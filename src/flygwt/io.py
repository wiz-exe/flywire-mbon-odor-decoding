"""Loading, writing and integrity-checking of connectome files.

SPECIFICATION (contract).  Function bodies are implemented against these
docstrings; the signatures and documented behaviour must not change.

Real file schemas (FlyWire v783, Zenodo 10.5281/zenodo.10676866)
----------------------------------------------------------------
``proofread_root_ids_783.npy``
    1-D int64 array of root ids (139,255 in the real file), arbitrary order.
``proofread_connections_783.feather``
    One row per (presynaptic neuron, postsynaptic neuron, neuropil) with at
    least one synapse.  Columns: ``pre_pt_root_id`` (int64),
    ``post_pt_root_id`` (int64), ``neuropil`` (string), ``syn_count`` (int),
    ``gaba_avg``, ``ach_avg``, ``glut_avg``, ``oct_avg``, ``ser_avg``,
    ``da_avg`` (float; mean transmitter probabilities over the synapses of the
    row).  No synapse-count threshold has been applied.
``per_neuron_neuropil_count_pre_783.feather`` / ``..._post_783.feather``
    Columns: ``pre_pt_root_id`` or ``post_pt_root_id`` (int64), ``neuropil``
    (string) and one integer count column whose name is not guaranteed
    (``count`` or ``Count``).  These count ALL synapses of a neuron, including
    those whose partner is not a proofread neuron.
``Supplemental_file1_neuron_annotations.tsv`` (flywire_annotations v3.2.0)
    Tab-separated, one row per neuron, 31 columns: ``supervoxel_id``,
    ``root_id``, ``pos_x``, ``pos_y``, ``pos_z``, ``soma_x``, ``soma_y``,
    ``soma_z``, ``nucleus_id``, ``flow``, ``super_class``, ``cell_class``,
    ``cell_sub_class``, ``supertype``, ``cell_type``, ``hemibrain_type``,
    ``ito_lee_hemilineage``, ``hartenstein_hemilineage``, ``top_nt``,
    ``top_nt_conf``, ``known_nt``, ``known_nt_source``, ``side``, ``nerve``,
    ``vfb_id``, ``fbbt_id``, ``status``, ``dimorphism``, ``matching_notes``,
    ``fru_dsx``, ``synonyms``.  ``root_id`` is the v783 root id.

All loaders must be robust to pandas 3 defaults (string dtype ``str``,
copy-on-write) and must read ids as int64 (never float).
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import scipy.sparse as sp

#: Column order of the per-row transmitter averages in the connections file.
NT_COLUMNS: tuple[str, ...] = ("gaba_avg", "ach_avg", "glut_avg", "oct_avg", "ser_avg", "da_avg")

#: The 31 columns of the v3.2.0 neuron annotation table, in file order.
ANNOTATION_COLUMNS: tuple[str, ...] = (
    "supervoxel_id", "root_id", "pos_x", "pos_y", "pos_z", "soma_x", "soma_y", "soma_z",
    "nucleus_id", "flow", "super_class", "cell_class", "cell_sub_class", "supertype",
    "cell_type", "hemibrain_type", "ito_lee_hemilineage", "hartenstein_hemilineage",
    "top_nt", "top_nt_conf", "known_nt", "known_nt_source", "side", "nerve", "vfb_id",
    "fbbt_id", "status", "dimorphism", "matching_notes", "fru_dsx", "synonyms",
)

_PRE_COLUMN = "pre_pt_root_id"
_POST_COLUMN = "post_pt_root_id"
_ROOT_ID_COLUMN = "root_id"
_NEUROPIL_COLUMN = "neuropil"
_SYN_COLUMN = "syn_count"
_COUNT_COLUMN = "count"
_ANNOTATED_COLUMN = "annotated"

_INT64_MAX = int(np.iinfo(np.int64).max)
_INT32_MAX = int(np.iinfo(np.int32).max)
_INT16_MAX = int(np.iinfo(np.int16).max)

# Dtypes of the non-text annotation columns; every other column is text.  The
# dtype depends on the column name only, never on the file content.  Identifier
# columns are nullable integers because supervoxel ids exceed 2**53 as well.
_ANNOTATION_INTEGER_COLUMNS: frozenset[str] = frozenset({"supervoxel_id", "nucleus_id"})
_ANNOTATION_FLOAT_COLUMNS: frozenset[str] = frozenset(
    {"pos_x", "pos_y", "pos_z", "soma_x", "soma_y", "soma_z", "top_nt_conf"}
)
_DIGITS_PATTERN = r"[0-9]+"
# The outer group keeps the alternation intact however the regex engine anchors a full match.
_FLOAT_PATTERN = r"(?:[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[nN][aA][nN])"


@dataclass(frozen=True)
class Connectome:
    """Neuron list plus the per-(pre, post, neuropil) connection rows.

    Attributes
    ----------
    root_ids : int64 array, shape (N,), strictly ascending.  Position = neuron index.
    src, dst : int32 arrays, shape (R,).  Neuron indices of the pre/postsynaptic neuron of each row.
    syn : int32 array, shape (R,).  Synapse count of each row (>= 1).
    neuropil : int16 array, shape (R,).  Code into ``neuropil_names``.
    neuropil_names : tuple of str, sorted ascending; code ``k`` means ``neuropil_names[k]``.
    nt_avg : float32 array, shape (R, 6) in ``NT_COLUMNS`` order, or ``None`` if not loaded.
    n_dropped_rows : rows of the file dropped because an endpoint was not in ``root_ids``.
    n_dropped_synapses : sum of ``syn_count`` over the dropped rows.

    Rows are sorted lexicographically by (src, dst, neuropil).  Self-connections
    (src == dst) are kept here; removing them is ``graph.collapse_pairs``' job.
    """

    root_ids: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    syn: np.ndarray
    neuropil: np.ndarray
    neuropil_names: tuple[str, ...]
    nt_avg: np.ndarray | None
    n_dropped_rows: int
    n_dropped_synapses: int

    @property
    def n_neurons(self) -> int:
        return int(self.root_ids.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.src.shape[0])


def _to_int64(values: np.ndarray, what: str) -> np.ndarray:
    """Cast an integer array to int64 without passing through a float."""
    if values.dtype.kind not in "iu":
        raise ValueError(f"{what} must have an integer dtype, got {values.dtype}")
    if values.dtype.kind == "u" and values.size and int(values.max()) > _INT64_MAX:
        raise ValueError(f"{what} holds values above the int64 range")
    return values.astype(np.int64, copy=False)


def _as_root_ids(root_ids: np.ndarray) -> np.ndarray:
    """Validate the neuron id array (1-D, integer, strictly ascending) and return it as int64."""
    ids = np.asarray(root_ids)
    if ids.ndim != 1:
        raise ValueError(f"root_ids must be 1-D, got shape {ids.shape}")
    ids = _to_int64(ids, "root_ids")
    if ids.size > 1 and not bool(np.all(ids[1:] > ids[:-1])):
        raise ValueError("root_ids must be strictly ascending (as returned by load_root_ids)")
    return ids


def _as_names(names: Sequence[str], what: str) -> tuple[str, ...]:
    """Validate a sequence of distinct neuropil names and return it as a tuple."""
    result = tuple(names)
    if not all(isinstance(name, str) for name in result):
        raise ValueError(f"{what} must contain only str")
    if len(set(result)) != len(result):
        raise ValueError(f"{what} contains duplicate names")
    return result


def _feather_column_names(path: Path) -> list[str]:
    """Column names of an Arrow IPC (Feather V2) file, read from its footer only."""
    with pa.OSFile(str(path), "rb") as source:
        return list(pa.ipc.open_file(source).schema.names)


def _read_feather_columns(path: Path, columns: Sequence[str]) -> pa.Table:
    """Read the named columns of a feather file; ``KeyError`` if one is absent."""
    available = _feather_column_names(path)
    missing = [name for name in columns if name not in available]
    if missing:
        raise KeyError(f"{path.name} lacks column(s) {missing}; found {available}")
    return feather.read_table(str(path), columns=list(columns))


def _integer_column(table: pa.Table, name: str) -> np.ndarray:
    """A table column as int64; ``ValueError`` unless it is a null-free integer column."""
    column = table.column(name)
    if not pa.types.is_integer(column.type):
        raise ValueError(f"column {name!r} must be stored as integers, found {column.type}")
    if column.null_count:
        raise ValueError(f"column {name!r} contains {column.null_count} missing value(s)")
    return _to_int64(column.to_numpy(), f"column {name!r}")


def _float_column(table: pa.Table, name: str) -> np.ndarray:
    """A table column as a float array in file precision (missing values become NaN)."""
    column = table.column(name)
    if not pa.types.is_floating(column.type):
        raise ValueError(f"column {name!r} must be stored as floats, found {column.type}")
    return column.to_numpy()


def _string_codes(
    column: pa.ChunkedArray, name: str, rows: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Encode a string column as int64 codes into its sorted distinct values.

    With ``rows`` (positions) only those rows are encoded, and only the values
    they use are listed.
    """
    is_dictionary = pa.types.is_dictionary(column.type)
    value_type = column.type.value_type if is_dictionary else column.type
    if not (
        pa.types.is_string(value_type) or pa.types.is_large_string(value_type) or pa.types.is_string_view(value_type)
    ):
        raise ValueError(f"column {name!r} must be stored as strings, found {column.type}")
    if column.null_count:
        raise ValueError(f"column {name!r} contains {column.null_count} missing value(s)")
    encoded = (column if is_dictionary else pc.dictionary_encode(column)).unify_dictionaries().combine_chunks()
    labels = encoded.dictionary.to_pylist()
    file_codes = encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if rows is not None:
        file_codes = file_codes[rows]
    used = np.flatnonzero(np.bincount(file_codes, minlength=len(labels)))
    used_labels = [labels[i] for i in used]
    if any(label is None for label in used_labels):
        raise ValueError(f"column {name!r} contains missing values")
    names = tuple(sorted(set(used_labels)))
    position = {label: code for code, label in enumerate(names)}
    remap = np.full(len(labels), -1, dtype=np.int64)
    remap[used] = np.array([position[label] for label in used_labels], dtype=np.int64)
    return remap[file_codes], names


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the lowercase hexadecimal MD5 digest of a file, read in chunks."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(data_dir: str | Path, manifest: dict[str, dict]) -> pd.DataFrame:
    """Check files in ``data_dir`` against a manifest.

    ``manifest`` maps file name -> ``{"md5": str, "bytes": int}`` (either key may
    be absent).  Returns one row per manifest entry with columns ``file``,
    ``exists`` (bool), ``bytes`` (int or <NA>), ``bytes_ok`` (bool or <NA>),
    ``md5`` (str or <NA>), ``md5_ok`` (bool or <NA>), ``ok`` (bool: exists and no
    failed check).  Never raises for a missing file.
    """
    data_dir = Path(data_dir)
    files: list[str] = []
    exists: list[bool] = []
    sizes: list[int | None] = []
    sizes_ok: list[bool | None] = []
    digests: list[str | None] = []
    digests_ok: list[bool | None] = []
    oks: list[bool] = []
    for name, expected in manifest.items():
        path = data_dir / name
        found = path.is_file()
        size = path.stat().st_size if found else None
        digest = md5_file(path) if found else None
        size_ok = None
        if found and "bytes" in expected:
            size_ok = bool(size == expected["bytes"])
        digest_ok = None
        if found and "md5" in expected:
            # Hexadecimal digests are case-insensitive; md5_file returns lowercase.
            digest_ok = isinstance(expected["md5"], str) and digest == expected["md5"].lower()
        files.append(name)
        exists.append(found)
        sizes.append(size)
        sizes_ok.append(size_ok)
        digests.append(digest)
        digests_ok.append(digest_ok)
        oks.append(found and size_ok is not False and digest_ok is not False)
    return pd.DataFrame(
        {
            "file": pd.Series(files, dtype="str"),
            "exists": pd.Series(exists, dtype=bool),
            "bytes": pd.Series(sizes, dtype="Int64"),
            "bytes_ok": pd.Series(sizes_ok, dtype="boolean"),
            "md5": pd.Series(digests, dtype="string"),
            "md5_ok": pd.Series(digests_ok, dtype="boolean"),
            "ok": pd.Series(oks, dtype=bool),
        }
    )


def load_root_ids(path: str | Path) -> np.ndarray:
    """Load the proofread root ids and return them as a strictly ascending int64 array.

    Raises ``ValueError`` if the array is not 1-D, not an integer dtype, or
    contains duplicates.
    """
    loaded = np.load(Path(path), allow_pickle=False)
    if not isinstance(loaded, np.ndarray):
        loaded.close()
        raise ValueError(f"{Path(path).name} must be a .npy file holding a single array")
    if loaded.ndim != 1:
        raise ValueError(f"{Path(path).name} must hold a 1-D array, got shape {loaded.shape}")
    ids = np.sort(_to_int64(loaded, "root ids"))
    if ids.size > 1 and bool(np.any(ids[1:] == ids[:-1])):
        raise ValueError(f"{Path(path).name} contains duplicate root ids")
    return ids


def neuron_index(root_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Map root ids to neuron indices.

    ``root_ids`` is the ascending id array.  Returns an int64 array the shape of
    ``ids`` holding the index of each id, or -1 where the id is not present.
    """
    root_ids = _as_root_ids(root_ids)
    ids = np.asarray(ids)
    missing = np.full(ids.shape, -1, dtype=np.int64)
    if ids.size == 0:
        return missing
    if ids.dtype.kind not in "iu":
        raise ValueError(f"ids must have an integer dtype (ids never pass through a float), got {ids.dtype}")
    if root_ids.size == 0:
        return missing
    if ids.dtype.kind == "u":
        # Unsigned values above the int64 range cannot be root ids; mask them before the cast.
        representable = ids <= np.asarray(_INT64_MAX, dtype=np.uint64)
        ids = np.where(representable, ids, 0).astype(np.int64)
    else:
        representable = np.True_
        ids = ids.astype(np.int64, copy=False)
    position = np.searchsorted(root_ids, ids)
    found = (root_ids[np.minimum(position, root_ids.size - 1)] == ids) & representable
    return np.where(found, position, -1).astype(np.int64, copy=False)


def load_connections(path: str | Path, root_ids: np.ndarray, with_nt: bool = True) -> Connectome:
    """Load the connections feather file into a :class:`Connectome`.

    Rows whose pre- or postsynaptic id is not in ``root_ids`` are dropped and
    counted.  Duplicate (pre, post, neuropil) rows, if any, are merged by summing
    ``syn_count`` and synapse-weighted averaging of the transmitter columns.
    Rows with ``syn_count < 1`` raise ``ValueError``.  With ``with_nt=False`` the
    transmitter columns are not read (saves memory) and ``nt_avg`` is ``None``.
    A missing transmitter column with ``with_nt=True`` raises ``KeyError``.
    """
    path = Path(path)
    root_ids = _as_root_ids(root_ids)
    wanted = [_PRE_COLUMN, _POST_COLUMN, _NEUROPIL_COLUMN, _SYN_COLUMN]
    if with_nt:
        wanted.extend(NT_COLUMNS)
    table = _read_feather_columns(path, wanted)

    syn = _integer_column(table, _SYN_COLUMN)
    if syn.size and int(syn.min()) < 1:
        raise ValueError(f"{path.name} has {int(np.count_nonzero(syn < 1))} row(s) with syn_count < 1")
    src = neuron_index(root_ids, _integer_column(table, _PRE_COLUMN))
    dst = neuron_index(root_ids, _integer_column(table, _POST_COLUMN))
    keep = (src >= 0) & (dst >= 0)
    n_dropped_rows = int(keep.size - np.count_nonzero(keep))
    # Added as Python integers: an int64 sum would wrap around silently beyond 2**63 - 1.
    n_dropped_synapses = int(syn[~keep].sum(dtype=object))

    # From here on every array holds the kept rows only; ``rows`` are their positions in the file.
    rows = np.flatnonzero(keep)
    src, dst, syn = src[rows], dst[rows], syn[rows]
    codes, names = _string_codes(table.column(_NEUROPIL_COLUMN), _NEUROPIL_COLUMN, rows)
    n_neurons, n_names = int(root_ids.size), len(names)
    if n_neurons > _INT32_MAX or n_names > _INT16_MAX + 1 or n_neurons**2 * max(n_names, 1) > _INT64_MAX:
        raise ValueError(
            f"{n_neurons} neurons x {n_names} neuropils exceed the int32 / int16 index types of a Connectome"
        )
    src, dst, codes = src.astype(np.int32), dst.astype(np.int32), codes.astype(np.int16)
    nt_table = table.select(list(NT_COLUMNS)) if with_nt else None
    del table  # frees the id, count and neuropil buffers of the file

    # Stable sort: duplicate rows keep their file order, so merged values are reproducible.
    order = np.argsort((src.astype(np.int64) * n_neurons + dst) * n_names + codes, kind="stable")
    src, dst, syn, codes, rows = src[order], dst[order], syn[order], codes[order], rows[order]
    is_first = np.ones(rows.size, dtype=bool)
    is_first[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1]) | (codes[1:] != codes[:-1])
    starts = np.flatnonzero(is_first)
    has_duplicates = starts.size < rows.size
    group_size = np.diff(np.append(starts, rows.size))
    in_group = group_size > 1

    # A merged count is at least its largest row and, every count being at least 1, at least its
    # number of rows.  The int64 sums are formed only when both fit in int32: they cannot wrap
    # around then, which makes the range check on the sums themselves exact.
    summable = rows.size == 0 or max(int(syn.max()), int(group_size.max())) <= _INT32_MAX
    syn_merged = np.add.reduceat(syn, starts) if summable and has_duplicates else syn
    if not summable or (syn_merged.size and int(syn_merged.max()) > _INT32_MAX):
        raise ValueError("a (pre, post, neuropil) synapse count exceeds the int32 range")

    nt_avg = None
    if nt_table is not None:
        nt_avg = np.empty((starts.size, len(NT_COLUMNS)), dtype=np.float32)
        for k, name in enumerate(NT_COLUMNS):
            values = _float_column(nt_table, name)[rows]
            nt_table = nt_table.drop_columns([name])  # each column is released once it is consumed
            merged = values[starts]
            if has_duplicates:
                # Rows without a duplicate keep their value bit-exactly; only real
                # groups are averaged (in float64, at the precision of the file).
                weighted = np.add.reduceat(values.astype(np.float64) * syn, starts) / syn_merged
                merged = np.where(in_group, weighted, merged)
            nt_avg[:, k] = merged

    return Connectome(
        root_ids=root_ids,
        src=src[starts],
        dst=dst[starts],
        syn=syn_merged.astype(np.int32),
        neuropil=codes[starts],
        neuropil_names=names,
        nt_avg=nt_avg,
        n_dropped_rows=n_dropped_rows,
        n_dropped_synapses=n_dropped_synapses,
    )


def _rows_for_writing(
    connectome: Connectome,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray | None]:
    """Validate a :class:`Connectome` and return ``(root_ids, src, dst, syn, neuropil, names, nt_avg)``.

    Everything that decides which rows the loader gives back must hold exactly:
    indices and codes in range, counts within [1, int32 max], names strictly
    ascending and rows strictly ascending by (src, dst, neuropil), so that a
    reloaded connectome has the same rows in the same order.  Dtypes are not
    insisted on, because casting checked values is lossless: any integer dtype
    is accepted, and ``nt_avg`` may be float32 or float64.
    """
    root_ids = _as_root_ids(connectome.root_ids)
    columns = []
    for field in ("src", "dst", "syn", "neuropil"):
        column = np.asarray(getattr(connectome, field))
        if column.ndim != 1 or column.dtype.kind not in "iu":
            raise ValueError(f"Connectome.{field} must be a 1-D integer array")
        columns.append(column)
    src, dst, syn, neuropil = columns
    n_rows = src.size
    if not (dst.size == syn.size == neuropil.size == n_rows):
        raise ValueError("Connectome.src, dst, syn and neuropil must have the same length")
    names = tuple(connectome.neuropil_names)
    if not all(isinstance(name, str) for name in names) or any(a >= b for a, b in zip(names, names[1:])):
        raise ValueError("Connectome.neuropil_names must hold str, sorted ascending without duplicates")
    nt_avg = connectome.nt_avg
    if nt_avg is not None:
        nt_avg = np.asarray(nt_avg)
        if nt_avg.dtype not in (np.float32, np.float64) or nt_avg.shape != (n_rows, len(NT_COLUMNS)):
            raise ValueError(
                f"Connectome.nt_avg must be None or a float32 / float64 array of shape ({n_rows}, {len(NT_COLUMNS)})"
            )
    if n_rows:
        if min(int(src.min()), int(dst.min())) < 0 or max(int(src.max()), int(dst.max())) >= root_ids.size:
            raise ValueError("Connectome.src / dst hold indices outside [0, n_neurons)")
        if int(syn.min()) < 1 or int(syn.max()) > _INT32_MAX:
            raise ValueError("Connectome.syn must hold counts between 1 and the int32 maximum")
        if int(neuropil.min()) < 0 or int(neuropil.max()) >= len(names):
            raise ValueError("Connectome.neuropil holds codes outside neuropil_names")
        same_src, same_dst = src[1:] == src[:-1], dst[1:] == dst[:-1]
        ascending = (src[1:] > src[:-1]) | (
            same_src & ((dst[1:] > dst[:-1]) | (same_dst & (neuropil[1:] > neuropil[:-1])))
        )
        if not bool(ascending.all()):
            raise ValueError("Connectome rows must be sorted by (src, dst, neuropil) without duplicate rows")
    return root_ids, src.astype(np.intp), dst.astype(np.intp), syn.astype(np.int64), neuropil, names, nt_avg


def write_connections(path: str | Path, connectome: Connectome) -> None:
    """Write a :class:`Connectome` in the real feather schema (inverse of ``load_connections``).

    If ``nt_avg`` is ``None`` the six transmitter columns are written as NaN.
    """
    root_ids, src, dst, syn, neuropil, names, nt_avg = _rows_for_writing(connectome)
    columns = {
        _PRE_COLUMN: pa.array(root_ids[src], type=pa.int64()),
        _POST_COLUMN: pa.array(root_ids[dst], type=pa.int64()),
        _NEUROPIL_COLUMN: pa.array(names, type=pa.string()).take(pa.array(np.ascontiguousarray(neuropil))),
        _SYN_COLUMN: pa.array(syn, type=pa.int64()),
    }
    for k, name in enumerate(NT_COLUMNS):
        if nt_avg is None:
            columns[name] = pa.array(np.full(src.size, np.nan, dtype=np.float32))
        else:
            columns[name] = pa.array(np.ascontiguousarray(nt_avg[:, k]))
    feather.write_feather(pa.table(columns), str(Path(path)))


def _text_as_int64(text: pd.Series, name: str) -> np.ndarray:
    """Parse decimal digit strings as int64 exactly (the values never pass through a float)."""
    valid = text.str.fullmatch(_DIGITS_PATTERN).to_numpy(dtype=bool)
    if not valid.all():
        raise ValueError(f"column {name!r} holds a value that is not a plain integer: {text[~valid].iloc[0]!r}")
    try:
        return text.to_numpy(dtype=np.str_).astype(np.int64)
    except OverflowError as error:
        raise ValueError(f"column {name!r} holds a value above the int64 range") from error


def _text_as_nullable_integer(text: pd.Series, name: str) -> pd.arrays.IntegerArray:
    """Parse an identifier column with missing values into a nullable ``Int64`` array.

    Empty fields are missing.  A literal such as ``"123.0"`` (an integer that was
    written through a float column) is accepted; its digits are parsed exactly.
    """
    missing = (text == "").to_numpy(dtype=bool)
    values = np.zeros(text.size, dtype=np.int64)
    present = text[~missing].str.replace(r"\.0*$", "", regex=True)
    values[~missing] = _text_as_int64(present, name)
    return pd.arrays.IntegerArray(values, missing)


def _text_as_float64(text: pd.Series, name: str) -> np.ndarray:
    """Parse decimal literals as float64 (correctly rounded); empty fields become NaN."""
    missing = (text == "").to_numpy(dtype=bool)
    present = text[~missing]
    valid = present.str.fullmatch(_FLOAT_PATTERN).to_numpy(dtype=bool)
    if not valid.all():
        raise ValueError(f"column {name!r} holds a value that is not a number: {present[~valid].iloc[0]!r}")
    values = np.full(text.size, np.nan, dtype=np.float64)
    values[~missing] = present.to_numpy(dtype=np.str_).astype(np.float64)
    return values


def _check_quoted_fields(raw: pd.DataFrame, path: Path) -> None:
    """``ValueError`` unless CSV quoting leaves the rows and fields of the annotation file unambiguous.

    ``raw`` is the table as pandas tokenised it, with CSV quoting (what ``DataFrame.to_csv``
    writes): a field that starts with a double quote runs to the closing quote, across every tab
    and line break in between, and text after the closing quote is appended to it.  In a file
    written without quoting, a single unbalanced leading quote would therefore merge the fields or
    the lines that follow it, and pandas reports nothing.  A file that holds a quote character is
    accepted only if

    * no field contains a line break, so every row of the table is one line of the file;
    * no column name contains a tab, so the header has the same fields either way;
    * every row has as many fields as the header if any field contains a tab.  A row that lost a
      separator to a quote is a field short, and pandas pads short rows without notice;
    * every field that starts with a quote also ends with its closing quote (strict CSV).

    Such a file has the same rows and fields with and without quoting whenever it is valid as plain
    tab-separated text; quoting then only removes the quotes that enclose a whole field and halves
    the doubled quotes inside it.
    """
    data = path.read_bytes()
    if b'"' not in data:
        return
    if any(separator in name for name in raw.columns for separator in "\t\r\n"):
        raise ValueError(f"{path.name}: a quoted field of the header contains a tab or a line break")
    n_quoted_tabs = 0
    for name in raw.columns:
        spans_lines = raw[name].str.contains("[\r\n]", regex=True).to_numpy(dtype=bool)
        if spans_lines.any():
            raise ValueError(
                f"{path.name}: a quoted field of column {name!r} spans several lines (table row "
                f"{int(np.flatnonzero(spans_lines)[0]) + 1}); the file must have one line per neuron"
            )
        n_quoted_tabs += int(raw[name].str.count("\t").sum())
    # Every tab of the file either separates two fields or lies inside a quoted field, and the lines
    # pandas skips (blank ones) hold none: the count below is reached by complete rows only.
    if n_quoted_tabs and data.count(b"\t") != (raw.shape[0] + 1) * (raw.shape[1] - 1) + n_quoted_tabs:
        raise ValueError(
            f"{path.name}: a quoted field contains a tab although a row has fewer fields than the "
            "header; a stray leading quote may have merged two fields"
        )
    # pandas has no strict mode; the csv module reads the same dialect and has one.
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", strict=True)
        try:
            for _ in reader:
                pass
        except csv.Error as error:
            raise ValueError(f"{path.name}: line {reader.line_num} is not well-formed CSV ({error})") from error


def load_annotations(path: str | Path, root_ids: np.ndarray) -> pd.DataFrame:
    """Load the neuron annotation TSV aligned to the neuron index.

    Returns a DataFrame with exactly ``len(root_ids)`` rows, a RangeIndex equal
    to the neuron index, a ``root_id`` int64 column equal to ``root_ids``, every
    other column present in the file (missing optional columns are simply
    absent; ``root_id`` is required), and an ``annotated`` bool column that is
    False for neurons absent from the file (their other fields are missing
    values).  Text columns are stripped of surrounding whitespace and empty
    strings become missing values.  If a root id occurs more than once in the
    file the first occurrence is kept.

    ``df.attrs`` records ``n_file_rows``, ``n_duplicate_ids``,
    ``n_not_in_root_ids`` and ``n_unannotated``.
    """
    path = Path(path)
    root_ids = _as_root_ids(root_ids)
    # Every field is read as text: nothing is inferred, so no id can pass through
    # a float and strings such as "NA" or "None" stay strings.
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")
    if not isinstance(raw.index, pd.RangeIndex):
        # pandas silently turns the first field into an index when rows are longer than the header.
        raise ValueError(f"{path.name}: data rows have more fields than the header")
    _check_quoted_fields(raw, path)
    if _ROOT_ID_COLUMN not in raw.columns:
        raise KeyError(f"{path.name} lacks the required column {_ROOT_ID_COLUMN!r}")
    if _ANNOTATED_COLUMN in raw.columns:
        raise ValueError(f"{path.name} already has a column named {_ANNOTATED_COLUMN!r}")

    file_ids = _text_as_int64(raw[_ROOT_ID_COLUMN].str.strip(), _ROOT_ID_COLUMN)
    is_repeat = pd.Series(file_ids).duplicated(keep="first").to_numpy()
    index = neuron_index(root_ids, file_ids)
    use = ~is_repeat & (index >= 0)

    parsed: dict[str, object] = {}
    for name in raw.columns:
        if name == _ROOT_ID_COLUMN:
            continue
        text = raw[name].str.strip()
        if name in _ANNOTATION_INTEGER_COLUMNS:
            parsed[name] = _text_as_nullable_integer(text, name)
        elif name in _ANNOTATION_FLOAT_COLUMNS:
            parsed[name] = _text_as_float64(text, name)
        else:
            parsed[name] = text.mask(text == "")
    aligned = pd.DataFrame(parsed, index=raw.index)[use].set_axis(index[use]).reindex(pd.RangeIndex(root_ids.size))

    annotated = np.zeros(root_ids.size, dtype=bool)
    annotated[index[use]] = True
    columns: dict[str, object] = {}
    for name in raw.columns:
        columns[name] = root_ids.copy() if name == _ROOT_ID_COLUMN else aligned[name]
    columns[_ANNOTATED_COLUMN] = annotated
    result = pd.DataFrame(columns, index=pd.RangeIndex(root_ids.size))
    result.attrs.update(
        n_file_rows=int(raw.shape[0]),
        n_duplicate_ids=int(np.count_nonzero(is_repeat)),
        n_not_in_root_ids=int(np.count_nonzero(~is_repeat & (index < 0))),
        n_unannotated=int(root_ids.size - np.count_nonzero(annotated)),
    )
    return result


def load_neuropil_counts(
    path: str | Path, root_ids: np.ndarray, neuropil_names: tuple[str, ...] | None = None
) -> tuple[sp.csr_array, tuple[str, ...]]:
    """Load a per-neuron per-neuropil synapse-count table.

    The id column is whichever of ``pre_pt_root_id`` / ``post_pt_root_id`` /
    ``root_id`` is present; the count column is the single remaining integer
    column (its name is not relied on).  Returns ``(counts, names)`` where
    ``counts`` is an (N, P) int64 ``csr_array`` and ``names`` the neuropil names
    of the P columns.  If ``neuropil_names`` is given it fixes the column order
    and any neuropil of the file not in it raises ``ValueError``; otherwise the
    names are the sorted unique neuropils of the file.  Rows for ids not in
    ``root_ids`` are ignored.  Duplicate (id, neuropil) rows are summed.
    """
    path = Path(path)
    root_ids = _as_root_ids(root_ids)
    table = feather.read_table(str(path))
    id_columns = [name for name in (_PRE_COLUMN, _POST_COLUMN, _ROOT_ID_COLUMN) if name in table.column_names]
    if not id_columns:
        raise KeyError(f"{path.name} has none of the id columns {(_PRE_COLUMN, _POST_COLUMN, _ROOT_ID_COLUMN)}")
    if len(id_columns) > 1:
        raise ValueError(f"{path.name} has more than one id column: {id_columns}")
    if _NEUROPIL_COLUMN not in table.column_names:
        raise KeyError(f"{path.name} lacks the column {_NEUROPIL_COLUMN!r}")
    count_columns = [
        field.name
        for field in table.schema
        if field.name not in (id_columns[0], _NEUROPIL_COLUMN) and pa.types.is_integer(field.type)
    ]
    if len(count_columns) != 1:
        raise ValueError(f"{path.name} must have exactly one integer count column, found {count_columns}")

    ids = _integer_column(table, id_columns[0])
    count = _integer_column(table, count_columns[0])
    if count.size and int(count.min()) < 0:
        raise ValueError(f"{path.name} has negative values in the count column {count_columns[0]!r}")
    codes, file_names = _string_codes(table.column(_NEUROPIL_COLUMN), _NEUROPIL_COLUMN)
    if neuropil_names is None:
        names = file_names
    else:
        names = _as_names(neuropil_names, "neuropil_names")
        position = {name: column for column, name in enumerate(names)}
        unknown = [name for name in file_names if name not in position]
        if unknown:
            raise ValueError(f"{path.name} has neuropil(s) that are not in neuropil_names: {unknown}")
        codes = np.array([position[name] for name in file_names], dtype=np.int64)[codes]

    rows = neuron_index(root_ids, ids)
    keep = rows >= 0
    shape = (int(root_ids.size), len(names))
    # scipy keeps the index dtype of the coordinates; it widens them itself if the matrix needs it.
    index_dtype = np.int32 if max(shape) <= _INT32_MAX else np.int64
    coordinates = (rows[keep].astype(index_dtype), codes[keep].astype(index_dtype))
    kept = count[keep]
    counts = sp.coo_array((kept, coordinates), shape=shape).tocsr()
    counts.sum_duplicates()
    # scipy adds int64 modulo 2**64.  The counts are non-negative, so an entry whose rows add up to
    # more than the int64 maximum comes out a multiple of 2**64 too small, and so does the total of
    # the matrix; both totals are taken in Python integers.  No sum can exceed ``largest * rows``,
    # which spares every realistic file the comparison.
    if kept.size and int(kept.max()) * kept.size > _INT64_MAX:
        if int(counts.data.sum(dtype=object)) != int(kept.sum(dtype=object)):
            raise ValueError(f"{path.name}: the rows of an (id, neuropil) pair add up to more than the int64 maximum")
    counts.eliminate_zeros()
    return counts, names


def write_neuropil_counts(
    path: str | Path, root_ids: np.ndarray, counts: sp.csr_array, neuropil_names: tuple[str, ...], id_column: str
) -> None:
    """Write a per-neuron per-neuropil count table in the real feather schema.

    ``id_column`` is ``"pre_pt_root_id"`` or ``"post_pt_root_id"``; the count
    column is named ``count``; zero entries are not written.
    """
    if id_column not in (_PRE_COLUMN, _POST_COLUMN):
        raise ValueError(f"id_column must be {_PRE_COLUMN!r} or {_POST_COLUMN!r}, got {id_column!r}")
    root_ids = _as_root_ids(root_ids)
    names = _as_names(neuropil_names, "neuropil_names")
    if not sp.issparse(counts):
        raise TypeError(f"counts must be a scipy sparse array, got {type(counts).__name__}")
    if counts.shape != (root_ids.size, len(names)):
        raise ValueError(f"counts has shape {counts.shape}, expected {(root_ids.size, len(names))}")
    if counts.dtype.kind not in "iu":
        raise ValueError(f"counts must have an integer dtype, got {counts.dtype}")
    matrix = sp.csr_array(counts, copy=True)
    matrix.sum_duplicates()
    if matrix.nnz and int(matrix.data.min()) < 0:
        raise ValueError("counts must be non-negative")
    stored = matrix.data != 0
    rows = np.repeat(np.arange(root_ids.size), np.diff(matrix.indptr))[stored]
    table = pa.table(
        {
            id_column: pa.array(root_ids[rows], type=pa.int64()),
            _NEUROPIL_COLUMN: pa.array(names, type=pa.string()).take(pa.array(matrix.indices[stored])),
            _COUNT_COLUMN: pa.array(_to_int64(matrix.data[stored], "counts"), type=pa.int64()),
        }
    )
    feather.write_feather(table, str(Path(path)))
