"""flygwt: tests for a Global-Neuronal-Workspace-like architecture in Drosophila connectomes.

Conventions binding for every module
------------------------------------
* Neurons are indexed ``0..N-1`` in ascending order of their 64-bit root id.
* A directed connection goes from a presynaptic neuron ``src`` to a postsynaptic
  neuron ``dst``.
* Sparse adjacency matrices are ``scipy.sparse.csr_array`` with
  ``A[src, dst] = weight``: row = presynaptic, column = postsynaptic.  The
  out-edges of neuron ``i`` are row ``i``; its in-edges are column ``i``.
* Weights are synapse counts unless a function says otherwise.  "Degree" counts
  distinct partners; "strength" sums synapse counts.
* A *simple* directed graph has no self-loops and no duplicate ``(src, dst)``
  pair.  A reciprocal pair ``i -> j`` and ``j -> i`` is two edges.
* All randomness comes from an explicit integer ``seed`` or a
  ``numpy.random.Generator`` argument.  No function touches global RNG state,
  and the same inputs with the same seed give bit-identical outputs.
* Root ids exceed 2**53 and must never pass through a float.
"""

import os as _os
from pathlib import Path as _Path

# Keep numba's on-disk cache out of the (cloud-synced) source tree.
_cache_root = _os.environ.get("LOCALAPPDATA") or str(_Path.home() / ".cache")
_os.environ.setdefault("NUMBA_CACHE_DIR", str(_Path(_cache_root) / "flygwt" / "numba_cache"))

__version__ = "0.1.0"
