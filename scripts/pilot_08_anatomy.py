"""Anatomical selection and the source/target laterality audit for Pilot 08."""
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from run_pilot_07 import ROOT, OUT as P7, sha, read_json, freeze
from flygwt import config, io

OUT = ROOT / "results/pilot_08"
FIELDS = ["root_id","supervoxel_id","cell_type","cell_class","super_class","side","nerve"]
MOTORS = ["DNa03_left","DNa03_right","DNa02_left","DNa02_right"]


def frame(path):
    return pd.read_csv(path,dtype={"root_id":str,"supervoxel_id":str},keep_default_na=False)


def annotations():
    return pd.read_csv(config.data_dir()/"Supplemental_file1_neuron_annotations.tsv",sep="\t",
                       dtype=str,keep_default_na=False).set_index("root_id",drop=False)


def select(net, ids, ann, proof, parent, sources, unit):
    """Search two directed edges in the same signed CSR that generates spikes."""
    pn = parent[parent.use_A].model_index.to_numpy()
    motor = parent[parent.role.isin(MOTORS)].set_index("model_index").role.to_dict()
    assert len(pn)==49 and len(motor)==4
    def outgoing(source):
        rows=[]
        for pre in source:
            lo,hi=net.indptr[pre:pre+2]
            rows.append(pd.DataFrame(dict(pre=pre,post=net.indices[lo:hi],
                                         signed_count=np.rint(net.weights[lo:hi]/unit).astype(int))))
        return pd.concat(rows,ignore_index=True)
    first=outgoing(pn)
    idx=np.flatnonzero(np.isin(net.indices,list(motor)))
    last=pd.DataFrame(dict(pre=np.searchsorted(net.indptr,idx,side="right")-1,post=net.indices[idx],
                           signed_count=np.rint(net.weights[idx]/unit).astype(int)))
    mids=sorted(set(first.post)&set(last.pre))
    inv=ann.reindex(ids[mids].astype(str))[FIELDS].copy()
    inv.index=ids[mids].astype(str)
    inv["root_id"]=inv.index
    inv["model_index"]=mids
    inv["proofread"]=np.isin(ids[mids],proof)
    inv["selected"]=inv.proofread & inv.super_class.eq("central") & ~inv.cell_class.eq("ALPN") & ~inv.model_index.isin(motor)
    inv["n_input_PNs"]=inv.model_index.map(first.groupby("post").pre.nunique())
    orn_edges=outgoing(sources.loc[sources.odor=="A","model_index"])
    inv["n_input_A_ORNs"]=inv.model_index.map(orn_edges.groupby("post").pre.nunique()).fillna(0).astype(int)
    for role in MOTORS:
        subset=last[last.post.map(motor)==role].set_index("pre").signed_count
        inv["to_"+role]=inv.model_index.map(subset).fillna(0).astype(int)
    inv.to_csv(OUT/"candidate_inventory.csv",index=False)
    selected=inv[inv.selected].copy()
    assert not set(selected.model_index)&set(sources.model_index)
    first=first[first.post.isin(selected.model_index)]
    last=last[last.pre.isin(selected.model_index)]
    legs=pd.concat([first.assign(leg="PN_to_candidate"),last.assign(leg="candidate_to_DN")],ignore_index=True)
    legs["pre_root_id"]=ids[legs.pre].astype(str)
    legs["post_root_id"]=ids[legs.post].astype(str)
    legs.to_csv(OUT/"candidate_edges.csv",index=False)
    cells=ann.loc[parent.root_id,FIELDS].copy()
    cells["model_index"]=parent.model_index.to_numpy()
    cells["role"]=parent.role.to_numpy()
    cells["A_PN"]=parent.use_A.to_numpy()
    cells["B_PN"]=parent.use_B.to_numpy()
    for name in ["DNa03","DNa02"]:
        selected["relay_"+name]=selected[["to_"+name+"_left","to_"+name+"_right"]].ne(0).any(axis=1)
        cells["relay_"+name]=False
    selected=selected.assign(role="relay",A_PN=False,B_PN=False)
    cells=pd.concat([cells,selected[cells.columns]],ignore_index=True).sort_values("root_id").reset_index(drop=True)
    assert cells.root_id.is_unique and np.array_equal(ids[cells.model_index],cells.root_id.astype("int64"))
    cells.index.name="channel"
    cells.to_csv(OUT/"readouts.csv")
    return cells


def subset_feather(path,roots,columns):
    batches=[]
    keys=pa.array(roots,type=pa.int64())
    with pa.memory_map(str(path)) as source:
        reader=pa.ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch=reader.get_batch(i).select(columns)
            batches.append(batch.filter(pc.is_in(batch.column("pre_pt_root_id"),value_set=keys)))
    return pa.Table.from_batches(batches).to_pandas().rename(columns={"pre_pt_root_id":"pre","post_pt_root_id":"post"})


def audit_va2(ids, ann, proof, parent, sources):
    data=config.data_dir()
    files=["per_neuron_neuropil_count_pre_783.feather","proofread_connections_783.feather"]
    provenance={r["file"]:r for r in read_json(data/"PROVENANCE.json") if "file" in r}
    for name in files:
        assert sha(data/name)==provenance[name]["sha256"]
    with zipfile.ZipFile(data/"flywire_annotations-v3.2.0.zip") as z:
        path=next(x for x in z.namelist() if x.endswith("supplemental_files/README.md"))
        doc=z.read(path)
        assert b"nerve-entry side for sensory/ascending neurons" in doc
        tab=z.read(path.replace("README.md","Supplemental_file1_neuron_annotations.tsv"))
        assert hashlib.sha256(tab).hexdigest()==sha(data/"Supplemental_file1_neuron_annotations.tsv")
    chosen=sources[sources.odor.eq("B")].set_index("root_id")
    va=ann[ann.cell_type.eq("ORN_VA2") | ann.index.isin(chosen.index)][FIELDS].copy()
    va["selected"]=va.index.isin(chosen.index)
    va["source_side"]=chosen.side
    va["source_rank"]=chosen["rank"].astype("Int64")
    va["model_index"]=pd.Index(ids).get_indexer(va.root_id.astype("int64"))
    va["proofread"]=np.isin(va.root_id.astype("int64"),proof)
    va["source_matches"]=pd.Series(pd.NA,index=va.index,dtype="boolean")
    audit=va.loc[chosen.index]
    old=frame(ROOT/"results/pilot_06/cell_ids.csv").set_index("root_id").loc[chosen.index]
    match=(audit.side.eq(chosen.side) & audit.nerve.eq("AN") & audit.cell_type.eq("ORN_VA2") &
           audit.super_class.eq("sensory") & audit.cell_class.eq("olfactory") & audit.proofread &
           audit.model_index.eq(chosen.model_index) & audit.supervoxel_id.eq(old.supervoxel_id))
    va.loc[chosen.index,"source_matches"]=match
    roots=va.root_id.astype("int64")
    all_pre=subset_feather(data/files[0],roots,["pre_pt_root_id","neuropil","count"])
    edges=subset_feather(data/files[1],roots,["pre_pt_root_id","post_pt_root_id","neuropil","syn_count"])
    for df in [all_pre,edges]:
        df["neuropil"]=df.neuropil.astype("string").fillna("unassigned")
        df["pre"]=df.pre.astype(str)
    edges["post"]=edges.post.astype(str)
    assert np.all(np.isin(edges.post.astype("int64"),proof))
    edges["target_side"]=edges.post.map(ann.side).fillna("").replace("","unknown")
    edges["target_class"]=edges.post.map(ann.cell_class).fillna("").replace("","unknown")
    edges["target_type"]=edges.post.map(ann.cell_type).fillna("")
    edges["B_PN"]=edges.post.isin(parent[parent.use_B].root_id)
    edges["source_side"]=edges.pre.map(va.side)
    edges["selected"]=edges.pre.map(va.selected)
    all_pre.to_csv(OUT/"va2_all_outputs_by_neuropil.csv",index=False)
    edges.to_csv(OUT/"va2_partner_edges.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for label,df,col in [("all",all_pre,"count"),("proofread",edges,"syn_count")]:
        wide=df.pivot_table(index="pre",columns="neuropil",values=col,aggfunc="sum",fill_value=0,observed=True)
        l,r=(wide[k].reindex(va.index,fill_value=0) for k in ["AL_L","AL_R"])
        va[label+"_AL_L"],va[label+"_AL_R"]=l,r
        va[label+"_outside_AL"]=wide.sum(axis=1).reindex(va.index,fill_value=0)-l-r
        va[label+"_ipsi_fraction"]=np.where(va.side=="left",l,r)/((l+r).replace(0,np.nan))
    va["bilateral"]=(va.all_AL_L>0)&(va.all_AL_R>0)
    va.to_csv(OUT/"va2_orn_audit.csv",index=False)
    nested=[]
    for name,mask in [("all_proofread",edges.selected),("all_ALPN",edges.selected & edges.target_class.eq("ALPN")),
                      ("B_PN",edges.selected & edges.B_PN),("VA2_adPN",edges.selected & edges.target_type.eq("VA2_adPN"))]:
        g=edges[mask].groupby(["source_side","neuropil","target_side"],dropna=False).syn_count.sum()
        nested.append(g.reset_index().assign(target_group=name))
    pd.concat(nested).to_csv(OUT/"va2_neuropil_by_target_side.csv",index=False)
    spec=dict(source_files={name:provenance[name] for name in files},annotation_dictionary=path,
              dictionary_sha256=hashlib.sha256(doc).hexdigest(),selected=len(chosen),
              side_matches=int(match.sum()),all_labels_match=bool(match.all()),
              rows_per_antenna=chosen.side.value_counts().to_dict(),annotation_sha256=hashlib.sha256(tab).hexdigest())
    freeze(OUT/"va2_provenance.json",spec)
    return spec
