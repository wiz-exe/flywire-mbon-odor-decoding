"""Signed anatomical load, realized donor contrasts and source-score decomposition."""
import numpy as np
import pandas as pd
from pilot93_archive import OUT,R,P92,SOURCE,TARGET,quiet,save,summary,bounds


def main():
    with np.load(OUT/"cell_differences.npz") as z:
        x=z["arrival_A_minus_B"].reshape(-1,96).astype(np.int32)
        y=z["input_A_minus_B"].reshape(-1,96)
        spikes=z["count_A_minus_B"].reshape(-1,96)
        np.testing.assert_array_equal(z["source_root_ids"],SOURCE.root_id)
    q=quiet()
    all_edges=pd.read_csv(R/"pilot_38/target_inputs.csv.gz")
    edges=all_edges.loc[all_edges.from_mbon].copy()
    keys=["pre_root_id","post_root_id","signed_synapses"]
    pd.testing.assert_frame_equal(edges[keys].reset_index(drop=True),pd.read_csv(R/"pilot_38/mbon_to_targets.csv")[keys])
    ii=pd.Index(SOURCE.root_id).get_indexer(edges.pre_root_id)
    jj=pd.Index(TARGET.root_id).get_indexer(edges.post_root_id)
    w=edges.signed_synapses.to_numpy()
    assert ii.min()>=0 and jj.min()>=0 and not edges.duplicated(keys[:2]).any()
    mat=np.zeros((96,96),np.int32)
    mat[ii,jj]=w
    np.testing.assert_array_equal(x@mat,y)
    group=np.where(q,"silent29","other67")
    edges["group"]=group[jj]
    edges["source_slot"],edges["target_slot"]=ii,jj
    edges["sign"]=np.where(w>0,"exc","inh")
    edges["pairs"]=len(x)
    edges["sum_signed_contribution"]=x.sum(0)[ii]*w
    edges["sum_absolute_contribution"]=np.abs(x).sum(0)[ii]*np.abs(w)
    edges["nonzero_pairs"]=(x!=0).sum(0)[ii]
    mean,l,h=bounds(x.reshape(6144,6,96).mean(1))
    edges["mean_signed_per_pair"]=mean[ii]*w
    edges["signed_lo95"]=np.minimum(l[ii]*w,h[ii]*w)
    edges["signed_hi95"]=np.maximum(l[ii]*w,h[ii]*w)
    mean,l,h=bounds(np.abs(x).reshape(6144,6,96).mean(1))
    edges["mean_absolute_per_pair"]=mean[ii]*np.abs(w)
    edges["absolute_lo95"]=l[ii]*np.abs(w)
    edges["absolute_hi95"]=h[ii]*np.abs(w)
    save("edge_contributions.csv.gz",edges)
    bycell=[];grouprows=[]
    sources=SOURCE.copy()
    with np.load(R/"pilot_49/source_reader.npz") as z:
        np.testing.assert_array_equal(z["source_root_ids"],SOURCE.root_id)
        for k in ("scale","coef","raw_coef"):
            sources[k]=z[k]
    contribution=x*sources.raw_coef.to_numpy()
    checks=pd.read_csv(P92/"stage_2/pairs.csv.gz",usecols=["source_delta"])
    np.testing.assert_allclose(contribution.sum(1),checks.source_delta,atol=4e-14,rtol=0)
    np.savez_compressed(OUT/"source_pair_contributions.npz",contribution=contribution,source_root_ids=SOURCE.root_id,
                        block=np.repeat(np.arange(1,6145),6),recipient=np.tile(list("AB")*3,6144),
                        duration_ms=np.tile([125,125,250,250,375,375],6144))
    sources["pairs"]=len(x)
    sources["mean_abs_score_contribution"]=np.abs(contribution).mean(0)
    sources["nonzero_score_pairs"]=(contribution!=0).sum(0)
    m,l,h=bounds(contribution.reshape(6144,6,96).mean(1))
    sources["mean_score_contribution"]=m;sources["lo95"]=l;sources["hi95"]=h
    for sign,a in (("exc",np.maximum(mat,0)),("inh",np.minimum(mat,0))):
        realized=x@a
        abs_realized=np.abs(x)@np.abs(a)
        whole=all_edges.loc[(all_edges.signed_synapses>0) if sign=="exc" else (all_edges.signed_synapses<0)]
        load=whole.groupby("post_root_id").signed_synapses.apply(lambda s:s.abs().sum()).reindex(TARGET.root_id,fill_value=0).to_numpy()
        tab=TARGET.copy()
        tab["group"]=group;tab["sign"]=sign;tab["pairs"]=len(x)
        tab["all_incoming_abs_synapses"]=load
        tab["mbon_connections"]=(a!=0).sum(0);tab["mbon_abs_synapses"]=np.abs(a).sum(0)
        tab["signed_sum_over_pairs"]=realized.sum(0);tab["abs_sum_over_edges_pairs"]=abs_realized.sum(0)
        tab["mean_signed"]=realized.mean(0);tab["mean_sum_abs_edges"]=abs_realized.mean(0)
        tab["mean_abs_net"]=np.abs(realized).mean(0)
        for col,array in (("mean_signed",realized),("mean_sum_abs_edges",abs_realized)):
            m,l,h=bounds(array.reshape(6144,6,96).mean(1))
            np.testing.assert_allclose(m,tab[col])
            tab[col+"_lo95"]=l;tab[col+"_hi95"]=h
        bycell.append(tab)
        for label,keep in (("silent29",q),("other67",~q)):
            sources[f"{label}_{sign}_synapses"]=np.abs(a[:,keep]).sum(1)
            pairm=np.stack((realized[:,keep].mean(1),abs_realized[:,keep].mean(1)),axis=1).reshape(6144,6,2).mean(1)
            tab2=summary(["signed","sum_absolute_edges"],pairm)
            grouprows.append(tab2.assign(group=label,sign=sign,targets=keep.sum(),pairs=len(x),
                all_incoming_abs_synapses=load[keep].sum(),mbon_edges=(a[:,keep]!=0).sum(),mbon_abs_synapses=np.abs(a[:,keep]).sum(),
                mbon_abs_synapses_per_target=np.abs(a[:,keep]).sum()/keep.sum(),
                aggregate_signed=realized[:,keep].sum(),aggregate_absolute=abs_realized[:,keep].sum()))
    save("target_inputs.csv",pd.concat(bycell));save("group_inputs.csv",pd.concat(grouprows))
    for lab in ("silent29","other67"):
        sources[lab+"_synapses"]=sources[lab+"_exc_synapses"]+sources[lab+"_inh_synapses"]
    sources["silent_load_fraction"]=sources.silent29_synapses/(sources.silent29_synapses+sources.other67_synapses).replace(0,np.nan)
    sources=sources.sort_values(["mean_abs_score_contribution","root_id"],ascending=[False,True])
    sources["rank"]=np.arange(1,97)
    save("source_weights_and_targets.csv",sources)
    groups=[]
    for label,subset in (("top10",sources.iloc[:10]),("all96",sources),("remaining86",sources.iloc[10:])):
        for field in ["mean_abs_score_contribution","silent29_synapses","other67_synapses","silent_load_fraction"]:
            arr=subset[field].dropna()
            groups.append(dict(group=label,metric=field,sources=len(subset),valid=len(arr),total=arr.sum(),mean=arr.mean(),
                q25=arr.quantile(.25),median=arr.median(),q75=arr.quantile(.75),minimum=arr.min(),maximum=arr.max()))
    save("source_distributions.csv",groups)
    assoc=[]
    for label,keep in (("silent29",q),("other67",~q),("all",np.ones(96,bool))):
        net=y[:,keep]; out=spikes[:,keep]
        for description,mask in (("net_nonzero",net!=0),("net_zero",net==0),("both_nonzero",(net!=0)&(out!=0))):
            eligible=mask.sum(1)
            success=(mask&((net*out>0) if description=="both_nonzero" else (out!=0))).sum(1)
            if eligible.sum():
                ratios=summary(["same_sign" if description=="both_nonzero" else "count_changes"],
                    np.column_stack([success,eligible]).reshape(6144,6,2).mean(1),statistic=lambda v:v[:,:1]/v[:,1:])
                assoc.append(ratios.assign(group=label,given=description,events=success.sum(),cell_pairs=eligible.sum()))
            else:
                assoc.append(pd.DataFrame([dict(metric="same_sign",group=label,given=description,events=0,cell_pairs=0,blocks=6144)]))
    save("input_output_conditional.csv",pd.concat(assoc))


if __name__=="__main__":
    main()
