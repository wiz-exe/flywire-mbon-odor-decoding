"""Verify anatomy and reader locks, summarize recorded dynamical paths and paired controls."""
import json
import numpy as np
import pandas as pd
from flygwt import config
from pilot93_archive import R,ROOT,OUT,P89,P92,STAGE,SOURCE,TARGET,CONDS,quiet,save,sha,summary


def audit_cells():
    audit=json.loads((P92/'stage_1/structural_audit.json').read_bytes())
    for name,checksum in audit['code_input_sha256'].items():
        assert sha(ROOT/name)==checksum
    anatomy=json.loads((R/'pilot_34/anatomy_lock.json').read_bytes())
    for name,checksum in anatomy['files'].items():
        assert sha(R/'pilot_34'/name)==checksum
    cells=pd.read_csv(P92/'stage_1/cells.csv',dtype={'supervoxel_id':'string'})
    cols=['root_id','cell_type','side','cell_class','super_class']
    path=config.data_dir()/'Supplemental_file1_neuron_annotations.tsv'
    annot=pd.read_csv(path,sep='\t',usecols=cols)
    types=annot.set_index('root_id').loc[cells.root_id].reset_index()
    np.testing.assert_array_equal(types.cell_type,cells.cell_type)
    np.testing.assert_array_equal(types.side,cells.side)
    cells['cell_class']=types.cell_class
    cells['super_class']=types.super_class
    registry=pd.read_csv(R/'pilot_04a/cell_ids.csv').query("eligible and cell_class=='MBON'")
    np.testing.assert_array_equal(np.sort(registry.root_id),np.sort(SOURCE.root_id))
    refs=pd.read_csv(R/'pilot_34/candidate_ranking.csv')
    ordered=refs.sort_values(['absolute_synapses','root_id'],ascending=[False,True])
    assert len(ordered)==11439 and not ordered.root_id.isin(SOURCE.root_id).any()
    np.testing.assert_array_equal(sorted(ordered.head(96).root_id),sorted(TARGET.root_id))
    np.testing.assert_array_equal(cells.root_id,np.r_[SOURCE.root_id,TARGET.root_id])
    cells['population']=list(['source']*96)+list(np.where(quiet(),'silent29','other67'))
    save('v783_cells.csv',cells)
    save('cell_types.csv',cells.groupby(['population','cell_type','side'],dropna=False).size().rename('cells').reset_index())
    save('cutoff.csv',ordered[ordered.absolute_synapses==254].assign(selected=lambda x:x['rank']<=96))
    readers=pd.read_csv(P92/'stage_1/readers.csv')
    for row in readers.itertuples():
        base=R/f'pilot_{row.pilot}'
        filename={46:'donor_reader',48:'input_reader',49:'source_reader',51:'logistic_reader',53:'logistic_reader'}[row.pilot]
        assert sha(base/(filename+'.npz'))==row.reader_sha256
        assert sha(ROOT/f'scripts/fit_pilot_{row.pilot}.py')==row.fit_sha256
    for label in ['temporal_frozen','frozen']:
        for name,checksum in json.loads((STAGE/(label+'.json')).read_bytes())['files'].items():
            assert sha(ROOT/name)==checksum
    verify={}
    with np.load(OUT/'cell_differences.npz') as z:
        for pilot,reader,key,hist in [(49,'source_reader','arrival_A_minus_B',22796),
                                     (48,'input_reader','input_A_minus_B',22763),
                                     (46,'donor_reader','count_A_minus_B',18491)]:
            with np.load(R/f'pilot_{pilot}'/(reader+'.npz')) as w:
                gap=z[key]@w['raw_coef']
                wins=int((gap>float(w['tolerance'])).sum())
                ties=int((abs(gap)<=float(w['tolerance'])).sum())
                assert wins==hist and ties==0
                verify[str(pilot)]={'correct':wins,'ties':ties,'pairs':gap.size}
    verify.update(annotation_sha256=sha(path),materialization=783,annotation='v3.2.0',targets=96,sources=96)
    (OUT/'audit.json').write_text(json.dumps(verify,indent=2)+'\n',encoding='utf-8')


def phase():
    a=pd.read_csv(OUT/'source_reset_and_scores.csv.gz')
    assert a.steps_with_different_incoming_events.sum()==a.departures_from_equal_state.sum()==0
    carry=a.different_arrival_times_late
    rows=[]
    for lab,m in [('all',np.ones(len(a),bool)),('state_diff_at_500',a.different_state_at_500ms),
                  ('different_late_arrivals',carry),('unequal_late_arrival_counts',a.arrival_delta_late!=0),
                  ('nonzero_source_score',a.source_score_contribution!=0)]:
        part=a[m]
        rows.append(dict(group=lab,cells_pairs=len(part),blocks=16,source_roots=part.root_id.nunique(),
                    first_mismatch_observed=part.first_unmatched_spike_ms.notna().sum(),
                    median_first_unmatched_ms=part.first_unmatched_spike_ms.median(),
                    regained_exact_state=part.first_equal_state_ms.notna().sum(),
                    median_rejoin_ms_among_observed=part.first_equal_state_ms.median(),
                    different_late_arrival_times=part.different_arrival_times_late.sum(),
                    unequal_late_counts=(part.arrival_delta_late!=0).sum(),nonzero_score=(part.source_score_contribution!=0).sum(),
                    sum_signed_score=part.source_score_contribution.sum(),sum_abs_score=part.source_score_contribution.abs().sum()))
    save('source_phase_summary.csv',rows)
    subset=a.query("block==1 and duration_ms==125 and recipient=='A' and source_score_contribution!=0").copy()
    subset['abs_score']=subset.source_score_contribution.abs()
    subset=subset.sort_values(['abs_score','root_id'],ascending=[False,True])
    # Illustrations only: one non-rejoining and one rejoining late-score contributor.
    examples=[subset[subset.first_equal_state_ms.isna()].iloc[0],subset[subset.first_equal_state_ms>500].iloc[0]]
    rec=[]
    with np.load(P92/'stage_3/dynamics_example.npz') as z:
        np.testing.assert_array_equal(z['source_indices'],SOURCE.model_index)
        for row in examples:
            i=int(row.slot)
            t=round((row.first_unmatched_spike_ms-375)*10)
            spike=[z[f'source_{o}_spiked'][:,i] for o in 'AB']
            assert bool(spike[0][t])!=bool(spike[1][t])
            steps={t:'first_unmatched_reset',1250:'late_start'}
            for o in 'AB':
                ms=row[f'first_reset_{o}_after_divergence_ms']
                if pd.notna(ms):
                    time=round((ms-375)*10)
                    steps[time]=steps.get(time,'')+f' next_reset_{o}'
            if pd.notna(row.first_equal_state_ms):
                equal=round((row.first_equal_state_ms-375)*10)
                steps[equal-1]='step_before_exact_state_equality'
                steps[equal]='first_equal_boundary'
            for step,label in sorted(steps.items()):
                item=dict(block=1,duration_ms=125,recipient='A',root_id=int(row.root_id),slot=i,
                       event=label.strip(),step_time_ms=375+.1*step,arrival_delta_late=row.arrival_delta_late,
                       score=row.source_score_contribution)
                for o in 'AB':
                    for field in ('v_mV','g_mV','remaining_steps'):
                        v=z[f'source_{o}_{field}'][:,i]
                        item[f'{o}_before_{field}']=v[step]
                        item[f'{o}_after_{field}']=v[step+1]
                    item[o+'_prethreshold_mV']=z[f'source_{o}_voltage_before_threshold_mV'][step,i]
                    item[o+'_spiked']=bool(z[f'source_{o}_spiked'][step,i])
                    assert item[o+'_spiked']==(item[o+'_before_remaining_steps']==0 and item[o+'_prethreshold_mV']> -45)
                    if item[o+'_spiked']:
                        assert item[o+'_after_v_mV']==-52 and item[o+'_after_g_mV']==0
                rec.append(item)
    save('phase_examples.csv',rec)


def joint_summaries():
    q=quiet()
    tonic=pd.read_csv(OUT/'tonic_transitions_by_cell.csv')
    tonic['population']=np.where(tonic.root_id.isin(TARGET.root_id[q]),'silent29','other67')
    save('tonic_by_population.csv',tonic.groupby(['population','group']).agg(targets=('root_id','size'),
        affected=('n',lambda x:(x>0).sum()),n=('n','sum'),population_hz_contribution=('hz_contribution_to_population','sum')).reset_index())
    occ=pd.read_csv(OUT/'occupancy.csv')
    occ['population']=np.where(occ.root_id.isin(TARGET.root_id[q]),'silent29','other67')
    sums=[]
    for (dose,pop),t in pd.concat([occ,occ.assign(population='all')]).groupby(['dose_mV','population']):
        sums.append(dict(population=pop,dose_mV=dose,target_bins=len(t),paired_indicators=t.pairs.sum(),
                    both_one=t.both_one.sum(),change=(t.only_A+t.only_B).sum(),all_both_one=(t.both_one_rate==1).sum(),
                    all_both_zero=(t.both_zero==t.pairs).sum(),both_one_rate=t.both_one_rate.mean(),change_rate=t.changed_rate.mean()))
    save('occupancy_groups.csv',sums)
    with np.load(OUT/'cell_differences.npz') as z:
        values=z['count_A_minus_B']
        freq=[]
        for i,(di,oi) in enumerate(CONDS):
            for j,(dj,oj) in enumerate(CONDS[:i]):
                prod=values[:,i].astype(int)*values[:,j]
                for name,s in [('all',np.ones(96,bool)),('other67',~q)]:
                    x=prod[:,s]
                    freq.append(dict(condition1=f'{di}_{oi}',condition2=f'{dj}_{oj}',group=name,
                            denominator=x.size,opposite=(x<0).sum(),same_nonzero=(x>0).sum(),either_zero=(x==0).sum()))
        save('context_sign_combinations.csv',freq)


if __name__=='__main__':
    audit_cells()
    phase()
    joint_summaries()
