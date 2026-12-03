"""Compare figure estimates with the supplied manuscript at the printed precision."""
import argparse
import csv
import hashlib
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
from paths import R,ROOT,BUILD,read,sha

def main(doc):
    ref=ROOT/'manuscript/reference'
    provenance=read(ref/'provenance.json')
    for image in provenance['images']:
        assert sha(ref/f"figure_{image['figure']}.png")==image['sha256']
    corrected_ref=ROOT/'manuscript/corrected'
    edition=read(corrected_ref/'provenance.json')
    doc_sha = sha(doc) if doc is not None else None
    corrected_hashes = {edition['manuscript_sha256'], *edition.get('editorial_sha256', [])}
    corrected = doc is None or doc_sha in corrected_hashes
    assert sha(corrected_ref/'figure_2.png')==next(i['sha256'] for i in edition['images'] if str(i['figure'])=='2')
    if doc:
        if corrected:
            provenance = edition
        else:
            assert doc_sha == provenance['manuscript_sha256']
        with ZipFile(doc) as z:
            for img in provenance['images']:
                assert hashlib.sha256(z.read(img['member'])).hexdigest()==img['sha256']
            body=ET.fromstring(z.read('word/document.xml'))
            text=' '.join(t.text or '' for t in body.findall('.//{*}t'))
            for s in ['+0,445','+11,745' if corrected else '+11,75','+1,77','−0,78','−2,47','1.057.469','827.020','230.449','2.977','2.796']:
                assert s in text,s
    rows=[]
    def check(location,measure,actual,printed,expected='pass'):
        numbers=Decimal(printed)
        rounded=Decimal(str(actual)).quantize(Decimal(1).scaleb(numbers.as_tuple().exponent),rounding=ROUND_HALF_UP)
        status='pass' if rounded==numbers else 'rounding discrepancy'
        rows.append(dict(location=location,measure=measure,computed=float(actual),printed=printed,
                         rounded_once=str(rounded),status=status))
        if status!=expected:raise ValueError(rows[-1])
    spec=read(R/'pilot_89/protocol.json')
    check('1','transferred MBON count',len(pd.read_csv(R/'pilot_34/mbons.csv')),'96')
    check('1','downstream target count',len(pd.read_csv(R/'pilot_34/targets.csv')),'96')
    for value,wanted,k in [(spec['transfer_ms'],'375','transfer'),(spec['windows_steps'][0][0]*spec['dt_ms'],'500','start'),(spec['windows_steps'][0][1]*spec['dt_ms'],'625','end')]:
        check('1',k+' (ms)',value,wanted)
    a=pd.read_csv(R/'pilot_91/comparison.csv').set_index('pilot')
    for cohort,vals in [(48,['11.34','10.28','12.41']),(91,['11.59','10.83','12.35'])]:
        for field,want in zip(['estimate','lo95','hi95'],vals):
            check('2A',f'{cohort} {field} pp',100*a.loc[cohort,field],want)
    b=pd.read_csv(R/'pilot_90/summary.csv').query("duration_ms=='all'").set_index(['reader','metric'])
    for reader,same,cross,gain,bodygain in [('pilot51','52.59','50.82','1.772','1.77'),('pilot48','61.75','50.00','11.745','11.745' if corrected else '11.75')]:
        for key,want in [('same_block',same),('different_block',cross),('pairing_gain',gain)]:
            check('2B',reader+' '+key,100*b.loc[(reader,key),'estimate'],want)
        check('2B manuscript prose',reader+' gain at printed precision',100*b.loc[(reader,'pairing_gain'),'estimate'],bodygain,
              'rounding discrepancy' if reader=='pilot48' and not corrected else 'pass')
    c=pd.read_csv(R/'pilot_89/comparison.csv').set_index('pilot')
    for cohort,vals in [(54,['56.39','50.60','49.87','0.726','0.355','1.097']),(89,['56.86','50.68','50.24','0.445','0.072','0.815'])]:
        for field,want in zip(['source_ba','chemical_ba','spike_ba','chemical_minus_spike_ba','primary_lo95','primary_hi95'],vals):
            check('2C',f'{cohort} {field}',100*c.loc[cohort,field],want)
    check('2C embedded label','confirmation difference at printed precision',100*c.loc[89,'chemical_minus_spike_ba'],
          '0.445' if corrected else '0.45','pass' if corrected else 'rounding discrepancy')
    p=pd.read_csv(R/'pilot_91/donor_pairs.csv.gz')
    for key,expected in [('chemical_hit','22763'),('target_spikes_hit','18491')]:
        check('2A',key,p[key].sum(),expected)
    with np.load(R/'pilot_93/cell_differences.npz') as f:
        d=f['count_A_minus_B']
    changed=np.count_nonzero(d);one=np.count_nonzero(np.abs(d)==1);n=d.size
    stat=pd.read_csv(R/'pilot_93/primary.csv').iloc[0]
    for k,v,w in [('different',changed,'1057469'),('all',n,'3538944'),('changed percent',100*changed/n,'29.88'),
                  ('lower CI',100*stat.lo95,'29.84'),('upper CI',100*stat.hi95,'29.93'),
                  ('changed targets min',(d!=0).sum(2).min(),'13'),('changed targets max',(d!=0).sum(2).max(),'44')]:
        check('3A',k,v,w)
    small=pd.read_csv(R/'pilot_93/dense_target_pairs.csv.gz')
    for i,(v,w) in enumerate(zip(['3272','171','2977','2796'],['35.50','1.86','32.30','30.34'])):
        count=(small.class_id==i).sum()
        check('3B',f'class {i} count',count,v);check('3B',f'class {i} percent',100*count/len(small),w)
    controls=pd.read_csv(R/'pilot_93/p92_primary_controls.csv')
    for row,vals in zip(controls.itertuples(),[('-0.78','-3.62','2.13'),('-2.47','-5.03','0.09')]):
        for k,w in zip(['estimate','lo95','hi95'],vals):
            check('4A',row.metric+' '+k,100*getattr(row,k),w)
    tab=pd.read_csv(R/'pilot_92/stage_4/test_summary.csv').set_index('metric')
    for key,w in [('mean_spikes_Hz_0mV_375ms','85.92'),('mean_spikes_Hz_5mV_500ms','92.94')]:
        check('4B',key,tab.loc[key,'estimate'],w)
    hz=pd.read_csv(R/'pilot_92/stage_4/firing_change.csv').iloc[0]
    for k,w in [('estimate','7.020'),('lo95','6.995'),('hi95','7.044')]:check('4B','Hz '+k,hz[k],w)
    for k,v,w in [('one spike',one,'827020'),('changed denominator',changed,'1057469'),('percent of changed',100*one/changed,'78.21'),
                  ('percent of all',100*one/n,'23.37'),('increases',(d==1).sum(),'413631'),('decreases',(d==-1).sum(),'413389'),
                  ('larger changes',changed-one,'230449'),('largest difference',np.abs(d).max(),'11')]:
        check('S1',k,v,w)
    rates=pd.read_csv(R/'pilot_94/reader_results.csv').set_index('reader')
    for name,w in [('ridge','50.16'),('MLP','49.99')]:check('S1 control',name+' accuracy',100*rates.loc[name,'rate'],w)
    # PNG compression can vary across platforms while all rendered pixels agree.
    with Image.open(BUILD/'figures/figure_S1.png') as generated, Image.open(ref/'figure_S1.png') as archived:
        assert generated.size == archived.size, "Supplementary Figure 1 dimensions changed"
        assert generated.info.get("dpi") == archived.info.get("dpi"), "Supplementary Figure 1 resolution changed"
        assert generated.convert("RGBA").tobytes() == archived.convert("RGBA").tobytes(), "Supplementary Figure 1 pixels changed"
    assert sha(BUILD/'figures/analysis_source/figure_2_source_data.csv')==sha(ROOT/'manuscript/figures/figure_2_source_data.csv')
    pd.DataFrame(rows).to_csv(BUILD/'paper_comparison.csv',index=False)
    print(pd.Series([r['status'] for r in rows]).value_counts().to_string())

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--manuscript',type=Path)
    main(cli.parse_args().manuscript)
