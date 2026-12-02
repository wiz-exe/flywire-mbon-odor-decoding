"""Draw the two prespecified donor-ranking comparisons and descriptive firing rates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pilot_92/stage_4"


def draw_panel(ax, rows, labels, selected, scale, unit, zero=False):
    values = rows[["estimate", "lo95", "hi95"]].to_numpy()*scale
    y = np.arange(len(rows))[::-1]
    width = max(values[:, 2].max(), 0 if zero else -np.inf) - min(values[:, 1].min(), 0 if zero else np.inf)
    margin = max(width*.12, .03)
    lower = min(values[:, 1].min(), 0) if zero else max(0, values[:, 1].min()-margin)
    upper = max(values[:, 2].max(), 0) if zero else values[:, 2].max()
    ax.set_xlim(lower - (margin if zero else 0), upper + margin)
    if zero:
        ax.axvline(0, ls="--", color="#647680", lw=1)
    ax.grid(axis="x", color="#d8dfe3", lw=.6, zorder=0)
    ax.set_yticks(y, labels)
    ax.set_ylim(-.65, y[0]+.7)
    ax.set_xlabel(unit)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines[["top","right","left"]].set_visible(False)
    for i,(v,lo,hi) in enumerate(values):
        color = "#00776c" if i in selected else "#4b6070"
        marker = "D" if i in selected else "o"
        ax.errorbar(v, y[i], xerr=np.array([[v-lo], [hi-v]]), fmt=marker, color=color,
                    ms=5.2, lw=1.35, capsize=3.2, zorder=3)
        fmt=(lambda x:f"{x:+.2f}") if zero else (lambda x:f"{x:.2f}")
        val=f"{fmt(v)}  [{fmt(lo)} … {fmt(hi)}]"
        ax.text(1.025,y[i],val.replace(".",","),transform=ax.get_yaxis_transform(),
                va="center",fontsize=8.4,color=color)
    ax.text(1.025,1.01,"Tahmin [%95 GA]",transform=ax.transAxes,fontsize=8.4,color="#354957")


def main():
    config=json.loads((OUT/"frozen.json").read_bytes())
    table=pd.read_csv(OUT/"test_summary.csv").set_index("metric")
    chosen=(config["dose_mV"],config["onset_ms"])
    dose,onset=chosen
    blocks=pd.read_csv(OUT/"test_block_metrics.csv.gz")
    assert blocks.block.tolist()==list(range(1,config["test_blocks"]+1))
    change=(blocks[f"mean_spikes_Hz_{dose}mV_{onset}ms"]-blocks["mean_spikes_Hz_0mV_375ms"]).to_numpy()
    rng=np.random.default_rng(config["bootstrap_seed"])
    draws=rng.integers(len(change),size=(config["bootstrap_draws"],len(change)))
    lo,hi=np.quantile(change[draws].mean(axis=1),[.025,.975])
    pd.DataFrame([dict(metric="paired_selected_minus_zero_hz",dose_mV=dose,onset_ms=onset,blocks=len(change),
                       estimate=change.mean(),lo95=lo,hi95=hi,bootstrap_seed=config["bootstrap_seed"],
                       bootstrap_draws=config["bootstrap_draws"])]).to_csv(OUT/"firing_change.csv",index=False)
    rule={"total":"toplam sayım","temporal":"zamansal"}[config["reader_name"]]
    prim=table.loc[["primary_temporal_minus_total_zero","primary_selected_tonic_minus_zero"]]
    regimes=sorted(map(tuple,config["regimes"]))
    hz=table.loc[[f"mean_spikes_Hz_{d}mV_{t}ms" for d,t in regimes]]
    labels=[("0 mV · kontrol" if d==0 else f"{d} mV · {t} ms") for d,t in regimes]
    labels[regimes.index(chosen)] += "  (seçilen)"
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.labelcolor":"#263943","xtick.color":"#354957","ytick.color":"#263943"})
    fig,(a,b)=plt.subplots(2,1,figsize=(7.8,5.85),gridspec_kw={"height_ratios":[1,2.25]})
    fig.subplots_adjust(left=.31,right=.735,bottom=.185,top=.88,hspace=.84)
    draw_panel(a,prim,["Zamansal − toplam sayım\n(0 mV)",
                       f"Seçilen akım − 0 mV\n({rule} okuyucusu)"],{0,1},100.,
               "Doğru sıralama farkı (yüzde puan)",zero=True)
    draw_panel(b,hz,labels,{regimes.index(chosen)},1.,"Ortalama hedef ateşleme hızı (Hz)")
    for label,title,ax in (("A","Donör kokusunu doğru sıralamada eşlenmiş fark",a),
                           ("B","Tonik sürüş altında hedef ateşlemesi",b)):
        pos=ax.get_position()
        fig.text(.035,pos.y1+.047,label,fontsize=15,weight="bold",color="#00776c")
        fig.text(.077,pos.y1+.050,title,fontsize=12,weight="bold",color="#20333e")
    fig.text(.035,.06,f"Seçilen sürüş +{dose} mV membran dengesi kaymasıyla {onset} ms’de başladı. Hızlar 500–625 ms penceresinden hesaplandı.",fontsize=8)
    fig.text(.035,.033,f"Aralıklar, {config['test_blocks']} bağımsız tam bloğun 10.000 eşlenmiş yeniden örneklemesinden elde edildi.",fontsize=8)
    fig.savefig(OUT/"experiment.png",dpi=260,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
