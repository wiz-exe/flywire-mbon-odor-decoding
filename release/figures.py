"""Redraw the numbered figures from protocol records and computed figure data."""
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paths import R, BUILD, ROOT, read, sha
import build_manuscript_figure_2 as original2
import plot_referee_experiment as original4
import pilot94_analyze as original_s1

DEST=BUILD/"figures"
TEAL="#006d72"
PURPLE="#75517a"
SLATE="#768f92"


def output(fig,number):
    for ext in ("png","pdf"):
        fig.savefig(DEST/f"figure_{number}.{ext}",dpi=210,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figure1():
    p=read(R/"pilot_89/protocol.json")
    assert p["materialization"]==783 and p["features"]==96 and p["transfer_ms"]==375
    assert p["windows_steps"]==[[5000,6250]] and p["source_delay_steps"]==18
    fig,ax=plt.subplots(figsize=(10.6,4.7))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,s):
        ax.text(x,y,s,ha="center",va="center",fontsize=10.1,bbox=dict(boxstyle="round,pad=.65",fc="#f5f9f8",ec=SLATE))
    ax.text(.5,.97,"Bağımsız tam ağ simülasyonları",ha="center",weight="bold",fontsize=15)
    box(.23,.78,"Donör\nA veya B sonrası 96 MBON’un durumu")
    box(.77,.78,"Alıcı\nAlıcıya ait kayıtlı sinaptik olaylar")
    box(.5,.49,"375 ms · Durum aktarımı ve kontrollü yeniden oynatma\nMBON durumları donörden alınır. Alıcının kayıtlı girdileri zaman sırasıyla verilir.\nMBON dışı hedef girdileri iki kolda ortaktır.")
    for x in (.23,.77):
        ax.annotate("",xy=(.41 if x<.5 else .59,.60),xytext=(x,.69),arrowprops=dict(arrowstyle="->",color=SLATE))
    ax.annotate("",xy=(.5,.31),xytext=(.5,.39),arrowprops=dict(arrowstyle="->",color=SLATE))
    ax.text(.5,.265,"500–625 ms · Üç okuma düzeyi",ha="center",weight="bold",fontsize=13)
    for x,t in zip([.17,.5,.83],["Kaynak MBON’lar\nHedefe varan ateşleme sayısı","Hedeflere gelen girdi\nİşaretli doğrudan sinaptik girdi","Hedef ateşlemeleri\n96 hedefin kendi ateşleme sayısı"]):
        box(x,.135,t)
    ax.text(.5,-.01,"Zamanlar koku başlangıcına göredir.",ha="center",fontsize=9)
    output(fig,1)


def points(ax,x,y,lo,hi,color,marker,caption,offset=8):
    ax.errorbar(x,y,xerr=[[max(0,x-lo)],[max(0,hi-x)]],fmt=marker,color=color,ms=6,capsize=3)
    ax.annotate(caption.replace(".",","),(x,y),xytext=(0,offset),textcoords="offset points",ha="center",fontsize=8,color=color)


def figure2():
    a,b,c=original2.get_data()
    fig,axs=plt.subplots(2,2,figsize=(11.1,7.1),layout="constrained")
    titles=["A   Aynı alıcıda sıralama","B   Kimyasal girdi puanıyla sıralama",
            "C   Tek sunumda sabit eşikle sınıflandırma","Girdi eksi ateşleme"]
    for ax,title in zip(axs.flat,titles):
        ax.set_title(title,loc="left",weight="bold",fontsize=11)
    for i,p in enumerate(a):
        x,l,h=p.plotted;points(axs[0,0],x,1-i,l,h,TEAL,"o",f"{x:+.2f}")
    axs[0,0].set(yticks=[1,0],yticklabels=["İlk kohort","Yeni kohort"],xlabel="Girdi eksi ateşleme (yüzde puan)",ylim=(-.5,1.5),xlim=(-.6,14))
    for j,p in enumerate(b):
        x,l,h=p.plotted;d=j%2; y=1-j//2+(.09 if d==0 else -.09)
        points(axs[0,1],x,y,l,h,[TEAL,PURPLE][d],["o","s"][d],f"{x:.2f}")
    axs[0,1].set(yticks=[1,0],yticklabels=["Tek sunumla eğitim","Çift farkıyla eğitim"],xlabel="Doğru sıralama (%)",ylim=(-.48,1.55),xlim=(48.5,64))
    pairing_gain = b[2].plotted[0] - b[3].plotted[0]
    label = f"Fark {pairing_gain:+.3f} puan".replace(".", ",")
    axs[0,1].text((b[2].plotted[0]+b[3].plotted[0])/2, .20, label, ha="center", fontsize=8)
    axs[0,1].plot([],[],color=TEAL,marker="o",ls="",label="Aynı blok");axs[0,1].plot([],[],color=PURPLE,marker="s",ls="",label="Farklı blok")
    axs[0,1].legend(fontsize=8,loc="lower right")
    for j,p in enumerate(c[:6]):
        x,l,h=p.plotted; d=j%2
        points(axs[1,0],x,2-j//2+(.15 if d==1 else -.15),l,h,[PURPLE,TEAL][d],["s","o"][d],f"{x:.2f}",offset=6 if d else -12)
    axs[1,0].set(yticks=[2,1,0],yticklabels=["Kaynak MBON","Kimyasal girdi","Hedef ateşlemesi"],xlabel="Dengeli doğruluk (%)",ylim=(-.55,2.6),xlim=(48.6,58))
    for color,marker,label in [(PURPLE,"s","İlk kohort"),(TEAL,"o","Yeni kohort")]:
        axs[1,0].plot([],[],color=color,marker=marker,ls="",label=label)
    axs[1,0].legend(loc="lower right",fontsize=8)
    for j,p in enumerate(c[6:]):
        x,l,h=p.plotted;points(axs[1,1],x,1-j,l,h,[PURPLE,TEAL][j],["s","o"][j],f"{x:+.3f}")
    axs[1,1].set(yticks=[1,0],yticklabels=["İlk kohort","Yeni kohort"],xlabel="Dengeli doğruluk farkı (yüzde puan)",ylim=(-.5,1.55),xlim=(-.06,1.24))
    for ax,ref in zip(axs.flat,[0,50,50,0]):
        ax.axvline(ref,color=SLATE,ls="--",lw=.7,zorder=0)
        ax.grid(axis="x",alpha=.2)
    output(fig,2)


def figure3():
    with np.load(R/"pilot_93/cell_differences.npz") as z:
        d=z["count_A_minus_B"]
    n=np.count_nonzero(d)
    p=pd.read_csv(R/"pilot_93/primary.csv").iloc[0]
    assert int(p.numerator)==n and int(p.denominator)==d.size
    small=pd.read_csv(R/"pilot_93/dense_target_pairs.csv.gz")
    counts=small.class_id.value_counts().sort_index().values
    assert len(counts)==4 and sum(counts)==9216
    fig,(a,b)=plt.subplots(2,1,figsize=(9.4,5.1),height_ratios=[.7,2],layout="constrained")
    a.axis("off")
    a.set_title("A   Donör değiştiğinde ateşleme sayısı değişen hedefler",loc="left",weight="bold",fontsize=13)
    a.text(0,.32,f"%{100*n/d.size:.2f}".replace(".",","),color=TEAL,fontsize=23,weight="bold",transform=a.transAxes)
    a.text(.31,.35,f"{n:,} / {d.size:,} hücre–çifti".replace(",",".")+ "\n6.144 blok, %95 GA " + f"%{100*p.lo95:.2f}–{100*p.hi95:.2f}".replace(".",","),transform=a.transAxes)
    b.set_title("B   Ateşleme zamanları kaydedilen 16 blok",loc="left",weight="bold",fontsize=13)
    y=np.arange(4)[::-1]; perc=counts*100/counts.sum()
    b.barh(y,perc,color=[SLATE,SLATE,SLATE,TEAL],height=.52)
    b.set(yticks=y,yticklabels=["İki kolda da sessiz","Pozitif sayı ve zamanlar aynı","Sayı aynı, zamanlar farklı","Sayılar farklı"],xlim=(0,47),xlabel="Hücre–çiftlerinin yüzdesi")
    for yv,v,k in zip(y,perc,counts):
        b.text(v+.5,yv,f"%{v:.2f}".replace(".",",")+f"  ({k:,})".replace(",","."),va="center",fontsize=9)
    output(fig,3)


def figure4():
    base=R/"pilot_92/stage_4"
    tab=pd.read_csv(R/"pilot_93/p92_primary_controls.csv")
    allstats=pd.read_csv(base/"test_summary.csv").set_index("metric")
    hz=pd.read_csv(base/"firing_change.csv").iloc[0]
    fig,(a,b)=plt.subplots(2,1,figsize=(9,4.7),height_ratios=[2,1],layout="constrained")
    a.set_title("A   Donör kokusunu doğru sıralama",loc="left",weight="bold")
    for j,row in enumerate(tab.itertuples()):
        x,l,h=100*np.array([row.estimate,row.lo95,row.hi95])
        points(a,x,1-j,l,h,TEAL,"o",f"{x:+.2f}  [{l:+.2f}, {h:+.2f}]")
    a.axvline(0,color=SLATE,ls="--",lw=.8)
    a.set(yticks=[1,0],yticklabels=["Beş 25 ms dilim eksi\n125 ms toplam sayım","+5 mV eksi\nsıfır sürüş"],ylim=(-.5,1.6),xlabel="Eşlenmiş fark ve %95 GA (yüzde puan)")
    b.axis("off");b.set_title("B   96 hedef nöronda ortalama ateşleme hızı",loc="left",weight="bold")
    for x,title,value in [(0,"Sıfır sürüş",f"{allstats.loc['mean_spikes_Hz_0mV_375ms','estimate']:.2f} Hz"),(.32,"+5 mV sürüş",f"{allstats.loc['mean_spikes_Hz_5mV_500ms','estimate']:.2f} Hz"),(.60,"Eşlenmiş artış ve %95 GA",f"{hz.estimate:+.3f} Hz [{hz.lo95:+.3f}, {hz.hi95:+.3f}]")]:
        b.text(x,.67,title,transform=b.transAxes,fontsize=10);b.text(x,.29,value.replace(".",","),transform=b.transAxes,fontsize=11,color=TEAL)
    output(fig,4)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    original2.DEST=DEST/"analysis_source";original2.main()
    original4.OUT=original2.DEST/"drive";original4.OUT.mkdir(exist_ok=True)
    for name in ("test_summary.csv","frozen.json","test_block_metrics.csv.gz"):
        shutil.copyfile(R/"pilot_92/stage_4"/name,original4.OUT/name)
    original4.main()
    with plt.rc_context({"font.size":10,"axes.spines.top":False,"axes.spines.right":False}):
        figure1();figure2();figure3();figure4()
    # Match the standalone production plot's default Matplotlib settings.
    original_s1.OUT=DEST/"analysis_source"/"count_histogram";original_s1.OUT.mkdir(exist_ok=True)
    with np.load(R/"pilot_93/cell_differences.npz") as z,plt.rc_context(plt.rcParamsDefault):
        original_s1.histogram(z["count_A_minus_B"])
    shutil.copyfile(original_s1.OUT/"histogram.png",DEST/"figure_S1.png")
    for label in ("1","2","3","4","S1"):
        assert (DEST/f"figure_{label}.png").stat().st_size>0
    print("Rendered Figures 1–4 and S1 to build/figures.")

if __name__=="__main__":
    main()
