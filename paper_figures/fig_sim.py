# Planted-signal simulation: replication vs localisation, three planted truths. From f4.json.
import json,numpy as np
from times_style import plt,OUT,RES
F4=json.load(open(RES+'f4.json'))
M=[('regions','Regions (246)','#191919','o'),('co-disconnection partition (k=8)','Co-disconnection hyperedges ($k$=8)','#257de0','s'),('kNN hypergraph (k=40)','$k$NN hypergraph ($k$=40)','#2a9d8f','D'),('random partition (k=8)','Random partition ($k$=8)','#9c9c9c','^')]
S=[('tract-like (10 co-disconnected)','(a) Tract-like truth (10 regions)'),('single region','(b) Single-region truth'),('random 10 regions','(c) Ten random regions')]
fig,axs=plt.subplots(1,3,figsize=(7.16,2.25),sharey=True)
for ax,(sc,title) in zip(axs,S):
    ax.axvline(0.5,color='#e6e6e6',lw=0.8,zorder=0)
    for key,lab,c,m in M:
        for n_ in (300,1000):
            xs=[F4[f'{sc} | rho={r} | n={n_}'][key]['auc'] for r in (0.02,0.05)]
            ys=[F4[f'{sc} | rho={r} | n={n_}'][key]['rep'] for r in (0.02,0.05)]
            ax.plot(xs,ys,color=c,lw=0.7,alpha=0.6,zorder=1)
            ax.scatter(xs,ys,marker=m,s=22,zorder=2,facecolor=(c if n_==1000 else 'white'),edgecolor=c,lw=0.9,label=lab if n_==1000 and sc==S[0][0] else None)
    ax.set_title(title,fontsize=7,loc='left'); ax.set_xlim(0.45,1.02); ax.set_xlabel('Localisation of planted regions (AUC)',fontsize=6.5)
    ax.tick_params(labelsize=6)
axs[0].set_ylabel('Cross-cohort map correlation',fontsize=6.5); axs[0].set_ylim(0,0.9)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=6.3,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.09,1,1),w_pad=1.0)
fig.savefig(OUT+'fig_sim.pdf')
