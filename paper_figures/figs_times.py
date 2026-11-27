# Re-render Figs. 3, 4, 8, 9 in Times (TeX Gyre Termes) from saved results; Youyi named first.
import json,csv,numpy as np
from times_style import plt,OUT,RES
B1,O2,GR='#257de0','#f47230','#9c9c9c'

# ---- Fig. 3 granularity
fig,axs=plt.subplots(1,2,figsize=(7.16,2.7),sharey=True)
for ax,f,title in [(axs[0],'full','Full cohorts (Youyi 1,607; Kailuan 1,024)'),(axs[1],'filtered','After exclusions (Youyi 1,307; Kailuan 741)')]:
    R=json.load(open(RES+f'granularity_{f}.json')); ks=sorted(int(k) for k in R['rand']); rd=R['rand']; ob=R['obs']
    ax.fill_between(ks,[rd[str(k)]['lo'] for k in ks],[rd[str(k)]['hi'] for k in ks],color='#e6e6e6',lw=0,label='Random size-matched partitions (95% of 1,024)')
    ax.plot(ks,[rd[str(k)]['mean'] for k in ks],color=GR,lw=1.1,ls='--')
    ax.plot(ks,[ob[f'youyi_{k}'] for k in ks],color=B1,lw=0.9,marker='o',ms=3,mfc='white',label='Co-disconnection, learned in Youyi')
    ax.plot(ks,[ob[f'kailuan_{k}'] for k in ks],color=B1,lw=1.5,marker='o',ms=3.5,label='Co-disconnection, learned in Kailuan')
    for nm,x,lab in [('anat_lobe',7,'lobes'),('anat_gyrus',25,'gyri'),('anat_homolog',123,'L–R homologs')]:
        ax.scatter(x,ob[nm],color=O2,marker='s',s=20,zorder=4,edgecolor='white',lw=0.5); ax.annotate(lab,(x,ob[nm]),xytext=(3,-9),textcoords='offset points',fontsize=6)
    ax.scatter(246,ob['region'],color='#191919',s=20,zorder=4); ax.annotate('regions',(246,ob['region']),xytext=(-14,-10),textcoords='offset points',fontsize=6)
    ax.annotate(f"$p$ = {rd['10']['p_K']:.3f}",(10,ob['kailuan_10']),xytext=(5,7),textcoords='offset points',fontsize=6,color=B1)
    ax.set_xscale('log'); ax.set_xticks([6,10,20,40,80,123,246]); ax.set_xticklabels(['6','10','20','40','80','123','246']); ax.minorticks_off()
    ax.set_title(title,fontsize=7.5,loc='left'); ax.set_xlabel('Number of units in the map (log scale)')
axs[0].scatter([],[],color=O2,marker='s',s=20,label='Anatomical groupings'); axs[0].set_ylabel('Mean Youyi–Kailuan map correlation\n(15 phenotypes)')
axs[0].legend(frameon=False,fontsize=6,loc='lower left'); axs[0].set_ylim(0.25,0.7)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT+'fig_granularity.pdf'); plt.close(fig)
# ---- Fig. 4 replication by phenotype
LBL={'age':'Age','sex':'Sex','htn':'Hypertension','fbg':'Fasting glucose','tc':'Total cholesterol','tg':'Triglycerides','hdl':'HDL','ldl':'LDL','ua':'Uric acid','crp':'CRP','lacune':'Lacunes','cmb':'Microbleeds','epvs':'EPVS','csvd':'CSVD score','moca':'MoCA'}
R=json.load(open(RES+'k6.json'))['rep_by_ph']; Ps=sorted(R,key=lambda p:R[p]['hyper'])
fig,ax=plt.subplots(figsize=(3.45,3.1))
for i,p in enumerate(Ps):
    ax.plot([R[p]['region'],R[p]['hyper']],[i,i],color='#d0d0d0',lw=1.5,zorder=1); ax.scatter(R[p]['region'],i,s=18,color=GR,zorder=2,edgecolor='white',lw=.6); ax.scatter(R[p]['hyper'],i,s=18,color=B1,zorder=3,edgecolor='white',lw=.6)
ax.set_yticks(range(len(Ps))); ax.set_yticklabels([LBL[p] for p in Ps]); ax.axvline(0,color='#e5e5e5',lw=.8,zorder=0); ax.set_xlim(-0.3,1.0)
ax.set_xlabel('Youyi–Kailuan map correlation')
ax.scatter([],[],color=GR,s=18,label='246 regions'); ax.scatter([],[],color=B1,s=18,label='6 hyperedges (frozen)'); ax.legend(frameon=False,fontsize=6.5,loc='lower right')
ax.tick_params(axis='y',length=0); fig.tight_layout(pad=0.3); fig.savefig(OUT+'fig_rep_by_ph_k6.pdf'); plt.close(fig)
# ---- Fig. 8 subgroup forest (Kailuan only), plotted from saved subgroup.csv
rows=list(csv.DictReader(open(RES+'subgroup.csv')))
fmtp=lambda p:'<0.001' if p<0.001 else (f'={p:.3f}' if p<0.01 else f'={p:.2f}')
fig,ax=plt.subplots(figsize=(3.45,3.3)); ylab=[]; y=0; order=[]
for r in rows:
    if r['group'] not in order: order.append(r['group'])
for g in order:
    sub=[r for r in rows if r['group']==g]
    if g!='All': ylab.append((y,g.replace('--','–')+'  ($p_{\\rm int}$'+fmtp(float(sub[0]['p_int']))+')',True)); y+=1
    for r in sub:
        b,lo,hi=float(r['b']),float(r['lo']),float(r['hi'])
        ax.errorbar(b,y,xerr=[[b-lo],[hi-b]],fmt='s' if g=='All' else 'o',color='black' if g=='All' else '#1f4e79',ms=3.2 if g=='All' else 2.8,capsize=1.5,lw=0.8)
        ylab.append((y,f"{r['level']} (n={r['n']})",False)); y+=1
    y+=0.4
ax.axvline(0,color='0.5',lw=0.6,ls=':'); ax.axvline(float(rows[0]['b']),color='0.3',lw=0.6,ls='--')
ax.set_yticks([t for t,_,_ in ylab]); ax.set_yticklabels([s for _,s,_ in ylab])
for t,lab in zip(ax.get_yticklabels(),ylab):
    if lab[2]: t.set_fontweight('bold')
ax.invert_yaxis(); ax.set_xlabel('Global SDC (SD) per SD of\n15-year TWA SBP'); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(OUT+'fig8_subgroup.pdf'); plt.close(fig)
# ---- Fig. 9 BP, global disconnection and cognition (Kailuan), from saved results.json
J=json.load(open(RES+'bp_results.json'))
fig,ax=plt.subplots(1,3,figsize=(7.16,2.35),gridspec_kw={'width_ratios':[1,1.05,1.25]})
w=J['waves']; xw=[int(r['wave']) for r in w]; bw=np.array([r['beta'] for r in w]); lw_=np.array([r['lo'] for r in w]); hw=np.array([r['hi'] for r in w])
ax[0].errorbar(xw,bw,yerr=[bw-lw_,hw-bw],fmt='o',color='#1f4e79',ms=3,capsize=2,lw=0.9); ax[0].axhline(0,color='grey',lw=.5)
ax[0].set_xticks(xw); ax[0].set_xticklabels([f"'{str(x)[2:]}" for x in xw]); ax[0].set_ylabel('2021 global SDC (SD) per SD SBP'); ax[0].set_xlabel('Survey wave (20xx)'); ax[0].set_title('(a) SBP at each survey wave',fontsize=7.5,loc='left')
d=J['dose_response']; cats=['<120']+[r['category'].replace('>=','≥').replace('-','–') for r in d]; bb=[0]+[r['beta_vs_lt120'] for r in d]
el=[0]+[r['beta_vs_lt120']-r['lo'] for r in d]; eh=[0]+[r['hi']-r['beta_vs_lt120'] for r in d]
ax[1].bar(cats,bb,yerr=[el,eh],color=['#bbbbbb','#9ecae1','#4292c6','#08519c'],capsize=2,error_kw={'lw':0.8},width=0.7)
ax[1].tick_params(axis='x',labelsize=6,rotation=30); ax[1].set_ylabel('Global SDC vs. <120 mmHg (SD)'); ax[1].set_xlabel('15-year TWA SBP (mmHg)'); ax[1].set_title('(b) Dose response',fontsize=7.5,loc='left')
mm=[(k,v) for k,v in J['mediation'].items() if '[' not in k]
ys=np.arange(len(mm)); est=np.array([v['indirect'][0] for _,v in mm]); lo=np.array([v['indirect'][1] for _,v in mm]); hi=np.array([v['indirect'][2] for _,v in mm])
ax[2].errorbar(est,ys,xerr=[est-lo,hi-est],fmt='o',color='#a50f15',ms=3,capsize=2,lw=0.9)
ax[2].set_yticks(ys); ax[2].set_yticklabels([k.replace(' -> MoCA','').replace(' -> ',' → ') for k,_ in mm]); ax[2].axvline(0,color='grey',lw=.5)
ax[2].set_xlabel('Indirect effect on MoCA (points)'); ax[2].set_title('(c) Mediation',fontsize=7.5,loc='left'); ax[2].tick_params(axis='y',length=0)
fig.tight_layout(w_pad=0.8); fig.savefig(OUT+'fig9_bp.pdf'); plt.close(fig)
print('done')
