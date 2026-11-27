# Merged clinical figure: (a) hyperedge t for all 15 phenotypes (Youyi first) + (b) Kailuan BP at each exam vs E6. From k6.json.
import json,numpy as np
from times_style import plt,OUT,RES
from matplotlib.colors import LinearSegmentedColormap
B1,O2='#257de0','#f47230'
J=json.load(open(RES+'k6.json')); U=J['units']; W=J['waves']
HN=['E1 ventral occ.-orbitofrontal','E2 L lat. temporo-occipital','E3 fronto-thalamo-striatal','E4 R temporo-parietal','E5 pericentral–opercular','E6 med. cingulate–precuneus']
cols=[('Age','age'),('Sex','sex'),('HTN','htn'),('Glucose','fbg'),('TC','tc'),('TG','tg'),('HDL','hdl'),('LDL','ldl'),('Uric\nacid','ua'),('CRP','crp'),('Lacunes','lacune'),('CMB','cmb'),('EPVS','epvs'),('CSVD','csvd'),('MoCA','moca')]
T=[];Q=[];lbl=[]
for nm,k in cols:
    for c,tk,qk in [('Y','tY','qY'),('K','tK','qK')]: T.append(U[k][tk]); Q.append(U[k][qk]); lbl.append(c)
T=np.array(T).T; Q=np.array(Q).T
cmap=LinearSegmentedColormap.from_list('div',['#1757ac',B1,'#efefef',O2,'#b8460e'])
fig=plt.figure(figsize=(7.16,2.75))
ax=fig.add_axes([0.197,0.085,0.585,0.70])
ax.imshow(T,cmap=cmap,vmin=-6,vmax=6,aspect='auto')
for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        v=int(round(T[i,j])); ax.text(j,i,f'{v}'+('*' if Q[i,j]<0.05 else ''),ha='center',va='center',fontsize=4.9)
ax.set_yticks(range(6)); ax.set_yticklabels(HN,fontsize=6.3); ax.set_xticks(range(T.shape[1])); ax.set_xticklabels(lbl,fontsize=5.5)
for j,(nm,k) in enumerate(cols): ax.text(2*j+0.5,-0.62,nm,ha='center',va='bottom',fontsize=6.2)
for x in np.arange(1.5,T.shape[1]-1,2): ax.axvline(x,color='white',lw=2.0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0); ax.add_patch(plt.Rectangle((-0.5,4.5),T.shape[1],1,fill=False,ec='#191919',lw=1.1,clip_on=False))
fig.text(0.005,0.975,'(a) Hyperedge $t$, all 15 phenotypes (Y: Youyi, K: Kailuan; * FDR $q<0.05$)',fontsize=7,va='top')
ax2=fig.add_axes([0.845,0.17,0.148,0.615])
xs=[2006,2008,2010,2012,2014,2016,2018,2021]; ks=['sbp_2006','sbp_2008','sbp_2010','sbp_2012','sbp_2014','sbp_2016','sbp_2018','sbp_21raw']; kd=[k.replace('sbp','dbp') for k in ks]
ax2.axhspan(-1.96,1.96,color='#f2f2f2',lw=0); ax2.axhline(0,color='#cccccc',lw=0.8)
ax2.plot(xs,[W[k]['t'] for k in ks],color=B1,marker='o',ms=3,lw=1.4,label='SBP'); ax2.plot(xs,[W[k]['t'] for k in kd],color=O2,marker='D',ms=3,lw=1.4,label='DBP')
ax2.set_xticks(xs); ax2.set_xticklabels(['06','08','10','12','14','16','18','21'],fontsize=5.5); ax2.set_xlabel('Kailuan exam (20xx)',fontsize=6.3); ax2.set_ylabel('$t$ (BP $\\rightarrow$ E6 SDC)',fontsize=6.3)
ax2.tick_params(labelsize=5.8); ax2.legend(frameon=False,fontsize=6,loc='upper left',handlelength=1.5); ax2.set_ylim(-0.5,4.8)
fig.text(0.805,0.975,'(b) BP at each exam vs. E6',fontsize=7,va='top')
fig.savefig(OUT+'fig7_clinical.pdf')
