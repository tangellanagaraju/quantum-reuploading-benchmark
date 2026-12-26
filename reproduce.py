from pathlib import Path
import numpy as np, pandas as pd, matplotlib
import hashlib,os
matplotlib.use("Agg")
os.chdir(Path(__file__).resolve().parent)
if not __debug__: raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
for line in Path("SHA256SUMS").read_text().splitlines():
 digest,path=line.split("  ",1)
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
out=Path("output")
out.mkdir(exist_ok=True)
def tab(id):
 return pd.read_csv(next(Path('reference').glob('tab'+id+'_*.csv')))
p,q,a,e,h,v=[pd.read_csv('data/'+n+'.csv') for n in ['policies','candidates','ablations','channels','aer','validation']]
assert list(map(len,[p,q,a,e,h,v]))==[2640,7200,1680,2160,60,2880]

k=['dataset','seed','arch_id','noise_channel','noise_rate']
f='test_macro_f1'
o='objective_adaptive';b='FixedDRQ_L4'

for d,n,group in [(p,'policies','policy'),(q,'candidates','arch_id'),(a,'ablations','ablation_variant'),(e,'channels','policy')]:
 d.groupby(['dataset','noise_channel','noise_rate',group])[[f,'test_accuracy','test_balanced_accuracy','test_precision','test_recall','test_mcc','test_roc_auc','test_classification_loss','cnot_gates','circuit_depth','trainable_parameters','total_gates']].agg(['mean','std']).to_csv(out/(n+'.csv'))
 if d is not q:
  j=d.merge(q[k+[f]],on=k,validate='many_to_one')
  assert len(j)==len(d) and np.allclose(j[f+'_x'],j[f+'_y'],rtol=0,atol=1e-12)

v=v.merge(v[v.noise_rate==0][k[:3]+['val_loss']].rename(columns={'val_loss':'cl'}),on=k[:3])
v['score']=v.val_loss+.15*v.cnot_gates/24+.10*v.circuit_depth/35+.20*abs(v.val_loss-v.cl)/(abs(v.cl)+1e-6)
g=["dataset","seed","noise_rate"]
assert (v.total_gates<=100).all() and (v.trainable_parameters<=80).all() and (v.cnot_gates<=24).all()
v=v[v.circuit_depth<=35].sort_values(['score','val_loss','cnot_gates','circuit_depth','arch_id']).drop_duplicates(g)
r=p[p.policy==o].merge(v,on=g)
print(len(r),'decision mismatches',(r.arch_id_x!=r.arch_id_y).sum())

assert len(r)==240 and (r.arch_id_x==r.arch_id_y).all()
from scipy import stats as s
x=tab('10');y=tab('10b')
ix=np.random.default_rng(42).integers(0,10,(10000,10))
def calc(r):
 g=p[(p.dataset==r.dataset)&(p.noise_rate==r.noise_rate)]
 l=g.set_index(['seed','policy'])[[f,'cnot_gates']].unstack().sort_index()
 assert len(l)==10 and not l.isna().any().any()
 i,j=(r.policy,b) if 'policy' in r else (o,'rule_based')
 d=(l[f][i]-l[f][j]).values
 cx=(l.cnot_gates[j]-l.cnot_gates[i]).values
 v=d.var(ddof=1)
 factor=.1+{'banknote_authentication':270/808,'breast_cancer':114/341,'moons':0,'circles':0}[r.dataset]
 lo,hi=np.percentile(d[ix].mean(axis=1),[2.5,97.5])
 lc,hc=np.percentile(cx[ix].mean(axis=1),[2.5,97.5])
 nz=d[d!=0];ranks=s.rankdata(abs(nz))
 return pd.Series(dict(mean_f1_diff=d.mean(),f1_diff_ci95_low=lo,f1_diff_ci95_high=hi,cnot_saved_mean=cx.mean(),cnot_saved_ci95_low=lc,cnot_saved_ci95_high=hc,cohens_dz=d.mean()/v**.5 if v else 0,rank_biserial_r=(ranks@np.sign(nz))/ranks.sum() if len(nz) else 0,wilcoxon_p_raw=np.mean(np.abs((2*((np.arange(2**len(nz))[:,None]>>np.arange(len(nz)))&1)-1)@ranks)>=abs(np.sign(nz)@ranks)) if len(nz) else 1,paired_t_p_raw=s.ttest_1samp(d,0).pvalue if v else 1,nb_variance_factor=factor,nadeau_bengio_p_raw=2*s.t.sf(abs(d.mean())/(v*factor)**.5,9) if v>1e-15 else 1))
def holm(x):
 idx=np.argsort(x);return np.minimum(1,np.maximum.accumulate(np.sort(x)*np.arange(6,0,-1)))[np.argsort(idx)]
for df in [x,y.rename(columns={'mean_diff':'mean_f1_diff','ci_low':'f1_diff_ci95_low','ci_high':'f1_diff_ci95_high'})]:
 z1=df.apply(calc,axis=1)
 for n,t in [('wilcoxon_p_raw','wilcoxon_p_holm'),('nadeau_bengio_p_raw','nb_p_holm')]:
  z1[t]=z1.groupby([df.dataset]+([df.policy] if 'policy' in df else []))[n].transform(lambda v:holm(v.to_numpy()))

 for n in z1.columns.intersection(df.columns):
  assert np.allclose(df[n].fillna(0),z1[n],atol=1e-10,rtol=0),n
 if len(df)==168:
  z1.loc[df.rank_biserial_r.isna(),'rank_biserial_r']=np.nan
  z1=pd.concat([df[['dataset','policy','baseline','noise_rate']],z1],axis=1)
 else:
  z1=pd.concat([df[['dataset','noise_rate']],z1],axis=1)
 z1.to_csv(out/('statistics_'+str(len(df))+'.csv'),index=False)
 print(len(df),'comparisons verified')
ds=['banknote_authentication','moons','circles','breast_cancer']
names=['Banknote','Moons','Circles','BC*']
c=pd.read_csv('data/classical.csv')
assert len(c)==350
for df in [c,q]:
 tn,fp,fn,tp=[df['test_'+i] for i in ['tn','fp','fn','tp']]
 assert np.allclose(tn/(2*tn+fp+fn)+tp/(2*tp+fn+fp),df[f],atol=1e-12,rtol=0)
u=['dataset','feature_space','model']
g=c.groupby(u)[f].mean()
assert np.allclose(g,tab('04').set_index(u).sort_index().test_f1_mean,atol=1e-12,rtol=0)
g.to_csv(out/'classical.csv')
h['short_label']=h.model_label.str.replace('ObjectiveAdaptive_L2_none','ObjectiveAdaptive')
u=['dataset','short_label']
g=h.groupby(u)[['ideal_aer_macro_f1','hw_inspired_macro_f1','mean_state_fidelity']].mean()
assert np.allclose(g,tab('12').set_index(u).sort_index()[['ideal_aer_f1_mean','hw_inspired_f1_mean','state_fidelity_mean']],atol=1e-12,rtol=0)
g.to_csv(out/'aer.csv')
os.chdir('output')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

P=p.groupby(['dataset','policy','noise_rate'])
m=P[f].mean()
keys=['FixedDRQ_L1','FixedDRQ_L2',b,'FixedDRQ_L6','NonEntanglingDRQ_Best','global_best_fixed','noise_unaware','rule_based','budget_constrained_val','unconstrained_val_tuned',o]
labels=['Linear 1','Linear 2','Linear 4','Linear 6','No entanglers','Global fixed','Noise-unaware','Rule-based','Budget only','Unconstrained','Penalized']
rates=sorted(p.noise_rate.unique())
colors=['#184d7a','#bb4313','#09816b','#704b99']
def chart(metric,file,y):
 fig,axes=plt.subplots(2,2,figsize=(6.1,4.35),sharex=True,sharey=True)
 for ax,d,n in zip(axes.flat,ds,names):
  for pol,l,col,mk,ls in zip([b,o,keys[6],keys[8]],['Linear 4','Penalized','Noise-unaware','Budget only'],colors,'os^D',['-','--',':','-.']):
   ax.plot(range(6),P[metric].mean().loc[d,pol].sort_index(),marker=mk,ms=4,mfc='white',color=col,ls=ls,lw=1.45,label=l)
  ax.set_title(n,loc='left',fontsize=10,fontweight='bold');ax.grid(axis='y',alpha=.25);ax.set_xticks(range(6),['0','.001','.005','.010','.020','.050'],fontsize=8)
  if metric!=f:ax.set_yticks(range(0,13,3))
 fig.subplots_adjust(left=.125,bottom=.16,right=.98,top=.84,hspace=.34,wspace=.15)
 fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=8.5,frameon=False,columnspacing=1)
 fig.text(.5,.025,'Depolarizing probability (ordered grid)',ha='center');fig.text(.01,.5,y,rotation=90,va='center')
 fig.savefig(file+'.pdf',bbox_inches='tight',pad_inches=.04)
chart(f,'Fig6','Mean macro F1')
chart('cnot_gates','Fig7','Mean logical CNOT count')
fig,ax=plt.subplots(figsize=(6,2.45))
u=p.query('noise_rate==.05').pivot(index=['dataset','seed'],columns='policy',values=f)
for i,d in enumerate(ds):
 v=(u[o]-u[b]).loc[d].sort_values()
 ax.scatter(v,i+np.linspace(-.16,.16,10),s=20,color=colors[0],label='Seed' if i==0 else None)
 ax.scatter(v.mean(),i,s=72,marker='D',color=colors[1],edgecolor='white',label='Mean' if i==0 else None,zorder=3)
ax.axvline(0,color='gray',ls='--',lw=1);ax.set_yticks(range(4),names);ax.invert_yaxis();ax.set_xlabel('Paired macro F1 difference (penalized minus linear 4)');ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,loc='lower left')
fig.savefig('Fig8.pdf',bbox_inches='tight',pad_inches=.04)

print('Analysis checks passed and figures written')
