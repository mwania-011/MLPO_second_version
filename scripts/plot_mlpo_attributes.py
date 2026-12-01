import json,zipfile,csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
p=Path(__file__).resolve().parent
with zipfile.ZipFile(p/'targeted_campaign_results.zip') as z: d=json.loads(z.read('E2/results.json'))
conditions=['unmasked_adapter','unmasked_modular','keyed_public','key_compromised']; attackers=['linear','mlp']
attrs=[m['attribute'] for m in d[conditions[0]]['linear']['runs'][0]['test_metrics']]; assert len(attrs)==37 and len(set(attrs))==37
values={}
for a in attackers:
 for c in conditions:
  runs=d[c][a]['runs']; assert len(runs)==3
  maps=[{m['attribute']:m['auc'] for m in r['test_metrics']} for r in runs]; assert all(set(m)==set(attrs) for m in maps)
  values[a,c]=np.array([[m[x] for x in attrs] for m in maps]); assert np.isfinite(values[a,c]).all()
with open(p/'MLPO_attribute_AUROC.csv','w',newline='') as f:
 w=csv.writer(f); w.writerow(['attribute','attacker','condition','mean_auroc','sd_auroc']);
 for a in attackers:
  for c in conditions:
   v=values[a,c]; w.writerows(zip(attrs,[a]*37,[c]*37,v.mean(0),v.std(0,ddof=1)))
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,2,figsize=(7.15,8.6)); fig.subplots_adjust(left=.24,right=.91,bottom=.10,top=.94,wspace=.13)
for i,(a,ax) in enumerate(zip(attackers,axs)):
 v=np.column_stack([values[a,c].mean(0) for c in conditions]); print(a, v.mean(0), 'keyed range',v[:,2].min(),v[:,2].max(), 'max attr',attrs[v[:,2].argmax()]); im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=.40,vcenter=.50,vmax=.90),interpolation='nearest'); ax.set_title(['(a) Linear classifier','(b) MLP classifier'][i],fontsize=10,pad=10); ax.set_xticks(range(4),['Unmasked\nadapter','Unmasked\nmodular','Keyed\npublic','Key\ncompromised'],fontsize=7); ax.set_yticks(range(37),[x.replace('_',' ') for x in attrs] if i==0 else ['']*37,fontsize=7); ax.tick_params(length=0); ax.set_xticks(np.arange(-.5,4,1),minor=True); ax.set_yticks(np.arange(-.5,37,1),minor=True); ax.grid(which='minor',color='white',linewidth=.45); ax.tick_params(which='minor',length=0)
 for j in range(37):
  for k in range(4): ax.text(k,j,f'{v[j,k]:.3f}',ha='center',va='center',fontsize=6,color='white' if v[j,k]>.76 or v[j,k]<.435 else '#161616')
cax=fig.add_axes([.925,.22,.018,.58]); cb=fig.colorbar(im,cax=cax,ticks=[.4,.5,.6,.7,.8,.9]); cb.set_label('Mean AUROC',fontsize=8); cb.ax.tick_params(labelsize=7)
for ext in ['png','svg','pdf']: fig.savefig(p/f'MLPO_attribute_heatmap.{ext}',dpi=600 if ext=='png' else 300,facecolor='white')
