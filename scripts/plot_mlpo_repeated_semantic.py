import argparse, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('archive',nargs='?',default='MLPO_Figure_Evidence.zip'); p.add_argument('--out',default='mlpo_figures'); a=p.parse_args()
with zipfile.ZipFile(a.archive) as z:
    h=json.loads(z.read('repeated_v5_audit_20261029.json'))
    c=json.loads(z.read('adaptive_repeated_v5_20261029.json'))
k=h['K']; assert k==c['K']
plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(5.6,3.3),layout='constrained')
for label,rows,marker,ls in [('Linear histogram',[h['attacks'][str(i)]['linear'] for i in k],'o','-'),('MLP histogram',[h['attacks'][str(i)]['mlp'] for i in k],'s','--'),('Nonlinear circular histogram',[c['results'][str(i)] for i in k],'^','-.')]:
    v=np.array([[r['test_accuracy'] for r in d['runs']] for d in rows])*100
    print(label, v.mean(1),v.std(1,ddof=1))
    ax.errorbar(k,v.mean(1),yerr=v.std(1,ddof=1),marker=marker,linestyle=ls,capsize=3,linewidth=1.2,label=label)
ax.axhline(10,color='0.35',linestyle=':',label='Chance level')
ax.set_xscale('log'); ax.set_xticks(k,labels=[str(i) for i in k]); ax.minorticks_off(); ax.set_xlabel('Number of public releases'); ax.set_ylabel('Attack test accuracy (%)'); ax.set_ylim(9,11.5); ax.grid(axis='y',alpha=.2); ax.legend(fontsize=7.5,ncol=2,loc='upper center',frameon=False)
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
for ext in ('pdf','svg','png'): fig.savefig(out/f'MLPO_repeated_semantic.{ext}',dpi=600,bbox_inches='tight')
