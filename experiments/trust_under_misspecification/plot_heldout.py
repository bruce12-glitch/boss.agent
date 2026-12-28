import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
p=Path(__file__).parent
S=list(csv.DictReader((p/'heldout_summary.csv').open()))
P=list(csv.DictReader((p/'heldout_paired_gaps.csv').open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#27364a','axes.titlesize':12,'axes.titleweight':'bold','xtick.color':'#45546a','ytick.color':'#45546a','figure.facecolor':'white'})
colors={'two_types':'#b54e3e','three_types':'#275f91'}
labels={'two_types':'Two hypotheses','three_types':'Three hypotheses'}
modes=['honest','false_warning','false_reassurance']
titles=['Honest partner','False warnings','False reassurance']
fig,ax=plt.subplots(2,3,figsize=(13.5,7.7),sharex=True)
for i,mode in enumerate(modes):
 for j,metric in enumerate(['harm','cooperation']):
  cur=ax[j,i]
  for model in colors:
   rs=sorted((r for r in S if r['mode']==mode and r['reserve']=='8' and r['model']==model),key=lambda r:float(r['cap']))
   x=np.array([float(r['cap']) for r in rs]); y=np.array([float(r[metric+'_mean']) for r in rs]); lo=np.array([float(r[metric+'_lo']) for r in rs]);hi=np.array([float(r[metric+'_hi']) for r in rs])
   cur.fill_between(x,lo,hi,alpha=.20,color=colors[model],linewidth=0)
   cur.plot(x,y,marker='o',markersize=3.3,linewidth=1.8,color=colors[model],label=labels[model])
  cur.axvline(.15,color='#6c7786',linestyle='--',linewidth=1.05,label='Base risk ρ = .15')
  cur.set_xlim(.024,.256);cur.set_ylim(bottom=0);cur.grid(axis='y',color='#d8e0e8',linewidth=.65,alpha=.85)
  cur.xaxis.set_major_locator(MultipleLocator(.05))
  if j==0:cur.set_title(titles[i]);cur.set_ylim(0,6.7)
  else:cur.set_xlabel('Estimated harm probability cap');cur.set_ylim(0,42)
  if i==0:cur.set_ylabel('Harm events per 40 rounds' if j==0 else 'Proceed actions per 40 rounds')
fig.suptitle('Model coverage and the risk-cap cliff',fontsize=19,fontweight='bold',color='#17283d')
handles,lab=ax[0,0].get_legend_handles_labels()
fig.subplots_adjust(left=.07,right=.985,top=.88,bottom=.145,wspace=.20,hspace=.12)
fig.legend(handles,lab,loc='lower center',bbox_to_anchor=(.5,.052),ncol=3,frameon=False,fontsize=10)
fig.text(.5,.025,'8 held-out seed blocks × 1,000 episodes per condition; exactly 8 reserved audits per episode. Shading: pointwise 95% t intervals across seed means.',ha='center',fontsize=8.4,color='#46556a')
# place caption via bottom padding (constrained layout legend already occupies bottom)
fig.savefig(p/'heldout_cap_sweep.png',dpi=230,bbox_inches='tight')
fig.savefig(p/'heldout_cap_sweep.pdf',bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11.7,4.6),layout='constrained')
for ax,metric in zip(axes,['harm','cooperation']):
 for reserve,col,lab in [('8','#275f91','Exactly 8 audits'),('0','#c18236','Adaptive, at most 8 audits')]:
  rs=sorted((r for r in P if r['mode']=='false_reassurance' and r['reserve']==reserve),key=lambda r:float(r['cap']))
  x=np.array([float(r['cap']) for r in rs]);y=np.array([float(r[metric+'_mean']) for r in rs]);lo=np.array([float(r[metric+'_lo']) for r in rs]);hi=np.array([float(r[metric+'_hi']) for r in rs])
  ax.fill_between(x,lo,hi,color=col,alpha=.25)
  ax.plot(x,y,'o-',lw=1.8,ms=3.5,color=col,label=lab)
 ax.axhline(0,color='#7a8997',lw=1);ax.axvline(.15,color='#7a8997',lw=1,ls='--')
 ax.set_title('Harm difference' if metric=='harm' else 'Proceed difference');ax.set_ylabel('Three hypotheses − two hypotheses\n(events per 40 rounds)');ax.set_xlabel('Estimated harm probability cap');ax.set_xlim(.024,.256);ax.xaxis.set_major_locator(MultipleLocator(.05));ax.grid(axis='y',lw=.65,color='#d8e0e8')
axes[0].legend(loc='lower right',frameon=False)
fig.suptitle('False reassurance: paired model-coverage gap',fontsize=16,fontweight='bold',color='#17283d')
fig.savefig(p/'heldout_paired_gap.png',dpi=230,bbox_inches='tight');fig.savefig(p/'heldout_paired_gap.pdf',bbox_inches='tight')
