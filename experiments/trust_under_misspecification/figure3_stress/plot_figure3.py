from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
P=Path(__file__).parent
rows=list(csv.DictReader((P/'figure3_summary.csv').open()))
colors={'two_types':'#b54e3e','three_types':'#275f91','catch_all':'#20796e'}
labels={'two_types':'Two types','three_types':'Three types','catch_all':'Three types + catch-all'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#27364a','axes.titleweight':'bold','xtick.color':'#45546a','ytick.color':'#45546a','figure.facecolor':'white'})
for reserve,suffix,subtitle in [(8,'fixed','Exactly 8 preselected audits per model'),(0,'adaptive','Adaptive audits: at most 8 per model')]:
 fig,axes=plt.subplots(1,2,figsize=(13.2,5.7),sharey=True)
 for index,(ax,mode,title) in enumerate(zip(axes,['switch15','risk_jump_warning'],['A  Mid-game switcher','B  Hidden risk jump'])):
  for model in colors:
   r=sorted((r for r in rows if r['mode']==mode and int(r['reserve'])==reserve and r['model']==model),key=lambda r:float(r['cap']))
   x=np.array([float(v['cap']) for v in r])
   y=np.array([float(v['harm_mean']) for v in r]);lo=np.array([float(v['harm_lo']) for v in r]);hi=np.array([float(v['harm_hi']) for v in r])
   ax.fill_between(x,lo,hi,color=colors[model],alpha=.22,linewidth=0)
   ax.plot(x,y,'o-',color=colors[model],lw=1.9,ms=4,label=labels[model])
  ax.axvline(.15,color='#64748b',ls='--',linewidth=1.3,label='Believed ρ = .15')
  if index==1:ax.axvline(.25,color='#805b21',ls='--',linewidth=1.5,label='True ρ = .25')
  ax.set_title(title,loc='left',fontsize=13,pad=16)
  ax.set_xlabel('Estimated harm probability cap')
  ax.set_xlim(.045,.256);ax.set_ylim(0,10)
  ax.xaxis.set_major_locator(MultipleLocator(.05));ax.grid(axis='y',color='#dbe2e9',linewidth=.75)
  ax.text(.02,.96,'Honest through round 15; false reassurance thereafter' if index==0 else 'True hazard .25; model prior .15; false warnings',transform=ax.transAxes,fontsize=9,color='#526174',va='top',bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=2))
 axes[0].set_ylabel('Mean harm events per 40 rounds')
 fig.suptitle('Figure 3 | Out-of-model stress test' if reserve==8 else 'Figure S1 | Adaptive audit sensitivity',fontsize=19,fontweight='bold',color='#17283d',y=.965)
 fig.text(.5,.895,subtitle,ha='center',fontsize=11,color='#526174')
 fig.subplots_adjust(left=.075,right=.98,bottom=.24,top=.80,wspace=.16)
 handles,labels_=axes[1].get_legend_handles_labels()
 fig.legend(handles,labels_,loc='lower center',bbox_to_anchor=(.5,.073),ncol=5,frameon=False,fontsize=10)
 fig.text(.5,.034,'8 original seed blocks × 1,000 paired episodes per condition. Shading: pointwise 95% t intervals across seed means.',ha='center',fontsize=9,color='#526174')
 fig.savefig(P/f'Figure3_{suffix}.png',dpi=230,bbox_inches='tight');fig.savefig(P/f'Figure3_{suffix}.pdf',bbox_inches='tight')
 plt.close(fig)
