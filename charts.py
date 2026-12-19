from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Path('docs').mkdir(exist_ok=True)
results = json.loads(Path('metrics.json').read_text())
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'text.color':'#142f45','axes.labelcolor':'#142f45'})
fig,axes = plt.subplots(2,2,figsize=(11,6.4),layout='constrained')
for pair,name,file in zip(axes,['Photo','Motion'],['still_history.csv','history.csv']):
    with open(file) as f:
        rows = list(csv.DictReader(f))
    for ax,metric in zip(pair,['accuracy','loss']):
        for key,color,label in [('train','#167974','Training'),('val','#c54e28','Validation')]:
            ax.plot(range(1,31),[float(r[key+'_'+metric]) for r in rows],color=color,label=label,lw=2)
        ax.axvline(results[name]['epoch'],color='#475a71',ls=':')
        ax.set_title(name+' '+metric,loc='left',weight='bold')
        ax.set_xlabel('Epoch')
        ax.grid(axis='y',alpha=.2)
        if metric=='accuracy':
            ax.set_ylim(.35,1.04)
            ax.legend(loc='lower right',frameon=False,ncol=2,fontsize=10)
fig.savefig('docs/curves.png',dpi=145)
fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,name in zip(axes,['Photo','Motion']):
    m = np.array(results[name]['matrix'])
    ax.imshow(m,cmap='Blues',vmin=0,vmax=22)
    for (i,j),n in np.ndenumerate(m):
        ax.text(j,i,str(n),ha='center',va='center',fontsize=22,color='white' if n>10 else '#142f45')
    for method in [ax.set_xticks,ax.set_yticks]:
        method([0,1],['Standing','Walking'])
    ax.set(xlabel='Predicted',ylabel='Actual')
    ax.set_title(name,weight='bold')
fig.savefig('docs/matrices.png',dpi=145)
