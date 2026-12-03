from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',type=Path,default=Path('results/tables/preprocessing_grid_72.csv'))
    parser.add_argument('--out',type=Path,default=Path('results/figures/preprocessing'))
    args=parser.parse_args()
    d=pd.read_csv(args.csv)
    assert len(d)==72 and d.configuration.nunique()==72
    assert not d.isna().any().any()
    from itertools import product
    keys=list(product(['none','mean','gaussian','median'],['none','equalization','stretching'],['off','on']))
    expected={(s,*k) for s in [64,96,128] for k in keys}
    assert set(d[['resolution','filter','contrast','normalization']].itertuples(index=False,name=None))==expected
    assert (d.features==442).all() and (d.train_images==2944).all() and (d.val_images==736).all()
    assert np.allclose(d.correct/d.val_images,d.val_accuracy)
    args.out.mkdir(parents=True,exist_ok=True)
    m=d.pivot(index=['filter','contrast','normalization'],columns='resolution',values='val_accuracy_percent').reindex(keys)[[64,96,128]]
    fig,ax=plt.subplots(figsize=(8,11)); im=ax.imshow(m.values,aspect='auto',cmap='viridis')
    ax.set_xticks(range(3),['64 × 64','96 × 96','128 × 128']); ax.set_yticks(range(24),[' / '.join(k) for k in keys],fontsize=9)
    for i in range(24):
        for j in range(3):
            v=m.iloc[i,j]; ax.text(j,i,f'{v:.2f}%',ha='center',va='center',color='black' if im.norm(v)>.55 else 'white',fontsize=9)
    ax.set_title('Preprocessing grid: validation accuracy\n442 features | Euclidean 1-NN'); fig.colorbar(im,ax=ax,label='VAL accuracy (%)',shrink=.7); fig.tight_layout(); fig.savefig(args.out/'grid_72_heatmap.png',dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for s,g in d.groupby('resolution'):
        ax.scatter(g.extraction_seconds_per_image*1000,g.val_accuracy_percent,label=f'{s} × {s}',alpha=.8)
    w=d.sort_values(['correct','extraction_seconds_per_image','configuration'],ascending=[False,True,True]).iloc[0]
    ax.scatter(w.extraction_seconds_per_image*1000,w.val_accuracy_percent,marker='*',s=220,facecolors='none',edgecolors='black',label='Selected configuration')
    ax.set(xlabel='Extraction time (ms/image)',ylabel='VAL accuracy (%)',title='Preprocessing accuracy versus extraction cost'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(args.out/'accuracy_vs_cost.png',dpi=200); plt.close(fig)
if __name__=='__main__': main()
