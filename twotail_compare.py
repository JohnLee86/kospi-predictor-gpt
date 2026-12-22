from pathlib import Path
import pandas as pd,numpy as np,json
root=Path('nightly_experiments')
out=root/'2026-12-23_twotail'
results={}
for name in ['validation','reused_final']:
    x,y=[pd.read_csv(root/('2026-12-23_'+k)/(name+'.csv'),index_col='date') for k in ['shortfall','twotail']]
    pd.testing.assert_frame_equal(x[['net','base_gated']],y[['net','base_gated']])
    rng=np.random.default_rng(18)
    ix=(rng.integers(len(x),size=(2000,(len(x)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(x)]%len(x)
    results[name]={}
    for k in ['residual','residual_hit','residual_gain','residual_loss','residual_tail','gated']:
        delta=(y[k]-x[k]).to_numpy()
        results[name][k]=[delta.mean(),*np.quantile(delta[ix].mean(1),[.025,.975])]
(out/'vs_shortfall.json').write_text(json.dumps(results,indent=2,allow_nan=False))
