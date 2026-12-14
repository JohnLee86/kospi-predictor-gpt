"""Collect candidate slices through existing collector; commit each completed slice."""
import argparse,json,subprocess,sys
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);a=p.parse_args();out=Path('nightly_experiments/2026-12-15_batches');out.mkdir(parents=True,exist_ok=True)
f=pd.read_csv('daily_forecasts/2026-12-14/ensemble_forecast.csv',dtype={'code':str});part=f.iloc[a.batch*50:(a.batch+1)*50];assert len(part)>0
path=out/f'candidates-{a.batch}.csv';part.to_csv(path,index=False)
subprocess.run([sys.executable,'collect_context.py','--universe',str(path)],check=True)
latest=Path('context_data/latest_run.txt').read_text().strip();(out/f'collection-{a.batch}.json').write_text(json.dumps({'batch':a.batch,'companies':len(part),'source':'daily_forecasts/2026-12-14/ensemble_forecast.csv','run':latest},indent=2))
