"""Recover only the documented Dec 2026 calibration window before live use."""
import sys,subprocess
from pathlib import Path
import pandas as pd

def december_files(root=Path('target70_results')):
    return [root/f'retrospective-2026-{i:02d}.parquet' for i in range(6,12)]

def ensure_december(root=Path('target70_results')):
    files=december_files(root)
    if any(not p.is_file() for p in files):
        if root!=Path('target70_results'):raise FileNotFoundError('Incomplete calibration window')
        root.mkdir(exist_ok=True)
        subprocess.run([sys.executable,'recover_calibration.py'],check=True)
    counts={}
    for p in files:
        df=pd.read_parquet(p,columns=['date','target_date','raw','target'])
        if df.empty or not df.date.dt.strftime('%Y-%m').eq(p.stem[-7:]).all() or not df.raw.between(0,1).all():
            raise ValueError(f'Invalid monthly calibration input {p.name}')
        eligible=df[df.target.notna() & (df.target_date<'2026-12-01')]
        if eligible.empty or not (eligible.target_date>eligible.date).all():raise ValueError('Invalid target horizon')
        counts[p.name]=len(eligible)
    return counts
if __name__=='__main__':
    import json
    print(json.dumps(ensure_december(),indent=2))
