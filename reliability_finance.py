from collect_context import finance,stamp,json,Path,ThreadPoolExecutor
root=Path('context_data/20270102T171455Z')
manifest=json.loads((root/'manifest.json').read_text())
def retry(code):
 try:return finance(code)
 except Exception as exc:return dict(code=code,error=str(exc),observed_at=stamp())
with ThreadPoolExecutor(5) as pool:
 rows=list(pool.map(retry,[r['label'] for r in manifest['errors'] if r['kind']=='finance']))
with (root/'finance_retry.json').open('x') as f:json.dump(rows,f)
result=dict(attempted=len(rows),recovered=sum(bool(r.get('metrics')) for r in rows),separate_snapshot=True)
Path('nightly_experiments/2027-01-03_reliability/finance_retry.json').write_text(json.dumps(result))
print(result)
