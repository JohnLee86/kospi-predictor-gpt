from collect_context import feed,json,Path,stamp

def issuer_args(code,registry):
    entry=registry[code]
    url='https://dart.fss.or.kr/api/companyRSS.xml?crpCd='+entry['corp_code']
    return url,'DART companyRSS','ko','company_release','company',[code],None,entry.get('dart_name',entry['name'])

if __name__=='__main__':
    root=Path('context_data/20261225T170959Z')
    registry=json.loads(Path('issuer_registry.json').read_text())
    rows=[]
    for e in json.loads((root/'manifest.json').read_text())['errors']:
        if not e['label'].startswith('DART '):continue
        code=e['label'].split()[1]
        r=dict(code=code,quarantine=[],events=[])
        try:r['events']=feed(*issuer_args(code,registry),quarantine=r['quarantine'])
        except Exception as exc:r['error']=str(exc)
        r['observed_at']=stamp()
        rows.append(r)
        print(code,len(r['events']),len(r['quarantine']),r.get('error'))
    with (root/'dart_retry.json').open('x') as f:json.dump(rows,f)
