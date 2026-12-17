"""Fail closed on issuer mismatch. Only exact KOSPI channel and item identities."""
def verify_channel(tree,name):
    if tree.findtext('./channel/title')!=f'DART : (유가){name}의 공시':
        raise ValueError('DART issuer channel mismatch')
    for item in tree.findall('.//item'):
        if not (item.findtext('title') or '').startswith(f'(유가){name} - '):
            raise ValueError('DART item issuer mismatch')
