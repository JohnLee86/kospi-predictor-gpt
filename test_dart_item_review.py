from dart_item_review import separate
def test_suffix_not_accepted():
    xml='<rss><channel><title>DART : (유가)카카오의 공시</title>'+''.join(f'<item><title>(유가){n} - 공시</title><link>x</link><pubDate>2026-12-17T01:00:00Z</pubDate></item>' for n in ['카카오','카카오페이'])+'</channel></rss>'
    rows=separate(xml,'카카오','035720','2026-12-18T13:00:00Z')
    assert rows[0]['codes']==['035720'] and rows[1]['codes']==[] and rows[1]['available_at'] is None
