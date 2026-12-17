from xml.etree import ElementTree as ET
from dart_guard import verify_channel
import pytest

def test_channel_and_item():
    t=ET.fromstring('<rss><channel><title>DART : (유가)삼성전자의 공시</title><item><title>(유가)삼성전자 - 공시</title></item></channel></rss>')
    verify_channel(t,'삼성전자')
    with pytest.raises(ValueError):verify_channel(t,'삼성')
    t.find('.//item/title').text='(유가)삼성전기 - 공시'
    with pytest.raises(ValueError):verify_channel(t,'삼성전자')
