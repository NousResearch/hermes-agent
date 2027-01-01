"""Exercise the bundled helper's real CLI and Atom parser without network access."""
import io
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'skills/research/arxiv/scripts/search_arxiv.py'


def test_metadata_batch_keeps_legacy_ids_and_reports_missing(monkeypatch, capsys):
    ids = ['1706.03762v7', 'solv-int/9701001v2', '2401.00001v1', '2401.00002v1', '2401.00003v1', '2401.00004v1']
    entries = ''.join(f'<entry><id>http://arxiv.org/abs/{p}</id><title>A &amp; B</title>'
                      '<published>2017-06-12</published><author><name>First</name></author>'
                      '<author><name>Second</name></author></entry>' for p in reversed(ids))
    def fetch(request, timeout):
        assert 'max_results=7' in request.full_url
        return io.BytesIO(f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode())
    monkeypatch.setattr(urllib.request, 'urlopen', fetch)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--id', ','.join([*ids, '2401.00005']), '--metadata'])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name='__main__')
    assert error.value.code == 1
    out, err = capsys.readouterr()
    assert '2401.00005' in err
    assert [json.loads(line) for line in out.splitlines()] == [
        {'id': p, 'title': 'A & B', 'first_author': 'First', 'published': '2017-06-12'} for p in reversed(ids)]
