import pytest
from dump import snapshot


def test_exact_bytes_and_live_wal(tmp_path):
    text = b"\xef\xbb\xbfline\r\n"
    (tmp_path / "file").write_bytes(text)
    (tmp_path / "binary").write_bytes(b"\xff")
    tree = snapshot(tmp_path)
    assert tree["file"]["text"].encode() == text
    assert "sha256" in tree["binary"]
    (tmp_path / "store").write_bytes(b"SQLite format 3\0")
    (tmp_path / "store-wal").write_bytes(b"pending")
    with pytest.raises(ValueError, match="live WAL"):
        snapshot(tmp_path)
