"""Local on-disk file store for the API server (per profile)."""

import hashlib
import json
import os
import secrets
import tempfile
import threading
from datetime import datetime, UTC
from pathlib import Path

from gateway.platforms.base import _secure_media_cache_dir, validate_inbound_media_size
from hermes_constants import get_hermes_home

_LOCK = threading.Lock()


def _root() -> Path:
    return get_hermes_home() / "files"


def _load_index(root: Path) -> list[dict]:
    try:
        with open(root / "index.json", encoding="utf-8-sig") as fh:
            records = json.load(fh)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt files index: {exc}") from exc
    except RecursionError as exc:
        raise ValueError("corrupt files index: nesting too deep") from exc
    if not isinstance(records, list):
        raise ValueError("corrupt files index: expected a JSON list")
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("corrupt files index: record is not an object")
        for field in ("id", "filename", "mime_type"):
            if not isinstance(record.get(field), str):
                raise ValueError(f"corrupt files index: record {field} is not a string")
        if not record["id"]:
            raise ValueError("corrupt files index: record id is empty")
        if isinstance(record.get("size"), bool) or not isinstance(record.get("size"), int):
            raise ValueError("corrupt files index: record size is not an int")
        if record["size"] < 0:
            raise ValueError("corrupt files index: record size is negative")
        if not isinstance(record.get("created_at"), str):
            raise ValueError("corrupt files index: record created_at is not a string")
        try:
            datetime.fromisoformat(record["created_at"])
        except ValueError as exc:
            raise ValueError("corrupt files index: unparseable created_at") from exc
    return records


def _write_index(root: Path, records: list[dict]) -> None:
    _secure_media_cache_dir(root)
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".index.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(records, fh)
        os.replace(tmp, root / "index.json")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class FilesStore:
    def upload(self, data: bytes, filename: str, mime_type: str = "") -> dict:
        validate_inbound_media_size(len(data))
        root = _root()
        _secure_media_cache_dir(root)
        fd, tmp = tempfile.mkstemp(dir=root, prefix=".upload.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            return self.upload_file(
                Path(tmp), filename, mime_type,
                size=len(data), sha256=hashlib.sha256(data).hexdigest(),
            )
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def upload_file(
        self, tmp_path: Path, filename: str, mime_type: str = "",
        *, size: int, sha256: str,
    ) -> dict:
        tmp_path = Path(tmp_path)
        try:
            validate_inbound_media_size(size)
            file_id = "file_" + secrets.token_hex(12)
            record = {
                "id": file_id,
                "filename": filename,
                "mime_type": mime_type,
                "size": size,
                "sha256": sha256,
                "created_at": datetime.now(UTC).isoformat(),
            }
            with _LOCK:
                root = _root()
                records = _load_index(root)
                _secure_media_cache_dir(root)
                payload = root / file_id
                try:
                    os.replace(tmp_path, payload)
                    try:
                        os.chmod(payload, 0o600)
                    except OSError:
                        pass
                    records.append(record)
                    _write_index(root, records)
                except BaseException:
                    for path in (payload, tmp_path):
                        try:
                            path.unlink()
                        except OSError:
                            pass
                    raise
            return dict(record)
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    def list_files(self) -> list[dict]:
        with _LOCK:
            return [dict(r) for r in _load_index(_root())]

    def get(self, file_id: str) -> dict | None:
        with _LOCK:
            for record in _load_index(_root()):
                if record.get("id") == file_id:
                    return dict(record)
        return None

    def read(self, file_id: str) -> bytes | None:
        with _LOCK:
            root = _root()
            if not any(r.get("id") == file_id for r in _load_index(root)):
                return None
            try:
                return (root / file_id).read_bytes()
            except FileNotFoundError:
                return None

    def delete(self, file_id: str) -> bool:
        with _LOCK:
            root = _root()
            records = _load_index(root)
            remaining = [r for r in records if r.get("id") != file_id]
            if len(remaining) == len(records):
                return False
            _write_index(root, remaining)
            try:
                (root / file_id).unlink()
            except FileNotFoundError:
                pass
            except OSError:
                _write_index(root, records)
                raise
            return True
