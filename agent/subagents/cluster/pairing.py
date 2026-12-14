"""Two short-lived public offers, exchanged directly between trusted owners."""
from __future__ import annotations

from base64 import b64decode, urlsafe_b64encode
import hashlib
from pathlib import Path
import sqlite3
import time

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
import httpx

from agent.subagents.cluster.client import Link
from agent.subagents.cluster.policy import _NAME, _address, capabilities, membership, project_revision
from agent.subagents.cluster.store import compatible_grant, database, grants


def state() -> list[dict]:
    if not database().is_file():
        return []
    with grants() as db:
        rows = db.execute("SELECT peer,name,project,root,terminal,url,code,expires,linked FROM grants ORDER BY peer")
        return [dict(row, linked=bool(row["linked"]), terminal=bool(row["terminal"])) for row in rows]


def _code(name: str, peer: str, project: str, terminal: bool, expires: int, public: bytes) -> str:
    # Names contain no dots. A code is public, never a bearer credential or a source of URLs.
    key = urlsafe_b64encode(public).decode("ascii").rstrip("=")
    return f"H1.{name}.{peer}.{project}.{int(terminal)}.{expires}.{key}"


def _derive(private: X25519PrivateKey, code: str, other: str, *, name: str, peer: str,
            project: str, terminal: bool, context: bytes = b"") -> tuple[bytes, int]:
    try:
        _, stamp, encoded = other.rsplit(".", 2)
        public = b64decode(encoded + "=", altchars=b"-_", validate=True)
        expires = int(stamp)
        if other != _code(peer, name, project, terminal, expires, public):
            raise ValueError
        if private.public_key().public_bytes_raw() == public:
            raise ValueError
        shared = private.exchange(X25519PublicKey.from_public_bytes(public))
    except ValueError:
        raise ValueError("mismatch") from None
    now = time.time()
    if not now < expires <= now + 660:
        raise ValueError("expired")
    transcript = "\n".join(sorted((code, other))).encode("ascii")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=hashlib.sha256(transcript).digest(),
               info=b"hermes cluster v1" + context).derive(shared)
    return key, expires


def offer(name: str, peer: str, project: str, root: str, terminal: bool, url: str,
          invitation: str | None = None) -> dict:
    if name == peer or not all(_NAME.fullmatch(label) for label in (peer, name, project)):
        raise ValueError("names")
    try:
        url = _address(url)
    except (httpx.InvalidURL, ValueError):
        url = ""
    if not url:
        raise ValueError("address")
    path = Path(root)
    if not path.is_absolute() or not project_revision(path):
        raise ValueError("checkout")
    root = str(path.resolve())
    private = X25519PrivateKey.generate()
    expires = int(time.time()) + 600
    code = _code(name, peer, project, terminal, expires, private.public_key().public_bytes_raw())
    if invitation is None:
        material = private.private_bytes_raw()
    else:
        material, valid_until = _derive(private, code, invitation, name=name, peer=peer, project=project,
                                        terminal=terminal)
        expires = min(expires, valid_until)
    with grants(create=True) as db:
        db.execute("DELETE FROM grants WHERE peer=? AND linked=0", (peer,))
        compatible_grant(db, name, peer, project, root, terminal)
        db.execute("INSERT INTO grants VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (peer, name, project, root, terminal, url, code, expires, invitation is not None, material))
    return {"code": code}


def _grant(db: sqlite3.Connection, code: str, linked: bool) -> sqlite3.Row:
    row = db.execute("SELECT * FROM grants WHERE code=? AND linked=?", (code, linked)).fetchone()
    if row is None:
        raise ValueError("expired")
    return row


def link(code: str, other: str) -> dict:
    with grants() as db:
        row = _grant(db, code, False)
        private = X25519PrivateKey.from_private_bytes(row["material"])
        key, _ = _derive(private, code, other, name=row["name"], peer=row["peer"], project=row["project"],
                         terminal=row["terminal"])
        db.execute("UPDATE grants SET linked=1, material=?, expires=0 WHERE code=?", (key, code))
    return {"linked": True}


def remove(code: str) -> dict:
    with grants() as db:
        db.execute("DELETE FROM grants WHERE code=?", (code,))
    return {"removed": True}


def check(code: str) -> dict:
    with grants() as db:
        row = _grant(db, code, True)
    cluster = membership()
    if not cluster or row["peer"] not in cluster.peers or cluster.peers[row["peer"]].key != row["material"]:
        raise ValueError("expired")
    if not (revision := project_revision(Path(row["root"]))):
        raise ValueError("checkout")
    requirements = capabilities(cluster, row["project"], revision)
    try:
        with httpx.Client(timeout=5, trust_env=False) as client:
            reply = Link(cluster.name, cluster.peers[row["peer"]]).request(client, "capacity", requirements)
    except (httpx.HTTPError, ValueError):
        return {"status": "offline"}
    if "slots" not in reply:
        return {"status": "incompatible"}
    return {"status": "ready" if reply["busy"] < reply["slots"] else "busy"}
