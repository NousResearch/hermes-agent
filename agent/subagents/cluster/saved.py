"""One-way tool grants over an already authenticated gateway connection.

Only the owner's Settings endpoints approve. The machine exchange accepts a public
request, returns a public reply or withdraws an offer with its cancellation proof.
No path, credential or callback address is taken from the other machine.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import time

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
import httpx

from agent.subagents.cluster import transport
from agent.subagents.cluster.client import Link
from agent.subagents.cluster.pairing import _code, _derive
from agent.subagents.cluster.policy import Cluster, Peer, _NAME, capabilities, project_revision
from agent.subagents.cluster.store import _has_requests, compatible_grant, database, grants
from hermes_platform.host.facts import host_name


def _label(value: str, fallback: str) -> str:
    slug = re.sub("[^a-z0-9-]+", "-", value.lower()).strip("-") or fallback
    return (slug if slug[0].isalpha() else f"{fallback}-{slug}")[:48]


def machine_name() -> str:
    return _label(host_name(), "machine")


def state() -> list[dict]:
    if not database().is_file():
        return []
    with grants() as db:
        if not _has_requests(db):
            return []
        rows = db.execute("""SELECT id, direction, status, peer, project, root, revision, terminal,
                             expires, connection_id AS connectionId FROM requests ORDER BY rowid DESC""")
        return [dict(row, terminal=bool(row["terminal"])) for row in rows]


def _lookup(db, request_id, direction=None, *, pending=False):
    row = db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
    if not row or (direction and row["direction"] != direction) or (pending and row["status"] != "pending"):
        raise ValueError("expired")
    return row


def _checkout(root: str) -> tuple[str, str]:
    path = Path(root)
    if not path.is_absolute() or not (revision := project_revision(path)):
        raise ValueError("checkout")
    return str(path.resolve()), revision


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _identity(code: str, revision: str, commitment: str) -> str:
    return _digest(f"{code}\n{revision}\n{commitment}")


def _key(private, code, other, row) -> bytes:
    # Bind the initiating offer, direction and revision as well as both public keys.
    key, _ = _derive(private, code, other, name=row["name"], peer=row["peer"], project=row["project"],
                     terminal=row["terminal"], context=b"/saved/" + row["id"].encode("ascii"))
    return key


def _exchange(connection_id: str, fingerprint: str, **payload) -> dict:
    try:
        with httpx.Client(timeout=5, trust_env=False) as client:
            response = transport.send(client, connection_id, fingerprint, "POST", "exchange",
                                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
        if not response.is_success:
            raise ValueError("offline")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("offline")
        return data
    except (ValueError, httpx.HTTPError):
        raise ValueError("offline") from None


def request(connection_id: str, root: str, terminal: bool) -> dict:
    root, revision = _checkout(root)
    fingerprint = transport.fingerprint(connection_id)
    name = machine_name()
    peer = _exchange(connection_id, fingerprint, action="info").get("machine")
    if not isinstance(peer, str) or not _NAME.fullmatch(peer) or peer == name:
        raise ValueError("names")
    project = _label(Path(root).name, "project")
    expires = int(time.time()) + 600
    private = X25519PrivateKey.generate()
    code = _code(name, peer, project, terminal, expires, private.public_key().public_bytes_raw())
    proof = secrets.token_hex(32)
    commitment = _digest(proof)
    request_id = _identity(code, revision, commitment)
    with grants(create=True) as db:
        compatible_grant(db, name, peer, project, root, terminal, direction="outgoing")
        db.execute("DELETE FROM requests WHERE direction='outgoing' AND status IN ('expired','denied') AND peer=?",
                   (peer,))
        db.execute("""INSERT INTO requests (id,direction,status,name,peer,project,root,revision,terminal,expires,
                      connection_id,fingerprint,proof,code,material) VALUES
                      (?,'outgoing','pending',?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (request_id, name, peer, project, root, revision, terminal, expires,
                    connection_id, fingerprint, proof, code, private.private_bytes_raw()))
    try:
        result = _exchange(connection_id, fingerprint, action="offer", code=code, revision=revision,
                           commitment=commitment)
        if result.get("id") != request_id:
            raise ValueError("mismatch")
    except ValueError:
        dismiss(request_id)
        raise
    return {"id": request_id}


def receive(code: str, revision: str, commitment: str) -> dict:
    name = machine_name()
    fields = code.split(".")
    if len(fields) != 7 or fields[0] != "H1" or fields[2] != name or fields[4] not in ("0", "1"):
        raise ValueError("mismatch")
    peer, project, terminal = fields[1], fields[3], fields[4] == "1"
    if peer == name or not _NAME.fullmatch(peer) or not _NAME.fullmatch(project):
        raise ValueError("names")
    # Reject malformed, expired and low-order public keys before presenting a request to the owner.
    _, expires = _derive(X25519PrivateKey.generate(), "", code, name=name, peer=peer,
                         project=project, terminal=terminal)
    request_id = _identity(code, revision, commitment)
    with grants(create=True) as db:
        if db.execute("SELECT 1 FROM requests WHERE id=? AND direction='incoming'", (request_id,)).fetchone():
            return {"id": request_id}
        if db.execute("SELECT count(*) FROM requests WHERE direction='incoming'").fetchone()[0] >= 16:
            raise ValueError("conflict")
        if db.execute("SELECT 1 FROM requests WHERE direction='incoming' AND peer=?", (peer,)).fetchone():
            raise ValueError("conflict")
        db.execute("""INSERT INTO requests (id,direction,status,name,peer,project,root,revision,terminal,expires,
                      connection_id,fingerprint,proof,code) VALUES
                      (?,'incoming','pending',?,?,?,'',?,?,?,'','',?,?)""",
                   (request_id, name, peer, project, revision, terminal, expires, commitment, code))
    return {"id": request_id}


def approve(request_id: str, root: str, terminal: bool) -> dict:
    root, revision = _checkout(root)
    with grants() as db:
        row = _lookup(db, request_id, "incoming", pending=True)
        if row["terminal"] != terminal or row["revision"] != revision or row["name"] != machine_name():
            raise ValueError("mismatch")
        compatible_grant(db, row["name"], row["peer"], row["project"], root, terminal, direction="incoming")
        private = X25519PrivateKey.generate()
        reply = _code(row["name"], row["peer"], row["project"], terminal, row["expires"],
                      private.public_key().public_bytes_raw())
        key = _key(private, reply, row["code"], row)
        db.execute("UPDATE requests SET root=?, code=?, status='linked', material=?, expires=0 WHERE id=?",
                   (root, reply, key, request_id))
    return {"status": "linked"}


def receipt(request_id: str, proof: str | None = None) -> dict:
    if not database().is_file():
        return {"status": "denied"}
    with grants() as db:
        if not _has_requests(db):
            return {"status": "denied"}
        row = db.execute("SELECT status,code,proof FROM requests WHERE direction='incoming' AND id=?",
                         (request_id,)).fetchone()
        if not row:
            return {"status": "denied"}
        if proof is not None:
            if not hmac.compare_digest(row["proof"], _digest(proof)):
                raise ValueError("mismatch")
            db.execute("DELETE FROM requests WHERE id=?", (request_id,))
            return {"status": "denied"}
        if row["status"] == "linked":
            return {"status": "linked", "reply": row["code"]}
        return {"status": "pending"}


def dismiss(request_id: str) -> dict:
    # Local revocation never waits for an offline peer and never depends on a remote success.
    with grants() as db:
        row = _lookup(db, request_id)
        db.execute("DELETE FROM requests WHERE id=?", (request_id,))
    if row["direction"] == "outgoing" and row["proof"]:
        try:
            _exchange(row["connection_id"], row["fingerprint"], action="withdraw", id=request_id, proof=row["proof"])
        except ValueError:
            return {"removed": True, "offline": True}
    return {"removed": True}


def _verify(row, key) -> str:
    revision = project_revision(Path(row["root"]))
    if not revision or (row["status"] == "pending" and revision != row["revision"]):
        return "incompatible"
    peer = Peer(row["peer"], "", False, "auto", key, True, row["connection_id"], row["fingerprint"])
    groups = ("file", "terminal") if row["terminal"] else ("file",)
    cluster = Cluster(row["name"], 1, {row["project"]: Path(row["root"])}, {peer.name: peer}, groups)
    with httpx.Client(timeout=5, trust_env=False) as client:
        data = Link(cluster.name, peer).request(client, "capacity", capabilities(cluster, row["project"], revision))
    if type(data.get("slots")) is not int or type(data.get("busy")) is not int:
        return "incompatible"
    return "ready" if data["busy"] < data["slots"] else "busy"


def refresh(request_id: str) -> dict:
    with grants() as db:
        row = _lookup(db, request_id, "outgoing")
    if row["status"] in ("expired", "denied"):
        return {"status": row["status"]}
    try:
        response = _exchange(row["connection_id"], row["fingerprint"], action="status", id=request_id)
        if response.get("status") == "denied":
            with grants() as db:
                db.execute("UPDATE requests SET status='denied', material=NULL, proof='' WHERE id=? AND status=?",
                           (request_id, row["status"]))
            return {"status": "denied"}
        if response.get("status") == "pending" and row["status"] == "pending":
            return {"status": "pending"}
        if response.get("status") != "linked" or not isinstance(response.get("reply"), str):
            return {"status": "offline"}
        key = row["material"]
        if row["status"] == "pending":
            key = _key(X25519PrivateKey.from_private_bytes(key), row["code"], response["reply"], row)
        status = _verify(row, key)
    except (ValueError, httpx.HTTPError):
        return {"status": "offline"}
    if status in ("ready", "busy"):
        with grants() as db:
            # Re-read after network I/O: cancellation or expiry must win over a delayed confirmation.
            current = _lookup(db, request_id, "outgoing")
            if current["status"] == "pending":
                db.execute("UPDATE requests SET status='linked', material=?, expires=0 WHERE id=?", (key, request_id))
            elif current["status"] != "linked":
                return {"status": current["status"]}
    return {"status": status}
