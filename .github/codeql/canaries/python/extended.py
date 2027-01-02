"""CodeQL detection canaries for the selected security-extended queries. Never imported.

``EXPECT ALERT`` functions must be flagged; ``EXPECT CLEAN`` functions must not.
"""
import os
import tarfile

import httpx
from fastapi import APIRouter

router = APIRouter()


@router.get("/canary/partial-ssrf")
def partial_ssrf(item: str):
    """EXPECT ALERT (py/partial-ssrf): caller text becomes part of the request path."""
    return httpx.get(f"https://api.example.com/items/{item}").text


@router.get("/canary/fixed-url")
def fixed_url(item: str):
    """EXPECT CLEAN: the request URL does not depend on the caller."""
    return httpx.get("https://api.example.com/items", params={"q": "fixed"}).text + item


@router.get("/canary/tarslip")
def tarslip(archive: str):
    """EXPECT ALERT (py/tarslip): members extracted with no check."""
    with tarfile.open(archive) as tf:
        for member in tf:
            tf.extract(member, "/srv/unpacked")


def world_writable(path: str):
    """EXPECT ALERT (hermes/py/overly-permissive-file)."""
    os.chmod(path, 0o777)


def owner_only(path: str):
    """EXPECT CLEAN: owner read/write only."""
    os.chmod(path, 0o600)


def lock_file(lock_path: str) -> int:
    """EXPECT CLEAN: a world-readable lock file holds nothing sensitive."""
    return os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)


def readable_key_file(private_key_path: str):
    """EXPECT ALERT: a key file that other users can read."""
    os.chmod(private_key_path, 0o644)


def group_writable(log_path: str) -> int:
    """EXPECT ALERT: group-writable is still reported."""
    return os.open(log_path, os.O_WRONLY | os.O_CREAT, 0o660)


def group_writable_world_readable(log_path: str):
    """EXPECT ALERT (hermes/py/overly-permissive-file): the group can write it, though others only read."""
    os.chmod(log_path, 0o664)


def windows_clear_readonly(part: str):
    """EXPECT CLEAN: on Windows chmod only clears the read-only flag."""
    if os.name == "nt":
        os.chmod(part, 0o666)
    os.unlink(part)
