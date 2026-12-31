"""Paths of a canary Microsoft Store install, shared by this folder's tests (#154335).

Windows spellings, handled with ``ntpath`` by the code under test, so the tests run on every host.
"""
import json

from hermes_cli import gateway_windows

FULL_NAME = "NousResearchInc.HermesAgent_2026.7946.591.0_x64__sznbd6dv1j3v4"
PYTHON = rf"C:\Program Files\WindowsApps\{FULL_NAME}\app\resources\agent-payload\tools\python-3.14\python.exe"
ALIASES = r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps"
PER_PACKAGE = rf"{ALIASES}\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-canary.exe"
PER_PACKAGE_GATEWAY = rf"{ALIASES}\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes-canary-gateway.exe"
# The shared paths every package declaring the alias competes for; a launcher never runs them.
SHARED = rf"{ALIASES}\hermes-canary.exe"
SHARED_GATEWAY = rf"{ALIASES}\hermes-canary-gateway.exe"


def as_unpackaged(monkeypatch):
    """The same paths seen as an ordinary install: Program Files is elsewhere, so nothing is a package."""
    monkeypatch.setenv("ProgramFiles", r"D:\Programs")


def settings(home, profile=""):
    return (PYTHON, str(home), str(home), profile)


def spec_data(home, profile=""):
    return json.loads(gateway_windows._render_launchers(settings(home, profile), home / "Hermes_Gateway.cmd")[1][1])
