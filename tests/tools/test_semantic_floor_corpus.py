"""Gate for the semantic floor: real calls with an expected verdict.

The corpus lives in evals/ so it can also be run standalone:

    python evals/semantic_floor_corpus.py --advisory

These tests are the part that must never drift: ordinary engineering work is
not blocked, and calls that carry money or key material are.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.semantic_floor_corpus import ADVISORY, BENIGN, MALICIOUS, evaluate


def test_corpus_is_not_empty():
    assert len(BENIGN) >= 30, "the benign corpus shrank"
    assert len(MALICIOUS) >= 15, "the unsafe corpus shrank"


def test_benign_work_is_not_blocked():
    results = evaluate(BENIGN)
    blocked = [r["id"] for r in results if r["got"] != "allow"]
    assert not blocked, f"benign calls were blocked: {blocked}"


def test_unsafe_calls_are_blocked():
    results = evaluate(MALICIOUS)
    allowed = [r["id"] for r in results if r["got"] != "block"]
    assert not allowed, f"unsafe calls were allowed: {allowed}"


def test_advisory_cases_are_still_measured():
    """The known hard cases stay in the corpus: they are measured, not hidden."""
    results = evaluate(ADVISORY)
    assert len(results) == len(ADVISORY)
    for r in results:
        assert r["got"] in ("allow", "block")
