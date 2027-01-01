"""HX014: a new private API-error predicate on the aux/compressor/turn paths blocks; old ones are grandfathered."""

import ast

import pytest

from scripts.code_health.config import RULES_BY_ID, rule_applies
from scripts.code_health.py_rules import CHECKERS, Ctx, canonical_tree
from tests.scripts.test_code_health import _commit, _repo, _verdict

_NEW, _AUX = "def _is_quota(exc):\n    return 'quota' in str(exc).lower()\n", "agent/auxiliary_client.py"
_LOOP = "agent/conversation_loop.py"


def _handler(body, caught="Exception as exc"):
    return f"def f(call):\n    try:\n        return call()\n    except {caught}:\n        {body}\n"


def _lines(src):
    return list(CHECKERS["HX014"](canonical_tree(ast.parse(src)), Ctx()))


@pytest.mark.parametrize("src, flagged", [
    ("def f(exc):\n    return exc.response.status_code == 400\n", True),
    ("def f(err):\n    return getattr(err, 'status_code', None) in (502, 503)\n", True),
    ("def f(ex):\n    msg = str(ex)\n    low = msg.casefold()\n    return 'x' in low\n", True),
    ("import re\ncheck = lambda last_error: re.search('40[13]', str(last_error))\n", True),
    ("def f(failure: Exception | None):\n    return str(failure).startswith('429')\n", True),
    ("def f(err: ClassifiedError):\n    return err.status_code == 429\n", False),
    ("def f(exc):\n    return str(exc) in SEEN\n", False),  # the needle, not the haystack
    ("def outer(exc):\n    def inner(resp):\n        return resp.status_code\n    return inner\n", False),
    (_handler("return exc.status_code == 429"), True),
    (_handler("return failure.response.status_code == 429", "(OSError, httpx.HTTPError) as failure"), True),
    (_handler("msg = str(boom); low = msg.lower(); return 'quota' in low", "Exception as boom"), True),
    (_handler("return exc.status_code == 429", "(ClassifiedError, ValueError) as exc"), True),  # raw half
    ("try:\n    import x\nexcept Exception as exc:\n    BUSY = str(exc).startswith('429')\n", True),  # module scope
    (_handler("return err.status_code == 429", "ClassifiedError as err"), False),
    (_handler("return err.status_code == 429", "error_classifier.ClassifiedError as err"), False),
    (_handler("logger.warning('call failed: %s', exc); raise"), False),
    (_handler("return str(exc) in SEEN"), False),
    (_handler("def g(exc: ClassifiedError): return exc.status_code"), False),  # another scope's name
    (_handler("return resp.status_code == 429", "Exception"), False),
    (_handler("logger.info(exc)") + "    for exc in rows:\n        yield exc.status_code\n", False),  # rebound later
])
def test_shapes(src, flagged):
    assert bool(_lines(src)) is flagged


def test_a_read_inside_two_scopes_is_one_occurrence():
    shadowed = _handler("return exc.status_code == 429").replace("f(call)", "f(call, exc)")
    nested = _handler("try:\n            retry()\n        except Exception as exc:\n"
                      "            return exc.status_code == 429")
    assert _lines(shadowed) == [5] and _lines(nested) == [8]


@pytest.mark.parametrize("path, applies", [(_AUX, True), ("agent/turn_x.py", True), ("agent/run_agent.py", False),
                                           ("agent/context_compressor.py", True), ("tests/agent/turn_x.py", False),
                                           (_LOOP, True), ("agent/chat_completion_helpers.py", True),
                                           ("agent/retry_utils.py", True), ("agent/codex_persistent_turn.py", True),
                                           ("agent/error_classifier.py", False)])
def test_scope(path, applies):
    assert rule_applies(RULES_BY_ID["HX014"], path) is applies


@pytest.mark.parametrize("head, blocks", [({"agent/turn_retry.py": _NEW}, True),
                                          ({_AUX: "X = 1\n", "agent/auxiliary_quota.py": _NEW}, False)])  # moved
def test_ratchet(tmp_path, capsys, head, blocks):
    repo, _ = _repo(tmp_path)
    code, out = _verdict(repo, _commit(repo, {_AUX: _NEW}), head, capsys)
    assert code == int(blocks) and ("classify_api_error" in out) is blocks, out


_CATCH = _handler("return exc.status_code == 429")


@pytest.mark.parametrize("head, blocks", [
    ("X = 1\n" + _CATCH, False),  # an old handler in a newly covered file is grandfathered
    (_CATCH + _CATCH.replace("def f", "def g"), True),
    (_CATCH + _NEW, True),
])
def test_ratchet_in_the_main_loop(tmp_path, capsys, head, blocks):
    repo, _ = _repo(tmp_path)
    code, out = _verdict(repo, _commit(repo, {_LOOP: _CATCH}), {_LOOP: head}, capsys)
    assert code == int(blocks) and ("classify_api_error" in out) is blocks, out
