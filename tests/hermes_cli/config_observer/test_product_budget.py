"""The activity observer's product budget (D04, §5.1): each limit is accepted exactly and refused at +1.

Units: the layer file in raw bytes; scalar text reached (keys and scalars, every alias reach) and the
characters ``${VAR}`` substitutions insert in codepoints (``len(str)``). No test asserts a UTF-8 ceiling:
a reached text of N 4-byte characters is N, not 4N. The wall/memory gates run parse + evaluate + freeze
of adversarial documents in a private subprocess (planned acceptance gates, not kernel limits).
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.host import ACTIVITY_OBSERVER_BUDGET as BUDGET
from hermes_cli.config_observer.model import Code, DeploymentDescriptor, Ready, Reason, Unavailable
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published
from tests.hermes_cli.config_observer.support import context

EMOJI = "\U0001F600"  # 4 bytes in UTF-8, one codepoint


def _acquire(home, text: str | bytes, **kwargs):
    data = text if isinstance(text, bytes) else text.encode("utf-8")
    (home / "config.yaml").write_bytes(data)
    return acquire_file(context(home, budget=BUDGET, **kwargs))


def _code(outcome):
    assert isinstance(outcome, Unavailable), outcome
    assert outcome.reason is Reason.BUDGET_EXCEEDED, outcome
    return outcome.diagnostics[0].code


def _sized(n: int) -> bytes:
    """A valid mapping of exactly *n* raw bytes, padded with a multibyte comment."""
    head = b"a: b\n#"
    pad = n - len(head)
    two = "\u00e9".encode()  # 2 bytes
    return head + two * (pad // 2) + b"x" * (pad % 2)


def test_raw_bytes_limit_and_plus_one(tmp_path):
    assert len(_sized(262144)) == 262144
    assert isinstance(_acquire(tmp_path, _sized(262144)), Ready)
    assert _code(_acquire(tmp_path, _sized(262145))) is Code.BYTES_EXCEEDED


def _aliased(extra_ascii: int) -> str:
    """Reached codepoints = 1 ("k") + 20000 + 12 * (3 + 20000) + 1 ("s") + extra_ascii."""
    lines = [f'k: &x "{EMOJI * 20000}"']
    lines += [f"a{i:02d}: *x" for i in range(12)]
    lines.append(f"s: {'z' * extra_ascii}")
    return "\n".join(lines) + "\n"


def test_reached_codepoints_limit_and_plus_one_counts_every_scalar_alias(tmp_path):
    exact = 262144 - (1 + 20000 + 12 * (3 + 20000) + 1)
    doc = _aliased(exact)
    assert len(doc.encode()) < 262144  # the raw file is far below the byte limit
    ready = _acquire(tmp_path, doc)
    assert isinstance(ready, Ready)
    reached_utf8 = sum(len(str(v).encode()) for v in ready.snapshot.document.values())
    assert reached_utf8 > 262144  # codepoints are the unit, not UTF-8 bytes
    assert _code(_acquire(tmp_path, _aliased(exact + 1))) is Code.EXPANDED_BYTES_EXCEEDED


def test_inserted_env_codepoints_limit_and_plus_one(tmp_path):
    view = {"OBS_BIG": EMOJI * 262144}
    assert isinstance(_acquire(tmp_path, "a: ${OBS_BIG}\n", user_env=view), Ready)
    view = {"OBS_BIG": EMOJI * 262145}
    assert _code(_acquire(tmp_path, "a: ${OBS_BIG}\n", user_env=view)) is Code.EXPANDED_BYTES_EXCEEDED


def test_published_layer_codepoints_limit_and_plus_one(tmp_path):
    deploy = DeploymentDescriptor("remote", "https://plane.example.test/cfg", "inst-1")
    ctx = context(tmp_path, budget=BUDGET, deployment=deploy)
    for size, ready in ((262143, True), (262144, False)):  # + the 1-character key "k"
        registry = PublishedLayers()
        publisher = LayerPublisher(kind="remote", ttl_seconds=60.0, budget=BUDGET, clock=lambda: 0.0,
                                   registry=registry)
        publisher.publish(ctx.scope.home_key, profile="default", origin=deploy.origin, instance=deploy.instance,
                          document={"k": EMOJI * size}, generation=(1,), expected_epoch=0, confirmed_at=0.0)
        outcome = peek_published(ctx, registry=registry, clock=lambda: 0.0)
        assert isinstance(outcome, Ready) is ready, (size, outcome)
        if not ready:
            assert outcome == Unavailable(Reason.BUDGET_EXCEEDED)


def test_product_budget_boundaries_and_scalar_alias_expansion(tmp_path):
    """A10: nodes, depth and container aliases at their limit and +1 (counts built by the generator)."""
    # nodes: root + key + list + items
    assert isinstance(_acquire(tmp_path, "l: [" + ",".join(["0"] * (16384 - 3)) + "]\n"), Ready)
    assert _code(_acquire(tmp_path, "l: [" + ",".join(["0"] * (16384 - 2)) + "]\n")) is Code.NODES_EXCEEDED
    # depth: a chain of D mappings reaches depth D + 1 (its innermost value)

    def chain(d):
        return "{a: " * d + "1" + "}" * d + "\n"

    assert isinstance(_acquire(tmp_path, chain(31)), Ready)
    assert _code(_acquire(tmp_path, chain(32))) is Code.DEPTH_EXCEEDED
    # container aliases: every reach after the first

    def aliases(n):
        return "x: &x [1]\n" + "".join(f"r{i}: *x\n" for i in range(n))

    assert isinstance(_acquire(tmp_path, aliases(256)), Ready)
    assert _code(_acquire(tmp_path, aliases(257))) is Code.ALIASES_EXCEEDED


_GATE = textwrap.dedent('''
    import json, os, resource, sys, threading, time, tracemalloc
    from pathlib import Path
    sys.path.insert(0, os.getcwd())
    from hermes_cli.config_observer.file import acquire_file
    from hermes_cli.config_observer.host import ACTIVITY_OBSERVER_BUDGET as BUDGET
    from tests.hermes_cli.config_observer.support import context

    root = Path(sys.argv[1])
    E = "\\U0001F600"
    docs = {
        # reached text at the codepoint limit through scalar aliases
        "aliases": "k: &x \\"" + E * 20000 + "\\"\\n" + "".join(f"a{i:02d}: *x\\n" for i in range(12))
                   + "s: " + "z" * (262144 - (1 + 20000 + 12 * 20003 + 1)) + "\\n",
        # node limit with container aliases of a 60-item list
        "dag": "x: &x [" + ",".join(["0"] * 60) + "]\\n" + "".join(f"r{i}: *x\\n" for i in range(250)),
        # depth limit, wide
        "deep": "".join(f"k{i}: " + "{a: " * 30 + "1" + "}" * 30 + "\\n" for i in range(250)),
        # near the raw byte limit, within the node limit
        "flat": "".join(f"k{i:05d}: " + "v" * 24 + "\\n" for i in range(7900)),
        # over every limit at once: refused within the same ceiling
        "over": "x: &x [" + ",".join(["0"] * 200) + "]\\n" + "".join(f"r{i}: *x\\n" for i in range(5000)),
    }
    results = {}

    def run(name, text):
        home = root / name
        home.mkdir()
        (home / "config.yaml").write_text(text, encoding="utf-8")
        t0 = time.perf_counter()
        outcome = acquire_file(context(home, budget=BUDGET))
        results[name] = (time.perf_counter() - t0, type(outcome).__name__)

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for name in docs:
        tracemalloc.start()
        run(name, docs[name])
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[name] += (peak,)
    tracemalloc.start()
    pair = [threading.Thread(target=run, args=(f"pair{i}", docs["aliases"])) for i in range(2)]
    for t in pair:
        t.start()
    for t in pair:
        t.join()
    _, pair_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) * 1024
    print(json.dumps({"results": results, "pair_peak": pair_peak, "rss_delta": rss}))
''')


@pytest.mark.platforms("posix")
def test_wall_and_memory_gates_for_adversarial_fixtures_at_the_budget(tmp_path):
    """A10 gates: 5 s wall and 96 MiB incremental Python peak per evaluation; two concurrent evaluations
    within 192 MiB aggregate, each <= 5 s; over-limit fixtures end within the same ceiling. RSS delta is
    reported to catch native parser allocation (planned gate, not a kernel limit)."""
    argv = [sys.executable, "-c", _GATE, str(tmp_path)]
    out = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                         check=True)
    data = json.loads(out.stdout.strip().splitlines()[-1])
    mib = 1024 * 1024
    for name, row in data["results"].items():
        if name.startswith("pair"):
            continue
        secs, kind, peak = row
        assert secs <= 5.0 and peak <= 96 * mib, (name, secs, peak)
        assert kind == ("Unavailable" if name == "over" else "Ready"), (name, kind)
    for name in ("pair0", "pair1"):
        assert data["results"][name][0] <= 5.0
    assert data["pair_peak"] <= 192 * mib
    assert data["rss_delta"] <= 192 * mib
