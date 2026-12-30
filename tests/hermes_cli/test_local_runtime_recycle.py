"""Supervisor contracts for replacing a poisoned llama-server child (#132778): the error state is
attributed to one model and one child instance, and a replacement counts only once the old child is
observed gone."""
import pytest

from hermes_cli.local_runtime.supervisor import LlamaServerSupervisor
from tests._fixtures.fake_llama_router import VERDICT, FakeRouter


@pytest.fixture
def managed(tmp_path):
    router = FakeRouter(tmp_path / "llama-server.log")
    sup = LlamaServerSupervisor(tmp_path / "llama-server", tmp_path / "models", port=router.port,
                                log_path=router.log_path)
    yield sup, router
    router.close()


def test_verdict_belongs_to_the_child_that_logged_it(managed):
    sup, router = managed
    router.spawn("a")
    router.spawn("b")
    router.poison("a")
    router.write(VERDICT)              # the router's own line: no child to blame
    router.write(f"[1] {VERDICT}")     # a port no spawn announced
    log = sup.router_log
    assert log.verdict("a", log.generation("a")) is not None
    assert log.verdict("b", log.generation("b")) is None

    router.spawn("a")                  # autoload, idle reload, eject: any new child
    assert log.generation("a") == 2
    assert log.verdict("a", 2) is None
    assert log.verdict("a", 1) is not None


def test_a_half_written_line_is_read_once_complete(managed):
    sup, router = managed
    router.spawn("a")
    line = f"[{router.ports['a']}] {VERDICT}\n"
    with open(router.log_path, "a", encoding="utf-8") as fh:
        fh.write(line[:20])
    assert sup.router_log.verdict("a", 1) is None
    with open(router.log_path, "a", encoding="utf-8") as fh:
        fh.write(line[20:])
    assert sup.router_log.verdict("a", 1) is not None


def test_recycle_waits_for_the_old_child_to_exit_then_loads_a_new_one(managed):
    sup, router = managed
    router.spawn("a")
    router.spawn("b")

    assert sup.recycle_model("a", 1) == 2
    assert router.unloads == ["a"] and router.loads == ["a"]
    assert router.status == {"a": "loaded", "b": "loaded"}


def test_late_strikes_against_a_replaced_child_never_kill_its_replacement(managed):
    sup, router = managed
    router.spawn("a")
    assert sup.recycle_model("a", 1) == 2

    assert sup.recycle_model("a", 1) == 2  # a sibling session that was served by the old child
    assert router.unloads == ["a"]

    assert sup.recycle_model("a", 2) == 3  # the replacement itself failed, however soon after
    assert router.unloads == ["a", "a"]


def test_an_unload_that_leaves_the_model_resident_is_not_a_replacement(managed):
    sup, router = managed
    router.spawn("a")
    router.unload_sticks = True

    with pytest.raises(RuntimeError, match="still resident"):
        sup._retire_child("a", 1, timeout_s=1)
    assert sup.router_log.generation("a") == 1 and router.loads == []


def test_a_replacement_that_dies_while_loading_is_reported(managed):
    sup, router = managed
    router.spawn("a")
    router.load_exits = True

    with pytest.raises(RuntimeError, match="did not load"):
        sup.recycle_model("a", 1, timeout_s=30)
