"""Execute optional research helpers offline; upstream/SDK doubles are boundary spies.

This covers importability and client routing, not the paid evolution loop. Document policy belongs to test_skill_document_contracts.
"""
from dataclasses import dataclass
import pickle
from pathlib import Path
import re
import runpy
import shlex
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from pydantic import BaseModel
import pytest

RESEARCH = Path(__file__).resolve().parents[2] / "optional-skills/research"


@pytest.mark.parametrize("relative", [
    "scripts/parrot_openrouter.py", "templates/custom_problem_template.py",
])
def test_evolver_provider_routing(relative, monkeypatch):
    # The upstream package is optional/AGPL; only its imported types are needed
    # to load these scripts and exercise their own provider client functions.
    class UpstreamType:
        def __class_getitem__(cls, _):
            return cls

    for module, names in {
        "cli_common": "build_hyperparameter_config_from_args register_hyperparameter_args parse_learning_log_view_type",
        "evolve_problem_loop": "EvolveProblemLoop",
        "learning_log": "LearningLogEntry",
        "problem": "EvaluationFailureCase EvaluationResult Evaluator Mutator Organism Problem",
    }.items():
        stub = ModuleType(f"darwinian_evolver.{module}")
        for name in names.split():
            setattr(stub, name, UpstreamType)
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    import openai

    constructor = Mock()
    monkeypatch.setattr(openai, "OpenAI", constructor)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only-key")
    monkeypatch.setenv("EVOLVER_MODEL", "test/provider-model")
    script = runpy.run_path(str(RESEARCH / "darwinian-evolver" / relative))
    create = constructor.return_value.chat.completions.create
    create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="reply"))])
    assert script["_prompt_llm"]("question") == "reply"
    constructor.assert_called_once_with(api_key="test-only-key", base_url="https://openrouter.ai/api/v1")
    assert create.call_args.kwargs["model"] == "test/provider-model"
    assert create.call_args.kwargs["messages"] == [{"role": "user", "content": "question"}]
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        script["_client"]()
    assert constructor.call_count == 1


def test_snapshot_requires_trust_before_unpickling(tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "snapshot.pkl"
    snapshot.write_bytes(pickle.dumps({"population_snapshot": pickle.dumps({"organisms": []})}))
    script = RESEARCH / "darwinian-evolver/scripts/show_snapshot.py"
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setattr(sys, "argv", [str(script), str(snapshot)])
    with pytest.raises(SystemExit, match="refusing to unpickle"):
        main()
    monkeypatch.setattr(sys, "argv", [str(script), str(snapshot), "--i-trust-this-file"])
    assert main() == 0
    assert "# organisms: 0" in capsys.readouterr().out


def test_documented_snapshot_command_opens_a_snapshot(tmp_path, monkeypatch, capsys):
    """The command SKILL.md tells the agent to run lists the organisms a directly run driver wrote."""
    @dataclass
    class ParrotFailure:
        phrase: str

    class ParrotOrganism(BaseModel):
        prompt_template: str
        from_failure_cases: list[ParrotFailure]

    organism = ParrotOrganism(prompt_template="Repeat {{ phrase }}", from_failure_cases=[ParrotFailure(phrase="bla")])
    with monkeypatch.context() as driver:  # the driver's classes exist in __main__ only while it runs
        for cls in (ParrotFailure, ParrotOrganism):
            cls.__module__, cls.__qualname__ = "__main__", cls.__name__
            driver.setattr(sys.modules["__main__"], cls.__name__, cls, raising=False)
        population = pickle.dumps({"organisms": [(organism, SimpleNamespace(score=0.5))]})
    skill = RESEARCH / "darwinian-evolver"
    blocks = re.findall(r"```bash\n(.*?)```", (skill / "SKILL.md").read_text(encoding="utf-8"), re.DOTALL)
    command, = [block for block in blocks if "show_snapshot.py" in block]
    words = shlex.split(command.replace("\\\n", " "))  # shlex keeps a continued line's newline as a word
    start = next(i for i, word in enumerate(words) if word.endswith("show_snapshot.py"))
    snapshot = tmp_path / "iteration_3.pkl"
    snapshot.write_bytes(pickle.dumps({"population_snapshot": population}))
    arguments = [str(snapshot) if word.endswith(".pkl") else word for word in words[start + 1:]]
    script = skill / "scripts/show_snapshot.py"
    monkeypatch.setattr(sys, "argv", [str(script), *arguments])
    assert runpy.run_path(str(script))["main"]() == 0
    output = capsys.readouterr().out
    assert "score=0.500" in output
    assert "Repeat {{ phrase }}" in output


def test_snapshot_viewer_keeps_driver_classes_it_can_find(tmp_path, monkeypatch, capsys):
    """Called from inside the driver, the viewer still shows what the organism's class computes."""
    class Organism(BaseModel):
        text: str

        @property
        def shouted(self) -> str:
            return self.text.upper()

    Organism.__module__, Organism.__qualname__ = "__main__", "Organism"
    monkeypatch.setattr(sys.modules["__main__"], "Organism", Organism, raising=False)
    population = pickle.dumps({"organisms": [(Organism(text="abc"), SimpleNamespace(score=1.0))]})
    snapshot = tmp_path / "snapshot.pkl"
    snapshot.write_bytes(pickle.dumps({"population_snapshot": population}))
    script = RESEARCH / "darwinian-evolver/scripts/show_snapshot.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(snapshot), "--i-trust-this-file", "--field", "shouted"])
    assert runpy.run_path(str(script))["main"]() == 0
    assert "ABC" in capsys.readouterr().out
