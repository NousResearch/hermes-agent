"""Execute optional research helpers offline; upstream/SDK doubles are boundary spies.

This covers importability and client routing, not the paid evolution loop. Document policy belongs to test_skill_document_contracts.
"""
import pickle
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

RESEARCH = Path(__file__).resolve().parents[2] / "optional-skills/research"


def _stub_upstream_evolver(monkeypatch):
    # The upstream package is optional/AGPL; only its imported types are needed
    # to load these scripts and exercise their own functions.
    class UpstreamType:
        def __init__(self, **fields):
            self.__dict__.update(fields)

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


@pytest.mark.parametrize("relative", [
    "scripts/parrot_openrouter.py", "templates/custom_problem_template.py",
])
def test_evolver_provider_routing(relative, monkeypatch):
    _stub_upstream_evolver(monkeypatch)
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


def test_evolver_renders_model_written_templates_in_a_sandbox(monkeypatch):
    """The mutator keeps the model's reply as the next prompt template and every
    generation renders it, so a template may read ``phrase`` and nothing of Python."""
    _stub_upstream_evolver(monkeypatch)
    import openai

    constructor = Mock()
    monkeypatch.setattr(openai, "OpenAI", constructor)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only-key")
    create = constructor.return_value.chat.completions.create
    script = runpy.run_path(str(RESEARCH / "darwinian-evolver/scripts/parrot_openrouter.py"))
    organism, mutator = script["ParrotOrganism"], script["ImproveParrotMutator"]

    def reply(text):
        create.reset_mock()
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    def sent_prompt():
        return create.call_args.kwargs["messages"][0]["content"]

    # An ordinary template still renders, and the phrase arrives byte for byte.
    reply("echo")
    assert organism(prompt_template="Say {{ phrase }} ({{ 7 * 7 }})").run('"a" <b> & c') == "echo"
    assert sent_prompt() == 'Say "a" <b> & c (49)'

    # A template that walks object internals is refused before any model call.
    reaching = "{{ ''.__class__.__mro__[1].__subclasses__() | length }}"
    reply("unused")
    assert organism(prompt_template=reaching).run("x").startswith("Error rendering prompt:")
    create.assert_not_called()

    # A single such read gives the template nothing: it renders as empty text, like a missing name.
    reply("echo")
    assert organism(prompt_template="[{{ phrase.__class__ }}{{ phrase['__class__'] }}]").run("x") == "echo"
    assert sent_prompt() == "[]"

    # The same template arriving the real way: as the last fenced block of the model's reply.
    reply(f"Improved:\n```\n{reaching}\n```")
    failure = SimpleNamespace(phrase="bla", response="nope")
    (child,) = mutator().mutate(organism(prompt_template="Say {{ phrase }}"), [failure], [])
    assert child.prompt_template == reaching
    assert "Say {{ phrase }}" in sent_prompt() and "nope" in sent_prompt()
    reply("unused")
    assert child.run("x").startswith("Error rendering prompt:")
    create.assert_not_called()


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
