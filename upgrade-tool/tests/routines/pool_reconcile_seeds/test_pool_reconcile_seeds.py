from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.pool_reconcile_seeds import VARIANTS


def test_unresolved_dotenv_reference_does_not_seed():
    work = Work("openrouter", {}, [], [])
    memory = Memory(env={"OPENROUTER_API_KEY": "op://fixture/only/reference"})
    state = PassState("0.20.1", Mock(spec=HomeView), "auth.json#openrouter", memory, Mock(spec=StepContext))
    variant = VARIANTS[0]
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(work, state)
    variant.run(work, state)
    assert not work.rows and not work.dirty


def test_0_21_0_does_not_unbench_a_matching_borrowed_fingerprint():
    row = {
        "id": "fixture",
        "source": "env:OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "label": "OPENROUTER_API_KEY",
        "auth_type": "api_key",
        "last_status": "dead",
        "last_status_at": 10,
        "secret_fingerprint": "sha256:f6d52920cacfd648",
    }
    env = {"OPENROUTER_API_KEY": "sk-ant-" + "oat-OBVIOUSLY-FAKE"}
    work = Work("openrouter", {}, [row], [row.copy()])
    state = PassState(
        "0.21.0", Mock(spec=HomeView), "auth.json#openrouter", Memory(env=env), Mock(spec=StepContext)
    )
    variant = VARIANTS[1]
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(work, state)
    variant.run(work, state)
    assert work.rows[0]["last_status"] == "dead" and not work.dirty
