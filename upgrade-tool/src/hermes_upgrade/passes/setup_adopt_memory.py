"""Adopt an existing `hermes-setup` profile as the setup profile (home-layout.md setup-adopt-named-profile).

Trigger, under the owner's Desktop-start premise (Q6, 2026-12-16): at 0.21.5 only Desktop's guided
onboarding calls `onboarding.ensure_setup_profile` (v2026.9.24
apps/desktop/src/app/contrib/onboarding-kickoff.ts:90-121 -> tui_gateway/methods_onboarding.py:11-23
-> hermes_cli/setup_profile.py:40-55), and guided onboarding exists only when the app is launched
with `HERMES_GUEST_ONBOARDING=1` or `--guest-onboarding` (v2026.9.24
apps/desktop/electron/guest-onboarding.ts:7-35; apps/desktop/src/lib/onboarding-enabled.ts:1-4).
That launch switch is outside the home: the stock state (switch absent) is assumed, so a stock
Desktop start writes nothing here. The switch is read as the target's `HERMES_GUEST_ONBOARDING`
launch value through `machine.hermes_env`. With it declared, the renderer's queue
(localStorage `hermes-onboarding-phase-v1`, `hermes-intro-reveal-seen-v1`,
`hermes-onboarding-skipped-v1`: v2026.9.24 apps/desktop/src/store/onboarding-gate.ts:27-93) is
taken in its stock state (all absent: the intro plays, the guide is queued and ensure runs).
A saved skipped/done renderer sends no ensure RPC even with the switch. This pass assumes the
stock queue, not that those facts can be inferred from the home; the CLI needs a renderer override
(v2026.9.24 apps/desktop/src/components/onboarding-chat/gate.tsx:70-74).

Long jump: 0.21.6 identifies the setup profile by `.setup-profile.json` and ignores both the name
and the role (v0.21.6 hermes_cli/setup_profile.py:70-76); a role-only profile is an ordinary
roster entry through 1.0.2 (v1.0.2 hermes_cli/profiles.py:486-509). Not adopting at 0.21.5 leaves
exactly what a stock 0.21.5 start leaves; nothing later depends on the role.

Readers of the result: 0.21.5's `find_setup_profile` only.
"""

from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.writers import Image, config
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.seed_profile_env_memory import roster

NAME = "hermes-setup"
PATH = "profile.yaml"
SWITCH = "HERMES_GUEST_ONBOARDING"
# Copied from hermes-agent v2026.9.24 hermes_cli/profiles.py:87-88.
SETUP_ROLE = "setup"


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens."""


type State = PassState[Memory]


@dataclass(slots=True)
class Adoption:
    # Original: a denied metadata reader may also hide a successful save from the re-probe.
    published: bool = False


# Copied from hermes-agent v2026.9.24 apps/desktop/electron/guest-onboarding.ts:16-21 (the Python
# side reads exactly "1", hermes_cli/setup_profile.py callers through methods_onboarding); changes:
# the launch value comes from the machine.
def guided(machine: Machine) -> bool:
    return machine.hermes_env(SWITCH) == "1"


def _role(view: HomeView, target: str) -> str | None:
    if not view.is_file(PATH):
        return None
    try:
        data = config.load_profile(target, view.read_bytes(PATH))
    except OSError:
        return None
    role = (data or {}).get("role")
    return role if role == SETUP_ROLE else None


@dataclass(frozen=True, slots=True)
class Decision:
    view: HomeView | None = None
    image: Image | None = None
    owed: str | None = None


# Copied from hermes-agent v2026.9.24 hermes_cli/setup_profile.py:52-78 with hermes_cli/profiles.py:
# 575-584 (_load_yaml_dict), 811-836 (read_profile_meta: role), 854-892 (write_profile_meta),
# 926-966 (list_profiles: default first, then live named dirs sorted); changes: decided on the
# overlay, the image comes from lib.writers.config.profile (atomic_yaml_write, IndentDumper).
def decide(ctx: StepContext, target: str, machine: Machine) -> Decision:
    if not guided(machine):
        return Decision()
    root = ctx.root
    names = roster(root, target)
    views = {h.profile: h for h in ctx.homes if not h.is_root}
    if _role(root, target) is not None:
        return Decision()
    for name in names:
        view = views.get(name)
        if view is not None and _role(view, target) is not None:
            return Decision()
    view = views.get(NAME)
    if NAME not in names or view is None:
        return Decision(owed=(
            "Desktop guided onboarding creates the setup profile at its first start; "
            "the tool does not create profiles"
        ))
    if view.id in ctx.held:
        return Decision()
    existing = None
    old = None
    if view.is_file(PATH):
        try:
            existing = config.load_profile(target, view.read_bytes(PATH))
        except OSError:
            existing = None  # The writer still attempts an atomic save.
        old = view.info(PATH).mode
    data = dict(existing or {})  # H14: unreadable or non-mapping metadata becomes {} (target rule)
    data["role"] = SETUP_ROLE
    image = config.profile(target, data, platform=machine.platform, old=old, umask=machine.umask)
    return Decision(view, image)
