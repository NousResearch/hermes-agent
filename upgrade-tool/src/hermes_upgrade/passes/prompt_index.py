"""Leave .skills_prompt_snapshot.json to a live prompt build (PASS-BRIEF b).

A turn can restore rather than build the prompt (v2026.8.3 agent/turn_context.py:616,
agent/conversation_loop.py:470-563; v1.0.2 :1354 and :811-937 respectively). Even a
build gates skills on the agent's available tools (agent/system_prompt.py:299-327
and :316-329). Neither service start nor the presence of skills proves that call.
This is a disposable scan cache, not a lazy conversion of the old document. A scan
needs the actual tree's signatures (agent/prompt_builder.py:1370-1412 and :1111-1127),
including any stock files Hermes itself installs at next start, not a projected tree.

Long jumps: every tag checks version and manifest before using entries, otherwise
rescans local files on a cold build and writes best-effort. In agent/prompt_builder.py:
  0.20.0..0.21.4 v2: v2026.8.3:1415-1449,1636-1737; v2026.9.21:1168-1177,1431-1463.
  0.21.5 v3: v2026.9.24:1171-1181,1427-1480 (requires_apps).
  0.21.6..0.22.5 v4: v0.21.6:1248-1258,1521-1587; v0.22.5:1130-1140,1413-1479.
  0.22.6..1.0.2 v5: v0.22.6:1119-1129,1390-1451; v1.0.2:1130-1140,1403-1464.
Thus no reader needs an intermediate rewrite: v2 can read the original skills list;
the required relative path is emitted from v4 (v0.21.6:1275,1564), never read from
v2/v3. From v0.23.4:1133-1135 a missing v5 desc_limit defaults to the stock limit;
a mismatch also misses. This does not promise repair of arbitrary bad entry data
inside a matching envelope. Never invalidate, parse or stage the cache offline.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.prompt_index_memory import Memory
from hermes_upgrade.routines import skills_create_index


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


BINDING = Binding(open_work)
VARIANTS = skills_create_index.VARIANTS
