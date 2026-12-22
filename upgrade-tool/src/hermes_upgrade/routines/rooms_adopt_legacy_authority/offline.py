"""No create request offline: a legacy room keeps its authority, roster, epoch and log (G16).

Long-jump proof (DESIGN.md rule 6): the adoption branch of create_room reads the stored shape
``authority_gateway_id='legacy'`` that room-open's authority backfill leaves, at every target:
v2026.8.31:gateway/hosted_rooms.py:1454-1548; v2026.9.7:gateway/hosted_rooms.py:844-850;
v0.22.1:gateway/hosted_rooms.py:841-862; v0.23.2:gateway/hosted_rooms.py:1060-1081;
v0.23.3:persistence/sqlite/gateway/hosted_rooms.py:263-284;
v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:264-285,636-645 (legacy matcher imported, :27).
No release in the chain rewrites that shape except this adoption itself.
"""

from sqlite3 import Connection

from hermes_upgrade.passes.room_adopt_memory import State


# Original: the release adopts only inside create_room, for the caller's gateway, name and members.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: no request means no fence, no authority.claimed event and no roster rewrite.
def run(db: Connection, state: State) -> None:
    return None
