"""Hosted authority's connection policy, by tagged opener span."""

from dataclasses import dataclass

from hermes_upgrade.lib.writers import since


@dataclass(frozen=True, slots=True)
class ConnectionPolicy:
    cross_vm: bool = False
    network: bool = False
    profile_holder: bool = False


# v2026.8.31:gateway/hosted_rooms.py:1114-1144 and hermes_state.py:1415-1575;
# v2026.9.7/v2026.9.11:gateway/hosted_rooms_common.py:105-139 use the same persistent policy.
_DIRECT = ConnectionPolicy()
# v2026.9.14:gateway/hosted_rooms_common.py:105-127, hermes_state_wal.py:274-314.
_CROSS_VM = ConnectionPolicy(cross_vm=True)
# v0.23.2:hermes_state_wal.py:199-231,359-409 adds the network default gate.
_NETWORK = ConnectionPolicy(cross_vm=True, network=True)
# v0.23.3:persistence/sqlite/gateway/_hosted_store.py:72-92,134-141:
# a shared writer still sets journal mode; a profile holder already owns that choice.
_HOLDER = ConnectionPolicy(cross_vm=True, network=True, profile_holder=True)


# Original: select the effective connection span in release data order.
def for_target(target: str) -> ConnectionPolicy:
    for first, policy in (("0.23.3", _HOLDER), ("0.23.2", _NETWORK), ("0.21.3", _CROSS_VM)):
        if since(target, first):
            return policy
    return _DIRECT
