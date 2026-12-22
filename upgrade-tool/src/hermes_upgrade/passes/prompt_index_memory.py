"""No inventory or cache data is needed outside an actual prompt build."""

from hermes_upgrade.passes.api import PassState


class Memory:
    __slots__ = ()


type State = PassState[Memory]
