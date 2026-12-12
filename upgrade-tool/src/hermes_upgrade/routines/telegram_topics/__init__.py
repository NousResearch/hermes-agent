from hermes_upgrade.passes.api import Variant

from . import offline

V2 = "telegram-topics-v2"
V3 = "telegram-topics-v3"
VARIANTS = (
    Variant(V2, "0.20.0", offline.pending, run=offline.run),
    Variant(V3, "0.21.1", offline.pending, run=offline.run),
    Variant(V3, "0.21.4", offline.pending, run=offline.run),
)
__all__ = ["V2", "V3", "VARIANTS"]
