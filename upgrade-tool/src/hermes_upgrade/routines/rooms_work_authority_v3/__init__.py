from hermes_upgrade.passes.api import Variant

from . import since_1_0_1 as schema

VARIANTS = (Variant(schema.ROUTINE, schema.SINCE, schema.pending, run=schema.run, publishes=True),)
