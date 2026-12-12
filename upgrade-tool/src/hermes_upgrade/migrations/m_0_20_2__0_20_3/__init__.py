from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.20.2', '0.20.3', steps=steps('0.20.3'), markers=(),
    notices=notices('0.20.3'),
    holds=holds('0.20.3')
)
