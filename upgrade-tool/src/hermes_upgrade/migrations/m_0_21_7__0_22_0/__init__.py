from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.21.7', '0.22.0', steps=steps('0.22.0'), markers=(),
    notices=notices('0.22.0'),
    holds=holds('0.22.0')
)
