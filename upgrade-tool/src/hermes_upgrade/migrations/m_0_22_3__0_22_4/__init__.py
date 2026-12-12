from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.22.3', '0.22.4', steps=steps('0.22.4'), markers=(),
    notices=notices('0.22.4'),
    holds=holds('0.22.4')
)
