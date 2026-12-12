from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.22.2', '0.22.1', steps=steps('0.22.1'), markers=markers('0.22.1'),
    notices=notices('0.22.1'),
    holds=holds('0.22.1')
)
