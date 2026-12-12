from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.23.0', '0.23.1', steps=steps('0.23.1'), markers=markers('0.23.1'),
    notices=notices('0.23.1'),
    holds=holds('0.23.1')
)
