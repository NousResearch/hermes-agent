from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '1.0.0', '1.0.1', steps=steps('1.0.1'), markers=markers('1.0.1'),
    notices=notices('1.0.1'),
    holds=holds('1.0.1')
)
