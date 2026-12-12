from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.21.1', '0.21.2', steps=steps('0.21.2'), markers=markers('0.21.2'),
    notices=notices('0.21.2'),
    holds=holds('0.21.2')
)
