from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.21.3', '0.21.4', steps=steps('0.21.4'), markers=markers('0.21.4'),
    notices=notices('0.21.4'),
    holds=holds('0.21.4')
)
