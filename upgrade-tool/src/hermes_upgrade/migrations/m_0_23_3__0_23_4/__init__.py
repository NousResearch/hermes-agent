from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.23.3', '0.23.4', steps=steps('0.23.4'), markers=markers('0.23.4'),
    notices=notices('0.23.4'),
    holds=holds('0.23.4')
)
