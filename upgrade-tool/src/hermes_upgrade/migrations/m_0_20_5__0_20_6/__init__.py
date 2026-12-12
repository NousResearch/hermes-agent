from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.20.5', '0.20.6', steps=steps('0.20.6'), markers=markers('0.20.6'),
    notices=notices('0.20.6'),
    holds=holds('0.20.6')
)
