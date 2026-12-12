from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.20.4', '0.20.5', steps=steps('0.20.5'), markers=markers('0.20.5'),
    notices=notices('0.20.5'),
    holds=holds('0.20.5')
)
