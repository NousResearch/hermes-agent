from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.21.4', '0.21.5', steps=steps('0.21.5'), markers=markers('0.21.5'), notices=(), holds=holds('0.21.5')
)
