from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.21.5', '0.21.6', steps=steps('0.21.6'), markers=markers('0.21.6'), notices=(), holds=holds('0.21.6')
)
