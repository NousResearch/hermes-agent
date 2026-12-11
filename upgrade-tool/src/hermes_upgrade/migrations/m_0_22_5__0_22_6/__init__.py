from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.22.5', '0.22.6', steps=steps('0.22.6'), markers=markers('0.22.6'), notices=(), holds=holds('0.22.6')
)
