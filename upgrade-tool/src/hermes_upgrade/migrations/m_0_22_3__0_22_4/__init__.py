from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.22.3', '0.22.4', steps=steps('0.22.4'), markers=(), notices=(), holds=holds('0.22.4')
)
