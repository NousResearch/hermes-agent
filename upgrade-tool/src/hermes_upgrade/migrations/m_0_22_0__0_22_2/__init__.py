from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.22.0', '0.22.2', steps=steps('0.22.2'), markers=(), notices=(), holds=holds('0.22.2')
)
