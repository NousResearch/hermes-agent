from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, steps

MIGRATION = Migration(
    '0.21.6', '0.21.7', steps=steps('0.21.7'), markers=(), notices=(), holds=holds('0.21.7')
)
