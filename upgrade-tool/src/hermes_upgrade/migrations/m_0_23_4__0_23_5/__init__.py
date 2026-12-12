from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.23.4', '0.23.5', steps=steps('0.23.5'), markers=(),
    notices=notices('0.23.5'),
    holds=holds('0.23.5')
)
