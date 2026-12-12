from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.23.6', '1.0.0', steps=steps('1.0.0'), markers=markers('1.0.0'),
    notices=notices('1.0.0'),
    holds=holds('1.0.0')
)
