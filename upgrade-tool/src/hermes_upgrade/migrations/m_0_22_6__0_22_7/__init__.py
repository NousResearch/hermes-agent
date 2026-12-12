from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import holds, notices, steps

MIGRATION = Migration(
    '0.22.6', '0.22.7', steps=steps('0.22.7'), markers=markers('0.22.7'),
    notices=notices('0.22.7'),
    holds=holds('0.22.7')
)
