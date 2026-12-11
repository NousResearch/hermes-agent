from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.2', '0.21.3', steps=steps('0.21.3'), markers=markers('0.21.3'), notices=())
