from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.0', '0.21.1', steps=steps('0.21.1'), markers=markers('0.21.1'), notices=())
