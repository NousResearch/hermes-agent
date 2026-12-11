from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.1', '0.21.2', steps=steps('0.21.2'), markers=markers('0.21.2'), notices=())
