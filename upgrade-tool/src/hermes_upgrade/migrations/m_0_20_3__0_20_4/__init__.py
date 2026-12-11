from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.20.3', '0.20.4', steps=steps('0.20.4'), markers=markers('0.20.4'), notices=())
