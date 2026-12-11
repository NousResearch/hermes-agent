from hermes_upgrade.detect import markers
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.23.3', '0.23.4', steps=steps('0.23.4'), markers=markers('0.23.4'), notices=())
