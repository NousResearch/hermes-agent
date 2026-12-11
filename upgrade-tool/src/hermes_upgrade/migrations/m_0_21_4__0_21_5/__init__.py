from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.4', '0.21.5', steps=steps('0.21.5'), markers=(), notices=())
