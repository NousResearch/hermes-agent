from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.6', '0.21.7', steps=steps('0.21.7'), markers=(), notices=())
