from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.20.5', '0.20.6', steps=steps('0.20.6'), markers=(), notices=())
