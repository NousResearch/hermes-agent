"""Rules for one fallback-chain entry.

- ``endpoint``: whether an entry's ``base_url`` belongs to another provider, and the entry a switch then uses.

A new package, not names in ``fallback_config``: a process that outlives ``hermes update`` holds the old
``fallback_config`` while its first fallback imports the modules that need these names.
"""
from hermes_cli.fallback.endpoint import (
    describe_other_provider_endpoints,
    own_endpoint_chain,
    own_endpoint_entry,
)

__all__ = ["describe_other_provider_endpoints", "own_endpoint_chain", "own_endpoint_entry"]
