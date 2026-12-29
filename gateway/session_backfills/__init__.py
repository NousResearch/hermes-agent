"""Boot-time repairs of legacy session rows, run once the authority owns its profile.

legacy_rows stamps pre-ownership owners and compressed chains' created_source; both are idempotent.
"""
