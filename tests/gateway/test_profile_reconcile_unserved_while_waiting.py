"""Regression tests for #174457: named-profile reconcile racing with unserve/rename."""

import asyncio
from pathlib import Path

from gateway.run_profile_reconcile import GatewayProfileReconcileMixin


class _Runner(GatewayProfileReconcileMixin):
    def __init__(self, served_homes: dict[str, Path]) -> None:
        self._running = True
        self._primary_profile_name = "default"
        self._profile_reconcile_lock = None
        self._platform_change_ledger = None
        self._served_profile_signatures = {}
        self._served_profile_homes = served_homes
        self._profile_adapters = {}
        self.reconciled: list[str] = []

    def _primary_resource_claims(self, active):
        return {}

    async def _start_one_profile_adapters(self, name, home, claimed):
        return 0

    async def _reconcile_secondary_locked(self, profile_name: str, reason: str) -> dict:
        self.reconciled.append(profile_name)
        return await super()._reconcile_secondary_locked(profile_name, reason)


def test_reconcile_returns_not_served_if_profile_unserved_while_waiting():
    async def run():
        runner = _Runner({"default": Path("/opt/data"), "old": Path("/opt/data/profiles/old")})
        async with runner._reconcile_lock():
            task = asyncio.ensure_future(runner.reconcile_profile_platforms("old", reason="plugin-loaded"))
            await asyncio.sleep(0)
            runner._served_profile_homes = {"default": Path("/opt/data")}
        result = await task
        assert result == {"applied": False, "error": "profile 'old' is not served by this gateway"}
        assert runner.reconciled == []

    asyncio.run(run())


def test_reconcile_proceeds_if_profile_still_served_after_lock(tmp_path):
    class _StubbedRunner(_Runner):
        async def _reconcile_secondary_locked(self, profile_name: str, reason: str) -> dict:
            self.reconciled.append(profile_name)
            return {"applied": True, "profile": profile_name, "reason": reason}

    async def run():
        runner = _StubbedRunner({"default": tmp_path / "default", "named": tmp_path / "named"})
        async with runner._reconcile_lock():
            task = asyncio.ensure_future(runner.reconcile_profile_platforms("named", reason="plugin-loaded"))
            await asyncio.sleep(0)
        result = await task
        assert runner.reconciled == ["named"]
        assert result == {"applied": True, "profile": "named", "reason": "plugin-loaded"}

    asyncio.run(run())
