"""Fail-closed startup checks for cron and delegated worker routing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping


class WorkerConfigDriftError(RuntimeError):
    """Raised when a worker would start with an unsafe or stale route."""


def _is_banned_model(model: Any) -> bool:
    normalized = str(model or "").strip().lower()
    return normalized == "gemma3:4b" or normalized.startswith("gpt-6")


def verify_and_log_worker_config(
    profile_name: str,
    config_path: str | Path,
    resolved_cfg: Mapping[str, Any],
    *,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Emit a redacted route attestation and refuse known drift before execution."""
    path_obj = Path(config_path).resolve()
    raw_bytes = path_obj.read_bytes()
    cfg_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return _emit_and_enforce_worker_config(
        profile_name,
        path_obj,
        cfg_hash,
        resolved_cfg,
        emit=emit,
    )


def verify_and_log_frozen_worker_config(
    profile_name: str,
    source: str | Path,
    resolved_cfg: Mapping[str, Any],
    *,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Attest a worker that intentionally uses its frozen policy instead of a file.

    Safe/bypass workers may have no profile ``config.yaml``.  They still get the
    same banned-route and verification gate, with a hash of the frozen, secret-free
    route snapshot instead of a missing-file exception.
    """
    path_obj = Path(source).resolve()
    raw_bytes = json.dumps(
        dict(resolved_cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    cfg_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return _emit_and_enforce_worker_config(
        profile_name,
        path_obj,
        cfg_hash,
        resolved_cfg,
        emit=emit,
        config_source="frozen_policy",
    )


def _emit_and_enforce_worker_config(
    profile_name: str,
    path_obj: Path,
    cfg_hash: str,
    resolved_cfg: Mapping[str, Any],
    *,
    emit: Callable[[str], None],
    config_source: str | None = None,
) -> dict[str, Any]:
    """Emit one redacted attestation and enforce the shared startup gate."""

    provider = resolved_cfg.get("provider")
    main_model = resolved_cfg.get("model") or resolved_cfg.get("main_model")
    compression_model = resolved_cfg.get("compression_model")
    verify_on_stop = resolved_cfg.get("verify_on_stop") is True
    attestation = {
        "event": "worker_config_attestation",
        "profile": profile_name,
        "config_path": str(path_obj),
        "config_sha256_12": cfg_hash,
        "provider": provider,
        "main_model": main_model,
        "compression_model": compression_model,
        "verify_on_stop": verify_on_stop,
    }
    if config_source is not None:
        attestation["config_source"] = config_source
    emit(json.dumps(attestation, sort_keys=True))

    if _is_banned_model(main_model) or _is_banned_model(compression_model):
        raise WorkerConfigDriftError(
            f"STOP-SHIP: worker '{profile_name}' resolved a banned model "
            f"(main={main_model}, compression={compression_model}) from "
            f"{path_obj} [{cfg_hash}]"
        )
    if not verify_on_stop:
        raise WorkerConfigDriftError(
            f"STOP-SHIP: worker '{profile_name}' has verify_on_stop=False in "
            f"{path_obj} [{cfg_hash}]"
        )
    return attestation


def worker_config_route(
    config: Mapping[str, Any],
    *,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Build the small, secret-free route snapshot used by the startup gate."""
    auxiliary = config.get("auxiliary") if isinstance(config, Mapping) else {}
    auxiliary = auxiliary if isinstance(auxiliary, Mapping) else {}
    compression = auxiliary.get("compression")
    if not isinstance(compression, Mapping):
        compression = config.get("compression") if isinstance(config, Mapping) else {}
    compression = compression if isinstance(compression, Mapping) else {}
    agent_cfg = config.get("agent") if isinstance(config, Mapping) else {}
    agent_cfg = agent_cfg if isinstance(agent_cfg, Mapping) else {}
    return {
        "provider": provider,
        "model": model,
        "compression_model": compression.get("model") or "",
        "verify_on_stop": agent_cfg.get("verify_on_stop", False),
    }
