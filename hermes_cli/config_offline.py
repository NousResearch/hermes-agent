"""``agent.offline``: no network request Hermes starts on its own."""

from hermes_cli.config import cfg_get, load_config_readonly
from hermes_cli.config_backend import ConfigBackendUnavailable
from utils import is_truthy_value


def offline_mode_enabled(config: dict | None = None) -> bool:
    """Whether ``agent.offline`` is on in ``config`` (default: the active config.yaml, read live and
    mtime-cached, so a running gateway picks up an edit without a restart)."""
    try:
        cfg = load_config_readonly() if config is None else config
    except ConfigBackendUnavailable:  # a SystemExit on purpose; this optional read answers "off" instead
        return False
    return is_truthy_value(cfg_get(cfg, "agent", "offline", default=False))
