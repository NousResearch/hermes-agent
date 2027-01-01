"""The model picker resolves a provider's config once, however many models the provider lists."""
from collections import Counter

import hermes_cli.inventory as inv
from hermes_cli import config_providers


def _provider_work(monkeypatch, size: int) -> tuple[Counter, dict]:
    """Provider-level calls made to describe three providers with *size* models each, and the rows' answers."""
    import providers
    models = {name: [f"{name}-m{i}" for i in range(size)] for name in ("one", "two", "three")}
    config = {"providers": {
        name: {"base_url": f"http://127.0.0.1:9/{name}", "models": {m: {} for m in ids}}
        for name, ids in models.items()}}
    config["providers"]["two"]["models"]["two-m1"] = {"reasoning_efforts": ["low", "high"]}
    rows = [{"slug": name, "models": ids, "api_url": config["providers"][name]["base_url"]}
            for name, ids in models.items()]
    calls: Counter = Counter()

    def counted(module, name):
        real = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)
        monkeypatch.setattr(module, name, wrapper)

    with monkeypatch.context() as patch:
        monkeypatch = patch
        counted(config_providers, "_normalize_custom_provider_entry")
        counted(providers, "list_providers")
        counted(providers, "get_provider_profile")
        inv._apply_capabilities(rows, metadata_config=config)
    return calls, {m: caps for row in rows for m, caps in row["capabilities"].items()}


def test_provider_config_work_does_not_grow_with_the_catalog(monkeypatch):
    _provider_work(monkeypatch, 2)  # first-use registry discovery is not part of either count
    small, _ = _provider_work(monkeypatch, 2)
    large, caps = _provider_work(monkeypatch, 60)

    assert large == small
    # The one model that declares its levels still carries them, and no other model does.
    assert {m: c["reasoning_efforts"] for m, c in caps.items() if "reasoning_efforts" in c} \
        == {"two-m1": ["none", "low", "high"]}
