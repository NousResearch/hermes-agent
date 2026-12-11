"""Entry factories for ``config_defaults.OPTIONAL_ENV_VARS``, platform plugin manifests' included (pure-data leaf, stdlib only)."""

import threading
from typing import Any

_FILL_LOCK = threading.Lock()  # held only to publish: the fill itself runs holding no lock
_FILLING = threading.local()   # .active: this thread is running the fill (it reads the table)


class OptionalEnvVars(dict):
    """``OPTIONAL_ENV_VARS``: a dict that runs one armed fill before it is first read.

    Some entries (provider profiles', platform plugin manifests') are only known after work that
    must not run at import, or that most processes never need (``hermes_cli.config_provider_env``). ``fill()`` returns the entries to add and may read
    config, so it runs holding no lock (concurrent first readers may each run it; the first to
    finish publishes, under a lock held only for that). Reads made by the fill itself see the
    table without them. A fill that raises publishes nothing and stays armed. Writes never fill."""

    _fill = None
    _published = None

    def arm(self, fill, published=None) -> None:
        """``fill() -> dict`` of entries; ``published(entries)`` runs once they are in the table."""
        self._fill, self._published = fill, published

    def _ready(self) -> None:
        fill = self._fill
        if fill is None or getattr(_FILLING, "active", False):
            return
        _FILLING.active = True
        try:
            entries = fill()
        finally:
            _FILLING.active = False
        with _FILL_LOCK:
            if self._fill is not fill:
                return  # another reader published first
            for key, value in entries.items():
                dict.__setitem__(self, key, value)
            self._fill = None
            if self._published is not None:
                self._published(entries)

    def __getitem__(self, key):
        self._ready()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        self._ready()
        return dict.get(self, key, default)

    def __contains__(self, key) -> bool:
        self._ready()
        return dict.__contains__(self, key)

    def __iter__(self):
        self._ready()
        return dict.__iter__(self)

    def __len__(self) -> int:
        self._ready()
        return dict.__len__(self)

    def keys(self):
        self._ready()
        return dict.keys(self)

    def items(self):
        self._ready()
        return dict.items(self)

    def values(self):
        self._ready()
        return dict.values(self)

    def copy(self) -> dict:
        self._ready()
        return dict(dict.items(self))


# Env-name suffixes that make a platform variable a secret unless its declaration says otherwise.
PLATFORM_SECRET_ENV_SUFFIXES = ("_TOKEN", "_SECRET", "_KEY", "_PASSWORD", "_JSON")


def _platform_manifest_env_entries(manifest: dict, *, optional: bool = True):
    """Yield ``(name, is_secret, meta)`` for a manifest's ``requires_env`` (and, unless
    ``optional=False``, ``optional_env``) entries (a bare name or a dict with ``name`` plus optional
    ``description``/``url``/``password``/``prompt``/``category``). A name ending in
    PLATFORM_SECRET_ENV_SUFFIXES is a password field unless the entry says ``password: false``."""
    for entry in [*(manifest.get("requires_env") or []), *((manifest.get("optional_env") or []) if optional else [])]:
        meta = {"name": entry} if isinstance(entry, str) else entry if isinstance(entry, dict) else {}
        name = meta.get("name")
        if not name or not isinstance(name, str):
            continue
        is_secret = bool(meta.get("password") or meta.get("secret"))
        if not is_secret and not meta.get("password") is False:
            is_secret = name.upper().endswith(PLATFORM_SECRET_ENV_SUFFIXES)
        yield name, is_secret, meta


def _manifest_env_info(manifests) -> dict[str, dict[str, Any]]:
    """``OPTIONAL_ENV_VARS``-shaped entries for the env vars *manifests* declare (first one wins)."""
    info: dict[str, dict[str, Any]] = {}
    for dir_name, manifest in manifests:
        label = manifest.get("label") or manifest.get("name") or dir_name
        for name, is_secret, meta in _platform_manifest_env_entries(manifest):
            info.setdefault(name, {"description": meta.get("description") or f"{label} configuration",
                                   "prompt": meta.get("prompt") or name, "url": meta.get("url") or None,
                                   "password": is_secret, "category": meta.get("category") or "messaging"})
    return info


def _env(description, prompt, **keys):
    """One OPTIONAL_ENV_VARS entry; keyword order is preserved as dict key order."""
    return {"description": description, "prompt": prompt, **keys}


_OMIT = object()


def _category(category, password, advanced):
    """Entry factory for one category with its usual password/advanced defaults.

    ``url``/``help``/``tools`` are only written when passed; ``password=None`` omits the key;
    ``advanced`` is only written when true. Key order matches the plain ``_env`` entries.
    """
    def make(description, prompt, url=_OMIT, *, help=_OMIT, tools=_OMIT, password=password,
             advanced=advanced):
        d = {"description": description, "prompt": prompt}
        d.update((k, v) for k, v in (("help", help), ("url", url), ("tools", tools)) if v is not _OMIT)
        if password is not None:
            d["password"] = password
        d["category"] = category
        if advanced:
            d["advanced"] = True
        return d
    return make


_prov = _category("provider", password=True, advanced=True)
_tool = _category("tool", password=True, advanced=False)
_msg = _category("messaging", password=False, advanced=False)
_skill = _category("skill", password=True, advanced=True)
_setting = _category("setting", password=False, advanced=False)


def _base_url(name, prompt_name=None):
    """Provider ``*_BASE_URL`` override entry (advanced, not a secret)."""
    prompt = f"{prompt_name or name} base URL (leave empty for default)"
    return _prov(f"{name} base URL override", prompt, None, password=False)
