"""The one folder a plugin shares across every profile of an install."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from hermes_constants import SHARED_PLUGIN_DATA_DIR

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

# Catalog entry -> the folder under the install root that already holds its shared files, for a plugin renamed
# since it first wrote them. Keyed by the installer's record, so a plugin cannot claim a folder by its name.
_KEPT_FOLDERS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "hermes-mobile-app-connector": ("plugin-data", "hermes-mobile-push"),
})


def shared_data_dir(manifest: "PluginManifest", namespace: str) -> Path:
    """*manifest*'s install-wide folder, not created. Call with the owning profile's home bound.

    *namespace* is the plugin's folder name under a profile's ``plugin-data``: one safe path part, whatever
    the plugin is called. Profiles share a folder when their plugins have the same *namespace*. Native and
    portable packages with the same ID can have different ones, and a renamed catalog plugin may keep an older folder.
    """
    from hermes_cli.plugins_cmd_catalog import installed_catalog_name
    from hermes_constants import get_default_hermes_root, get_hermes_home

    entry = installed_catalog_name(Path(manifest.path)) if manifest.source == "user" and manifest.path else None
    folder = _KEPT_FOLDERS.get(entry or "", (SHARED_PLUGIN_DATA_DIR, namespace))
    return get_default_hermes_root(home=get_hermes_home()).joinpath(*folder)
