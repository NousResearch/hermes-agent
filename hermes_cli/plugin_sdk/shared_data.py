"""The one folder a reviewed plugin shares across every profile of an install."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from hermes_constants import SHARED_PLUGIN_DATA_DIR

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

SHARED_DATA_RULE = ("a data folder shared by every profile is available only to plugins bundled with Hermes or "
                    "installed from the Hermes plugin catalog at tier verified or official")

# Catalog entry -> the folder under the install root that already holds its shared files, for a plugin renamed
# since it first wrote them. Keyed by the installer's record, so a plugin cannot claim a folder by its name.
_KEPT_FOLDERS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "hermes-mobile-app-connector": ("plugin-data", "hermes-mobile-push"),
})


def shared_data_dir(manifest: "PluginManifest", namespace: str) -> Path:
    """*manifest*'s install-wide folder, not created. Call with the owning profile's home bound.

    *namespace* is the plugin's folder name under a profile's ``plugin-data``. Raises `PermissionError`
    unless the plugin is bundled or a catalog install at a reviewed tier and pin.
    """
    from hermes_cli.plugins_cmd_catalog import installed_catalog_name, login_backend_provenance_error
    from hermes_constants import get_default_hermes_root, get_hermes_home

    refused = login_backend_provenance_error(manifest, rule=SHARED_DATA_RULE)
    if refused:
        raise PermissionError(refused)
    entry = installed_catalog_name(Path(manifest.path)) if manifest.source == "user" and manifest.path else None
    folder = _KEPT_FOLDERS.get(entry or "", (SHARED_PLUGIN_DATA_DIR, namespace))
    return get_default_hermes_root(home=get_hermes_home()).joinpath(*folder)
