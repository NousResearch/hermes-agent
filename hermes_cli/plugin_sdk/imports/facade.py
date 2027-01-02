"""The plugin's side: typed handles over one callback that carries plain values."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hermes_cli.plugin_host_wire import PluginHostError
from hermes_sdk.imports import ImportOutcome, InstalledSkill, MemoryImport

if TYPE_CHECKING:
    from hermes_sdk.services import CuratedMemory

_Call = Callable[..., Any]


class Target:
    def __init__(self, call: _Call, facts: Mapping[str, Any]) -> None:
        self._call = call
        self._id: int = facts["id"]
        self.name: str = facts["name"]
        self.display_home: str = facts["display_home"]
        self.exists: bool = facts["exists"]
        self.data_dir = Path(facts["data_dir"])

    def working_folder(self) -> str:
        return self._call("working_folder", self._id)

    def add_memories(self, store: "CuratedMemory", entries: Sequence[str]) -> MemoryImport:
        if isinstance(entries, str):
            raise TypeError("Pass entries as a sequence, not one string")
        answer = self._call("add_memories", self._id, store, list(entries))
        return MemoryImport(
            tuple(ImportOutcome(**item) for item in answer["outcomes"]),
            answer["existing"], answer["limit"], answer["used"], answer["backup"])

    def set_persona(self, text: str, *, overwrite: bool = False, same_if_contains: str = "") -> ImportOutcome:
        return ImportOutcome(**self._call("set_persona", self._id, text, overwrite, same_if_contains))

    def skills(self) -> tuple[InstalledSkill, ...]:
        return tuple(InstalledSkill(**row) for row in self._call("skills", self._id))

    def install_skill(
        self, category: str, folder: str, staged: str, *, replace: bool = False, category_note: str = "",
    ) -> ImportOutcome:
        return ImportOutcome(**self._call(
            "install_skill", self._id, category, folder, str(staged), replace, category_note))


class Imports:
    def __init__(self, call: _Call) -> None:
        self._call = call

    def target(self, name: str | None = None, *, planned: bool = False, dry_run: bool = False) -> Target:
        return Target(self._call, self._call("target", name, planned, dry_run))

    def create(self, name: str) -> Target:
        try:
            return Target(self._call, self._call("create", name))
        except PluginHostError as error:  # the plugin host's wire keeps only this type's name
            if error.type_name != FileExistsError.__name__:
                raise
            raise FileExistsError(error.remote_message) from None
