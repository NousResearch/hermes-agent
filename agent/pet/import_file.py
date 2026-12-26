"""Import user-selected pet files into the current profile's pet store."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

from agent.pet import store

MAX_PET_FILE_BYTES = 100 * 1024 * 1024


def _validate_vrm(data: bytes) -> None:
	if len(data) < 20:
		raise store.PetStoreError("Invalid VRM file: missing GLB header")
	magic, version, length, json_length, chunk_type = struct.unpack_from("<4sIIII", data)
	if magic != b"glTF" or version != 2 or length != len(data) or chunk_type != 0x4E4F534A or json_length > len(data) - 20:
		raise store.PetStoreError("Invalid VRM file: malformed GLB")
	try:
		document = json.loads(data[20:20 + json_length])
	except (ValueError, UnicodeDecodeError) as exc:
		raise store.PetStoreError("Invalid VRM file: malformed glTF metadata") from exc
	extensions = document.get("extensions", {}) if isinstance(document, dict) else {}
	if not isinstance(extensions, dict) or not ({"VRM", "VRMC_vrm"} & extensions.keys()):
		raise store.PetStoreError("Invalid VRM file: no VRM extension")


def _validate_sprite(data: bytes) -> None:
	from PIL import Image, UnidentifiedImageError

	try:
		with Image.open(io.BytesIO(data)) as image:
			if image.format != "WEBP" or image.size not in {(1536, 1872), (1728, 1664)}:
				raise store.PetStoreError("WebP must be a petdex spritesheet (1536x1872 or 1728x1664)")
			image.verify()
	except (UnidentifiedImageError, OSError, ValueError) as exc:
		raise store.PetStoreError("Invalid WebP spritesheet") from exc


def import_pet_file(filename: str, data: bytes) -> store.InstalledPet:
	"""Validate and copy a VRM or WebP to a new, non-overwriting pet directory."""
	name = Path(filename.replace("\\", "/")).name
	suffix = Path(name).suffix.lower()
	if not data or len(data) > MAX_PET_FILE_BYTES:
		raise store.PetStoreError("Pet file must be between 1 byte and 100 MiB")
	if suffix == ".vrm":
		_validate_vrm(data)
		asset_name = "model.vrm"
	elif suffix == ".webp":
		_validate_sprite(data)
		asset_name = "spritesheet.webp"
	else:
		raise store.PetStoreError("Choose a .vrm or .webp file")

	display_name = Path(name).stem.strip() or "Pet"
	while True:
		slug = store.unique_slug(display_name)
		directory = store.pets_dir() / slug
		try:
			directory.mkdir()
			break
		except FileExistsError:
			continue
	try:
		(directory / asset_name).write_bytes(data)
		meta = {"id": slug, "displayName": display_name, "description": "", "createdBy": "import"}
		if suffix == ".vrm":
			meta.update({"renderer": "vrm", "modelPath": asset_name})
		else:
			meta["spritesheetPath"] = asset_name
		store._write_pet_json(directory, meta)
		pet = store.load_pet(slug)
		if pet is None or not pet.exists:
			raise store.PetStoreError("Could not load imported pet")
		return pet
	except (OSError, store.PetStoreError):
		import shutil
		shutil.rmtree(directory)
		raise
