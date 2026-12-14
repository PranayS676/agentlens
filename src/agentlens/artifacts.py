"""Canonical serialization and append-only files for local experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel

_PORTABLE_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_DEVICE_NAME = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)


def validate_reference(ref: str) -> str:
    """Require a portable path relative to the artifact directory."""
    if any(
        len(part) > 255
        or not _PORTABLE_COMPONENT.fullmatch(part)
        or part.endswith(".")
        or _DEVICE_NAME.fullmatch(part.split(".", 1)[0])
        for part in ref.split("/")
    ):
        raise ValueError(
            f"Invalid artifact reference {ref!r}: expected a portable relative POSIX path"
        )
    return ref


def canonical_json(value: object) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", warnings="error")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def content_digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _filesystem_path(path: Path) -> Path:
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    # The extended path syntax avoids MAX_PATH for nested experiment records.
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


class ArtifactCollisionError(FileExistsError):
    """A different artifact already occupies this reference."""


class ArtifactStore:
    """Publish complete artifacts without replacing prior bytes."""

    def __init__(self, root: Path) -> None:
        self._reject_link(root)
        filesystem_root = _filesystem_path(root)
        filesystem_root.mkdir(parents=True, exist_ok=True)
        self.root = filesystem_root.resolve(strict=True)

    def write_json(self, ref: str, value: object) -> str:
        return self._write(ref, canonical_json(value))

    def write_text(self, ref: str, text: str) -> str:
        return self._write(ref, text.encode("utf-8"))

    def write_bytes(self, ref: str, data: bytes) -> str:
        return self._write(ref, data)

    def read_json(self, ref: str) -> object:
        return json.loads(self.read_bytes(ref))

    def read_bytes(self, ref: str) -> bytes:
        return self._path(ref).read_bytes()

    @staticmethod
    def _reject_link(path: Path) -> None:
        path = _filesystem_path(path)
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Artifact path uses a symbolic link or junction: {path}")

    def _path(self, ref: str) -> Path:
        parts = validate_reference(ref).split("/")
        path = self.root
        self._reject_link(path)
        for part in parts:
            path /= part
            self._reject_link(path)
        return _filesystem_path(path)

    def _write(self, ref: str, data: bytes) -> str:
        destination = self._path(ref)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            # Windows rename refuses existing files. POSIX rename would replace them.
            try:
                if os.name == "nt":
                    temporary.rename(destination)
                else:
                    destination.hardlink_to(temporary)
            except FileExistsError:
                existing = self._path(ref)
                if not existing.is_file() or existing.read_bytes() != data:
                    raise ArtifactCollisionError(
                        f"Artifact already exists with different content: {ref}"
                    ) from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return hashlib.sha256(data).hexdigest()
