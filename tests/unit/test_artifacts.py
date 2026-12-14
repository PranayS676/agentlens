from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import BaseModel

from agentlens.artifacts import (
    ArtifactCollisionError,
    ArtifactStore,
    canonical_json,
    content_digest,
)


class Example(BaseModel):
    b: int
    a: str


def test_json_is_canonical_and_round_trips(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    record = Example(b=2, a="café")
    raw = canonical_json(record)
    assert raw == '{"a":"café","b":2}'.encode()
    assert store.write_json("run/record.json", record) == content_digest({"b": 2, "a": "café"})
    assert (tmp_path / "run" / "record.json").read_bytes() == raw
    assert store.read_bytes("run/record.json") == raw
    assert Example.model_validate(store.read_json("run/record.json")) == record
    with pytest.raises(ValueError):
        store.write_json("run/invalid.json", {"value": float("nan")})
    assert not (tmp_path / "run" / "invalid.json").exists()


def test_append_only_idempotence_and_collision(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    ref = "report.md"
    digest = store.write_text(ref, "original\n")
    metadata = (tmp_path / ref).stat()
    assert store.write_text(ref, "original\n") == digest
    with pytest.raises(ArtifactCollisionError, match="already exists"):
        store.write_text(ref, "replacement\n")
    assert (tmp_path / ref).read_bytes() == b"original\n"
    assert (tmp_path / ref).stat().st_mtime_ns == metadata.st_mtime_ns
    assert list(tmp_path.iterdir()) == [tmp_path / ref]


@pytest.mark.parametrize(
    "ref",
    [
        "../escape.json",
        "run/../escape.json",
        "/absolute",
        "C:/path",
        "run\\file",
        "run//file",
        "./report.json",
        "report.json:payload",
        "COM1.txt",
        "file.",
        "file ",
        "x" * 256,
        "",
    ],
)
def test_rejects_nonportable_and_escaping_references(tmp_path: Path, ref: str) -> None:
    store = ArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="Invalid artifact reference"):
        store.write_json(ref, {})
    with pytest.raises(ValueError, match="Invalid artifact reference"):
        store.read_json(ref)
    with pytest.raises(ValueError, match="Invalid artifact reference"):
        store.read_bytes(ref)
    assert list(tmp_path.iterdir()) == []


def test_rejects_symlinks_on_read_and_write(tmp_path: Path) -> None:
    target = tmp_path / "outside"
    target.mkdir()
    (target / "data.json").write_text("{}", encoding="utf-8")
    store = ArtifactStore(tmp_path / "artifacts")
    try:
        (store.root / "alias").symlink_to(target, target_is_directory=True)
        (store.root / "file.json").symlink_to(target / "data.json")
    except (NotImplementedError, OSError):
        pytest.skip("This environment cannot create symbolic links")

    for ref in ("alias/data.json", "file.json"):
        with pytest.raises(ValueError, match="symbolic link"):
            store.write_json(ref, {})
        with pytest.raises(ValueError, match="symbolic link"):
            store.read_json(ref)


def test_concurrent_writers_do_not_replace_or_publish_partial_json(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    barrier = Barrier(2)

    def write(value: dict[str, str]) -> bool:
        barrier.wait(timeout=5)
        try:
            store.write_json("contended.json", value)
        except ArtifactCollisionError:
            return False
        return True

    values = [{"data": "a" * 50_000}, {"data": "b" * 50_000}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        won = list(pool.map(write, values))
    assert sum(won) == 1
    assert store.read_json("contended.json") == values[won.index(True)]
    assert list(tmp_path.iterdir()) == [tmp_path / "contended.json"]


def test_writes_deep_paths(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    ref = "/".join(["x" * 50] * 5 + ["raw.json"])
    store.write_json(ref, {"deep": True})
    assert store.read_json(ref) == {"deep": True}
