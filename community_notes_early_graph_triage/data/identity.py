"""Content identities for local study inputs and their derived artifacts."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def identity(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@lru_cache(maxsize=256)
def _file_digest(path: Path, version: tuple[int, ...]) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_digest(path: Path) -> str:
    path = path.resolve(strict=True)
    stat = path.stat()
    version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _file_digest(path, version)


def read_record(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text())
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_record(path: Path, payload: dict) -> None:
    """Atomically publish a small JSON record next to the files it certifies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


CUTOFF_RECORD = "cutoff_inputs.json"
CUTOFF_FILES = ("hetero_graph.pt", "pool.parquet", "window_notes.parquet", "note_id_map.parquet", "rater_id_map.parquet")


def cutoff_files(directory: Path, *, require: bool = True) -> dict[str, str]:
    """Hash the graph, study rows and ID maps in their saved order."""
    return {
        name: file_digest(directory / name)
        for name in CUTOFF_FILES
        if require or (directory / name).is_file()
    }


def cutoff_source(directory: Path) -> dict:
    """Describe only the inputs with a receipt for this exact cutoff bundle."""
    record = read_record(directory / CUTOFF_RECORD)
    if record is None or record.get("files") != cutoff_files(directory, require=False):
        return {}
    inputs = record.get("inputs")
    if not isinstance(inputs, dict):
        return {}
    return {name: inputs[name] for name in ("status_sha256", "ratings_sha256") if name in inputs}


def verify_cutoff_sources(directory: Path, **sources: Path) -> None:
    """Prevent workflows that also read raw data from crossing release boundaries."""
    expected = cutoff_source(directory)
    for name, path in sources.items():
        if name in expected and file_digest(path) != expected[name]:
            raise RuntimeError(f"{path} changed since {directory} was built; rerun build_windows")
