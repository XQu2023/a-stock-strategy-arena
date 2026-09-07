"""Serialize → temp → flush → fsync → rename → fsync parent dir."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


class SimulatedCrash(RuntimeError):
    """Test-only crash injection. Never a committed write."""


def atomic_write_bytes(
    dest: Path,
    data: bytes,
    *,
    overwrite: bool = False,
    crash_before_rename: bool = False,
) -> bool:
    """Write bytes atomically. Returns False if dest already exists (no-op)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() == data:
            return False
        if not overwrite:
            raise FileExistsError(f"refusing to overwrite existing file: {dest}")
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp-",
        suffix=".partial",
        dir=str(dest.parent),
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if crash_before_rename:
            raise SimulatedCrash("crash before rename")
        os.replace(str(tmp), str(dest))
        tmp = Path()
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except SimulatedCrash:
        raise
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return True


def is_partial_name(name: str) -> bool:
    return name.startswith(".tmp-") or name.endswith(".partial")
