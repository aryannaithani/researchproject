"""NPZ-backed cache for expensive intermediate Pass-1 inference results ("stubs")."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional

import numpy as np

Stub = Dict[str, np.ndarray]


class StubCache:
    """Save, load, and auto-build stub dictionaries."""

    def __init__(self, stubs_dir: Path | str, enabled: bool = True) -> None:
        self.stubs_dir = Path(stubs_dir)
        self.enabled = enabled
        self.stubs_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, key: Optional[str] = None) -> Path:
        if key:
            digest = hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:8]
            return self.stubs_dir / f"{name}__{digest}.npz"
        return self.stubs_dir / f"{name}.npz"

    def exists(self, name: str, key: Optional[str] = None) -> bool:
        return self.enabled and self._path(name, key).exists()

    def save(self, name: str, data: Mapping[str, np.ndarray], key: Optional[str] = None) -> Path:
        path = self._path(name, key)
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in data.items()})
        return path

    def load(self, name: str, key: Optional[str] = None) -> Stub:
        path = self._path(name, key)
        with np.load(path, allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}

    def get_or_build(
        self,
        name: str,
        build_fn: Callable[[], Mapping[str, np.ndarray]],
        key: Optional[str] = None,
        force: bool = False,
    ) -> Stub:
        """Return the cached stub, building and saving it when missing."""
        if self.enabled and not force and self.exists(name, key):
            print(f"[cache] loading stub '{name}'")
            return self.load(name, key)

        print(f"[cache] building stub '{name}' ...")
        data = build_fn()
        if self.enabled:
            path = self.save(name, data, key)
            print(f"[cache] saved stub '{name}' -> {path.name}")
        return dict(data)

    def invalidate(self, name: str, key: Optional[str] = None) -> None:
        path = self._path(name, key)
        if path.exists():
            path.unlink()
