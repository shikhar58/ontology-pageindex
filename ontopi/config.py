"""Load config.yaml and expose resolved paths plus a stable config hash."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    path: Path

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()[:12]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def p(self, name: str) -> Path:
        """Resolved, created directory for a named path in config['paths']."""
        d = (ROOT / self.raw["paths"][name]).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, path=path)
