"""
Persistent patient profile.

Single-user, JSON-file-backed store for facts the agent should remember across
turns and sessions (age, sex, allergies, meds, conditions, body metrics, etc.).
Lives at PROFILE_PATH (env) or <project>/data/profile.json by default.

This is hackathon-grade storage — plaintext JSON, no encryption, no auth.
For a real product you'd want consent flows, encryption at rest, and per-user
isolation.
"""

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

logger = logging.getLogger(__name__)


_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_list_item(value: str) -> str:
    """
    Canonicalize a free-text list item (allergy, medication, condition) so
    duplicates with different capitalization or whitespace collapse.
    'Penicillin', 'penicillin ', and 'PENICILLIN' all normalize to 'penicillin'.
    """
    if not isinstance(value, str):
        return value
    return _WHITESPACE_RE.sub(" ", value).strip().lower()

# Default storage location. Override with PROFILE_PATH env var if needed.
_DEFAULT_PATH = Path(
    os.environ.get(
        "PROFILE_PATH",
        Path(__file__).resolve().parent.parent.parent / "data" / "profile.json",
    )
)


@dataclass
class PatientProfile:
    """Facts the agent should remember across turns and sessions."""
    # Demographics
    age: int | None = None
    sex: str | None = None          # 'male' | 'female'
    country: str | None = None      # 'US' | 'UK' | 'EU' | etc. (for emergency #s)

    # Body metrics
    height_cm: float | None = None
    weight_kg: float | None = None

    # Medical history (lists are accumulated, deduplicated)
    allergies: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)

    # Lifestyle / state flags
    is_pregnant: bool | None = None
    is_smoker: bool | None = None

    # Longitudinal vitals. Each entry is a dict:
    #   {"kind": "blood_pressure", "value": "146/92", "unit": "mmHg",
    #    "timestamp": "2026-05-21T13:42:00"}
    # We store as a list (newest appended last) so the UI can show the most
    # recent reading or a simple trend without a separate table.
    vitals: list[dict] = field(default_factory=list)

    def is_empty(self) -> bool:
        for v in asdict(self).values():
            if v is None:
                continue
            if isinstance(v, list) and not v:
                continue
            return False
        return True

    def summary(self) -> str:
        """Compact human-readable summary suitable for injection into prompts."""
        if self.is_empty():
            return "(no profile information stored yet)"
        parts: list[str] = []
        if self.age is not None:
            parts.append(f"age {self.age}")
        if self.sex:
            parts.append(self.sex)
        if self.height_cm:
            parts.append(f"{self.height_cm:.0f}cm")
        if self.weight_kg:
            parts.append(f"{self.weight_kg:.0f}kg")
        if self.country:
            parts.append(f"country={self.country}")
        if self.is_pregnant:
            parts.append("pregnant")
        if self.is_smoker:
            parts.append("smoker")
        if self.allergies:
            parts.append(f"allergies: {', '.join(self.allergies)}")
        if self.medications:
            parts.append(f"meds: {', '.join(self.medications)}")
        if self.conditions:
            parts.append(f"conditions: {', '.join(self.conditions)}")
        if self.vitals:
            # Show only the most recent reading per kind so the prompt stays
            # compact. Vitals are appended in order, so we walk in reverse.
            latest: dict[str, dict] = {}
            for v in reversed(self.vitals):
                kind = v.get("kind")
                if kind and kind not in latest:
                    latest[kind] = v
            for kind, v in latest.items():
                val = v.get("value")
                unit = v.get("unit") or ""
                parts.append(f"latest {kind}: {val} {unit}".rstrip())
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def load_profile(path: Path | None = None) -> PatientProfile:
    """Load profile from disk. Returns an empty profile if missing or corrupt."""
    p = path or _DEFAULT_PATH
    if not p.exists():
        return PatientProfile()
    try:
        data = json.loads(p.read_text())
        valid = {f.name for f in fields(PatientProfile)}
        return PatientProfile(**{k: v for k, v in data.items() if k in valid})
    except Exception as e:
        logger.warning(f"[PROFILE] failed to load {p}: {e}")
        return PatientProfile()


def save_profile(profile: PatientProfile, path: Path | None = None) -> None:
    """Persist profile to disk (creates parent dirs)."""
    p = path or _DEFAULT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile.to_dict(), indent=2))


def clear_profile(path: Path | None = None) -> None:
    """Delete the profile file (used for demo resets)."""
    p = path or _DEFAULT_PATH
    if p.exists():
        p.unlink()


def apply_updates(profile: PatientProfile, **updates) -> PatientProfile:
    """
    Apply field updates in place. List fields get merged (deduplicated by a
    normalized key — case- and whitespace-insensitive — so 'Penicillin',
    'penicillin', and 'PENICILLIN ' don't all land as separate entries).
    None values are ignored so callers can pass sparse updates.
    """
    for k, v in updates.items():
        if not hasattr(profile, k) or v is None:
            continue
        cur = getattr(profile, k)
        if k == "vitals" and isinstance(cur, list) and isinstance(v, list):
            # Vitals are dicts, not strings — don't string-normalize them.
            # We append in order; no dedup, since two readings of the same
            # kind at different times are legitimate data points.
            for item in v:
                if isinstance(item, dict):
                    cur.append(item)
        elif isinstance(cur, list) and isinstance(v, list):
            seen_keys = {_normalize_list_item(x) for x in cur}
            for item in v:
                key = _normalize_list_item(item)
                if not key or key in seen_keys:
                    continue
                # Store the normalized form so the profile is consistent
                # across turns regardless of how the user typed it.
                cur.append(key)
                seen_keys.add(key)
        else:
            setattr(profile, k, v)
    return profile
