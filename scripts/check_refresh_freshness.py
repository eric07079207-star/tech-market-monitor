from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_AGE_HOURS = 9
sys.path.insert(0, str(ROOT))


def needs_refresh(metadata: dict, now: datetime | None = None) -> bool:
    timestamp = metadata.get("updated_at_utc")
    if not timestamp:
        return True
    try:
        updated = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    except ValueError:
        return True
    if updated.tzinfo is None:
        return True
    current = now or datetime.now(timezone.utc)
    if (current - updated).total_seconds() > MAX_AGE_HOURS * 3600:
        return True
    quality = metadata.get("price_quality")
    if quality is not None:
        from src.price_quality import expected_session, QUALITY_VERSION
        try:
            return (quality.get("quality_version") != QUALITY_VERSION or not quality.get("continuity_checked")
                    or not quality.get("ready") or quality.get("expected_session") != expected_session(current))
        except Exception:
            return True
    return False


def main() -> None:
    path = ROOT / "data/cache/metadata.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = {}
    print(f"should_refresh={'true' if not metadata.get('price_quality') or needs_refresh(metadata) else 'false'}")
    print(f"last_updated_utc={metadata.get('updated_at_utc', 'unknown')}")


if __name__ == "__main__":
    main()
