import unittest
from datetime import datetime, timedelta, timezone

from scripts.check_refresh_freshness import needs_refresh


class RefreshFreshnessTests(unittest.TestCase):
    def test_recent_cache_does_not_trigger_recovery(self):
        now = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)
        updated = now - timedelta(hours=8)
        self.assertFalse(needs_refresh({"updated_at_utc": updated.isoformat()}, now))

    def test_delayed_cache_triggers_recovery(self):
        now = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)
        updated = now - timedelta(hours=10)
        self.assertTrue(needs_refresh({"updated_at_utc": updated.isoformat()}, now))

    def test_missing_or_invalid_timestamp_triggers_recovery(self):
        now = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)
        for metadata in ({}, {"updated_at_utc": "invalid"}, {"updated_at_utc": "2026-12-02"}):
            with self.subTest(metadata=metadata):
                self.assertTrue(needs_refresh(metadata, now))


if __name__ == "__main__":
    unittest.main()
