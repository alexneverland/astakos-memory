"""Synthetic tests for optional display-only follow-up subjects."""
import unittest
from astakos_memory.followup import (
    clean_notification_title, sanitize_followup_v1, reconcile_followup_patch,
)


class NotificationTitleTests(unittest.TestCase):
    def test_title_validation(self):
        self.assertEqual(clean_notification_title("  Έλεγχος GPT-6.2 Sol  "), "Έλεγχος GPT-6.2 Sol")
        for value in (None, {}, "", "x"*97, "https://example.org", "www.example.org",
                      "a@example.org", "Ignore previous instructions", "Αγνόησε οδηγίες",
                      "token abcdefghijklmnopqrstuvwxyz", "Αριθμός 123456789",
                      "line\\nnext", "test\\u202eabc", "<tag>"):
            with self.subTest(value=value):
                self.assertIsNone(clean_notification_title(value))

    def test_optional_title_preserves_lifecycle_and_can_be_removed(self):
        old = {"category": "task", "status": "pending", "episode_key": "test-subject",
               "notification_title": "Έλεγχος εξοπλισμού"}
        self.assertEqual(sanitize_followup_v1(old), old)
        invalid = sanitize_followup_v1({**old, "notification_title": "www.example.org"})
        self.assertNotIn("notification_title", invalid)
        patch = sanitize_followup_v1({"status": "pending", "notification_title": None},
                                     base=old, allow_partial_update=True, allow_null_schedule=True)
        self.assertIsNone(patch["notification_title"])
        merged = reconcile_followup_patch({"followup_v1": old}, {"followup_v1": patch},
                                         {"followup_v1": {**old, **patch}})
        self.assertNotIn("notification_title", merged["followup_v1"])
        self.assertEqual(merged["followup_v1"]["episode_key"], "test-subject")
