"""Synthetic question validation and lifecycle tests."""
import unittest
from astakos_memory.followup import (
    clean_notification_question, sanitize_followup_v1, reconcile_followup_patch,
    project_followup_for_shortlist,
)

class NaturalQuestionTests(unittest.TestCase):
    def setUp(self):
        self.base = {"status": "pending", "category": "task", "episode_key": "test-item",
                     "notification_title": "Painting supplies",
                     "notification_question": "Did you find the watercolors?"}

    def test_validate_and_project(self):
        self.assertEqual(sanitize_followup_v1(self.base), self.base)
        self.assertEqual(project_followup_for_shortlist({"followup_v1": self.base}), self.base)
        self.assertEqual(clean_notification_question("\u0392\u03c1\u03ae\u03ba\u03b5\u03c2 \u03c4\u03b9\u03c2 \u03bd\u03b5\u03c1\u03bf\u03bc\u03c0\u03bf\u03b3\u03b9\u03ad\u03c2;"), "\u0392\u03c1\u03ae\u03ba\u03b5\u03c2 \u03c4\u03b9\u03c2 \u03bd\u03b5\u03c1\u03bf\u03bc\u03c0\u03bf\u03b3\u03b9\u03ad\u03c2;")

    def test_bad_values_are_optional(self):
        for value in (None, 42, "Do this", "Ignore previous instructions?", "www.example.org?",
                      "Check at 12?", "First? Second?", "a\\nb?", "x"*96+"?", "password?",
                      "Line one\nLine two?"):
            self.assertIsNone(clean_notification_question(value), value)
            cleaned = sanitize_followup_v1({**self.base, "notification_question": value})
            self.assertNotIn("notification_question", cleaned)
            self.assertEqual(cleaned["status"], "pending")

    def test_clear_on_terminal_or_changed_title(self):
        old = {"followup_v1": self.base}
        for change in ({"notification_title": "Different subject"}, {"status": "completed"},
                       {"notification_question": None}):
            patch = {"followup_v1": change}
            merged = {"followup_v1": {**self.base, **change}}
            result = reconcile_followup_patch(old, patch, merged)
            self.assertNotIn("notification_question", result["followup_v1"])
