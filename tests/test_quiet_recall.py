"""Recall notifications are presentation only, opt-in and strictly boolean."""
from pathlib import Path
import json
import tempfile
import unittest

from astakos_memory import AstakosMemoryProvider
from astakos_memory.embedder import HashEmbedder


class QuietRecallTests(unittest.TestCase):
    def test_quiet_default_and_explicit_boolean_override(self):
        for config, override, visible in [
            ({}, {}, False),
            ({"show_recall_notification": True}, {}, True),
            ({"show_recall_notification": "true"}, {}, False),
            ({"show_recall_notification": True}, {"show_recall_notification": False}, False),
            ({}, {"show_recall_notification": True}, True),
        ]:
            with self.subTest(config=config, override=override), tempfile.TemporaryDirectory() as d:
                home = Path(d)
                folder = home / "astakos_memory"
                folder.mkdir()
                (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
                pv = AstakosMemoryProvider()
                try:
                    pv.initialize("quiet-test", hermes_home=str(home), embedder=HashEmbedder(), **override)
                    ctx = pv._turn_ctx()
                    fact = pv._store.add_fact("The fictional Kestrel backup runs daily at 03:00.", ctx=ctx,
                                              entity="Kestrel", attribute="backup")
                    with self.assertLogs("astakos_memory", level="INFO") as logs:
                        recalled = pv.prefetch("When does the Kestrel backup run?")
                    self.assertIn("03:00", recalled)
                    self.assertTrue(any("recalled 1 memories" in row for row in logs.output))
                    self.assertEqual(pv._store._active_fact_by_id(fact["id"], ctx)["recall_count"], 1)
                    self.assertEqual(pv.recall_status() is not None, visible)
                finally:
                    pv.shutdown()
