"""Phase 2.2 Temporal Intelligence regression tests.

Covers relative Greek/English/Greeklish dates, European DD.MM.YYYY parsing,
recurring event retention, historical & past-date prefetch abstention,
as-of point-in-time history (including delayed replay observed_at and
Greeklish normalization), future-date ranking & temporal_match recall trace
signal, compact temporal tags in prefetch rendering, timezone midnight
boundaries, and preservation of recurring events, followups, and isolation.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from astakos_memory import AstakosMemoryProvider
from astakos_memory.authz import AccessContext
from astakos_memory.gates import (
    check_precision,
    select_bounded_anchors,
    select_bounded_facts,
    select_prefetch_facts,
)
from astakos_memory.recall_trace import RecallTraceCollector, set_recall_tracing_authorized
from astakos_memory.text_norm import (
    extract_all_dates,
    extract_query_temporal_intent,
    is_recurring_event_text,
    memory_validity,
    parse_as_of_instant,
)

ATHENS_TZ = ZoneInfo("Europe/Athens")


class _DeterministicEmbedder:
    model_name = "det-temporal-v1"
    dim = 32

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in (text or "").lower().split():
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]


class TestPhase2TemporalTextNorm(unittest.TestCase):
    def test_numeric_date_requires_a_clear_order(self) -> None:
        token = "03/04/2027"
        self.assertEqual(extract_all_dates(token), [])
        self.assertIsNone(parse_as_of_instant(token))
        self.assertEqual(parse_as_of_instant(token, date_order="dmy").date().isoformat(), "2027-04-03")
        self.assertEqual(parse_as_of_instant(token, date_order="mdy").date().isoformat(), "2027-03-04")
        self.assertEqual(parse_as_of_instant("04/13/2027").date().isoformat(), "2027-04-13")
        self.assertEqual(parse_as_of_instant("13/04/2027").date().isoformat(), "2027-04-13")
        self.assertEqual(parse_as_of_instant("03.04.2027").date().isoformat(), "2027-04-03")
        with self.assertRaisesRegex(ValueError, "Ambiguous calendar date"):
            memory_validity("I am out of office on " + token, "temporary_state", None)
        intent = extract_query_temporal_intent("Meeting on " + token, now=datetime(2027, 3, 5, tzinfo=timezone.utc))
        self.assertEqual(intent["target_dates"], [])

    def test_day_words_plus_minus_two(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        for txt, expected_day in (
            ("Είμαι εκτός γραφείου μεθαύριο.", "2026-12-18T00:00:00"),
            ("I am out of office the day after tomorrow.", "2026-12-18T00:00:00"),
            ("Eimai ektos grafeiou methaurio.", "2026-12-18T00:00:00"),
            ("Είμαι στο σπίτι προχτές.", "2026-12-14T00:00:00"),
            ("I was at home the day before yesterday.", "2026-12-14T00:00:00"),
            ("Eimai sto spiti proxtes.", "2026-12-14T00:00:00"),
        ):
            mtype, until = memory_validity(txt, "fact", None, now=now)
            self.assertEqual(mtype, "temporary_state", msg=txt)
            self.assertIsNotNone(until, msg=txt)
            local_until = datetime.fromisoformat(until).astimezone(ATHENS_TZ)
            self.assertEqual(local_until.strftime("%Y-%m-%dT%H:%M:%S"), expected_day, msg=txt)

    def test_european_dotted_date_parsing(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        mtype, until = memory_validity("Είμαι εκτός γραφείου στις 20.12.2026.", "fact", None, now=now)
        self.assertEqual(mtype, "temporary_state")
        local_until = datetime.fromisoformat(until).astimezone(ATHENS_TZ)
        self.assertEqual(local_until.strftime("%Y-%m-%dT%H:%M:%S"), "2026-12-21T00:00:00")
        # Software versions must NOT be misparsed as dates
        self.assertEqual(extract_all_dates("Release v1.2.2026 and 05.06.2026", now=now), [datetime(2026, 6, 5).date()])
        self.assertEqual(extract_all_dates("Version 12.10.20260", now=now), [])

    def test_recurring_event_does_not_auto_expire(self) -> None:
        now = datetime(2026, 12, 1, 9, 0, tzinfo=ATHENS_TZ)
        for text in (
            "Κάθε Τετάρτη στις 18:00 από 2026-12-02 προπόνηση μπάσκετ.",
            "Every Monday at 09:30 weekly sync starting 2026-12-07.",
            "Kathe Paraskevi stis 17:00 gia 2026-12-04 backup check.",
        ):
            self.assertTrue(is_recurring_event_text(text), msg=text)
            mtype, until = memory_validity(text, "event", None, now=now)
            self.assertEqual(mtype, "event", msg=text)
            self.assertIsNone(until, msg=text)

        # Explicit valid_until on recurring event is still honored.
        _, explicit_until = memory_validity(
            "Κάθε Τετάρτη στις 18:00 από 2026-12-02 προπόνηση.",
            "event",
            "2027-06-30T23:59:00+03:00",
            now=now,
        )
        self.assertIsNotNone(explicit_until)

    def test_parse_as_of_instant_formats(self) -> None:
        dt_iso = parse_as_of_instant("2026-06-15", tz=ATHENS_TZ)
        self.assertIsNotNone(dt_iso)
        # End-of-day UTC equivalent for date-only input
        self.assertEqual(dt_iso.astimezone(ATHENS_TZ).strftime("%Y-%m-%d %H:%M:%S"), "2026-06-15 23:59:59")
        dt_dot = parse_as_of_instant("15.06.2026", tz=ATHENS_TZ)
        self.assertEqual(dt_dot, dt_iso)
        dt_slash = parse_as_of_instant("15/06/2026", tz=ATHENS_TZ)
        self.assertEqual(dt_slash, dt_iso)
        dt_full = parse_as_of_instant("2026-06-15T14:30:00+03:00", tz=ATHENS_TZ)
        self.assertEqual(dt_full.astimezone(timezone.utc), datetime(2026, 6, 15, 11, 30, tzinfo=timezone.utc))
        self.assertIsNone(parse_as_of_instant("not-a-date", tz=ATHENS_TZ))
        self.assertIsNone(parse_as_of_instant("2026-02-30", tz=ATHENS_TZ))
        # DST-aware host_local_time matches naive datetime.astimezone() for the target date
        summer_expected = datetime(2026, 6, 15, 23, 59, 59, 999999).astimezone(timezone.utc)
        winter_expected = datetime(2026, 12, 15, 23, 59, 59, 999999).astimezone(timezone.utc)
        self.assertEqual(parse_as_of_instant("2026-06-15", tz=None, host_local_time=True), summer_expected)
        self.assertEqual(parse_as_of_instant("2026-12-15", tz=None, host_local_time=True), winter_expected)
        # Rule-aware ZoneInfo resolves summer EEST (+03:00 -> 20:59:59Z) and winter EET (+02:00 -> 21:59:59Z)
        self.assertEqual(
            parse_as_of_instant("2026-06-15", tz=ATHENS_TZ),
            datetime(2026, 6, 15, 20, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_as_of_instant("2026-12-15", tz=ATHENS_TZ),
            datetime(2026, 12, 15, 21, 59, 59, 999999, tzinfo=timezone.utc),
        )

    def test_query_temporal_intent(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        self.assertTrue(extract_query_temporal_intent("What port did Cedar use last year?", now=now)["is_historical"])
        self.assertTrue(extract_query_temporal_intent("Ποια θύρα είχε το Cedar πέρσι;", now=now)["is_historical"])
        self.assertTrue(extract_query_temporal_intent("Τι ήταν η θύρα του Cedar παλιότερα;", now=now)["is_historical"])
        self.assertTrue(extract_query_temporal_intent("ti itan to port tou Cedar paliotera?", now=now)["is_historical"])
        self.assertTrue(extract_query_temporal_intent("Cedar port as of 2026-06-15", now=now)["is_historical"])
        self.assertTrue(extract_query_temporal_intent("Cedar port on 15.06.2026", now=now)["is_historical"])
        future = extract_query_temporal_intent("What meeting do I have on 2026-12-20?", now=now)
        self.assertFalse(future["is_historical"])
        self.assertEqual(future["target_dates"], [datetime(2026, 12, 20).date()])
        self.assertFalse(extract_query_temporal_intent("What port is Cedar using as of today?", now=now)["is_historical"])
        self.assertFalse(extract_query_temporal_intent("What port is Cedar using as of now?", now=now)["is_historical"])
        as_of_future = extract_query_temporal_intent("What meeting is scheduled as of 2026-12-20?", now=now)
        self.assertFalse(as_of_future["is_historical"])
        self.assertEqual(as_of_future["target_dates"], [datetime(2026, 12, 20).date()])
        # Present-passive "used to" must NOT be classified as historical
        for q in (
            "Which port is used to connect to Cedar?",
            "What tool is used to deploy Cedar?",
            "Which flag is not used to start Cedar?",
            "How can this key be used to sign tokens?",
        ):
            self.assertFalse(extract_query_temporal_intent(q, now=now)["is_historical"], msg=q)
        # Past-habit "used to" MUST remain historical
        for q in (
            "What port did Cedar used to use?",
            "Cedar used to run on port 2201?",
        ):
            self.assertTrue(extract_query_temporal_intent(q, now=now)["is_historical"], msg=q)


class TestPhase2TemporalStoreAndProvider(unittest.TestCase):
    def _make_provider(self, td: str, clock_dt: datetime, *, trace: bool = False) -> AstakosMemoryProvider:
        home = Path(td)
        p = AstakosMemoryProvider()
        p.initialize(
            "temp-sess",
            hermes_home=str(home),
            user_id="owner-t",
            platform="desktop",
            gateway_session_key="agent:main:local:dm:owner-t",
            embedder=_DeterministicEmbedder(),
            llm_fn=lambda _s, _u: '{"ops":[]}',
            allow_fallback=False,
            clock=lambda: clock_dt,
        )
        if trace:
            set_recall_tracing_authorized(home, True)
            p.shutdown()
            p = AstakosMemoryProvider()
            p.initialize(
                "temp-sess",
                hermes_home=str(home),
                user_id="owner-t",
                platform="desktop",
                gateway_session_key="agent:main:local:dm:owner-t",
                embedder=_DeterministicEmbedder(),
                llm_fn=lambda _s, _u: '{"ops":[]}',
                allow_fallback=False,
                clock=lambda: clock_dt,
            )
        return p

    def test_historical_and_past_date_abstain_in_prefetch_and_gates(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        fact = {"id": "f1", "content": "Cedar SSH port is 2203.", "entity": "Cedar", "attribute": "port", "dense_score": 0.9, "exact_id_hits": 0}
        for q in (
            "What port did Cedar use last year?",
            "Ποια θύρα είχε το Cedar πέρσι;",
            "Ποια θύρα είχε το Cedar στις 15.06.2026;",
            "ti itan to port tou Cedar back in 2025?",
        ):
            ok, reason = check_precision(q, fact, now=now)
            self.assertFalse(ok, msg=q)
            self.assertEqual(reason, "historical_query_abstained_in_prefetch", msg=q)
            kept, _ = select_prefetch_facts(q, [fact], verified_session_channel="desktop", now=now)
            self.assertEqual(kept, [], msg=q)

    def test_ambiguous_slash_date_abstains_in_prefetch_and_bounded_paths(self) -> None:
        fact = {
            "id": "f1", "content": "Cedar SSH port is 2203.", "entity": "Cedar", "attribute": "port",
            "visibility": "user_private", "verification_state": "user_confirmed",
            "dense_score": 0.9, "exact_id_hits": 0,
        }
        ctx = AccessContext(profile_id="p1", user_id="u1", session_id="s1",
                            origin_channel="desktop", verified_channel="desktop")
        # Both interpretations in the past -> historical + ambiguous, abstains everywhere
        now_dec = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        q_past = "What port did Cedar use on 03/04/2026?"
        past_intent = extract_query_temporal_intent(q_past, now=now_dec, date_order=None)
        self.assertTrue(past_intent["is_historical"])
        self.assertTrue(past_intent["has_ambiguous_date"])
        self.assertEqual(past_intent["explicit_dates"], [])
        self.assertEqual(past_intent["target_dates"], [])
        ok, reason = check_precision(q_past, fact, now=now_dec, date_order=None)
        self.assertEqual((ok, reason), (False, "historical_query_abstained_in_prefetch"))
        kept, _ = select_prefetch_facts(q_past, [fact], verified_session_channel="desktop", now=now_dec, date_order=None)
        self.assertEqual(kept, [])
        self.assertEqual(select_bounded_anchors(q_past, [fact], now=now_dec, date_order=None), [])
        self.assertEqual(select_bounded_facts(q_past, [], ctx=ctx, now=now_dec, date_order=None), [])

        # Mixed/future interpretations -> ambiguous_date_abstained_in_prefetch + trace reason
        q_mixed = "Meeting on 03/04/2027"
        for now_check in (
            datetime(2027, 3, 5, 10, 0, tzinfo=timezone.utc),
            datetime(2027, 2, 1, 10, 0, tzinfo=timezone.utc),
        ):
            with self.subTest(now=now_check.isoformat()):
                mixed_intent = extract_query_temporal_intent(q_mixed, now=now_check, date_order=None)
                self.assertFalse(mixed_intent["is_historical"])
                self.assertTrue(mixed_intent["has_ambiguous_date"])
                meeting_fact = {
                    "id": "f2", "content": "Cedar meeting scheduled.", "entity": "Cedar", "attribute": "meeting",
                    "visibility": "user_private", "verification_state": "user_confirmed",
                    "dense_score": 0.9, "exact_id_hits": 0,
                }
                ok_m, reason_m = check_precision(q_mixed, meeting_fact, now=now_check, date_order=None)
                self.assertEqual((ok_m, reason_m), (False, "ambiguous_date_abstained_in_prefetch"))
                collector = RecallTraceCollector(
                    profile_id="p1", owner_user_id="u1", authorized_channel="desktop", entry_point="prefetch",
                )
                kept_m, _ = select_prefetch_facts(
                    q_mixed, [meeting_fact], verified_session_channel="desktop",
                    now=now_check, date_order=None, trace_collector=collector,
                )
                self.assertEqual(kept_m, [])
                prepared = collector.prepare_for_persistence(1.0)
                self.assertIn("precision_ambiguous_date_abstain",
                              [r["reason_code"] for r in prepared.rejs])
                self.assertEqual(select_bounded_anchors(q_mixed, [meeting_fact], now=now_check, date_order=None), [])
                self.assertEqual(select_bounded_facts(q_mixed, [], ctx=ctx, now=now_check, date_order=None), [])

    def test_search_active_applies_profile_date_order_to_fact_content(self) -> None:
        now = datetime(2027, 2, 1, 10, 0, tzinfo=ZoneInfo("America/New_York"))
        for date_order, matching_iso, swapped_iso in (
            ("dmy", "2027-04-03", "2027-03-04"),
            ("mdy", "2027-03-04", "2027-04-03"),
        ):
            with self.subTest(date_order=date_order), tempfile.TemporaryDirectory() as td:
                root = Path(td) / "astakos_memory"
                root.mkdir()
                (root / "config.json").write_text(json.dumps({"date_order": date_order}), encoding="utf-8")
                provider = self._make_provider(td, now)
                try:
                    added = provider._store.add_fact(
                        "Cedar appointment on 03/04/2027.", entity="Cedar", memory_type="fact",
                        now=now, ctx=provider._ctx,
                    )
                    self.assertEqual(added["status"], "added")
                    fid = added["id"]
                    slash_hits, _ = provider._store.search_active(
                        "Cedar appointment on 03/04/2027", ctx=provider._ctx, now=now,
                    )
                    match_hits, _ = provider._store.search_active(
                        f"Cedar appointment on {matching_iso}", ctx=provider._ctx, now=now,
                    )
                    swap_hits, _ = provider._store.search_active(
                        f"Cedar appointment on {swapped_iso}", ctx=provider._ctx, now=now,
                    )
                    slash_row = next(r for r in slash_hits if r["id"] == fid)
                    match_row = next(r for r in match_hits if r["id"] == fid)
                    swap_row = next(r for r in swap_hits if r["id"] == fid)
                    self.assertTrue(slash_row.get("_temporal_match"))
                    self.assertTrue(match_row.get("_temporal_match"))
                    self.assertFalse(swap_row.get("_temporal_match"))
                    self.assertAlmostEqual(match_row["score"] - swap_row["score"], 0.15, delta=0.05)
                finally:
                    provider.shutdown()

    def test_history_and_expiry_use_the_profile_date_order(self) -> None:
        now = datetime(2027, 2, 1, 10, tzinfo=ZoneInfo("America/New_York"))
        for date_order, expected_day in ((None, None), ("dmy", "2027-04-03"), ("mdy", "2027-03-04")):
            with self.subTest(date_order=date_order), tempfile.TemporaryDirectory() as td:
                root = Path(td) / "astakos_memory"
                root.mkdir()
                (root / "config.json").write_text(json.dumps({"date_order": date_order}), encoding="utf-8")
                provider = self._make_provider(td, now)
                try:
                    response = json.loads(provider.handle_tool_call("astakos_history", {"as_of": "03/04/2027"}))
                    added = provider._store.add_fact("The appointment is on 03/04/2027.", memory_type="event",
                                                     now=now, ctx=provider._ctx)
                    if expected_day is None:
                        self.assertEqual(response["reason"], "ambiguous_as_of")
                        self.assertEqual(added["status"], "rejected")
                    else:
                        local_as_of = datetime.fromisoformat(response["as_of"]).astimezone(now.tzinfo)
                        self.assertEqual(local_as_of.date().isoformat(), expected_day)
                        [event] = provider._store.list_active(now=now, ctx=provider._ctx)
                        expiry = datetime.fromisoformat(event["valid_until"]).astimezone(now.tzinfo)
                        self.assertEqual((expiry - timedelta(seconds=1)).date().isoformat(), expected_day)
                finally:
                    provider.shutdown()

    def test_as_of_history_supersession_and_delayed_replay(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                r1 = p._store.add_fact("Cedar gateway SSH port is 2201.", entity="Cedar", attribute="port", slot_key="cedar.port", ctx=p._ctx, now=datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc))
                r2 = p._store.update_fact("Cedar gateway SSH port is 2202.", replaces_id=r1["id"], expected_revision=r1["revision"], entity="Cedar", attribute="port", slot_key="cedar.port", ctx=p._ctx, now=datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc))
                p._store.update_fact("Cedar gateway SSH port is 2203.", replaces_id=r2["id"], expected_revision=r2["revision"], entity="Cedar", attribute="port", slot_key="cedar.port", ctx=p._ctx, now=datetime(2026, 9, 1, 9, 0, tzinfo=timezone.utc))

                # Greeklish query + dotted European as_of date
                res = json.loads(p.handle_tool_call("astakos_history", {"query": "ti port eixe o Cedar?", "as_of": "15.06.2026"}))
                self.assertIn("as_of", res)
                self.assertEqual(res["count"], 1)
                self.assertIn("2202", res["history"][0]["content"])
                self.assertEqual(res["history"][0]["status_as_of"], "active")

                # Invalid as_of fails cleanly
                bad = json.loads(p.handle_tool_call("astakos_history", {"query": "Cedar", "as_of": "2026-13-99"}))
                self.assertEqual(bad.get("status"), "rejected")
                self.assertEqual(bad.get("reason"), "invalid_as_of")

                # Delayed replay observed earlier than ingested_at
                p._store.add_fact(
                    "Atlas primary region is eu-west-1.",
                    entity="Atlas",
                    slot_key="atlas.region",
                    ctx=p._ctx,
                    now=datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc),
                    replay_observed_at=datetime(2026, 5, 10, 8, 0, tzinfo=timezone.utc),
                )
                replay_res = json.loads(p.handle_tool_call("astakos_history", {"query": "Atlas region", "as_of": "2026-06-01"}))
                self.assertEqual(replay_res["count"], 1)
                self.assertIn("eu-west-1", replay_res["history"][0]["content"])

                # Authorization still enforced in as_of
                foreign = p._ctx.with_turn(user_id="other", session_id="other-s")
                p._store.add_fact("Cedar gateway SSH port is 9999.", entity="Cedar", visibility="user_private", ctx=foreign, now=datetime(2026, 6, 2, 9, 0, tzinfo=timezone.utc))
                iso_res = json.loads(p.handle_tool_call("astakos_history", {"query": "Cedar port", "as_of": "2026-06-15"}))
                joined = " ".join(x["content"] for x in iso_res["history"])
                self.assertNotIn("9999", joined)
                self.assertIn("2202", joined)
            finally:
                p.shutdown()

    def test_future_date_boost_and_temporal_match_trace_signal(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now, trace=True)
            try:
                p._store.add_fact("Review meeting with Atlas team on 2026-12-17 about roadmap.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now)
                p._store.add_fact("Review meeting with Atlas team on 2026-12-20 about release.", entity="Atlas", memory_type="event", ctx=p._ctx, now=now)
                p.on_turn_start(1, "Atlas review meeting on 2026-12-20", session_id=p._ctx.session_id, author_id="owner-t", platform="desktop")
                out = p.prefetch("Atlas review meeting on 2026-12-20", session_id=p._ctx.session_id)
                self.assertIn("release", out)
                # Ensure trace contains temporal_match signal
                db_path = Path(td) / "astakos_memory" / "astakos_memory.db"
                with closing(sqlite3.connect(str(db_path))) as conn:
                    row = conn.execute("SELECT candidates_json FROM recall_traces ORDER BY seq DESC LIMIT 1").fetchone()
                    self.assertIsNotNone(row)
                    cands = json.loads(row[0])
                    self.assertTrue(any("temporal_match" in (c.get("signals") or []) for c in cands))
            finally:
                p.shutdown()

    def test_prefetch_renders_compact_temporal_tags(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                p._store.add_fact("Είμαι εκτός γραφείου μεθαύριο.", entity="Owner", memory_type="fact", ctx=p._ctx, now=now)
                p._store.add_fact("Κάθε Τετάρτη στις 18:00 από 2026-12-02 προπόνηση μπάσκετ.", entity="Owner", memory_type="event", ctx=p._ctx, now=now)
                p._store.add_fact(
                    "Atlas backup target is /mnt/nas.",
                    entity="Atlas",
                    ctx=p._ctx,
                    now=datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc),
                    replay_observed_at=datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc),
                )
                out_temp = p.prefetch("Είμαι εκτός γραφείου μεθαύριο;", session_id=p._ctx.session_id)
                self.assertIn("temporary", out_temp)
                out_rec = p.prefetch("Κάθε Τετάρτη προπόνηση μπάσκετ;", session_id=p._ctx.session_id)
                self.assertIn("recurring", out_rec)
                out_obs = p.prefetch("Atlas backup target /mnt/nas", session_id=p._ctx.session_id)
                self.assertIn("observed=2026-11-20", out_obs)
            finally:
                p.shutdown()

    def test_as_of_archived_row_upper_bound(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        created = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
        archived_at = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                p._store.add_fact(
                    "Legacy note about Harbor cluster.",
                    entity="Harbor",
                    importance=0.2,
                    ctx=p._ctx,
                    now=created,
                )
                arch = p._store.archive_stale_facts(older_than_days=30, max_importance=0.5, ctx=p._ctx, now=archived_at)
                self.assertEqual(arch["archived_count"], 1)

                # Reindexing after archival must NOT shift valid_until or updated_at
                p._store.reindex()

                before = json.loads(p.handle_tool_call("astakos_history", {"query": "Harbor cluster", "as_of": "2026-05-01"}))
                self.assertEqual(before["count"], 1)
                self.assertEqual(before["history"][0]["status_as_of"], "active")
                self.assertEqual(before["history"][0]["valid_until"], archived_at.isoformat())

                after = json.loads(p.handle_tool_call("astakos_history", {"query": "Harbor cluster", "as_of": "2026-07-01"}))
                self.assertEqual(after["count"], 0)
            finally:
                p.shutdown()

    def test_as_of_delayed_replay_supersession_returns_successor_only(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                r1 = p._store.add_fact(
                    "Cedar backup window is 01:00.",
                    entity="Cedar",
                    slot_key="cedar.backup_window",
                    ctx=p._ctx,
                    now=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
                    replay_observed_at=datetime(2026, 4, 1, 9, 0, tzinfo=timezone.utc),
                )
                p._store.update_fact(
                    "Cedar backup window is 03:00.",
                    replaces_id=r1["id"],
                    expected_revision=r1["revision"],
                    entity="Cedar",
                    slot_key="cedar.backup_window",
                    ctx=p._ctx,
                    now=datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc),
                    replay_observed_at=datetime(2026, 5, 1, 9, 0, tzinfo=timezone.utc),
                )
                res = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.backup_window", "as_of": "2026-06-01"}))
                self.assertEqual(res["count"], 1)
                self.assertIn("03:00", res["history"][0]["content"])

                # Revoking the May replacement must NOT reactivate the April predecessor in June as_of
                succ_id = res["history"][0]["id"]
                rev = p._store.revoke_fact(succ_id, ctx=p._ctx, reason="test_revoke")
                self.assertEqual(rev.get("status"), "revoked")
                after_revoke = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.backup_window", "as_of": "2026-06-01"}))
                self.assertEqual(after_revoke["count"], 0)
                # April predecessor remains visible prior to the May replacement
                before_may = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.backup_window", "as_of": "2026-04-15"}))
                self.assertEqual(before_may["count"], 1)
                self.assertIn("01:00", before_may["history"][0]["content"])
            finally:
                p.shutdown()

    def test_prefetch_allows_as_of_today_and_future_date(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                p._store.add_fact("Cedar SSH port is 2203.", entity="Cedar", attribute="port", ctx=p._ctx, now=now)
                p._store.add_fact("Review meeting with Cedar team on 2026-12-20.", entity="Cedar", memory_type="event", ctx=p._ctx, now=now)
                out_today = p.prefetch("What SSH port is Cedar using as of today?", session_id=p._ctx.session_id)
                self.assertIn("2203", out_today)
                out_future = p.prefetch("What meeting with Cedar is scheduled as of 2026-12-20?", session_id=p._ctx.session_id)
                self.assertIn("2026-12-20", out_future)
                out_passive = p.prefetch("Which port is used to connect to Cedar?", session_id=p._ctx.session_id)
                self.assertIn("2203", out_passive)
            finally:
                p.shutdown()

    def test_astakos_remember_respects_provider_clock_for_methavrio(self) -> None:
        fixed_clock = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, fixed_clock)
            try:
                res = json.loads(p.handle_tool_call("astakos_remember", {
                    "content": "Είμαι εκτός γραφείου μεθαύριο.",
                    "entity": "Owner",
                }))
                self.assertIn(res.get("status"), {"added", "updated"})
                saved = p._store._active_fact_by_id(res["id"], p._ctx, now=fixed_clock)
                self.assertIsNotNone(saved)
                self.assertEqual(saved["memory_type"], "temporary_state")
                local_until = datetime.fromisoformat(saved["valid_until"]).astimezone(ATHENS_TZ)
                self.assertEqual(local_until.strftime("%Y-%m-%dT%H:%M:%S"), "2026-12-18T00:00:00")
            finally:
                p.shutdown()

    def test_future_starting_valid_from_boundaries(self) -> None:
        now = datetime(2026, 12, 15, 10, 0, tzinfo=ATHENS_TZ)
        created = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
        future_start = datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            p = self._make_provider(td, now)
            try:
                r = p._store.add_fact(
                    "Cedar migrates to eu-central-1.",
                    entity="Cedar",
                    slot_key="cedar.migration",
                    ctx=p._ctx,
                    now=created,
                )
                with p._store._lock:
                    p._store._conn.execute(
                        "UPDATE facts SET valid_from = ?, observed_at = ?, created_at = ? WHERE id = ?",
                        (future_start.isoformat(), created.isoformat(), created.isoformat(), r["id"]),
                    )
                    p._store._conn.commit()

                # Excluded from active retrieval before valid_from
                self.assertEqual(p._store.list_active(ctx=p._ctx, now=now), [])
                cands_now, _ = p._store.search_active("Cedar eu-central-1", ctx=p._ctx, now=now)
                self.assertEqual(cands_now, [])

                # Excluded from as_of before valid_from, included on/after valid_from
                before = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.migration", "as_of": "2026-12-15"}))
                self.assertEqual(before["count"], 0)
                after = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.migration", "as_of": "2027-01-15"}))
                self.assertEqual(after["count"], 1)
                self.assertIn("eu-central-1", after["history"][0]["content"])

                # Ordinary history view labels it [ΜΕΛΛΟΝΤΙΚΟ] / status="future" before valid_from
                raw_hist = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "cedar.migration"}))
                self.assertEqual(raw_hist["count"], 1)
                self.assertEqual(raw_hist["history"][0]["status"], "future")
                self.assertEqual(raw_hist["history"][0]["label"], "[ΜΕΛΛΟΝΤΙΚΟ]")

                # Delayed-replay fact (observed_at < created_at == valid_from) remains visible at as_of between them
                p._store.add_fact(
                    "Atlas primary region is eu-west-1.",
                    entity="Atlas",
                    slot_key="atlas.region",
                    ctx=p._ctx,
                    now=datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc),
                    replay_observed_at=datetime(2026, 5, 10, 8, 0, tzinfo=timezone.utc),
                )
                replay_res = json.loads(p.handle_tool_call("astakos_history", {"slot_key": "atlas.region", "as_of": "2026-06-01"}))
                self.assertEqual(replay_res["count"], 1)
                self.assertIn("eu-west-1", replay_res["history"][0]["content"])
            finally:
                p.shutdown()


if __name__ == "__main__":
    unittest.main()
