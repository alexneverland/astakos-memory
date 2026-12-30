"""Stage D tests: two-layer dedup, bounded semantic verifier, safe supersession, compatibility & rollback."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from astakos_memory.authz import AccessContext
from astakos_memory.embedder import Embedder
from astakos_memory.lifecycle_review import (
    LifecycleReviewPolicy,
    LifecycleReviewer,
    canonical_pair_key,
    detect_duplicate_candidates,
    verify_duplicate_pairs_semantic,
)
from astakos_memory.store import AstakosStore


class _IdenticalPairEmbedder(Embedder):
    """Returns identical vectors for texts sharing a prefix tag, orthogonal otherwise."""

    model_name = "test-mpnet"
    dim = 4

    def embed_documents(self, texts):
        out = []
        for t in texts:
            tl = t.lower()
            if "cleaning" in tl or "καθαρισμ" in tl or "μεροκαματ" in tl:
                v = np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32)
            elif "stool" in tl or "σκαμπ" in tl:
                v = np.array([0.0, 0.99, 0.1, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 0.99, 0.1], dtype=np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out) if out else np.zeros((0, 4), dtype=np.float32)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class TestLifecycleStageD(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.profile_id = str(self.home.resolve()).lower()
        self.owner_id = "owner-1"
        self.ctx = AccessContext(
            profile_id=self.profile_id,
            user_id=self.owner_id,
            verified_channel="desktop",
            session_id="sess-1",
        )
        self.db_path = self.home / "astakos_memory" / "astakos_memory.db"
        self.store = AstakosStore(self.db_path, _IdenticalPairEmbedder(), profile_id=self.profile_id)
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def _add_fv(
        self,
        ep: str,
        content: str,
        *,
        entity: str = "",
        category: str = "commitment",
        status: str = "scheduled",
        responsibility: str = "owner",
        start_at: str | None = None,
        title: str | None = None,
        created_at: datetime | None = None,
        channel: str | None = None,
        relationships: list[dict] = (),
        relationship_evidence: str = "",
    ) -> str:
        fv: dict = {
            "category": category,
            "status": status,
            "responsibility": responsibility,
            "episode_key": ep,
        }
        if start_at:
            fv["start_at"] = start_at
        if title:
            fv["notification_title"] = title
        res = self.store.add_fact(
            content,
            ctx=self.ctx,
            entity=entity,
            visibility="user_private",
            applicable_channel=channel,
            verification_state="user_confirmed",
            structured_value={"followup_v1": fv},
            relationships=relationships,
            relationship_evidence=relationship_evidence,
            now=created_at or self.now,
        )
        self.assertEqual(res["status"], "added")
        return res["id"]

    def test_duplicate_detection_flag_only_and_semantic_cache_and_daily_cap(self):
        f_old = self._add_fv(
            "sofia-house-work-2026-12-14",
            "On 2026-12-14 Sofia will go for cleaning work.",
            entity="",
            start_at="2026-12-14",
            title="Cleaning shift",
            created_at=self.now - timedelta(days=16),
        )
        f_done = self._add_fv(
            "sofia-cleaning-2026-12-14",
            "Sofia completed her cleaning work on 2026-12-14.",
            entity="Sofia",
            status="completed",
            start_at="2026-12-14",
            title="Cleaning shift",
            created_at=self.now,
        )
        t_old = self.store._active_fact_by_id(f_old, self.ctx, now=self.now)
        policy = LifecycleReviewPolicy(enable_duplicate_detection=True, semantic_dedup_enabled=True)
        pairs = detect_duplicate_candidates(self.store, self.ctx, [t_old], policy=policy)
        self.assertEqual(len(pairs), 1)

        calls = 0

        def _llm(sys_p: str, usr_p: str) -> str:
            nonlocal calls
            calls += 1
            return json.dumps({
                "pairs": [{
                    "pair_index": 0,
                    "classification": "same_episode_duplicate",
                    "recommended_winner_id": f_done,
                    "reason_code": "same_shift_resolved",
                }]
            })

        out1 = verify_duplicate_pairs_semantic(self.store, pairs, policy=policy, llm_fn=_llm, provider="p", model="m", now_dt=self.now)
        self.assertEqual(out1["calls"], 1)
        self.assertEqual(calls, 1)
        self.assertEqual(out1["results"][pairs[0].pair_key]["classification"], "same_episode_duplicate")
        self.assertEqual(out1["results"][pairs[0].pair_key]["recommended_winner_id"], f_done)

        # Flag-only default: NEITHER fact is automatically superseded!
        self.assertIsNotNone(self.store._active_fact_by_id(f_old, self.ctx, now=self.now))
        self.assertIsNotNone(self.store._active_fact_by_id(f_done, self.ctx, now=self.now))

        # Repeated run uses revision-bound cache -> 0 LLM calls!
        out2 = verify_duplicate_pairs_semantic(self.store, pairs, policy=policy, llm_fn=_llm, provider="p", model="m", now_dt=self.now)
        self.assertEqual(out2["calls"], 0)
        self.assertEqual(out2["cache_hits"], 1)
        self.assertEqual(calls, 1)

        # Daily cap (3/day) enforced strictly!
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.execute("INSERT OR REPLACE INTO schema_meta VALUES ('lifecycle_dedup_daily_date', ?)", (self.now.strftime("%Y-%m-%d"),))
            conn.execute("INSERT OR REPLACE INTO schema_meta VALUES ('lifecycle_dedup_daily_calls', '3')")
            conn.commit()
        f_extra = self._add_fv(
            "sofia-cleaning-extra-2026-12-14",
            "Extra duplicate cleaning shift on 2026-12-14.",
            entity="",
            start_at="2026-12-14",
            title="Cleaning shift",
        )
        pairs_extra = detect_duplicate_candidates(self.store, self.ctx, [self.store._active_fact_by_id(f_extra, self.ctx, now=self.now)], policy=policy)
        out3 = verify_duplicate_pairs_semantic(self.store, pairs_extra, policy=policy, llm_fn=_llm, now_dt=self.now)
        self.assertEqual(out3["calls"], 0)
        self.assertTrue(out3["daily_cap_skipped"])
        self.assertEqual(calls, 1)

    def test_duplicate_metadata_persisted_even_when_horizon_fingerprint_unchanged(self):
        # First pass reviews f1 cleanly (no duplicate peer yet).
        f1 = self._add_fv("dup-late-a", "On 2026-12-14 Sofia will clean.", entity="", start_at="2026-12-14", title="Clean shift")
        pol = LifecycleReviewPolicy(enable_duplicate_detection=True, enable_auto_archive=False)
        rev = LifecycleReviewer(self.store, hermes_home=self.home, policy=pol, clock=lambda: self.now)
        rev.run_pass(self.ctx, force=True)
        self.assertEqual(self.store.get_followup_lifecycle_review(f1)["duplicate_peer_id"], "")

        # Now a duplicate peer arrives; f1's own horizon fingerprint is unchanged!
        f2 = self._add_fv("dup-late-b", "On 2026-12-14 Sofia completed cleaning.", entity="Sofia", status="completed", start_at="2026-12-14", title="Clean shift")
        rev.run_pass(self.ctx, force=True)
        self.assertEqual(self.store.get_followup_lifecycle_review(f1)["duplicate_peer_id"], f2)

    def test_recurring_different_dates_rejected_at_layer1_zero_llm_calls(self):
        f1 = self._add_fv("ac-dec-15", "Check AC on 2026-12-15.", entity="AC", start_at="2026-12-15", title="Check AC")
        f2 = self._add_fv("ac-dec-18", "Check AC on 2026-12-18.", entity="AC", start_at="2026-12-18", title="Check AC")
        t1 = self.store._active_fact_by_id(f1, self.ctx, now=self.now)
        pairs = detect_duplicate_candidates(self.store, self.ctx, [t1], policy=LifecycleReviewPolicy(enable_duplicate_detection=True))
        self.assertEqual(pairs, [])
        self.assertIsNotNone(self.store._active_fact_by_id(f2, self.ctx, now=self.now))

    def test_stools_pickup_vs_cash_withdrawal_remain_distinct_actions(self):
        f_pickup = self._add_fv("stools-pickup", "Pickup the kitchen stools.", category="task", start_at="2026-12-24")
        f_cash = self._add_fv("stools-cash", "Withdraw cash for the kitchen stools.", category="task", start_at="2026-12-24")
        policy = LifecycleReviewPolicy(enable_duplicate_detection=True, semantic_dedup_enabled=True)
        pairs = detect_duplicate_candidates(self.store, self.ctx, [self.store._active_fact_by_id(f_pickup, self.ctx, now=self.now)], policy=policy)
        if pairs:
            def _llm(sys_p: str, usr_p: str) -> str:
                return json.dumps({
                    "pairs": [{
                        "pair_index": 0,
                        "classification": "distinct_actions",
                        "recommended_winner_id": None,
                        "reason_code": "different_action",
                    }]
                })
            res = verify_duplicate_pairs_semantic(self.store, pairs, policy=policy, llm_fn=_llm, now_dt=self.now)
            self.assertEqual(res["results"][pairs[0].pair_key]["classification"], "distinct_actions")
        self.assertIsNotNone(self.store._active_fact_by_id(f_pickup, self.ctx, now=self.now))
        self.assertIsNotNone(self.store._active_fact_by_id(f_cash, self.ctx, now=self.now))

    def test_supersede_duplicate_followup_guards_and_preservation(self):
        f_loser = self._add_fv(
            "ep-loser-cleaning",
            "On 2026-12-14 Sofia will clean the house.",
            entity="Sofia",
            start_at="2026-12-14",
            title="Cleaning shift",
        )
        f_winner = self._add_fv(
            "ep-winner-cleaning",
            "Sofia completed the 2026-12-14 cleaning shift.",
            entity="",
            status="completed",
            start_at="2026-12-14",
            title="Cleaning shift",
        )
        # Bare unconfirmed LLM-only call MUST be rejected!
        rej_bare = self.store.supersede_duplicate_followup(
            f_winner, 1, f_loser, 1, ctx=self.ctx, now=self.now,
        )
        self.assertEqual(rej_bare["status"], "rejected")
        self.assertEqual(rej_bare["reason"], "requires_owner_confirmation_or_identity_proof")

        # Valid independent identity proof succeeds and preserves entity, lineage keys, & suppression!
        ok_res = self.store.supersede_duplicate_followup(
            f_winner, 1, f_loser, 1,
            ctx=self.ctx,
            independent_identity_proof={"kind": "same_session_title_date", "verified": True},
            bridge_state={"loser_suppressed": True},
            now=self.now,
        )
        self.assertEqual(ok_res["status"], "superseded")
        self.assertTrue(ok_res["notification_suppressed"])
        self.assertIn("ep-winner-cleaning", ok_res["lineage_episode_keys"])
        self.assertIn("ep-loser-cleaning", ok_res["lineage_episode_keys"])
        win_fact = self.store._active_fact_by_id(f_winner, self.ctx, now=self.now)
        self.assertEqual(win_fact["entity"], "Sofia")  # Preserved from loser!
        self.assertTrue(win_fact["structured_value"]["followup_v1"]["notification_suppressed"])
        self.assertIsNone(self.store._active_fact_by_id(f_loser, self.ctx, now=self.now))

        # Conflicting terminal outcomes MUST be rejected!
        f_comp = self._add_fv("ep-c1", "Task X completed.", status="completed", start_at="2026-12-20", title="Task X")
        f_canc = self._add_fv("ep-c2", "Task X cancelled.", status="cancelled", start_at="2026-12-20", title="Task X")
        rej_conf = self.store.supersede_duplicate_followup(
            f_comp, 1, f_canc, 1, ctx=self.ctx, explicit_owner_confirmed=True, now=self.now,
        )
        self.assertEqual(rej_conf["status"], "rejected")
        self.assertEqual(rej_conf["reason"], "conflicting_terminal_outcomes")

    def test_compatibility_rollback_and_permanent_erasure_cleanup(self):
        # 1. Verify rc.18 (git show 2826b87:astakos_memory/followup.py) ignores new optional keys cleanly
        # when full git history is available (CI uses shallow checkout).
        repo_root = Path(__file__).resolve().parent.parent
        has_rc18 = subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", "2826b87:astakos_memory/followup.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
        if has_rc18:
            rc18_src = subprocess.check_output(
                ["git", "-C", str(repo_root), "show", "2826b87:astakos_memory/followup.py"],
                text=True,
                encoding="utf-8",
            )
            mod_dir = self.home / "rc18_compat" / "astakos_memory"
            mod_dir.mkdir(parents=True, exist_ok=True)
            (mod_dir / "__init__.py").write_text("", encoding="utf-8")
            (mod_dir / "followup.py").write_text(rc18_src, encoding="utf-8")
            (mod_dir / "text_norm.py").write_text(
                (repo_root / "astakos_memory" / "text_norm.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            check_code = (
                "import sys; sys.path.insert(0, r'" + str(self.home / "rc18_compat") + "'); "
                "from astakos_memory.followup import sanitize_followup_v1; "
                "res = sanitize_followup_v1({"
                "'category': 'appointment', 'status': 'scheduled', 'responsibility': 'owner', 'episode_key': 'ep-1', "
                "'lifecycle_disposition': 'archived_unconfirmed', 'archived_reason': 'past_event_horizon_unconfirmed', "
                "'notification_suppressed': True, 'agent_execution': {'status': 'attempted'}, "
                "'dedup_lineage_episode_keys': ['ep-1', 'ep-2']}); "
                "assert res is not None and res['episode_key'] == 'ep-1' and res['status'] == 'scheduled', res"
            )
            subprocess.check_call([sys.executable, "-c", check_code])

        # 1b. Verify rollback suppression safety: pending winner with suppressed loser persists
        # acknowledged=True and clears check_at/recheck_at so rc.18 sanitizer preserves suppression.
        f_sup_l = self._add_fv(
            "ep-rb-sup-l",
            "Reminder task on 2026-12-22.",
            entity="Clinic",
            status="pending",
            start_at="2026-12-22",
            title="Clinic call",
        )
        f_sup_w = self._add_fv(
            "ep-rb-sup-w",
            "Call clinic on 2026-12-22.",
            entity="Clinic",
            status="pending",
            start_at="2026-12-22",
            title="Clinic call",
        )
        with self.store._lock:
            import json as _json
            row_w = self.store._conn.execute("SELECT structured_value_json FROM facts WHERE id=?", (f_sup_w,)).fetchone()
            sv_w = _json.loads(row_w[0])
            sv_w["followup_v1"]["check_at"] = "2026-12-22T09:00:00+02:00"
            sv_w["followup_v1"]["recheck_at"] = "2026-12-22T10:00:00+02:00"
            self.store._conn.execute(
                "UPDATE facts SET structured_value_json=? WHERE id=?",
                (_json.dumps(sv_w, ensure_ascii=False), f_sup_w),
            )
            self.store._conn.commit()
        sup_rb = self.store.supersede_duplicate_followup(
            f_sup_w, 1, f_sup_l, 1,
            ctx=self.ctx,
            independent_identity_proof={"kind": "same_session_title_date", "verified": True},
            bridge_state={"loser_suppressed": True},
            now=self.now,
        )
        self.assertEqual(sup_rb["status"], "superseded")
        self.assertTrue(sup_rb["notification_suppressed"])
        w_after = self.store._active_fact_by_id(f_sup_w, self.ctx, now=self.now)
        w_fv = w_after["structured_value"]["followup_v1"]
        self.assertTrue(w_fv["notification_suppressed"])
        self.assertTrue(w_fv["acknowledged"])
        self.assertNotIn("check_at", w_fv)
        self.assertNotIn("recheck_at", w_fv)
        if has_rc18:
            check_rb = (
                "import json, sys; sys.path.insert(0, r'" + str(self.home / "rc18_compat") + "'); "
                "from astakos_memory.followup import sanitize_followup_v1; "
                f"raw = json.loads({repr(json.dumps(w_fv))}); "
                "res = sanitize_followup_v1(raw); "
                "assert res is not None and res.get('acknowledged') is True and 'check_at' not in res and 'recheck_at' not in res, res"
            )
            subprocess.check_call([sys.executable, "-c", check_rb])

        # 2. Verify permanent erasure purges followup_lifecycle_reviews AND followup_dedup_decisions.
        f1 = self._add_fv("erase-ep-1", "Erase me duplicate one.", start_at="2026-12-14", title="Erase test")
        f2 = self._add_fv("erase-ep-2", "Erase me duplicate two.", start_at="2026-12-14", title="Erase test")
        pk = canonical_pair_key(f1, 1, f2, 1)
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            self.store.upsert_followup_lifecycle_review_on_conn(
                conn,
                fact_id=f1, profile_id=self.profile_id, owner_user_id=self.owner_id,
                fact_revision=1, review_fingerprint="fp1", disposition="active",
                duplicate_peer_id=f2, duplicate_peer_revision=1,
                now_iso=self.now.isoformat(),
            )
            self.store.upsert_dedup_decision_on_conn(
                conn,
                pair_key=pk, profile_id=self.profile_id,
                fact_a_id=f1, fact_a_rev=1, fact_b_id=f2, fact_b_rev=1,
                classification="uncertain", now_iso=self.now.isoformat(),
            )
            conn.commit()
        self.store.forget_fact(f1, ctx=self.ctx, reason="erase_test", now=self.now)
        self.store.purge_forgotten_facts(
            ctx=self.ctx, explicit_confirm=True, older_than_days=0, now=self.now + timedelta(seconds=1)
        )
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM followup_lifecycle_reviews WHERE fact_id=? OR duplicate_peer_id=?", (f1, f1)).fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM followup_dedup_decisions WHERE fact_a_id=? OR fact_b_id=?", (f1, f1)).fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
