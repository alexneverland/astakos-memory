"""Offline lineage regressions on synthetic SQLite facts."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any
import unittest

from astakos_memory.authz import AccessContext
from astakos_memory.curator import AstakosCurator
from astakos_memory.embedder import HashEmbedder
from astakos_memory.store import AstakosStore


class SplitMergeLineageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="astakos_lineage_")
        self.addCleanup(tmp.cleanup)
        self.store = AstakosStore(Path(tmp.name) / "lineage.db", HashEmbedder(), profile_id="synthetic-lineage-profile")
        self.addCleanup(self.store.close)
        self.ctx = AccessContext(profile_id=self.store.profile_id, user_id="synthetic-owner", session_id="synthetic-session")
        self.now = datetime(2030, 5, 1, tzinfo=timezone.utc)

    def test_split_requires_explicit_partition_of_compound_metadata(self):
        parent = self.store.add_fact(
            "Aster Observatory stores plate scans and field notes.", entity="Aster Observatory",
            aliases=["Plate Annex"], structured_value={"scans": {"format": "tiff", "count": 14}, "notes": "bound"},
            provenance_source="catalog", provenance_ref="record-34", confidence=0.63, importance=0,
            verification_state="uncertain", domain="archives", now=self.now,
        )["id"]
        children: list[dict[str, Any]] = [
            {"content": "Aster Observatory stores fifteen plate scans.", "structured_value": {"scans": {"count": 15}}},
            {"content": "Aster Observatory keeps bound field notes."},
        ]
        result = self.store.split_update_fact(parent, children, ctx=self.ctx, now=self.now)
        self.assertEqual(result.get("reason"), "split_requires_structured_partition")
        self.assertEqual([f["id"] for f in self.store.list_active(now=self.now)], [parent])
        children[1]["structured_value"] = {"scans": {}, "notes": "bound"}
        result = self.store.split_update_fact(parent, children, ctx=self.ctx, now=self.now)
        self.assertEqual(result.get("reason"), "split_requires_structured_partition")
        self.assertEqual([f["id"] for f in self.store.list_active(now=self.now)], [parent])
        children[1]["structured_value"] = {"notes": "bound"}
        result = self.store.split_update_fact(parent, children, ctx=self.ctx, now=self.now)
        self.assertEqual(result["status"], "split_updated")
        active = {f["id"]: f for f in self.store.list_active(now=self.now)}
        scans, notes = [active[fid] for fid in result["new_ids"]]
        self.assertEqual(scans["structured_value"], {"scans": {"format": "tiff", "count": 15}})
        self.assertEqual(notes["structured_value"], {"notes": "bound"})
        for child in (scans, notes):
            self.assertEqual(child["merged_from"], [parent])
            self.assertEqual(child["revision"], 2)
            self.assertEqual((child["provenance_source"], child["provenance_ref"]), ("catalog", "record-34"))
            self.assertEqual((child["confidence"], child["importance"], child["verification_state"]), (0.63, 0, "uncertain"))
            self.assertEqual(child["owner_user_id"], "")
        old = next(f for f in self.store.history() if f["id"] == parent)
        self.assertEqual(old["superseded_by_ids"], result["new_ids"])
        self.assertIn("plate annex", self.store.active_entities_and_aliases(now=self.now)[0])

    def test_curator_can_partition_structured_fields_from_authorized_parent(self):
        structured = {"scans": {"format": "tiff", "count": 14}, "notes": "bound"}
        parent = self.store.add_fact(
            "Aster Observatory stores plate scans and field notes.", entity="Aster Observatory",
            source="migration", structured_value={**structured, "migration_batch_id": "fixture-batch"},
            ctx=self.ctx, now=self.now,
        )["id"]
        private = self.store.add_fact(
            "Aster Observatory archives a separate scan inventory.", entity="Aster Observatory",
            structured_value={"inventory": "other-owner fixture"}, visibility="user_private",
            ctx=replace(self.ctx, user_id="other-owner"), now=self.now,
        )["id"]
        neighbor = self.store.add_fact(
            "Aster Observatory stores a separate plate scan index.", entity="Aster Observatory",
            structured_value={"index": "neighbor fixture"}, ctx=self.ctx, now=self.now,
        )["id"]
        prompts = []

        def judge(_system_prompt, user_prompt):
            prompts.append(user_prompt)
            memories = user_prompt.split("<untrusted_existing_memories>")[1].split("</untrusted_existing_memories>")[0]
            data = json.loads(memories)
            if isinstance(data, dict):
                fields = data["parent_fields"]
                return json.dumps({"ops": [
                    {"structured_value": {key: {"count": 15} for key in fields if key == "scans"}},
                    {"structured_value": {key: value for key, value in fields.items() if key != "scans"}},
                ]})
            return json.dumps({"ops": [{
                "action": "SPLIT_UPDATE", "replaces_id": parent,
                "replacement_facts": [
                    {"content": "Aster Observatory stores fifteen plate scans."},
                    {"content": "Aster Observatory keeps field notes."},
                ],
            }]})

        curator = AstakosCurator(self.store, llm_fn=judge)
        result = curator.curate_turn("Aster Observatory has fifteen plate scans now. Keep the field notes separate.",
                                     ctx=self.ctx, now=self.now)
        split, = result["results"]
        self.assertEqual(split["status"], "split_updated", split)
        active = {f["id"]: f for f in self.store.list_active(ctx=self.ctx, now=self.now)}
        scans, notes = [active[fid]["structured_value"] for fid in split["new_ids"]]
        self.assertEqual(scans, {"scans": {"format": "tiff", "count": 15}, "migration_batch_id": "fixture-batch"})
        self.assertEqual(notes, {"notes": "bound", "migration_batch_id": "fixture-batch"})
        initial_prompt, partition_prompt = prompts
        self.assertIn(neighbor, initial_prompt)
        self.assertNotIn('"structured_value"', initial_prompt)
        self.assertIn("exactly one replacement", partition_prompt)
        self.assertIn('"format": "tiff"', partition_prompt)
        self.assertNotIn(neighbor, partition_prompt)
        for prompt in prompts:
            self.assertNotIn("neighbor fixture", prompt)
            self.assertNotIn("fixture-batch", prompt)
            self.assertNotIn(private, prompt)
            self.assertNotIn("other-owner fixture", prompt)

    def test_curator_withholds_structured_fields_with_legacy_secret(self):
        content = "Aster Observatory stores plate scans and field notes."
        parent = self.store.add_fact(content, entity="Aster Observatory", ctx=self.ctx, now=self.now)["id"]

        fake_key = "sk-" + "synthetic-test-value-1234567890"
        cases = [("Access PIN", 9462), ("κωδικός", 9462), ("κωδικός πρόσβασης", 9462), ("value", fake_key)]
        for field_name, secret in cases:
            with self.subTest(field_name=field_name):
                fields = {"scans": [{field_name: secret}]}
                rejected = self.store.add_fact(content, structured_value=fields, ctx=self.ctx, now=self.now)
                self.assertEqual(rejected.get("reason"), "secret_detected")
                # Insert an old row into the temporary fixture database, bypassing current write checks.
                self.store._conn.execute("UPDATE facts SET structured_value_json = ? WHERE id = ?",
                                         (json.dumps(fields), parent))
                prompts = []

                def judge(_system_prompt, user_prompt):
                    prompts.append(user_prompt)
                    return json.dumps({"ops": [{"action": "SPLIT_UPDATE", "replaces_id": parent,
                                                 "replacement_facts": [{"content": "Aster keeps plate scans."},
                                                                       {"content": "Aster keeps field notes."}]}]})

                curator = AstakosCurator(self.store, llm_fn=judge)
                result = curator.curate_turn("Separate the plate scans and field notes at Aster Observatory.",
                                             ctx=self.ctx, now=self.now)
                prompt, = prompts
                self.assertIn(parent, prompt)
                self.assertNotIn(str(secret), prompt)
                self.assertNotIn('"structured_value"', prompt)
                self.assertEqual(result["results"][0]["reason"], "split_requires_structured_partition")
                single = self.store.split_update_fact(parent, [{"content": "Aster keeps both records."}],
                                                      ctx=self.ctx, now=self.now)
                self.assertEqual(single.get("reason"), "secret_detected")

    def test_merge_keeps_complementary_fields_and_only_supported_edges(self):
        a = self.store.add_fact(
            "Aster Observatory stores plate scans at Nimbus Archive.", entity="Aster Observatory", aliases=["Plate Annex"],
            structured_value={"storage": {"scans": "tiff"}}, state_markers=["catalogued"],
            verification_state="verified", confidence=0.82, provenance_source="catalog", provenance_ref="record-34",
            relationships=[{"predicate": "archives_at", "object": "Nimbus Archive", "confidence": 0.79}],
            now=self.now,
        )["id"]
        b = self.store.add_fact(
            "Aster Observatory keeps bound field notes.", entity="Aster Observatory", aliases=["Aster Yard"],
            structured_value={"storage": {"notes": "bound"}}, state_markers=["indexed"],
            verification_state="assistant_inferred", confidence=0.61, provenance_source="survey", provenance_ref="survey-7",
            relationships=[{"predicate": "maintained_by", "object": "Fern Society"}], now=self.now,
        )["id"]
        result = self.store.merge_facts([b, a], "Aster Observatory stores plate scans at Nimbus Archive. "
                                        "Aster Observatory keeps bound notes.", ctx=self.ctx,
                                        aliases=["Aster Site"], now=self.now)
        self.assertEqual(result["status"], "merged")
        merged, = self.store.list_active(ctx=self.ctx, now=self.now)
        self.assertEqual(merged["structured_value"], {"storage": {"scans": "tiff", "notes": "bound"}})
        self.assertEqual(set(merged["state_markers"]), {"catalogued", "indexed"})
        self.assertEqual((merged["verification_state"], merged["confidence"]), ("assistant_inferred", 0.61))
        self.assertEqual(merged["owner_user_id"], "")
        self.assertEqual(merged["merged_from"], [b, a])
        self.assertEqual(merged["provenance_ref"], f"{b},{a}")
        old = {f["id"]: f for f in self.store.history()}
        for fid, source, ref in [(a, "catalog", "record-34"), (b, "survey", "survey-7")]:
            self.assertEqual(old[fid]["superseded_by_ids"], [merged["id"]])
            self.assertEqual((old[fid]["provenance_source"], old[fid]["provenance_ref"]), (source, ref))
        aliases = self.store.active_entities_and_aliases(now=self.now)[0]
        self.assertTrue({"plate annex", "aster yard", "aster site"} <= aliases)
        rows = self.store._conn.execute("SELECT source_fact_id, predicate, status FROM entity_relationships").fetchall()
        self.assertEqual({(r["source_fact_id"], r["predicate"], r["status"]) for r in rows}, {
            (a, "archives_at", "superseded"), (b, "maintained_by", "superseded"),
            (merged["id"], "archives_at", "active"),
        })

    def test_merge_compatibility_is_not_granted_by_output_label(self):
        a = self.store.add_fact("Fern keeps a paper ledger.", now=self.now)["id"]
        b = self.store.add_fact("Nimbus migrates to fiber.", now=self.now)["id"]
        result = self.store.merge_facts([a, b], "Combined records.", entity="Fictional Catalog", now=self.now)
        self.assertEqual(result.get("reason"), "unrelated_sources_in_merge")
        self.assertEqual({f["id"] for f in self.store.list_active(now=self.now)}, {a, b})

    def test_merge_rejects_conflicting_nested_values(self):
        a, b = [self.store.add_fact(
            f"Nimbus lists route {route}.", entity="Nimbus", structured_value={"routing": {"route": route}}, now=self.now,
        )["id"] for route in ("oak", "fern")]
        result = self.store.merge_facts([a, b], "Nimbus lists a route.", now=self.now)
        self.assertEqual(result["reason"], "conflicting_structured_values_in_merge")
        self.assertEqual({f["id"] for f in self.store.list_active(now=self.now)}, {a, b})

    def test_merge_cannot_mix_migration_batch_with_existing_memory(self):
        a = self.store.add_fact('Nimbus lists the timetable.', entity='Nimbus', now=self.now)['id']
        b = self.store.add_fact('Nimbus provides checklist templates.', entity='Nimbus', now=self.now,
                                 source='migration', structured_value={'migration_batch_id':'fixture-batch'})['id']
        result = self.store.merge_facts([a,b], 'Nimbus provides timetables and templates.', now=self.now)
        self.assertEqual('mixed_migration_batches_in_merge', result['reason'])
        self.assertEqual({a,b}, {r['id'] for r in self.store.list_active(now=self.now)})

    def test_merge_will_not_retire_shared_rows_into_an_owned_fact(self):
        a = self.store.add_fact("Nimbus has a printed schedule.", entity="Nimbus", now=self.now)["id"]
        b = self.store.add_fact("Nimbus has a route map.", entity="Nimbus", ctx=self.ctx, now=self.now)["id"]
        result = self.store.merge_facts([a, b], "Nimbus has a schedule and route map.", ctx=self.ctx, now=self.now)
        self.assertEqual(result.get("reason"), "mixed_owners_in_merge")
        self.assertEqual({f["id"] for f in self.store.list_active(ctx=self.ctx, now=self.now)}, {a, b})

    def test_mutations_require_verified_source_channel(self):
        verified = replace(self.ctx, verified_channel="telegram")
        unverified = replace(self.ctx, origin_channel="telegram")
        a, b = [self.store.add_fact(
            text, entity="Juniper Guild", applicable_channel="telegram", ctx=verified, now=self.now,
        )["id"] for text in ("Juniper Guild keeps a roster.", "Juniper Guild keeps a charter.")]
        self.assertEqual(self.store.split_update_fact(a, [{"content": "New roster."}], ctx=unverified,
                                                       now=self.now).get("reason"), "source_channel_denied")
        self.assertEqual(self.store.merge_facts([a, b], "Juniper Guild keeps a roster and charter.", ctx=unverified,
                                               now=self.now).get("reason"), "source_channel_denied")
        self.assertFalse(self.store.forget_fact(b, ctx=unverified, now=self.now))
        self.assertEqual({f["id"] for f in self.store.list_active(ctx=verified, now=self.now)}, {a, b})
        result = self.store.merge_facts([a, b], "Juniper Guild keeps a roster and charter.", ctx=verified, now=self.now)
        self.assertEqual(result["status"], "merged")
        self.assertEqual(self.store.list_active(ctx=unverified, now=self.now), [])
        self.assertTrue(self.store.forget_fact(result["id"], ctx=verified, now=self.now))

    def test_expired_parent_cannot_be_split(self):
        end = self.now + timedelta(hours=1)
        old = self.store.add_fact("Juniper Lab is running on reserve power.", now=self.now, valid_until=end.isoformat())["id"]
        result = self.store.split_update_fact(old, [{"content": "Juniper Lab uses reserve power."}], now=end)
        self.assertEqual(result.get("reason"), "parent_not_active")
        self.assertEqual(self.store.list_active(now=end), [])
        self.assertEqual([f["id"] for f in self.store.history()], [old])

    def test_split_requires_deliberate_placement_of_relationships(self):
        parent = self.store.add_fact(
            "Juniper Guild keeps rosters in Nimbus Archive and maintains its charter.", entity="Juniper Guild",
            relationships=[{"predicate": "archives_at", "object": "Nimbus Archive"}], now=self.now,
        )["id"]
        children: list[dict[str, Any]] = [{"content": "Juniper Guild keeps rosters in Nimbus Archive."},
                                          {"content": "Juniper Guild maintains a charter."}]
        self.assertEqual(self.store.split_update_fact(parent, children, now=self.now).get("reason"),
                         "split_requires_relationship_assignment")
        children[0]["relationships"] = [{"predicate": "archives_at", "object": "Nimbus Archive"}]
        result = self.store.split_update_fact(parent, children, now=self.now)
        self.assertEqual(result["status"], "split_updated")
        edges = self.store._conn.execute("SELECT source_fact_id, status FROM entity_relationships").fetchall()
        self.assertEqual({tuple(row) for row in edges}, {(parent, "superseded"), (result["new_ids"][0], "active")})

    def test_merge_cannot_mix_unrestricted_and_channel_limited_sources(self):
        verified = replace(self.ctx, verified_channel="telegram")
        a = self.store.add_fact("Nimbus has a printed schedule.", entity="Nimbus", ctx=verified, now=self.now)["id"]
        b = self.store.add_fact("Nimbus has a route map.", entity="Nimbus", ctx=verified,
                                applicable_channel="telegram", now=self.now)["id"]
        result = self.store.merge_facts([a, b], "Nimbus has a schedule and route map.", ctx=verified, now=self.now)
        self.assertEqual(result.get("reason"), "conflicting_applicable_channels")
        self.assertEqual({f["id"] for f in self.store.list_active(ctx=verified, now=self.now)}, {a, b})

    def test_merge_rejects_numeric_conflicts_for_same_entity_attribute(self):
        a, b = [self.store.add_fact(f"Nimbus uses port {port}.", entity="Nimbus", attribute="port", now=self.now)["id"]
                for port in (7443, 8443)]
        result = self.store.merge_facts([a, b], "Nimbus uses a port.", now=self.now)
        self.assertEqual(result.get("reason"), "conflicting_comparison_signals_in_merge")
        self.assertEqual({f["id"] for f in self.store.list_active(now=self.now)}, {a, b})

    def test_merge_does_not_collapse_preference_into_fact(self):
        a = self.store.add_fact("Nimbus has a printed schedule.", entity="Nimbus", now=self.now)["id"]
        b = self.store.add_fact("Nimbus members prefer a route map.", entity="Nimbus", memory_type="preference",
                                now=self.now)["id"]
        result = self.store.merge_facts([a, b], "Nimbus has a schedule and route map.", now=self.now)
        self.assertEqual(result.get("reason"), "mixed_memory_types_in_merge")
        self.assertEqual({f["id"] for f in self.store.list_active(now=self.now)}, {a, b})

    def test_stale_candidate_cannot_bridge_via_another_current_fact(self):
        end = self.now + timedelta(hours=1)
        anchor = self.store.add_fact("Juniper Lab hosts the optics unit.", entity="Juniper Lab",
                                     valid_until=end.isoformat(), aliases=["Expired Annex"], now=self.now)["id"]
        self.store.add_fact("Juniper Lab routes data to Nimbus Archive.", entity="Juniper Lab", now=self.now,
                            relationships=[{"predicate": "archives_at", "object": "Nimbus Archive"}])
        self.store.add_fact("Nimbus Archive uses a paper index.", entity="Nimbus Archive", now=self.now)
        candidate = next(row for row in self.store.list_active(now=self.now) if row["id"] == anchor)
        candidate["fts_rank"] = 0
        self.assertIn("expired annex", self.store.active_entities_and_aliases(now=self.now)[0])
        self.assertNotIn("expired annex", self.store.active_entities_and_aliases(now=end)[0])
        self.assertEqual(self.store.expand_structured_relationships("Juniper Lab", [candidate], now=end), [])
        self.assertTrue(self.store.forget_fact(anchor, now=end))
        self.assertNotIn(anchor, {f["id"] for f in self.store.history()})
        self.assertEqual(self.store.expand_structured_relationships("Juniper Lab", [candidate], now=self.now), [])

    def test_expired_rows_do_not_crowd_out_fts_current_candidates(self):
        exp = (self.now + timedelta(hours=1)).isoformat()
        self.store.add_fact("Nimbus optics index", valid_until=exp, now=self.now)
        live = self.store.add_fact("Old brass instruments for the Nimbus optics index are boxed and catalogued.",
                                   now=self.now)["id"]
        facts, _ = self.store.search_active("Nimbus optics index", now=self.now + timedelta(hours=1))
        self.assertEqual([(f["id"], f["fts_rank"]) for f in facts], [(live, 0)])

    def test_scoped_maintenance_respects_verified_channel(self):
        verified = replace(self.ctx, verified_channel="telegram")
        old = self.store.add_fact("Nimbus Archive uses a fiche index.", importance=0.1, ctx=verified,
                                  applicable_channel="telegram", now=self.now)["id"]
        later = self.now + timedelta(days=31)
        self.assertEqual(self.store.archive_stale_facts(ctx=self.ctx, now=later)["archived_ids"], [])
        self.assertEqual(self.store.archive_stale_facts(ctx=verified, now=later)["archived_ids"], [old])
        self.assertTrue(self.store.forget_fact(old, ctx=verified, now=later))
        later += timedelta(days=31)
        self.assertEqual(self.store.purge_forgotten_facts(ctx=self.ctx, explicit_confirm=True, now=later)["purged_count"], 0)
        self.assertEqual(self.store.purge_forgotten_facts(ctx=verified, explicit_confirm=True, now=later)["purged_count"], 1)

    def test_merge_busy_retry_rolls_back_first_attempt_and_replay_does_not_duplicate(self):
        a = self.store.add_fact("Nimbus has a printed schedule.", entity="Nimbus", now=self.now)["id"]
        b = self.store.add_fact("Nimbus has a route map.", entity="Nimbus", now=self.now)["id"]
        attempts = 0

        def lock_once(operation):
            nonlocal attempts
            if operation == "merge_facts":
                attempts += 1
                if attempts == 1:
                    raise sqlite3.OperationalError("database is locked")

        self.store._fault_hook = lock_once
        content = "Nimbus has a schedule and route map."
        result = self.store.merge_facts([b, a], content, now=self.now)
        self.store._fault_hook = None
        self.assertEqual((attempts, result["status"]), (2, "merged"))
        self.assertEqual(self.store.merge_facts([b, a], content, now=self.now)["status"], "rejected")
        self.assertEqual([f["id"] for f in self.store.list_active(now=self.now)], [result["id"]])
        self.assertEqual({f["id"] for f in self.store.history()}, {a, b, result["id"]})
        self.assertEqual([row["target_id"] for row in self.store.curator_log_entries()
                          if row["action"] == "MERGE"], [result["id"]])

    def test_curator_merge_inherits_omitted_visibility_and_applies_structured_fields(self):
        a = self.store.add_fact("Nimbus has a printed schedule.", entity="Nimbus", visibility="session",
                                ctx=self.ctx, now=self.now)["id"]
        b = self.store.add_fact("Nimbus has a route map.", entity="Nimbus", visibility="session",
                                ctx=self.ctx, now=self.now)["id"]
        response = {"ops": [{"action": "MERGE", "source_ids": [a, b],
                             "content": "Nimbus has a printed schedule and route map.",
                             "structured_value": {"schedule": "printed", "map": "available"}}]}
        curator = AstakosCurator(self.store, llm_fn=lambda *_: json.dumps(response))
        result = curator.curate_turn("Please consolidate the Nimbus schedule and route map records.",
                                     ctx=self.ctx, now=self.now)
        self.assertEqual(result["results"][0]["status"], "merged")
        merged, = self.store.list_active(ctx=self.ctx, now=self.now)
        self.assertEqual((merged["visibility"], merged["session_id"]), ("session", self.ctx.session_id))
        self.assertEqual(merged["structured_value"], {"schedule": "printed", "map": "available"})
        self.assertEqual(self.store.list_active(ctx=replace(self.ctx, session_id="other"), now=self.now), [])

    def test_expired_edge_is_not_counted_as_active(self):
        fact = self.store.add_fact("Nimbus routes data to Fern.", entity="Nimbus",
                                   valid_until=(self.now + timedelta(hours=1)).isoformat(), now=self.now,
                                   relationships=[{"predicate": "routes_to", "object": "Fern"}])["id"]
        end = self.now + timedelta(hours=1)
        self.store.mark_recalled([fact], now=end)
        self.assertEqual(self.store.history()[0]["recall_count"], 0)
        self.assertEqual(self.store.get_diagnostics(now=end)["relationship_counts_by_status"], {"expired": 1})
