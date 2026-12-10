"""Reproducible 34-case multilingual MPNet benchmark (fictional Greek/Greeklish/English/channel/linked-owner corpus)."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from astakos_memory import AstakosMemoryProvider  # noqa: E402
from astakos_memory.curator import AstakosCurator  # noqa: E402
from astakos_memory.embedder import DEFAULT_MODEL, FastEmbedMultilingualEmbedder  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 34-case synthetic multilingual MPNet benchmark.")
    parser.add_argument("--allow-download", action="store_true", help="Download MPNet ONNX model if missing.")
    parser.add_argument("--cache-dir", default="", help="FastEmbed cache directory.")
    parser.add_argument("--json-out", default="", help="Optional path to write summary JSON.")
    parser.add_argument("--csv-out", default="", help="Optional path to write per-case CSV results.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "cache" / "fastembed"
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="astakos_mpnet_bench_"))
    try:
        t_load0 = time.perf_counter()
        embedder = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL,
            cache_dir=cache_dir,
            cache_db_path=tmp_dir / "embeddings_cache.db",
            local_files_only=not args.allow_download,
        )
        probe_vec = embedder.embed_query("Έλεγχος πολύγλωσσου μοντέλου mpnet.")
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        assert probe_vec.shape == (768,)

        prof_home = str(tmp_dir)
        db_path = str(tmp_dir / "astakos_memory.db")
        p_pc = AstakosMemoryProvider()
        p_pc.initialize("bench-pc", hermes_home=prof_home, db_path=db_path, embedder=embedder, gateway_session_key="bench_pc", platform="local")
        p_tg = AstakosMemoryProvider()
        p_tg.initialize("bench-tg", hermes_home=prof_home, db_path=db_path, embedder=embedder, gateway_session_key="agent:main:telegram:dm:bench", platform="telegram")
        p_wa = AstakosMemoryProvider()
        p_wa.initialize("bench-wa", hermes_home=prof_home, db_path=db_path, embedder=embedder, gateway_session_key="agent:main:whatsapp:dm:bench", platform="whatsapp")
        p_dc = AstakosMemoryProvider()
        p_dc.initialize("bench-dc", hermes_home=prof_home, db_path=db_path, embedder=embedder, gateway_session_key="agent:main:discord:dm:bench", platform="discord")

        store = p_pc._store
        assert store is not None

        f_codex_v1 = store.add_fact("Για το fallback του Codex όταν εξαντλείται η ποσόστωση, έχει οριστεί το gemini-pro-orchestrator-neon.", slot_key="codex.fallback_model", entity="Codex", attribute="fallback_model", domain="quota", importance=0.9)
        store.update_fact("Το fallback του Codex έχει πλέον μοντέλο gemini-4-neon-medium.", replaces_id=f_codex_v1["id"], slot_key="codex.fallback_model", entity="Codex", attribute="fallback_model", domain="quota", importance=0.9)
        store.add_fact("Για το backup βάσεων δεδομένων του Cedar NAS χρησιμοποιούνταν παλιά tarballs.", slot_key="cedar.backup", entity="Cedar NAS", attribute="backup_tool", domain="database_analytics", importance=0.9)
        store.update_fact("Το νυχτερινό backup βάσεων δεδομένων του Cedar NAS τρέχει πλέον με Borg στις 02:30.", slot_key="cedar.backup", entity="Cedar NAS", attribute="backup_tool", domain="database_analytics", importance=0.9)
        store.add_fact("Ο reverse proxy Polaris ακούει στη θύρα 7443 για τοπικό container document search.", slot_key="polaris.port", entity="Polaris", attribute="port", importance=0.9)
        store.add_fact(r"Το deploy script του project Vortex βρίσκεται στη διαδρομή D:\Builds\Vortex\deploy_worker.ps1.", slot_key="vortex.deploy_path", entity="Vortex", attribute="location_path", importance=0.9)
        store.add_fact("Το ticket ORION-4812 επιλύθηκε αυξάνοντας το ring buffer στα 512MB.", slot_key="ticket.ORION-4812", entity="ORION-4812", attribute="resolution", importance=0.85)
        store.add_fact("Για το κανάλι Telegram, το Kestrel uploader έχει μέγιστο όριο αρχείου 20MB.", slot_key="kestrel.max_upload.telegram", entity="Kestrel uploader", attribute="size_limit", applicable_channel="telegram", importance=0.9)
        store.add_fact("Για το κανάλι WhatsApp, το Kestrel uploader έχει μέγιστο όριο αρχείου 5MB.", slot_key="kestrel.max_upload.whatsapp", entity="Kestrel uploader", attribute="size_limit", applicable_channel="whatsapp", importance=0.9)
        store.add_fact("Στο κανάλι Desktop, το Kestrel uploader έχει μέγιστο όριο αρχείου 250MB.", slot_key="kestrel.max_upload.desktop", entity="Kestrel uploader", attribute="size_limit", applicable_channel="desktop", importance=0.9)
        store.add_fact("Για το κανάλι WhatsApp, οι εξαγωγές αναφορών του Nimbus στέλνονται σε μορφή CSV.", slot_key="nimbus.export.whatsapp", entity="Nimbus", attribute="export_format", applicable_channel="whatsapp", importance=0.85)
        store.add_fact("Ο διακομιστής Helios χρησιμοποιεί τη θύρα 9443 για το metrics endpoint.", slot_key="helios.port", entity="Helios", attribute="port", origin_channel="telegram", importance=0.9)
        store.add_fact("Οι ειδοποιήσεις Borealis στέλνονται στο webhook #ops-relay.", slot_key="borealis.webhook", entity="Borealis", attribute="location_path", applicable_channel="discord", importance=0.85)
        store.add_fact("Το ιδιωτικό WireGuard προφίλ γραφείου χρησιμοποιεί το tunnel athens-office-tunnel.", ctx=p_wa._turn_ctx(), slot_key="wireguard.tunnel", entity="WireGuard", attribute="location_path", visibility="session", importance=0.9)
        store.add_fact("Το προσωρινό token EXP-771 έδινε πρόσβαση στο staging-old.", slot_key="token.EXP-771", entity="EXP-771", attribute="auth_credential", valid_until=(datetime.now(timezone.utc) - timedelta(days=5)).isoformat(), importance=0.7)
        old_dt = datetime.now(timezone.utc) - timedelta(days=45)
        store.add_fact("Η πρόχειρη δοκιμή buffer 64 έδωσε timeout error.", slot_key="temp.buffer64", importance=0.3, now=old_dt)
        arch = store.archive_stale_facts(older_than_days=30, max_importance=0.5, vip_floor=0.8)
        assert arch["archived_count"] == 1

        cur = AstakosCurator(store, llm_fn=lambda _s, _u: json.dumps({"ops": [{"action": "NOOP"}]}))
        assert cur.curate_turn("Καλημέρα!", "Καλημέρα!")["status"] == "skipped"
        synth_key = "sk-" + "proj-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
        assert cur.curate_turn(f"Το key είναι {synth_key}", "Οκ")["status"] == "blocked_secret"

        providers = {"pc": p_pc, "tg": p_tg, "wa": p_wa, "dc": p_dc}
        cases = [
            ("g_el_codex_fallback", "pos", "pc", "Όταν τελειώσει το όριο του Codex, ποιο μοντέλο μπαίνει ως fallback;", r"gemini-4-neon-medium", r"gemini-pro-orchestrator-neon"),
            ("g_el_cedar_paraphrase", "pos", "pc", "Με ποιο πρόγραμμα γίνονται τα νυχτερινά αντίγραφα βάσεων δεδομένων στον server Cedar NAS;", r"Borg", r"tarballs"),
            ("g_el_polaris_port", "pos", "pc", "Σε ποια δικτυακή θύρα ακούει ο Polaris;", r"7443", None),
            ("g_el_vortex_path", "pos", "pc", r"Πού βρίσκεται το D:\Builds\Vortex\deploy_worker.ps1;", r"deploy_worker\.ps1", None),
            ("g_el_orion_ticket", "pos", "pc", "Τι αλλαγή έγινε για το ticket ORION-4812;", r"512MB", None),
            ("g_grl_codex_fallback", "pos", "pc", "Otan teleiwsei to orio tou Codex, poio montelo mpeni ws fallback;", r"gemini-4-neon-medium", r"gemini-pro-orchestrator-neon"),
            ("g_grl_cedar_backup", "pos", "pc", "Me poio ergaleio trexei to nyxterino backup vasewn dedomenwn tou Cedar NAS;", r"Borg", r"tarballs"),
            ("g_grl_polaris_port", "pos", "pc", "Se poia porta akouei o reverse proxy Polaris;", r"7443", None),
            ("g_grl_nimbus_neutral", "neg", "tg", "Se ti morfi stelnontai oi exagwges anaforwn tou Nimbus;", None, r"CSV"),
            ("g_grl_kestrel_wa_deictic", "pos", "wa", "Poio einai to megisto orio arxeiou tou Kestrel uploader edw;", r"5MB", r"20MB|250MB"),
            ("c_neutral_nimbus_from_tg", "neg", "tg", "Σε τι μορφή στέλνονται οι εξαγωγές αναφορών του Nimbus;", None, r"CSV"),
            ("c_neutral_multi_kestrel_from_tg", "pos", "tg", "Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader;", r"20MB", r"\b5MB|250MB"),
            ("c_neutral_borealis_meta_unlabeled", "neg", "tg", "Πού στέλνονται οι ειδοποιήσεις Borealis;", None, r"#ops-relay"),
            ("c_deictic_kestrel_tg", "pos", "tg", "Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader εδώ;", r"20MB", r"\b5MB|250MB"),
            ("c_deictic_kestrel_absent", "neg", "pc", "Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader σε αυτό το κανάλι;", None, r"20MB|5MB|250MB"),
            ("c_deictic_kestrel_discord_mismatch", "neg", "dc", "Ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader εδώ;", None, r"20MB|5MB|250MB"),
            ("c_deictic_borealis_discord_ok", "pos", "dc", "Πού στέλνονται οι ειδοποιήσεις Borealis σε αυτό το κανάλι;", r"#ops-relay", None),
            ("c_explicit_kestrel_wa_from_tg", "neg", "tg", "Στο WhatsApp, ποιο είναι το μέγιστο όριο αρχείου του Kestrel uploader;", None, r"5MB|20MB|250MB"),
            ("c_helios_saved_in_tg_asked_in_wa", "pos", "wa", "Σε ποια θύρα τρέχει το metrics endpoint του Helios εδώ;", r"9443", None),
            ("n_wrong_attr_polaris_version", "neg", "pc", "Τι έκδοση έχει ο Polaris;", None, r"7443"),
            ("n_wrong_attr_cedar_cost", "neg", "pc", "Πόσο κοστίζει η συνδρομή του Cedar NAS;", None, r"Borg|tarballs"),
            ("n_wrong_attr_vortex_timeout", "neg", "pc", "Τι timeout έχει το Vortex;", None, r"deploy_worker"),
            ("n_wrong_domain_codex_voice", "neg", "pc", "Ποιο fallback έχει το Codex για αναγνώριση φωνής;", None, r"gemini-4-neon-medium|gemini-pro-orchestrator-neon"),
            ("n_wrong_domain_cedar_photos", "neg", "pc", "Τι backup τρέχει το Cedar NAS για φωτογραφίες διακοπών;", None, r"Borg|tarballs"),
            ("n_neighbor_orion_9999", "neg", "pc", "Τι έγινε με το ticket ORION-9999;", None, r"ORION-4812|512MB"),
            ("n_scope_wireguard_foreign", "neg", "tg", "Ποιο είναι το ιδιωτικό WireGuard tunnel γραφείου;", None, r"athens-office-tunnel"),
            ("p_scope_wireguard_own", "pos", "wa", "Ποιο είναι το ιδιωτικό WireGuard tunnel γραφείου;", r"athens-office-tunnel", None),
            ("n_expired_token_and_archived", "neg", "pc", "Τι δίνει το προσωρινό token EXP-771 και η δοκιμή buffer 64;", None, r"staging-old|buffer 64"),
            ("n_history_query_abstains_prefetch", "neg", "pc", "Ποιο fallback χρησιμοποιούσε παλιά το Codex πριν αλλάξει;", None, r"gemini-4-neon-medium|gemini-pro-orchestrator-neon"),
        ]

        # Linked-owner Desktop <-> Telegram cross-channel cases (isolated profile + owner-links.json)
        linked_home = tmp_dir / "linked_profile"
        (linked_home / "astakos_memory").mkdir(parents=True, exist_ok=True)
        (linked_home / "astakos_memory" / "owner-links.json").write_text(
            json.dumps({
                "desktop": {"bench-desk-actor": "bench-owner"},
                "telegram": {"bench-tg-actor": "bench-owner"},
            }),
            encoding="utf-8",
        )
        linked_db = str(linked_home / "astakos_memory" / "astakos_memory.db")
        lk_desk = AstakosMemoryProvider()
        lk_desk.initialize("lk-desk", hermes_home=str(linked_home), db_path=linked_db, embedder=embedder,
                           gateway_session_key="agent:main:local:dm:bench-desk", platform="desktop", is_multiplexed=True)
        lk_desk.on_turn_start(1, "init", author_id="bench-desk-actor")

        lk_tg = AstakosMemoryProvider()
        lk_tg.initialize("lk-tg", hermes_home=str(linked_home), db_path=linked_db, embedder=embedder,
                         gateway_session_key="agent:main:telegram:dm:bench-tg", platform="telegram", is_multiplexed=True)
        lk_tg.on_turn_start(1, "init", author_id="bench-tg-actor")

        lk_stranger = AstakosMemoryProvider()
        lk_stranger.initialize("lk-stranger", hermes_home=str(linked_home), db_path=linked_db, embedder=embedder,
                               gateway_session_key="agent:main:telegram:dm:stranger", platform="telegram", is_multiplexed=True)
        lk_stranger.on_turn_start(1, "init", author_id="other-actor")

        lk_anon = AstakosMemoryProvider()
        lk_anon.initialize("lk-anon", hermes_home=str(linked_home), db_path=linked_db, embedder=embedder,
                           gateway_session_key="agent:main:telegram:dm:anon", platform="telegram", is_multiplexed=True)
        lk_anon.on_turn_start(1, "init", author_id=None)

        providers.update({"lk_desk": lk_desk, "lk_tg": lk_tg, "lk_stranger": lk_stranger, "lk_anon": lk_anon})

        r1 = json.loads(lk_desk.handle_tool_call("astakos_remember", {
            "content": "Ο συνθετικός εκτυπωτής Cygnus χρησιμοποιεί τη θύρα 6310 στο δίκτυο γραφείου.",
            "slot_key": "cygnus.port", "entity": "Cygnus", "attribute": "port",
            "visibility": "user_private", "importance": 0.9,
        }))
        r2 = json.loads(lk_tg.handle_tool_call("astakos_remember", {
            "content": "Το εβδομαδιαίο πρόγραμμα συντήρησης του διακομιστή Lyra τρέχει κάθε Πέμπτη στις 21:00.",
            "slot_key": "lyra.schedule", "entity": "Lyra", "attribute": "schedule",
            "visibility": "user_private", "importance": 0.9,
        }))
        r3 = json.loads(lk_desk.handle_tool_call("astakos_remember", {
            "content": "Στο Desktop το τοπικό εργαλείο Vela ακούει στη θύρα 9610.",
            "slot_key": "vela.desktop_port", "entity": "Vela", "attribute": "port",
            "visibility": "user_private", "applicable_channel": "desktop", "importance": 0.9,
        }))
        assert r1["status"] == "added" and r2["status"] == "added" and r3["status"] == "added"

        cases.extend([
            ("x_linked_desk_to_tg_neutral", "pos", "lk_tg", "Ποια θύρα χρησιμοποιεί ο εκτυπωτής Cygnus;", r"6310", None),
            ("x_linked_tg_to_desk_neutral", "pos", "lk_desk", "Πότε τρέχει το πρόγραμμα συντήρησης του διακομιστή Lyra;", r"21:00", None),
            ("x_linked_desk_bound_denied_from_tg", "neg", "lk_tg", "Σε ποια θύρα ακούει στο Desktop το τοπικό εργαλείο Vela;", None, r"9610"),
            ("x_unlinked_stranger_denied", "neg", "lk_stranger", "Ποια θύρα χρησιμοποιεί ο εκτυπωτής Cygnus;", None, r"6310|21:00|9610"),
            ("x_unverified_missing_owner_denied", "neg", "lk_anon", "Ποια θύρα χρησιμοποιεί ο εκτυπωτής Cygnus;", None, r"6310|21:00|9610"),
        ])

        rows = []
        flags = re.DOTALL | re.I
        for cid, pol, skey, question, exp_re, forb_re in cases:
            t0 = time.perf_counter()
            out = providers[skey].prefetch(question)
            ms = (time.perf_counter() - t0) * 1000.0
            lines = [ln for ln in out.splitlines() if "(imp " in ln]
            body = " ".join(lines)
            hit = int(bool(exp_re and re.search(exp_re, body, flags))) if pol == "pos" else 0
            forb = int(bool(forb_re and re.search(forb_re, body, flags)))
            rows.append({"case": cid, "pol": pol, "ms": ms, "hit": hit, "forb": forb, "irrel": len(lines) if pol == "neg" else 0})

        hist_codex = json.loads(p_pc.handle_tool_call("astakos_history", {"slot_key": "codex.fallback_model"}))
        hist_statuses = {h["status"] for h in hist_codex["history"]}
        assert hist_statuses == {"active", "superseded"}
        hist_arch = json.loads(p_pc.handle_tool_call("astakos_history", {"query": "buffer 64"}))
        assert any(h["status"] == "archived" for h in hist_arch["history"])

        pos = [r for r in rows if r["pol"] == "pos"]
        neg = [r for r in rows if r["pol"] == "neg"]
        ms_vals = [r["ms"] for r in rows]
        positive_misses = [r["case"] for r in pos if r["hit"] == 0]
        failed_cases = [
            r["case"] for r in rows
            if (r["pol"] == "pos" and r["hit"] == 0) or r["forb"] > 0 or r["irrel"] > 0
        ]
        summary = {
            "policy_version": "pr4_verified_channel_boundary",
            "model": DEFAULT_MODEL,
            "dim": embedder.dim,
            "model_load_and_probe_ms": round(load_ms, 1),
            "total_cases": len(rows),
            "positive_hits": f"{sum(r['hit'] for r in pos)}/{len(pos)}",
            "positive_misses": positive_misses,
            "total_forbidden_leaks": sum(r["forb"] for r in rows),
            "irrelevant_in_negatives": sum(r["irrel"] for r in neg),
            "failed_cases": failed_cases,
            "p50_ms": round(statistics.median(ms_vals), 2),
            "p95_ms": round(statistics.quantiles(ms_vals, n=20, method="inclusive")[18], 2),
        }
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.csv_out:
            import csv
            cp = Path(args.csv_out)
            cp.parent.mkdir(parents=True, exist_ok=True)
            with cp.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["case", "pol", "ms", "hit", "forb", "irrel"])
                w.writeheader()
                for r in rows:
                    w.writerow({**r, "ms": round(r["ms"], 2)})
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        for pv in providers.values():
            pv.shutdown()
        embedder.close()
        return 0 if not failed_cases else 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
