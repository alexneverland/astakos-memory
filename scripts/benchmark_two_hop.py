"""Compare bounded two-hop retrieval using only fictional facts and cached MPNet.

Run against either release checkout with --repo; no model downloads or live
Hermes data. Use the same cache and hardware, and avoid concurrent CPU loads.
"""
from pathlib import Path
import argparse
import json
import statistics
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--cache-dir", type=Path, required=True)
parser.add_argument("--rounds", type=int, default=10)
parser.add_argument("--require-all", action="store_true", help="Fail if any case misses or leaks.")
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve()))

from astakos_memory import AstakosMemoryProvider
from astakos_memory.embedder import FastEmbedMultilingualEmbedder, DEFAULT_MODEL


def main():
    with tempfile.TemporaryDirectory(prefix="astakos_twohop_bench_") as tmp:
        home = Path(tmp)
        embedder = FastEmbedMultilingualEmbedder(
            model_name=DEFAULT_MODEL, cache_dir=args.cache_dir,
            cache_db_path=home/"embeddings_cache.db", local_files_only=True,
        )
        provider = AstakosMemoryProvider()
        try:
            assert embedder.embed_query("Synthetic test warmup.").shape == (768,)
            provider.initialize("bench", hermes_home=str(home), db_path=str(home/"facts.db"),
                                embedder=embedder, user_id="synthetic-owner", platform="desktop")
            store = provider._store
            ctx = provider._turn_ctx()
            def add(text, entity, attr="", relations=(), **kw):
                result = store.add_fact(text, entity=entity, attribute=attr, ctx=ctx,
                                        relationships=relations, **kw)
                assert result["status"] == "added", result
            add("Project Vortex is hosted on Atlas.", "Vortex",
                relations=[{"predicate":"hosted_on","object":"Atlas"}])
            add("Atlas uses gateway Cedar.", "Atlas",
                relations=[{"predicate":"uses","object":"Cedar"}])
            add("Gateway Cedar SSH port is 2222.", "Cedar", "port")
            add("Project Juniper is hosted on Elm.", "Juniper",
                relations=[{"predicate":"hosted_on","object":"Elm"}])
            add("Elm SSH port is 3333.", "Elm", "port")
            add("Polaris SSH port is 7443.", "Polaris", "port")
            add("Project MentionOnly refers to Cedar.", "MentionOnly")
            # Distractors deliberately unrelated to network configuration.
            for idx in range(20):
                add(f"Orchard {idx} grows a seasonal crop of peaches.", f"Orchard {idx}")
            cases = [
                ("two_hop_en", "What SSH port is used for project Vortex?", "2222", ["3333","7443"]),
                ("two_hop_el", "\u03a3\u03b5 \u03c0\u03bf\u03b9\u03b1 \u03b8\u03cd\u03c1\u03b1 SSH \u03c3\u03c5\u03bd\u03b4\u03ad\u03bf\u03bc\u03b1\u03b9 \u03b3\u03b9\u03b1 \u03c4\u03bf Vortex;", "2222", ["3333","7443"]),
                ("two_hop_grl", "se poia thira SSH gia to project Vortex?", "2222", ["3333","7443"]),
                ("direct", "What SSH port does Polaris use?", "7443", ["2222","3333"]),
                ("one_hop", "What SSH port does project Juniper use?", "3333", ["2222","7443"]),
                ("wrong_attribute", "What is the price of Vortex?", "", ["2222","3333","7443"]),
                ("mention_only", "What SSH port is used for project MentionOnly?", "", ["2222","3333","7443"]),
                ("historical", "What SSH port did Vortex use previously?", "", ["2222","3333","7443"]),
            ]
            rows = []
            for label, query, expected, forbidden in cases:
                out = provider.prefetch(query)
                timings = []
                for _ in range(args.rounds):
                    start = time.perf_counter()
                    observed = provider.prefetch(query)
                    timings.append((time.perf_counter()-start)*1000)
                    assert observed == out, "unstable repeated recall"
                rows.append(dict(case=label, hit=expected in out if expected else not bool(out),
                                 forbidden=any(x in out for x in forbidden),
                                 evidence_lines=max(0,len(out.splitlines())-1),
                                 evidence_chain=all(x in out for x in ("Vortex is hosted on Atlas","Atlas uses gateway Cedar","2222")) if label.startswith("two_hop") else None,
                                 p50_ms=round(statistics.median(timings),3),
                                 p95_ms=round(sorted(timings)[min(len(timings)-1,int(.95*len(timings)))],3)))
            print(json.dumps(rows,ensure_ascii=True),flush=True)
            if args.require_all and any(not row["hit"] or row["forbidden"] or row["evidence_chain"] is False for row in rows):
                raise SystemExit(1)
        finally:
            provider.shutdown()
            embedder.close()


if __name__=="__main__":
    main()
