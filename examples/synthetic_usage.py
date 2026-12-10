"""Standalone synthetic usage demo for Astakos Memory (uses offline HashEmbedder and fictional data)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import shutil

from astakos_memory import AstakosMemoryProvider
from astakos_memory.embedder import HashEmbedder


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="astakos_demo_"))
    provider = AstakosMemoryProvider()
    try:
        provider.initialize(
            "demo-session",
            hermes_home=str(tmp),
            db_path=str(tmp / "astakos_memory.db"),
            embedder=HashEmbedder(),
            platform="telegram",
            user_id="demo_user",
        )
        ctx = provider._turn_ctx()
        assert provider._store is not None

        # Store atomic fictional facts and a structured 1-hop relationship
        provider._store.add_fact(
            "Το project Vortex φιλοξενείται στον server Atlas.",
            ctx=ctx,
            entity="Vortex",
            attribute="host",
            relationships=[{"subject": "Vortex", "predicate": "hosted_on", "object": "Atlas", "polarity": "positive"}],
        )
        provider._store.add_fact(
            "Ο server Atlas έχει SSH στη θύρα 2222.",
            ctx=ctx,
            slot_key="atlas.ssh",
            entity="Atlas",
            attribute="port",
        )
        provider._store.add_fact(
            "Ο Νικόλαος έχει προπόνηση ποδοσφαίρου κάθε Τετάρτη στις 18:00.",
            ctx=ctx,
            entity="Νικόλαος",
            attribute="schedule",
        )

        print("--- 1-hop bridge recall ---")
        print(provider.prefetch("Σε ποια θύρα συνδέομαι με SSH για το project Vortex;"))

        print("\n--- Greek inflection recall ---")
        print(provider.prefetch("Πότε είναι η προπόνηση ποδοσφαίρου του Νικολάου;"))
    finally:
        provider.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
