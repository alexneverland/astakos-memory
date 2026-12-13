# Contextual replies to delivered Bridge reminders

Astakos Memory optionally correlates the immediately preceding plain assistant
message in the Hermes-supplied transcript with a successful local Bridge delivery
receipt, under a verified linked Telegram direct-chat actor, profile, owner and
recipient. Only a unique recent (24-hour) exact normalized message match under
240 characters is eligible. The Bridge journal is opened read-only, with a
bounded timeout, and no new DB is created. Missing, stale, incompatible,
ambiguous and failed receipts fall back to ordinary curation. This is contextual
correlation, not cryptographic proof of a Telegram reply. Native reply-to
metadata is not required or inferred. Long/truncated messages, ambiguous
multi-item batches and other transports are not covered by this adapter.

Memory independently rechecks the active pending fact, owner, channel access,
revision and lifecycle. The fact is pinned into the existing authorized
curator shortlist even if semantic retrieval misses it. The model receives a
bounded reminder reference and the preceding message as untrusted data,
alongside the current user message. The receipt is not evidence of completion.
The existing curator semantically interprets the user's reply and can return
NOOP. No completion-word list is added. Only normal validated lifecycle
updates can affect the referenced fact, with the original episode/category and
revision checks; unrelated terminal updates, duplicate terminal ADDs and
split/merge operations are rejected in this context. No new model call is
introduced per curated turn. A previously skipped short response may now
qualify for the normal single curator invocation. Existing secret and
tool-noise screening remains in place.

Bridge and Autonomous delivery rules are unchanged. No backfill or replay of
historic messages, no live DB mutations during development, no schema migration.
Mocked semantic decisions test the pipeline, not the live model's language
accuracy. The next live reply must still be verified after deployment.
