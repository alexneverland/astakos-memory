# Contextual replies to delivered Bridge reminders

The adapter is limited to the immediately preceding plain assistant message in
the host-provided transcript of a verified linked Telegram direct chat. The
fixed Bridge notification envelope prefix identifies possible reminders, not
user intent. A recent (24-hour) numeric host timestamp is required. The local
Bridge journal is opened read-only; all scoped historical attempts overlapping
a five-second timestamp window are considered before current labels, including
uncertain or in-flight attempts. Unfinished claims are considered within a
conservative five-minute window (the companion uses 120-second leases and
transport timeout); older unfinished claims do not permanently disable
correlation. Completed or uncertain receipts still use their full historical
interval. Exactly one successful current receipt, same
fact/revision, same recipient, same latest transport ID and exact normalized
message under 240 characters are required. No historical text match alone.
The host timestamp is trusted metadata, not cryptographic or native reply-to
identity; this intentionally conservative adapter does not infer a reply-to ID.

A recognized but stale, missing, ambiguous, failed, long/truncated or
unverifiable reminder skips that curator turn. The owner can restate the
request independently. Non-reminder turns retain ordinary curation. No
automatically guessed multi-item or cross-channel mapping.

Memory independently rechecks the active pending fact, owner, channel access,
revision and lifecycle. The receipt is context, not evidence of completion.
Only the exact referenced fact is shortlisted for the existing semantic curator
call. NOOP or a normal validated UPDATE of that exact lifecycle is permitted;
unrelated updates, new facts, split/merge and forget are rejected in this
context. The store's existing transactional revision and authorization checks
remain in force. No completion-word list and no second intent-model invocation.
A previously skipped short response may now qualify for the ordinary curator
call; ambiguous intent must remain NOOP. This deliberately sacrifices unrelated
same-turn curation to avoid accidental lifecycle changes. Existing explicit
protected-episode commands do not gain authority over dedicated lifecycle facts
through a reminder.

Bridge and Autonomous delivery rules are unchanged by this adapter. No backfill,
historical replay, live DB writes during development or schema migration.
Mocked semantic decisions test the pipeline, not live model language accuracy.
