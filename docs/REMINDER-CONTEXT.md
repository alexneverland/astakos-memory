# Contextual replies to delivered Bridge reminders

The adapter is limited to the immediately preceding plain assistant message in
the host-provided transcript of a verified linked Telegram direct chat. The
fixed Bridge notification envelope prefix identifies possible reminders, not
user intent. A recent (24-hour) numeric host timestamp is required. Whenever the
projection includes a durable host message UID, the adapter independently
checks the exact active uncompacted assistant row in the same session, with
exact normalized content and no tool calls. An absent projected timestamp may
be recovered from that row; a conflicting or unverifiable UID/timestamp is
rejected rather than silently restamped. No transcript text search or guessing. Both the
host state DB and the local Bridge journal are opened read-only; all scoped historical attempts overlapping
a five-second timestamp window are considered before current labels, including
uncertain or in-flight attempts. Unfinished claims are considered within a
conservative five-minute window (the companion uses 120-second leases and
transport timeout); older unfinished claims do not permanently disable
correlation. Completed or uncertain receipts still use their full historical
interval. One successful current transport receipt is required: all its journal
members must share the same recipient, latest transport ID, finish time and
exact normalized message under 240 characters. Each member must match its
current fact/revision; at most 20 distinct members may be bound. For a batch,
the immutable SENT events must also prove a complete unique rendered order
and size, matching the numbered lines in the delivered message. Separate
sends, duplicate members, uncertain, incomplete or legacy unordered batch
evidence fail closed. No historical text match alone.
The host timestamp is trusted metadata, not cryptographic or native reply-to
identity; this intentionally conservative adapter does not infer a reply-to ID.

A recognized but stale, missing, ambiguous, failed, long/truncated or
unverifiable reminder skips that curator turn. The owner can restate the
request independently. Non-reminder turns retain ordinary curation. No guessed multi-item or cross-channel mapping.

Memory independently rechecks the active pending fact, owner, channel access,
revision and lifecycle. The receipt is context, not evidence of completion.
A single reminder retains the normal one-call curator interpretation.
For a verified batch, the curator receives only the ordered owner-visible
delivery lines, current local time and complete owner reply. It produces a
small structured decision set (member number, complete/cancel/reschedule,
precise time if applicable, and exact separate target/action/time evidence
spans from the owner reply). If there is a nonempty valid proposal, an
independent skeptical verifier reads the same input without seeing the
first proposal or the assistant reply. Both decisions must agree on the
entire set of member, action and normalized UTC time. First-pass abstention
does not spend a second call. Invalid output, disagreement, timeout or
unavailable provider cause no writes. No retries or provider fallback on
this batch path, and no subagents or tools. Model agreement is probabilistic,
not proof of correct intent.

Natural subject references, explicit ordinals, affirmative corrections and
explicit collective answers do not require command syntax. Numbered headers
remain optional and, if explicitly used, independently fence the target.
Exact evidence spans cannot split a word or reuse the same span as both
target and action. Evidence is not retained. Model outputs cannot rewrite
source prose, scope, identity, arbitrary structured fields or other metadata.
Only an agreed lifecycle patch is constructed by code; the old fact content
is retained, with its structured followup envelope authoritative for current
status. Multiple agreed members are preflighted before any write, then updated
using the existing per-fact revision CAS (not an atomic multi-fact transaction).
A concurrent change before preflight aborts the whole batch; a race during
writes can result in only a subset being committed, never a stale overwrite.

The optional batch_verifier_model setting pins a different model on the same
configured curator provider; blank inherits the curator model. No implicit
provider/model fallback is introduced. Use an explicitly supported compact
model if available. The same-model default is two independent prompts, not
two different model families.
An explicit request to remind the owner again at a new time is a scheduled
owner-facing recheck (check_at), preserving the episode. Ambiguous member
selection or lifecycle intent should cause abstention; agreement can still be wrong. The store's existing transactional revision and authorization checks
remain in force. No completion-word list. A second intent-model invocation is confined to verified batches with valid nonempty proposals.
A previously skipped short response may now qualify for the ordinary curator
call; ambiguous intent must remain NOOP. This deliberately sacrifices unrelated
same-turn curation to avoid accidental lifecycle changes. Existing explicit
protected-episode commands do not gain authority over dedicated lifecycle facts
through a reminder.

Bridge uses numbered batch lines and immutable SENT-event position metadata;
Autonomous delivery rules are unchanged by this adapter. No backfill,
historical replay, live DB writes during development or schema migration.
Mocked semantic decisions test the pipeline, not live model language accuracy. A separate bounded synthetic provider smoke test may check language handling without production writes.
