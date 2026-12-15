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
A single reminder retains normal semantic interpretation. For a batch, an
independent deterministic selection gate requires exactly one owner-visible
member, explicitly selected in a reply header at the beginning of the message
and followed by a colon and nonempty lifecycle payload (e.g. "#2: remind me
tomorrow"). A unique complete multiword display subject or explicitly quoted
unique subject fragment may be used instead of the number. A negated marker
mentioned in free prose is not a selection. Bare confirmation, bare
rescheduling, natural-language ordinals without an explicit header, competing
explicit markers/subjects, and unverifiable labels do not select a member.
A valid header is only scope, not semantic confirmation; the existing curator
must NOOP if the payload contradicts that scope or does not establish a
lifecycle change. The post-turn adapter cannot itself issue a chat response;
the batch header shows the required selection syntax, and the owner may
restate the request when selection is unresolved.
The other members are not shortlisted. The existing semantic curator can
NOOP or issue a validated UPDATE of the selected lifecycle only; unrelated
updates, new facts, split/merge and forget are rejected. This intentionally
requires separate replies when several batch members are mentioned.
An explicit request to remind the owner again at a new time is a scheduled
owner-facing recheck (check_at), preserving the episode. Ambiguous member
selection or lifecycle intent remains NOOP. The store's existing transactional revision and authorization checks
remain in force. No completion-word list and no second intent-model invocation.
A previously skipped short response may now qualify for the ordinary curator
call; ambiguous intent must remain NOOP. This deliberately sacrifices unrelated
same-turn curation to avoid accidental lifecycle changes. Existing explicit
protected-episode commands do not gain authority over dedicated lifecycle facts
through a reminder.

Bridge uses numbered batch lines and immutable SENT-event position metadata;
Autonomous delivery rules are unchanged by this adapter. No backfill,
historical replay, live DB writes during development or schema migration.
Mocked semantic decisions test the pipeline, not live model language accuracy.
