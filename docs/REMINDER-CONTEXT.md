# Contextual replies to delivered Bridge reminders

The adapter runs in a verified linked Telegram direct chat. It prefers a
native reply from the gateway's bound MessageEvent. The plugin checks the
event's chat, actor and inbound message ID against the bound turn. A native
reply can refer to an older or unmirrored Bridge delivery. To bind it, Memory
requires the exact recipient and Telegram receipt ID, the full delivered body
with its verified digest for a batch, and complete ordered membership. Partial
Telegram quotes cannot authenticate the original full body. The durable current
user row must carry the same inbound platform ID and message UID.

A turn without a native reply uses the immediately preceding plain assistant
message in the host transcript. The fixed Bridge envelope identifies possible
reminders and a recent (24-hour) numeric host timestamp is required. Whenever the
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
exact normalized message (verified via the immutable `SENT` event's
`message_sha256` digest up to 1200 characters, or exact normalized summary
under 240 characters for legacy receipts). Each member must match its
current fact/revision; at most 20 distinct members may be bound. For a batch,
the immutable SENT events must also prove a complete unique rendered order
and size, matching the numbered lines in the delivered message. Separate
sends, duplicate members, uncertain, incomplete or legacy unordered batch
evidence fail closed. No historical text match alone.
The adjacent path uses host timestamp metadata. The native path gets its ID
from the actual gateway event. Model arguments and quoted text supply no
identity or authority. A missing reply body or incompatible receipt fails
closed when the turn is recognized as referring to a reminder. A bound inbound
message in a worker that cannot expose its trusted event also fails closed.

A recognized but stale, missing, ambiguous, failed, long/truncated or
unverifiable reminder skips that curator turn. The owner can restate the
request independently. Non-reminder turns retain ordinary curation, including native Telegram swipe-replies to non-Bridge messages when `bridge.db` is genuinely absent (for example Memory-only installations or fresh profiles); recognized `Astakos · ` replies and unsafe or symlinked journal paths still fail closed. No guessed multi-item or cross-channel mapping. Verified linked WhatsApp DMs also publish an ordinary-write turn policy for paired companion interactive tools without enabling Telegram batch confirmation, explicit scheduling, or Bridge live delivery.

Memory independently rechecks the active pending fact, owner, channel access,
revision and lifecycle. The receipt is context, not evidence of completion.
A single reminder retains the normal one-call curator interpretation.
For a verified grouped reminder, the live primary agent proposes the full
change set with the memory tool astakos_confirm_batch. The plugin captures
the preceding durable assistant row at turn start, rechecks the persisted
current user row and exact receipt at tool execution, and shows a single
native Hermes clarification card using the bound form callback. There are
no auxiliary curator or verifier model calls on the batch path. Normal
primary-agent tool continuation can still require a primary model step.

Natural language is interpreted by the main model, not by keyword or
negation dictionaries. Each proposed member, action, future offset-aware ISO
time (when rescheduling), and exact source evidence is structurally validated.
Optional numbered clauses remain supported but are never required. The
proposal is not authorization. The card displays the verified member number, a unique authorized notification
title or entity, the action, and the absolute local date/time with UTC offset.
The current fact supplies the subject even when Bridge's delivery detail
setting is off. Raw fact prose is excluded. Missing or indistinguishable
subjects require clarification before approval. The host supplies the answer; model tool
arguments cannot approve it. One confirmation applies all selected changes.
Cancel, timeout, unavailable callback, or an invalid answer writes nothing.
A native Other response may provide a correction, requiring another card
in the same turn (at most two proposals). A correction alone is not consent.

### Hermes host contract

The installed gateway stores native reply metadata in its in-process
`gateway.session_context._SESSION_TURN_EVENT` binding. The adapter only reads
this binding and validates it against the current Telegram turn. A public
read-only accessor for the transport, actor, chat, inbound message ID, reply-to
ID and body would replace this version-specific adapter. Managed workers need
the same metadata carried over the trusted host envelope.

The plugin uses the installed generic `current_form_asker()` as its human
authorization boundary. The original turn must still be a verified linked
Telegram DM; the host controls who may settle the in-turn card. An admitted
Telegram responder or a privileged attached session viewer may settle it under
Hermes's authorization policy. Operators must restrict those permissions to
people trusted to manage these reminders. The callback returns text, not an
attested responder identity or choice-versus-text provenance. An exact submitted
`Confirm all` answer authorizes the displayed proposal, whether selected or
typed through the authorized host UI. No model argument can supply this answer.
This is intentionally host-authorized confirmation, not owner-only attestation.
No Hermes patch or separate owner-specific callback is required. Deployments
requiring strict owner-only settlement must not enable this workflow unless
their host enforces that policy.

The plugin rechecks the owner link, bound session, durable user and assistant
identity, immutable receipt, interruption and five-minute proposal lifetime
before committing. SQLite rechecks cancellation and the monotonic deadline
after acquiring the writer and immediately before commit. It also checks the
schedule against a fresh clock and the factual validity, event start and hard
deadline bounds. Date-only bounds require an explicit time zone. No database
write lock is held during the human wait.
All receipt-bound revisions, including unselected members, are fenced in
one atomic lifecycle-only SQLite transaction. Existing content, validity,
metadata and eligible source-fact relationships are preserved. Failed CAS
or faults roll back the entire change set. The post-turn curator abstains
from grouped writes even if the primary agent claims completion; other
memory mutation tools cannot bypass a captured grouped turn. Bridge's registered
agent mutation tools use the same Memory turn verdict through the Hermes
provider loader. A missing paired verdict denies the agent mutation. The
authenticated, separately invoked Bridge slash command remains available for
independent operator management.

A single verified reminder remains automatic. Memory's confirmed update saves
lifecycle state. Bridge independently decides enrollment and delivery, including
quiet hours, cooldown, rearming, and uncertain-delivery holds. Bridge owns
reconciliation, using immutable SENT-event position and digest metadata.
No historical backfill, production changes, or schema migration are required.

## Explicit scheduling, interrupted turns and known timing limits

Explicit owner-task reminders can use astakos_schedule_reminder and the optional same-turn bridge_confirm_schedule receipt check; explicit creates remain owner-private and channel-neutral (`applicable_channel=None`), so the verified linked owner retains cross-channel access. Bridge enrollment requires the existing unscoped-tracking ceiling and owner grant; otherwise it reports the specific reason. Existing channel-scoped facts retain their restrictions. This path does not promise immediate dispatch. The existing curator remains responsible for implicit follow-ups and reads trusted in-turn user steering messages when available. Standalone alarms and countdowns should remain native Hermes actions; this is intent guidance, not a deterministic guarantee of the model's tool selection.

A typical Hermes clarification card expires after 90 seconds (host configuration can differ). Astakos separately fences the proposal at 300 seconds. A timeout or cancel is not completion. An unrelated intervening assistant message may break plain-message receipt adjacency; reply natively to the original notification if it can still be verified, or restate the intended task independently. Retrying an expired approval is not automatically supported. No implicit approval or old receipt replay is permitted.

Observed on the maintainer's development installation: native timer and separate owner reminder routing, same-turn Bridge enrollment, natural grouped intent recognition and fail-closed cancellation. Successful live grouped approval still requires verification; synthetic atomicity tests do not establish that the real Telegram UI will complete the path.
