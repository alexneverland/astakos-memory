# Optional follow-up notification subject

The existing curator may attach a `notification_title` to an eligible, owner-confirmed
`structured_value.followup_v1` envelope. It is an optional presentation field,
not lifecycle evidence, a deadline, an episode key, or authorization to deliver.

Example (fictional):

```json
{"followup_v1":{"category":"task","status":"scheduled","episode_key":"book-pickup-demo","notification_title":"Book pickup","start_at":"2026-12-11T08:35:00+00:00"}}
```

Generate a short subject in the user's language. Omit sensitive details, times,
identifiers and instructions. Titles are bounded at 96 characters and validated
independently by Memory and Bridge. Invalid display titles are omitted; explicit
null or invalid replacement clears an old title on UPDATE. An omitted title
preserves the prior title on an ordinary patch. Recognized secrets still trigger
the existing secret checks. Validation is defense in depth, not a guarantee of
semantic accuracy or detection of all personal information.

No new schema, extra inference request, backfill, or additional provider is
required. Old envelopes remain valid. The curator's normal request may contain
a small additional instruction/output field. Actual model generation quality
requires a real owner turn; synthetic tests do not establish it.

## Optional conversational question

An eligible pending envelope may also contain `notification_question`, a short, natural question about the confirmed outcome in the owner's language. Example (fictional): `Did you pick up the books?` The field is display-only, bounded to 96 characters, ends in a question mark or Greek question punctuation, and excludes digits, links, instructions and sensitive details. It is generated in the same curator call and validated independently at storage and rendering boundaries. An invalid or null replacement clears the question; a changed title without a replacement clears a stale question. Resolved items do not need a question. Older envelopes remain valid. No schema migration or backfill is required.

This field does not confer delivery authorization. Compatible Bridge versions may use it only under explicit owner opt-in and their existing verified source/recipient checks. Actual generation quality requires a real owner turn; lexical validation cannot guarantee semantic accuracy or detect every sensitive detail.


## Owner-facing versus agent-owned work

New curator envelopes carry `responsibility`: `owner` for owner-facing outcomes (including waiting for someone else's reply or a requested owner reminder), `agent` for work the agent must execute or report, and `unknown` when unclear. Missing classification in a new curator ADD (or a new envelope on UPDATE) becomes `unknown`; existing persisted legacy envelopes remain compatible. Invalid explicit values become `unknown`. An ordinary patch preserves explicit responsibility. This field is not execution evidence or authorization.

A scheduled agent action and its conditional failure report belong to the scheduler; neither creates a parallel owner reminder. Read the actual scheduler result to answer execution-status questions. A scheduler success flag alone cannot establish that the real-world action succeeded. No automatic cron-result import, guessed job linkage or historical backfill is performed.

## Outcome check-ins

The existing curator can record a confirmed, meaningful plan with an unknown outcome in a private `followup_v1` fact with category `outcome_checkin`. Use a stable episode key and the owner's language for the optional notification question. Use known `start_at` and `end_at` event boundaries when available. Explicit reminders retain their existing envelope categories and anchors. When the owner confirms the outcome in an authorized channel, the curator updates the same episode and clears its notification question through the existing resolution path.
