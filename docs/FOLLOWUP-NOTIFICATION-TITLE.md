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
