# Structured relationship lifecycle

Beta.11 normalized predicates to ASCII after removing Greek accents, which
discarded predicates written entirely in Greek. Optional edge validation
could also discard a whole fact or raise on a bad confidence value. ADD
deduplicated content without inspecting new edges. UPDATE copied old edges
based on unchanged entity identity, even when the new text contradicted them.
MERGE could also carry relationships into text that omitted their supporting
statement. The curator's prior prompt described the optional field without
explaining when to extract it or how to target an existing source.

The curator still makes one request using its existing provider and model.
It can extract an explicit directed link from Greek, Greeklish or English.
It uses stable English predicates where possible. The store folds Greek
accents and case, validates bounded identifiers, and maps known synonyms
such as `φιλοξενείται_σε` and `filoxeneitai_se` to `hosted_on`. Valid
unmapped Greek predicates keep a stable Unicode identifier in trusted
structured writes. Curator proposals additionally require `evidence` equal
to the whole owner statement, including any surrounding context, after
trimming outer whitespace. Both that statement and the saved fact must
match a supported direct assertion for the same subject, object, predicate,
and polarity. The matcher supports a small set of forms for `hosted_on`,
`uses`, `depends_on`, and `runs_on`. Unsupported wording, multiword
endpoint names, quotations and hypothetical or compound statements abstain.
This intentionally trades coverage for precision. The evidence text is
transient and is never persisted. Invalid optional metadata leaves the fact
write intact.

An exact duplicate ADD never enriches a fact. The curator can enrich an
unchanged confirmed owner fact with UPDATE, its exact shortlist ID, exact
unchanged content, and relationships. The store checks the shortlist
revision, current validity, owner, profile, session and channel inside the
write transaction. Enrichment adds only missing edges and starts each new
edge's interval at enrichment. The fact's content, timestamps and revision
are preserved so existing Bridge delivery receipts keep their source identity.
Repeating an identical enrichment changes neither facts nor edges. An
opposite polarity cannot overwrite an existing edge in place. A factual
correction uses the regular revision path. The existing `astakos_remember`
tool remains unchanged because the curator path already provides a scoped
and revision-fenced entry point.

When UPDATE changes the source text, the old edge is retired with its source.
The curator must restate any link supported by the revised text. Identical
content can retain current same-scope edges. SPLIT_UPDATE validates the
explicit placement of a retained relationship on its supporting child and
preserves its expiry. MERGE carries across an inherited edge only when the
original supporting statement remains intact in the resulting text.
FORGET, ARCHIVE and supersession end the edge's active interval without
deleting history. Expired and negated rows cannot contribute positive
traversal. An authorized current negation vetoes the corresponding positive
edge in both prefetch paths. Explicit recall and version-pinned code graph
lookup retain their separate contracts.

`get_diagnostics()` exposes profile-level aggregate `relationship_outcomes`
for proposals, validation, rejection by fixed code, persistence, duplicate
attempts, unchanged edges, retirement, and successful recall by depth.
The `evidence_validated` counter identifies edges that passed the statement
check as distinct from `validated`, which also covers trusted structured
writes that have no owner statement to check.
These counters reuse the existing curator metrics table. They store no
message text, fact content, endpoint labels, or supplied predicates.
Current relationship status counts still use the existing retrieval scope.

## Optional backfill preview

Use an offline copy and an explicitly authorized scope. Read current facts
with their exact IDs and revisions. Show only candidates with named
endpoints and an explicit assertion in the supporting fact, and include
the proposed predicate, polarity, scope, validity and rejection reasons.
Never infer candidates from co-occurrence or similarity. Include separate
counts for ambiguous, unsupported, duplicate and expired candidates.
The preview writes no edges and needs no model calls. Any future apply
phase requires separate maintainer approval, reviewed entries and the
same revision, expiry and scope checks as interactive enrichment. Skip
historical facts rather than backdating or transferring their edges.

## Rollout and rollback

1. Review the branch and regression results. Validate the package and
   upgrade against an isolated copy using the existing installer workflow.
2. Before a separately approved rollout, keep a consistent SQLite backup
   using the backup API or an offline checkpoint, and retain the prior plugin.
3. Use fictional owner statements to verify positive and negated edges,
   an exact enrichment, and the absence of traversal across channels without
   permission. Confirm that relationship counters and normal recall behave
   as expected. Keep backfill disabled.
4. If the code needs rollback, pause writers and restore the prior plugin.
   The unchanged schema makes a code-only rollback possible. It leaves
   graph data written since rollout in place and restores beta.11 behavior.
   If those writes also need rollback, restore the consistent backup and
   reconcile any later Memory writes explicitly.
