# Marketplace readiness

This is a work-in-progress engineering checklist, not a catalog submission.
The released beta.9 uses the manual installer. The development branch declares
the runtime requirements in the plugin manifest for subdirectory distribution.

- The Hermes validator registered the released plugin and passed its security
  scan with dependencies already present. A clean dependency install has not
  yet been demonstrated.
- The current curator imports three internal functions from
  `agent.auxiliary_client`: call_llm, extract_content_or_reasoning and
  resolve_provider_client. These protect provider/model selection and prevent
  unintended fallback before sending private text. Do not remove the routing
  checks just to silence warnings.
- Evaluate the documented plugin LLM surface or request a supported pinned,
  no-fallback inference seam upstream. A replacement must verify authorization
  before egress and preserve fail-closed behavior with synthetic regression tests.
- Validate a pinned, versioned candidate in an isolated compatible Hermes
  environment with --install-deps; confirm the actual minimum Hermes release.
  No version floor should be guessed.
- Disclose external curator inference, local database access, dependency/model
  downloads, and the absence of independent security certification. Pin a full
  commit SHA and submit as community only after the remaining checks pass.

See the [upstream admission rules](https://github.com/NousResearch/hermes-agent/blob/main/plugin-catalog/README.md).

The newer development tree also uses the host's verified inbound reply metadata and human confirmation callback for grouped reminders. Test these seams and tool discovery with the exact installed host. Runtime schemas and manifest discovery metadata must be checked for parity before a catalog submission; do not infer availability from the manifest alone.
