# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.5-quinriva.7] - 2026-07-07

### Fixed

- Cross-provider `tool_use.id` rejection on Vertex replay. A tool-call id minted
  by a non-Anthropic provider (e.g. codex/OpenAI) can contain characters outside
  Anthropic's `^[a-zA-Z0-9_-]+$`; replaying that history to Vertex was rejected
  with `messages.N.content.M.tool_use.id: String should match pattern ...`
  (`blocks=0`, no content). This is the tool-id sibling of the thinking-signature
  crash — same root family: history minted under one provider replayed to an
  Anthropic-shaped provider. `transformMessages` already carried an unused
  `normalizeToolCallId` hook that rewrites offending ids and remaps the matching
  `tool_result` ids to keep call/result pairing intact; `convertMessages` now
  passes a sanitiser through it. Applied only to cross-provider (`!isSameModel`)
  turns, so same-backend ids (already Anthropic-shaped) are untouched.

## [0.1.5-quinriva.6] - 2026-07-07

### Changed

- Surface the raw API `stop_reason` in stream-error reporting. `mapStopReason`
  collapses several distinct reasons to the `"error"` StopReason, which made a
  deterministic model refusal indistinguishable from a transport failure
  (`Vertex stream ended with stopReason=error; … no content emitted`). The
  thrown error / `errorMessage` now preserves the raw reason
  (`stopReason=error (raw=refusal); …`), and for `refusal` specifically adds a
  plain-language note that the model refused (Anthropic safety refusal) so a
  user seeing it in the UI knows retrying the same context will not help. The
  mapped `StopReason` contract is unchanged. Unknown stop reasons still surface
  their raw value via `mapStopReason`'s `Unhandled stop reason: X` throw, which
  propagates into `errorMessage`. Reporting-only change — no behavioural change
  to streaming, retries, or `transformMessages`.

## [0.1.5-quinriva.5] - 2026-07-06

### Fixed

- Cross-provider thinking-signature crash on mid-thread backend switch. A thread
  run on first-party Anthropic (`anthropic`) accumulates `thinking` blocks whose
  signatures validate only against that backend; switching the same thread to a
  Vertex-hosted Claude (`google-vertex-claude`) and replaying that history had
  Vertex reject the request before emitting any content (`stopReason=error`,
  `blocks=0` — `Invalid \`signature\` in \`thinking\` block`). This is precisely
  the failover path T3 Code's PiDriver exercises when it fails an overloaded
  Anthropic turn over to the Vertex capacity pool. `transformMessages` already
  carried the correct provenance rule (`isSameModel` = provider + api + model
  id) and downgrades a foreign-backend thinking block to plain text, dropping
  the unusable signature; this release adds explicit unit + live-Vertex
  regression coverage for the anthropic→vertex replay so it cannot regress.

## [0.1.5-quinriva.4] - 2026-07-02

### Added

- Support for Claude Fable 5 on Google Vertex AI (`claude-fable-5`). Fable 5
  shares Opus 4.7/4.8's always-on adaptive-thinking semantics, so it routes
  through the existing `output_config.effort` path (the `usesAdaptiveThinking`
  test now matches `claude-fable-5`). 1M context / 128K output, $10-in / $50-out
  per M tokens.

## [0.1.5-quinriva.3] - 2026-05-29

### Added

- Support for Claude Opus 4.8 on Google Vertex AI (`claude-opus-4-8`).

## [0.1.5-quinriva.2] - 2026-05-19

### Fixed

- Narrow retry for the intermittent Vertex-side 400
  `\`thinking\` or \`redacted_thinking\` blocks in the latest assistant
  message cannot be modified` that bricked Opus 4.7 forked subagent runs.
  Verified empirically that the captured request body is structurally valid
  (replays succeed via curl) — the error is a transient server-side
  validation hiccup specific to Opus 4.7 extended thinking + tool/agent
  replays. See e.g. anthropics/claude-code#52676. Retries are scoped to
  this exact error string, only fire before any output tokens have been
  emitted, and bound by `VERTEX_CLAUDE_THINKING_RETRY_MAX` (default 2,
  250ms×N linear backoff). The SDK client still has `maxRetries: 0` so
  genuine mid-stream failures continue to surface immediately.

## [0.1.3] - 2026-02-07

### Added
- Support for Claude Opus 4.6 model (`claude-opus-4-6`)

## [0.1.2] - 2025-01-30

### Changed
- Further simplified README - removed Features and Common Issues sections
- Cleaner title and structure following Pi extension conventions
- Removed copyright from LICENSE and README

### Removed
- GitHub Actions workflow (tests need peer dependencies)

## [0.1.1] - 2025-01-30

### Changed
- Simplified README - removed unnecessary sections (pricing, fish shell, excessive troubleshooting)
- Cleaner, more focused documentation

## [0.1.0] - 2025-01-30

### Added
- Initial release
- Support for all Vertex AI Claude models (Opus, Sonnet, Haiku)
- Full streaming support
- Extended thinking for reasoning models
- Tool/function calling support
- Image input support
- Prompt caching
- Token usage tracking and cost calculation
- Comprehensive test suite
- NPM and GitHub distribution
