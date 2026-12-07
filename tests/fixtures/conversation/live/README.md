# Live captures

Each line is `{"dir":"in"|"out","frame":…}` (what the agent sent / what the client sent) or `{"call":…}`, which is what the person did just before the frames it caused. Paths are scrubbed to `/work` (the scratch repo) and `/home/user`. Emails are `user@example.com`, and account and installation IDs are zeroed.

## Codex 0.173.0 captures (CLI-parity PR)

Recorded 2026-12-06 with `codex-cli 0.173.0` by a scripted client sending `initialize {capabilities.experimentalApi: true}` and then the requests the driver sends. The ChatGPT account was out of quota, so only `codex-usage-limit` and `codex-image` are OpenAI-backed. The rest run the real `codex app-server` against a scripted Responses-API provider (`model_providers.mock_provider`, `wire_api = "responses"`, an isolated `CODEX_HOME`, `/home/user/.codex` here). Every app-server frame is codex's own; only the model's SSE output, rate-limit headers, HTTP errors and `/alpha/search` results are scripted. Call lines carry a `note`. `{"call":"restart"}` separates sessions held in one file. Findings and line pointers: PurePoint `docs/research/cli-parity-audits/codex-captures.md`; the capture scripts are next to it.

| File | Covers |
|---|---|
| `codex-usage-limit` | real: rate limits at 100% / reached, `willRetry` reconnects, `usageLimitExceeded`, a sparse update for another limit id |
| `codex-status` | both rate-limit windows, sparse null updates, stream-drop retry, a 429 usage limit, compaction, `configWarning` |
| `codex-summary` | `summary` detailed / none / auto / concise and the reasoning summary deltas |
| `codex-sessions` | `thread/name/set`, `thread/list`, `thread/fork`, `thread/revert` (files not restored), `deprecationNotice` |
| `codex-plan` | Plan `collaborationMode`, `requestUserInput` round trip, the `plan` item; "Implement the plan." in Default; multi-file `turn/diff/updated` |
| `codex-review` | `review/start` baseBranch and commit, review-mode items, detached delivery rejected |
| `codex-web` | `webSearch` with `results` (standalone search) and the hosted action kinds |
| `codex-settings` | `serviceTier` values, per-turn `sandboxPolicy` effects, `thread/start.sandbox` values |
| `codex-elicit` | MCP tool approval and form elicitation: accepted with content, declined, cancelled; approval persisted for the session |
| `codex-image` | real: `imageGeneration` items (`savedPath`, `revisedPrompt`, inline `result`) read back with `thread/items/list` |
