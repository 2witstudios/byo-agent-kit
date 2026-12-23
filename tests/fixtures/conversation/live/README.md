# Live captures

Each line is `{"dir":"in"|"out","frame":…}` (what the agent sent / what the client sent) or `{"call":…}`, which is what the person did just before the frames it caused. Paths are scrubbed to `/work` (the scratch repo) and `/home/user`. Emails are `user@example.com`, and account and installation IDs are zeroed.

## Codex 0.173.0 captures (CLI-parity PR)

Recorded 2026-12-06 with `codex-cli 0.173.0` by a scripted client sending `initialize {capabilities.experimentalApi: true}` and then the requests the driver sends. The ChatGPT account was out of quota, so only `codex-usage-limit` and `codex-image` are OpenAI-backed. The rest run the real `codex app-server` against a scripted Responses-API provider (`model_providers.mock_provider`, `wire_api = "responses"`, an isolated `CODEX_HOME`, `/home/user/.codex` here). Every app-server frame is codex's own; only the model's SSE output, rate-limit headers, HTTP errors and `/alpha/search` results are scripted. Call lines carry a `note`. `{"call":"restart"}` separates sessions held in one file. Findings and line pointers: PurePoint `docs/research/cli-parity-audits/codex-captures.md`; the capture scripts are next to it.

| File | Model | Covers |
|---|---|---|
| `codex-usage-limit` | **real** (OpenAI) | rate limits at 100% / reached, `willRetry` reconnects, `usageLimitExceeded`, a sparse update for another limit id |
| `codex-image` | **real** (OpenAI, history read only) | `imageGeneration` items (`savedPath`, `revisedPrompt`, inline `result`) read back with `thread/items/list`; no turn was run |
| `codex-status` | MOCK PROVIDER | both rate-limit windows, sparse null updates, stream-drop retry, a 429 usage limit, compaction, `configWarning` |
| `codex-summary` | MOCK PROVIDER | `summary` detailed / none / auto / concise and the reasoning summary deltas |
| `codex-sessions` | MOCK PROVIDER | `thread/name/set`, `thread/list`, `thread/fork`, `thread/revert` (files not restored), `deprecationNotice` |
| `codex-config` | MOCK PROVIDER (no model turn) | `config/read {cwd}` with `plan_mode_reasoning_effort = "high"`, then (after `restart`) unset → `null` |
| `codex-plan` | MOCK PROVIDER | Plan `collaborationMode`, `requestUserInput` round trip, the `plan` item; "Implement the plan." in Default; multi-file `turn/diff/updated` |
| `codex-review` | MOCK PROVIDER | `review/start` baseBranch and commit, review-mode items, detached delivery rejected |
| `codex-review-targets` | MOCK PROVIDER | `review/start` uncommittedChanges ("current changes") and custom instructions, each run inline to `turn/completed` |
| `codex-slash` | MOCK PROVIDER | `/fast`, `/compact` and `/plan sketch it` sent as literal `turn/start` text: the app-server runs no command and the model gets the text, so the driver must handle each one itself |
| `codex-web` | MOCK PROVIDER | `webSearch` with `results` (scripted `/alpha/search`) and the hosted action kinds |
| `codex-settings` | MOCK PROVIDER | `serviceTier` values, per-turn `sandboxPolicy` effects, `thread/start.sandbox` values |
| `codex-elicit` | MOCK PROVIDER | MCP tool approval and form elicitation: accepted with content, declined, cancelled; approval persisted for the session |

MOCK PROVIDER means the real `codex app-server` 0.173.0 ran against the scripted Responses-API provider: every app-server frame is Codex's own, the model's output is scripted. The other `codex-*` files (`startup`, `controls`, `inputs`, `patch`, `tools`) predate this PR.

## Claude Code 2.1.335 captures (CLI-parity PR)

Recorded 2026-12-07 with Claude Code 2.1.335 in a scratch git repo by a scripted stream-json client (`claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --permission-prompt-tool=stdio`). Its request IDs and frame shape differ from the driver's own, so `claude/parity_tests.rs` pairs each control request by subtype and position rather than matching frames one for one. `claude-errors` ran against a scripted Messages API that answered 529 three times. `claude-mcp` used local stdio and OAuth MCP servers. Findings and line pointers: PurePoint `docs/research/cli-parity-audits/claude-captures.md`.

| File | Covers |
|---|---|
| `claude-effort` | `apply_flag_settings {effortLevel}` with `get_settings.applied.effort` read back; Claude's own clamps on Opus 4.6 and Haiku 4.5 |
| `claude-effort-launch` | the effort at launch, read before any message |
| `claude-rewind` | `rewind_files` (dry run, real, unknown message), `rewind_conversation`, `fork_conversation` refused locally |
| `claude-rewind-off` | `rewind_files` without file checkpoints: "File rewinding is not enabled." |
| `claude-rewind-settings` | file checkpoints turned on through `--settings` env |
| `claude-sessions` | `session_title_changed`, `generate_session_title`, `rename_session` |
| `claude-fork`, `claude-fork-at` | `--resume --fork-session`, cut with `--resume-session-at` |
| `claude-errors` | **MOCK PROVIDER** (a scripted Messages API; every stream-json frame is Claude's own): `api_retry` on 529, a synthetic error message and `terminal_reason: api_error` |
| `claude-background` | `background_tasks_changed`, `stop_task`, `get_context_usage`, denials, output style, fast mode |
| `claude-hooks` | `hook_started` / `hook_response` with `--include-hook-events` |
| `claude-mcp` | `mcp_status`, form elicitation accepted and declined, `mcp_reconnect`, `mcp_toggle`, `mcp_authenticate` |
| `claude-tui-shift-tab` | **Claude Code 2.1.337's interactive TUI**, run in a pty with no message sent: the footer mode after each Shift+Tab, for a plain launch, `--permission-mode default` and `--allow-dangerously-skip-permissions`. Lines are `{"call":"launch"\|"key"\|"screen"}`. Auto sits after plan (and after bypassPermissions when that is allowed) because the account's models say `supportsAutoMode: true` |
| `claude-modes` | **Claude Code 2.1.337 through a real PurePoint daemon**, launched from the launchArgs `--dangerously-skip-permissions --chrome --rc` with the account's own login (Remote Control refuses a token-only login). Claude starts in `bypassPermissions`. The driver's `remote_control` request gets the session link, and `bridge_state` goes ready → connected. `echo plain-ok` runs with no ask, while `rm -rf $(cat stale.txt)` asks anyway (`decision_reason_type: safetyCheck`) and is denied. Then Plan is chosen and the plan approved, and Claude reports `bypassPermissions` on `system/status` by itself. Calls are the daemon's: `send`, `set_mode`, `respond`, and `launch` (the argv, with no `--chrome` or `--rc`). Written by PurePoint's `live_modes.py` |

## pi captures

Recorded 2026-12-22 by the kit's own `PiDriver` running the real pi 1.1.0 (`pi --mode rpc`) with an isolated config folder; MOCK PROVIDER, a local server that scripts the replies. System prompts, the skill list and the messages repeated in `agent_end` were taken out. Calls are the driver's. `src/conversation/pi/tests.rs` replays them.

| File | Covers |
|---|---|
| `pi-tools` | a reply with reasoning; a command allowed for the session; steering; a write denied, then allowed; accept-edits; an edit and a read |
| `pi-control` | stops while writing, asking and retrying; a 401; `/compact`; model and effort changes; rename, stats, automatic compaction |
| `pi-resume` | `--session` with the history of `pi-tools` |
| `pi-fork` | `--fork`, cut before the second message, then a new message |

## OpenCode captures (CLI-parity gap round)

Recorded 2026-12-07 by the scripted ACP client in `/tmp`-scratch repos, scrubbed to `/work`.
The full OpenCode catalogue is in PurePoint's `crates/pu-core/tests/fixtures/conversation/live/README.md`.

| File | Covers |
|---|---|
| `opencode-1196-lsp-diagnostics` | **real OpenCode 1.19.6 and typescript-language-server; MOCK PROVIDER** scripting two `edit` calls. A TypeScript project with `"lsp": true`. The first edit makes a type error, and its `rawOutput.metadata.diagnostics` carries it (`{path: [{range, severity, message, code, source}]}`, 0-based) (15). The second edits another file, and its map still holds the first file's error next to its own empty list (19). |
| `opencode-quota` | **real OpenCode 2.1.3; MOCK PROVIDER**. A turn that replies (9–13); a provider `insufficient_quota` 429 → `-32603` `errorName: provider.quota` (16); a `FreeUsageLimitError` body → `provider.free-limit` with OpenCode's own message (19) |
| `opencode-subagent-nested` | **real OpenCode 2.1.3; MOCK PROVIDER**. A subagent that runs a subagent. Nesting needs `agent.general.permission.subagent: "allow"` and `experimental.subagent_depth: 2`; by default subagents get no `subagent` tool and the depth limit is 1. Child updates come at `depth` 1 (13, 15–17, 19, 23–25), and the grandchild's at `depth` 2 with the child as `parentSessionId` (18, 20–22). |
