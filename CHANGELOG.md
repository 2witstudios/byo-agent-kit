# Changelog

## [Unreleased]

### Added

- Show and change reasoning effort through `SessionInfo::efforts` and `current_effort`, `Capabilities::set_effort` and `Driver::set_effort`. When a model change drops the selected effort from the offered list, the selection is cleared.
- Show every rate-limit window an agent reports in `SessionInfo::rate_limits`. A window without the agent's own status counts as a warning from 80% use, and the most constrained window is mirrored into `rate_limit`.
- Report what the agent is doing between replies, such as retrying, compacting or being rate-limited, through `Event::Activity` and `SessionInfo::activity`. The activity is cleared at every turn end.
- Change agent-specific options through `SessionInfo::settings` and `Driver::set_setting`. List the order Shift+Tab steps through modes with `SessionInfo::mode_cycle`.
- Run conversation actions with `ConversationAction`, `Driver::action` and `Effect::ActionResult`. The actions cover listing, opening and forking sessions, rewind and redo, stopping background tasks, context breakdowns, MCP reconnect and sign-in, review targets, implementing a plan, sharing, renaming, stats and saved permissions. Each family is gated by its own `Capabilities` flag, and `Capabilities::allows` checks an action. Forks open through `OpenOptions::fork`.
- `NativeSession` is now serializable, and a `list_sessions` action returns what `Driver::list_sessions` reports. The ACP and Codex drivers report `Capabilities::list_sessions`.
- Add transcript items for hooks, denied permissions, turn diffs, generated images and plan proposals. Subagent progress, reasoning summaries, per-message rewind choices, file diagnostics, web result snippets and the MCP server behind an elicitation are new fields.
- Add `SessionInfo::rewind_options` and `background_tasks`.
- Take items back out of the transcript after a rewind or undo with `Event::ItemsRemoved`. Items nested under them and the requests they raised are removed too. A redo restores items by sending them again.
- Show Codex generated images as `GeneratedImage` items with the saved file and the revised prompt. When Codex could not save the file, `data_base64` carries the image inline; a host should keep it as its own copy and strip it before sharing the snapshot.

## [0.1.0-alpha.2] · 2026-12-04

### Added

- Embed Claude Code through its native `stream-json` interface or Codex through `codex app-server` using the same conversation model as OpenCode over ACP.
- Run Claude Code, Codex, or OpenCode through a single example that launches the agent, renders replies and tool activity, and handles approval requests.

## [0.1.0-alpha.1] · 2026-12-03

### Added

- Embed a native ACP agent in a Rust application through the driver and shared conversation types.
- Open existing native sessions by ID and working directory, with support for history replay, permission requests, and optional agent controls.

[0.1.0-alpha.2]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.1
