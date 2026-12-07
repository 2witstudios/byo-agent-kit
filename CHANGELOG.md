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
- Show Codex generated images as `GeneratedImage` items with the saved file and the revised prompt. When Codex could not save the file, `data_base64` carries the image inline; a host should keep it as its own copy and strip it before sharing the snapshot.
- OpenCode over ACP (tested on 2.1.3):
  - Questions are asked as form questions. The driver declares `elicitation.form`, offers each question's own answer and leaves skipped questions out of the reply.
  - Subagents appear as `Subagent` items with live progress. Their replies and tools nest under the subagent through `parent_item_id`, with or without OpenCode's child-session updates.
  - Retries show as a `Retrying` activity. Provider sign-in, quota and rate-limit errors end the turn as `Auth` or `UsageLimit` with the provider's own message.
  - Compaction shows a `Compacting` activity and its summary, and declares `session.compaction`.
  - `usage.total` adds up every turn since the chat opened the session.
  - Shift+Tab steps through OpenCode's agents.
  - The generated session title is looked up with `session/list` after each turn until OpenCode has one.
  - `fork` copies the whole session with `session/fork` and opens the copy in a new chat, with its history. ACP has no way to fork from a message, so that is refused. Any ACP agent that offers `sessionCapabilities.fork` and `loadSession` gets the same.
  - Language-server diagnostics that OpenCode 1.19.6 reports after an edit show on that file's `FileChange::diagnostics`. OpenCode 2.1.3 has no language-server client and reports none.
  - Opening a session retries while OpenCode's background service is still starting.
  - Sessions open in the canonical working directory, which OpenCode needs for its snapshots.
  - OpenCode's `_meta` is read only when the agent says it is OpenCode.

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
