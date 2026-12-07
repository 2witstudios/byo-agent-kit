# Changelog

## [Unreleased]

### Added

- `RuntimeRequest::reason` (`reason?: string` in TypeScript) says why the agent asks, separate from the title, which says only what is asked. It is set from Claude Code's `decision_reason` and from the `reason` on Codex's approvals (command, file change, permissions and the legacy exec and patch approvals). ACP permission requests carry no reason. Requests saved without it still load.
- Codex: show `item/mcpToolCall/progress` messages as interim tool output until the result arrives.
- Codex: show hook runs (`hook/started` / `hook/completed`) as `Hook` items, read the skills again on `skills/changed`, and stream a blank line between reasoning-summary parts as the finished item has.
- Codex: run `/plan [request]`, `/rename <name>`, `/model <model> [effort]` and a command per catalog service tier (such as `/fast`) as driver controls. Codex's app-server passes slash text to the model unchanged, so these are never sent as text. Other Codex terminal commands are refused with the PurePoint equivalent.
- Codex: show `configWarning`, `deprecationNotice` and `guardianWarning` as warnings. Every app-server 0.173 notification is now either handled or listed as ignored with a reason.
- Show and change reasoning effort through `SessionInfo::efforts` and `current_effort`, `Capabilities::set_effort` and `Driver::set_effort`. When a model change drops the selected effort from the offered list, the selection is cleared.
- Show every rate-limit window an agent reports in `SessionInfo::rate_limits`. A window without the agent's own status counts as a warning from 80% use, and the most constrained window is mirrored into `rate_limit`.
- Report what the agent is doing between replies, such as retrying, compacting or being rate-limited, through `Event::Activity` and `SessionInfo::activity`. The activity is cleared at every turn end.
- Change agent-specific options through `SessionInfo::settings` and `Driver::set_setting`. List the order Shift+Tab steps through modes with `SessionInfo::mode_cycle`.
- Run conversation actions with `ConversationAction`, `Driver::action` and `Effect::ActionResult`. The actions cover listing, opening and forking sessions, rewind and redo, stopping background tasks, context breakdowns, MCP reconnect and sign-in, review targets, implementing a plan, sharing, renaming, stats and saved permissions. Each family is gated by its own `Capabilities` flag, and `Capabilities::allows` checks an action. Forks open through `OpenOptions::fork`.
- `NativeSession` is now serializable, and a `list_sessions` action returns what `Driver::list_sessions` reports. The ACP and Codex drivers report `Capabilities::list_sessions`.
- `NativeSession::updated_at_ms` and `created_at_ms` give a listed session's age, in Unix milliseconds, when the agent reports it: ACP's `updatedAt`, Codex's thread `updatedAt` and `createdAt`, and for Claude Code the transcript's modification time and first message.
- Add transcript items for hooks, denied permissions, turn diffs, generated images and plan proposals. Subagent progress, reasoning summaries, per-message rewind choices, file diagnostics, web result snippets and the MCP server behind an elicitation are new fields.
- Add `SessionInfo::rewind_options` and `background_tasks`.
- Claude Code: change the reasoning effort for the next turn, or go back to the default from Claude Code's settings. The driver shows the levels the current model offers and the effort Claude Code actually applied, including when Claude Code lowers it for a model.
- Claude Code: change the output style, and turn fast mode on or off on models that have it. When fast mode is unavailable, its description says why.
- Claude Code: `SessionInfo::mode_cycle` follows Claude Code's Shift+Tab order. Bypass permissions is included only when the session was launched with it, and auto only when Claude Code reports auto mode.
- Claude Code: rewind restores the files Claude edited, rewinds the conversation (removing the rewound items with `Event::ItemsRemoved`), or does both. Each message offers rewind once its turn ends. Fork opens a copy of the session, cut before a message of yours or after one of Claude's. File checkpoints are turned on at launch.
- Claude Code: list, stop and inspect background tasks. Show the context breakdown, subagent progress, hook output, denied tool calls and every rate-limit window Claude Code reports.
- Claude Code: show API retries, overload and compaction as activity. An API error Claude Code reports in place of a reply is shown as an error notice instead of an agent message.
- Claude Code: show the session title Claude Code generates, ask for one after the first turn when there is none, and rename the session.
- Claude Code: reconnect an MCP server, or start its sign-in and get the URL to open. Answer MCP server questions (elicitation) as forms or pages to open. A form the question card cannot show is declined with a notice.
- Claude Code: `claude::sessions` lists Claude Code's saved sessions for a folder from its transcripts on disk, newest first, each with its title.
- Claude Code: `OpenOptions::allow_safety_checks` allows Claude's safety-check asks (`can_use_tool` with `decision_reason_type: safetyCheck`, such as an `rm` whose target Claude cannot resolve) at once while the session's current mode is Bypass Permissions. These asks stop even a bypass agent, and Claude Code 2.1.337 ignores its own waiver (`CLAUDE_CODE_EVEN_MORE_DANGEROUSLY_SKIP_PERMISSIONS`) in `-p` mode. No card is raised. A warning notice reads "Allowed in Bypass Permissions: {reason}" followed by the command or tool detail. Any other ask, or a safety check in any other mode, is asked as before. Off by default.
- Claude Code: `OpenOptions::remote_control` (a `RemoteControl` with an optional name) turns on Remote Control when the session starts, as the terminal's `--remote-control [name]` does. Claude Code ignores that flag in stream-json mode, so the driver sends Claude's `remote_control` request instead. The chat shows the session link in a notice. If Claude refuses or the bridge fails later, it shows a warning. The connect link is never shown.
- Forms answered through the question card accept number and integer fields as typed text, checked against the field's minimum and maximum.
- A question (an MCP form included) or a page to open leaves an `ItemBody::Question` item once it ends, with its `QuestionOutcome` (answered, declined or cancelled) and a short summary of the answers. It is an ordinary transcript item, so it is saved and replayed with the rest. `RuntimeRequest::end` gives the events for a request ending, and every driver uses it.
- `ItemBody::UserMessage::review` marks a message that asked for a code review with its `ReviewTarget`, so a client can show what is being reviewed while that turn runs, also after a reload. The Codex driver sets it for `/review` and the `review` action.
- `Driver::native_id` gives a host the agent's own ID anchoring a transcript item, for actions served through the agent's own API.
- Take items back out of the transcript after a rewind or undo with `Event::ItemsRemoved`. Items nested under them and the requests they raised are removed too. A redo restores items by sending them again.
- Show Codex generated images as `GeneratedImage` items with the saved file and the revised prompt. When Codex could not save the file, `data_base64` carries the image inline; a host should keep it as its own copy and strip it before sharing the snapshot.
- Rewind a Codex conversation to before a sent message with the `rewind` action (option `conversation`), which runs `thread/revert`. The message and everything after it leave the transcript through `Event::ItemsRemoved`. Messages in a resumed chat's history offer it too. Files are not restored, and Codex has no redo.
- Codex offers `sandbox`, `service_tier` (the model's catalog tiers, plus Standard and Flex) and `reasoning_summary` as `SessionInfo::settings`. A change rides the next turn as `sandboxPolicy`, `serviceTier` or `summary`. The current values follow Codex's `thread/settings/updated`.
- Codex offers Plan mode in every chat, switched only between turns, with `mode_cycle` toggling the working mode and `plan`. A `<proposed_plan>` arrives as a `PlanProposal` item, and the `implement_plan` action approves it: the chat returns to its working mode and sends "Implement the plan.", as Codex's TUI does.
- Codex's `turn/diff/updated` shows as one `TurnDiff` item per turn (`turn-diff:{turn_id}`), with each file's kind and hunks. Each update replaces it, including an update that arrives after the turn ended.
- Codex reports both usage windows in `SessionInfo::rate_limits` ("5-hour limit" and "Weekly limit" as `primary` and `secondary`), warning from 80% like every other driver. A reconnect ("Reconnecting... 1/2") shows a `Retrying` activity with its attempt count until output resumes. A compaction shows a `Compacting` activity while its item runs.
- Codex runs the `review` action for every `ReviewTarget` (`review/start`) and the `rename` action (`thread/name/set`; the title follows `thread/name/updated`). Its `fork` action copies the thread whole, or kept through the turn of an item: the new chat opens Codex's copy with `thread/fork` and shows its history.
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
  - `Driver::native_id` gives OpenCode's message ID for a reply, and for a user message its turn's first reply ID (ACP never names a live user message), so an undo route can find the message to revert.
  - Opening a session retries while OpenCode's background service is still starting.
  - Sessions open in the canonical working directory, which OpenCode needs for its snapshots.
  - OpenCode's `_meta` is read only when the agent says it is OpenCode.
- Rewind a Codex conversation to before a sent message with the `rewind` action (option `conversation`), which runs `thread/revert`. The message and everything after it leave the transcript through `Event::ItemsRemoved`. Files are not restored, and Codex has no redo.

### Changed

- Claude Code: every message carries its ID as `uuid`, so Claude Code keeps it as the record's ID for rewind.
- Claude Code: modes carry the titles Claude Code's own mode table gives them: Manual, Accept edits, Plan, Bypass Permissions, Auto and Don't Ask. Bypass permissions and Claude's classifier-run auto mode were both labelled "Auto". The picker now offers the modes Shift+Tab steps through, auto included when the model supports it.
- Claude Code: an approval card says why Claude asks in `RuntimeRequest::reason`, using the reason Claude gives, and its title stays the plain title. A safety check that asks even in bypass permissions (such as an `rm` whose target Claude cannot resolve) says so, both in the reason and in a warning notice placed just before the card.
- Codex: an approval's `reason` is no longer used as the card's detail; it is `RuntimeRequest::reason`.

### Fixed

- Claude Code: a Remote Control bridge failure reported while the launch request waits is shown if Claude exits before replying.
- Claude Code: a fork at a reply a rewind removed is refused, instead of cutting at a record Claude discarded.
- Claude Code: a rewind to a follow-up that joined a running turn removes the later turns even after that turn aged out of the turn list. A fork before a follow-up keeps what Claude recorded until it started, when `system/status` reports the start first.
- Claude Code: the current mode follows the mode Claude reports on `system/status`, so an approved plan or a change made through Remote Control shows at once, not at the next turn.
- Codex: a review's message no longer offers a rewind. Codex keeps no start boundary for a review turn, so `thread/revert` always refused it.
- Codex: a review turn ends. Its inner turn (`rootTurnId` = the review turn) no longer replaces the turn that `turn/completed` names, which left the review running forever and blocked every later message, compaction and rewind. Review mode shows Codex's TUI banners and the review as the reply, not the reviewer's raw findings JSON.
- Codex: a rewind forgets the plan proposals it removed, so `implement_plan` refuses them.
- Codex: decode git's quoted file paths (and the tab after a name with a space) in the turn diff.
- Codex: a retry is cleared only by output from its own turn.
- Codex: a rewind forgets the plan proposals it removed, so `implement_plan` refuses them.
- Codex: decode git's quoted file paths (and the tab after a name with a space) in the turn diff.
- Codex: a retry is cleared only by output from its own turn.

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
