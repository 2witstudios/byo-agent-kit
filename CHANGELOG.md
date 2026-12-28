# Changelog

## [Unreleased]

### Added

- A host's say over every tool call: `OpenOptions::tool_gate` takes a `ToolGate`, which answers each call, sub-agents' and skills' commands too, with `GateAnswer::Allow`, `Refuse` or `Rules`, whatever the person's rules allow. Such a session keeps its permission mode and takes no settings, hooks, skills or MCP servers from the project's folder, nor its `CLAUDE.md`. The person's own MCP servers start only with `ToolGate::with_person_servers`. A file mentioned with `@`, which Claude reads without a tool call, is attached only to a message whose `sender` is `Ui` or `Cli`, and only such a message can be a command. Only Claude Code from 2.1.358 can be held to one; every other session does not open. Code that builds `OpenOptions` without `..Default::default()` needs the new field.
- MCP servers from the host: `OpenOptions::mcp_servers` takes `McpServers`, a checked list of `HostMcpServer`, and adds them to a new, resumed or forked session beside the person's own, with optional time limits. Every driver takes them. Claude and pi read them from a private file: write `DriverKind::mcp_servers_file` and pass its path with `McpServers::written_to`. A server's variables are put in neither the agent's environment nor a command line. When Codex or pi has a server of that name already, the host's gets a free one and the session says so. Code that builds `OpenOptions` without `..Default::default()` needs the new field.
- pi: `SessionInfo::mcp_servers` says whether the host's servers connected.
- `OpenOptions::ephemeral`: a new session that leaves no history, for a question the host asks on its own account.
- pi: `DriverKind::Pi` and `PiDriver` drive pi's own protocol (`pi --mode rpc`, 0.99.0 or later; an older one is refused with a message to update): streaming, reasoning, steering, stop, models, effort, compaction, images, rename, stats, resume with history, and fork from a message. pi runs tools without asking, so a host writes `pi::APPROVAL_EXTENSION` to a file and passes its path as `OpenOptions::approval_extension`; without it only `Auto` and `AgentDefault` open. `pi::sessions` lists and reads pi's saved sessions. Checked against pi 1.1.0 with a scripted model. A `match` on `DriverKind` needs the new arm.
- `AGENTS`, `AgentInfo` and `Checked`: the known agents, with each one's program, structured-mode arguments, sign-in command and how far it was checked. `DriverKind::for_agent` and `default_protocol_args` read it, and so now know Antigravity, MiniMax Code, GitHub Copilot, Grok Build, Kimi Code, Qwen Code, Droid, Kilo Code, Qoder, Auggie, Goose, Kiro, Cline, Devin and Mistral Vibe. None of these has been tried in a signed-in session.
- `Checked::Reply`: the real program took a message, replied and gave a session title, with a stand-in for its model. GitHub Copilot, Gemini CLI, Kimi Code, Qwen Code, Kilo Code, Goose and Mistral Vibe were checked this way; Kiro, Cline and Devin now answered the handshake, signed out. A `match` on `Checked` needs the new arm.
- ACP: signing in. A session refused for want of it is retried once after `authenticate`, with `OpenOptions::auth_method` or a method known to use a saved sign-in.
- ACP: `session/resume` for agents that cannot load a session or when the history is not wanted; workspace instructions as a system prompt where the agent takes one; the agent's own options as `SessionInfo::settings`.
- Cursor's questions, plans, to-dos, subagents and generated images. Before, its questions and plans were refused. Antigravity's questions and approval warnings. Steering for MiniMax Code. Typed answers beside a choice for Antigravity and Droid.
- `Usage::compact_at`: the tokens in the context at which the agent compacts by itself, as the agent reports it. Claude Code reports it (`get_context_usage`'s `autoCompactThreshold`, asked for once the session starts and again when the model or its window changes); it is absent while Claude's auto-compact is off. Codex and ACP agents do not report one, so it stays absent for them rather than estimated.
- `ItemBody::Compaction::stats` (`CompactionStats`): what started a compaction (`CompactionTrigger::Auto` or `Manual`), tokens before and after, and how long it took. Claude Code reports all four in `compact_boundary`. Code that builds a compaction with a struct literal needs `stats: None`; a pattern without `..` needs it too.

- `Driver::stderr`: a host passes the end of the program's stderr just before `closed`, so pi can tell a missing sign-in from a missing session.

### Changed

- ACP: Qoder's sign-in, like Antigravity's, says that a browser may open, and is not used with `OpenOptions::restore_only`. Before, a background restore could open one.
- ACP: a message waiting when an agent refuses to open for want of a sign-in now fails with `FailureKind::Auth`.
- Claude: the session title is asked for with the first message, from that message's text, and arrives while the turn runs. Before, it was asked for only after the first turn succeeded, and could describe the host's sender context. With no title for a message, the next one is tried. A resumed session keeps the title it has. A message waiting to be asked about is dropped if it is cancelled; one already asked about can still name the session.
- **ACP: `PermissionMode::Ask` and `AcceptEdits` are no longer ignored.** They select the agent's own mode for it (`AgentInfo::ask_mode`, `accept_edits_mode`), and nothing is sent, nor the mode it started in reported, until the agent confirms. An agent whose mode is not known, including one started without the new `OpenOptions::agent`, does not open. Before, such a session could edit and run commands without asking. A host that passed either one to OpenCode, Cursor or an agent of its own should pass `AgentDefault`.
- Gemini CLI starts with `--acp`, not the deprecated `--experimental-acp`, so it needs 0.33.0 or later. An older one gets a message to update (`AgentInfo::min_version`, `AgentInfo::outdated`).

### Fixed

- Claude: a reopened session reports its context (`Usage::context_used`, `context_window`) as soon as it opens. Before, it reported none until its next turn ended.
- Claude: `Usage::compact_at` is asked for again after every turn. Claude names its default point until a session's first turn, so a session could keep reporting that one.
- Claude: before the first turn, and after a change to a model with auto mode, `SessionInfo::modes` lacked `auto` while `mode_cycle` had it, so a host refused Shift+Tab's step to it. The two are now always published together.
- Claude Code: a message sent during a turn joins it at the next tool boundary on every version from 2.1.332. Before, this was allowed only for 2.1.332 through 2.1.335, so with a later version each message waited for a turn of its own. The version must be readable, and `msg_lifecycle_v1` and `interrupt_cancel_queued_v1` are still required. Checked against 2.1.358.

## [0.1.0-alpha.5] · 2026-12-14

### Added

- `Sender::machine` and `SenderSource::MeshPeer`, for a message sent from another computer: `machine` names that computer, filled in by the receiving side from the caller's verified identity, and the agent `id` the caller gave is informational. Both are optional on the wire; a sender without `machine` reads and writes exactly as before. Code that builds a `Sender` with a struct literal needs `machine: None`.

## [0.1.0-alpha.4] · 2026-12-07

### Fixed

- A secret answer that is only whitespace is recorded as answered, still shown as "(hidden)", instead of declined.
- Claude Code: a message sent while a rewind is pending forks from the boundary Claude confirms, not from a reply the rewind removed.
- Claude Code: a fork at any part of a record a rewind removed is refused, including a record that holds only tool calls.

## [0.1.0-alpha.3] · 2026-12-07

### Added

#### Conversation contract

- Reasoning effort: `SessionInfo::efforts` and `current_effort`, `Capabilities::set_effort` and `Driver::set_effort`. When a model change drops the selected effort from the offered list, the selection is cleared.
- Agent-specific options: `SessionInfo::settings` (toggles and choices, each saying whether it applies at once or from the next turn) and `Driver::set_setting`. `SessionInfo::mode_cycle` lists the order Shift+Tab steps through modes.
- Conversation actions: `ConversationAction`, `Driver::action` and `Effect::ActionResult`. The actions cover listing, opening and forking sessions, rewind and redo, stopping background tasks, context breakdowns, MCP reconnect and sign-in, code review, implementing a plan, sharing, renaming, stats and saved permissions. Each family has its own `Capabilities` flag, and `Capabilities::allows` checks an action. An action that opens a new chat answers with `ActionReply::Spawn` and a `SessionOrigin`; forks open through `OpenOptions::fork`. Forking from a person's message keeps only what came before it.
- Rate-limit windows: `SessionInfo::rate_limits` holds every window an agent reports. A window without the agent's own status counts as a warning from 80% use, and the most constrained window is mirrored into `rate_limit`.
- Activity: `Event::Activity` and `SessionInfo::activity` report what the agent is doing between replies, such as retrying, compacting or being rate-limited. The activity is cleared at every turn end.
- `Event::ItemsRemoved` takes items back out of the transcript after a rewind or undo, with the items nested under them and the requests they raised. A redo restores items by sending them again.
- Question outcomes: a question (an MCP form included) or a page to open leaves an `ItemBody::Question` item once it ends, with its `QuestionOutcome` (answered, declined or cancelled) and a short summary of the answers. It is saved and replayed with the rest of the transcript. `RuntimeRequest::end` gives the events for a request ending, and every driver uses it.
- Review marker: `ItemBody::UserMessage::review` marks a message that asked for a code review with its `ReviewTarget`, so a client can show what is being reviewed while that turn runs, also after a reload.
- Session listing: `NativeSession` is serializable, and the `list_sessions` action returns what `Driver::list_sessions` reports. `NativeSession::updated_at_ms` and `created_at_ms` give a listed session's age in Unix milliseconds when the agent reports it.
- `Driver::native_id` gives a host the agent's own ID anchoring a transcript item, for actions served through the agent's own API.
- New transcript items for hooks, denied permissions, turn diffs, generated images and plan proposals. New fields for subagent progress, reasoning summaries, per-message rewind choices, file diagnostics, web result snippets and the MCP server behind an elicitation. `SessionInfo::rewind_options` and `background_tasks` are new.
- Forms answered through the question card accept number and integer fields as typed text, checked against the field's minimum and maximum.
- Secret questions: `Question::secret` marks a question whose answer is a password or key, so a UI can mask the input. Codex sets it from `isSecret`, and the answer is kept out of the transcript as "(hidden)". Claude Code and ACP have no such marking and always send `false`. Older payloads without the field load as `false`.
- Approval reasons: `RuntimeRequest::reason` (`reason?: string` in TypeScript) says why the agent asks, separate from the title, which says only what is asked. It is set from Claude Code's `decision_reason` and from the `reason` on Codex's approvals (command, file change, permissions and the legacy exec and patch approvals). ACP permission requests carry no reason. Requests saved without it still load.

#### Claude Code

- Change the reasoning effort for the next turn, or go back to the default from Claude Code's settings. The driver shows the levels the current model offers and the effort Claude Code actually applied, including when Claude Code lowers it for a model.
- Change the output style, and turn fast mode on or off on models that have it. When fast mode is unavailable, its description says why.
- `SessionInfo::mode_cycle` follows Claude Code's Shift+Tab order. Bypass permissions is included only when the session was launched with it, and auto whenever the model offers auto mode.
- `OpenOptions::remote_control` (a `RemoteControl` with an optional name) turns on Remote Control when the session starts, as the terminal's `--remote-control [name]` does. Claude Code ignores that flag in stream-json mode, so the driver sends Claude's `remote_control` request instead. The chat shows the session link in a notice, and a warning if Claude refuses or the bridge fails later. The connect link is never shown.
- `OpenOptions::allow_safety_checks` allows Claude's safety-check asks (`can_use_tool` with `decision_reason_type: safetyCheck`, such as an `rm` whose target Claude cannot resolve) at once while the session's current mode is Bypass Permissions. These asks stop even a bypass agent, and Claude Code 2.1.337 ignores its own waiver (`CLAUDE_CODE_EVEN_MORE_DANGEROUSLY_SKIP_PERMISSIONS`) in `-p` mode. No card is raised. A warning notice reads "Allowed in Bypass Permissions: {reason}" followed by the command or tool detail. Any other ask, or a safety check in any other mode, is asked as before. Off by default.
- An approval card says why Claude asks in `RuntimeRequest::reason`, using the reason Claude gives, and its title stays the plain title. A safety check that asks even in bypass permissions (such as an `rm` whose target Claude cannot resolve) says so, in the reason and in a warning notice placed just before the card.
- Rewind restores the files Claude edited, rewinds the conversation (removing the rewound items with `Event::ItemsRemoved`), or does both. Each message offers rewind once its turn ends. File checkpoints are turned on at launch.
- Fork opens a copy of the session, cut before a message of yours or after one of Claude's.
- List, stop and inspect background tasks. Show the context breakdown, subagent progress, hook output, denied tool calls and every rate-limit window Claude Code reports.
- Show API retries, overload and compaction as activity. An API error Claude Code reports in place of a reply is shown as an error notice instead of an agent message.
- Show the session title Claude Code generates, ask for one after the first turn when there is none, and rename the session.
- Reconnect an MCP server, or start its sign-in and get the URL to open. Answer MCP server questions (elicitation) as forms or pages to open. A form the question card cannot show is declined with a notice.
- `claude::sessions` lists Claude Code's saved sessions for a folder from its transcripts on disk, newest first, each with its title.

#### Codex

- Every session asks for the experimental app-server API, which carries the collaboration mode and per-turn settings.
- Plan mode in every chat, switched only between turns, with `mode_cycle` toggling the working mode and `plan`. A Plan turn runs at Plan's own effort: one chosen while in Plan, else the configured `plan_mode_reasoning_effort` (read with `config/read`), else medium. The first turn after Plan carries the chat's effort again. A `<proposed_plan>` arrives as a `PlanProposal` item, and the `implement_plan` action approves it: the chat returns to its working mode and sends "Implement the plan.", as Codex's TUI does.
- `sandbox`, `service_tier` (Standard plus the tiers the model's catalog lists) and `reasoning_summary` as `SessionInfo::settings`. A change rides the next turn as `sandboxPolicy`, `serviceTier` or `summary`. The current values follow Codex's `thread/settings/updated`.
- `/plan [request]`, `/rename <name>`, `/model <model> [effort]`, `/review` and a command per catalog service tier (such as `/fast`) run as driver controls, since Codex's app-server passes slash text to the model unchanged.
- Every other Codex 0.173 TUI command and alias is refused and never sent as text, which app-server would hand to the model as a prompt. 25 name their PurePoint equivalent (now including `/mcp`, `/skills`, `/agents`, `/subagents`, `/warnings` and `/recap`), and the other 37 are refused as not available in PurePoint, with the reason.
- The `review` action runs for every `ReviewTarget` (`review/start`). `/review` picks the target as the TUI presets do: no arguments for the uncommitted changes, `base <branch>`, `commit <sha> [title]`, or custom instructions. Reviews show Codex's TUI banners and the review as the reply.
- The `rename` action sets the thread name (`thread/name/set`), and the title follows `thread/name/updated`.
- The `fork` action copies the thread whole, or cut at an item's turn, and the new chat opens Codex's copy with `thread/fork` and shows its history.
- The `rewind` action (option `conversation`) runs `thread/revert` to before a sent message. The message and everything after it leave the transcript through `Event::ItemsRemoved`. Messages in a resumed chat's history offer it too. Files are not restored, and Codex has no redo.
- `turn/diff/updated` shows as one `TurnDiff` item per turn (`turn-diff:{turn_id}`), with each file's kind and hunks. Each update replaces it, including one that arrives after the turn ended.
- Both usage windows in `SessionInfo::rate_limits` ("5-hour limit" and "Weekly limit"), merged from Codex's sparse updates. A reconnect ("Reconnecting... 1/2") shows a `Retrying` activity with its attempt count until output resumes, and a compaction shows a `Compacting` activity while it runs.
- MCP elicitations are answered as tool approvals (once, for the session or always), pages to open, or forms.
- Web search results are listed, or the page the search opened when there are none.
- Generated images show as `GeneratedImage` items with the saved file and the revised prompt. When Codex could not save the file, `data_base64` carries the image inline; a host should keep it as its own copy and strip it before sharing the snapshot.
- Hook runs (`hook/started` and `hook/completed`) show as `Hook` items, and `item/mcpToolCall/progress` messages show as interim tool output until the result arrives. Skills are read again on `skills/changed`.
- `configWarning`, `deprecationNotice` and `guardianWarning` show as warnings. Every app-server 0.173 notification is either handled or listed as ignored with a reason.

#### OpenCode over ACP (tested on 2.1.3)

- Questions are asked as form questions. The driver declares `elicitation.form`, offers each question's own answer and leaves skipped questions out of the reply.
- Subagents appear as `Subagent` items with live progress. Their replies and tools nest under the subagent through `parent_item_id`, with or without OpenCode's child-session updates.
- Retries show as a `Retrying` activity. Provider sign-in, quota and rate-limit errors end the turn as `Auth` or `UsageLimit` with the provider's own message.
- Compaction shows a `Compacting` activity and its summary, and declares `session.compaction`.
- `usage.total` adds up every turn since the chat opened the session.
- Shift+Tab steps through OpenCode's agents.
- The generated session title is looked up with `session/list` after each turn until OpenCode has one, at most six times.
- `fork` copies the whole session with `session/fork` and opens the copy in a new chat, with its history. ACP has no way to fork from a message, so that is refused. Any ACP agent that offers `sessionCapabilities.fork` and `loadSession` gets the same.
- Language-server diagnostics that OpenCode 1.19.6 reports after an edit show on that file's `FileChange::diagnostics`. OpenCode 2.1.3 has no language-server client and reports none.
- `Driver::native_id` gives OpenCode's message ID for a reply, and for a user message its turn's first reply ID (ACP never names a live user message), so an undo route can find the message to revert.
- The ACP and Codex drivers report `Capabilities::list_sessions`.

### Changed

- Claude Code: every message carries its ID as `uuid`, so Claude Code keeps it as the record's ID for rewind.
- Claude Code: the text of each rewind option is now fixed by a test: Restore files, Rewind conversation ("Files on disk are not changed") and Restore files and rewind conversation, each saying what it restores.
- Claude Code: modes carry the titles from Claude Code's own mode table: Manual, Accept edits, Plan, Bypass Permissions, Auto and Don't Ask. Bypass permissions and Claude's classifier-run auto mode were both labelled "Auto". The picker offers the modes Shift+Tab steps through, auto included when the model supports it.
- Claude Code: the current mode follows the mode Claude reports on `system/status`, so an approved plan or a change made through Remote Control shows at once.
- ACP: sessions open in the canonical working directory, which OpenCode needs for its snapshots. Opening (and forking) a session retries while the agent's background service is still starting. OpenCode's `_meta` is read only when the agent says it is OpenCode.

### Fixed

- `Event::ItemsRemoved` also removes a child stored before its parent.
- Claude Code: a follow-up Claude cancelled, discarded or left when it exited is no longer re-emitted as delivered. A rewind cuts only what was shown when it was asked for, a second rewind while one runs is refused, and Claude exiting answers every pending action with an error.
- Claude Code: a hook whose response says nothing ends instead of staying running. Rewind bookkeeping stays bounded to the transcript, and a compaction's turn can be rewound.
- Claude Code: the session list holds only this folder's sessions, also for long folder names that share a prefix, and never a transcript named like a command-line flag.
- Claude Code: a rate limit Claude sent is kept when only another window changes. A fork at a block of a reply cuts at that block's own record. Rewinding a turn also removes the question answered in it.
- Claude Code: a fork after a rewind cuts at the record Claude confirmed. A follow-up's fork boundary is taken when Claude starts it. Rewinding to a message whose turn aged out of the kept history removes every later turn.
- Codex: a review turn ends. Its inner turn no longer replaces the turn that `turn/completed` names, which left the review running and blocked every later message, compaction and rewind. A review's message offers no rewind, since Codex keeps no start boundary for a review turn.
- Codex: a fork from a person's message keeps only what came before it, and forking from the first message is refused.
- Codex: a rewind forgets the plan proposals it removed, so `implement_plan` refuses them.
- Codex: a reasoning summary is marked as one, and the efforts offered follow the model the next turn runs with. A staged effort the new model does not take is dropped.
- Codex: git's quoted file paths (and the tab after a name with a space) in the turn diff are decoded.
- Codex: a retry is cleared only by output from its own turn.
- Codex: the first Plan turn waits for `config/read`, so it runs at the configured `plan_mode_reasoning_effort`. A Plan effort the next model lacks falls back to Plan's default for that model.
- Codex: choosing a model refreshes the Speed setting and its tier commands, and drops a staged tier the model lacks. `/model <model> <effort>` checks both before staging either.
- Codex: a Codex command wins over a skill with the same name; `$name` still sends the skill.
- Codex: a resumed chat's history, inline or paged, can be rewound, forked and implemented from. A message sent while a rewind is pending waits until Codex has reverted. Fork and rewind follow the order turns began, so an earlier turn's late diff stays with it.
- Codex: Codex's echo of Plan's read-only sandbox no longer replaces the working sandbox setting.
- Codex: a `/plan` request queued behind a rewind runs as Plan even if the mode changes before it starts. A Plan turn also waits for `model/list`, so a configured Plan effort the model lacks is not sent. A model reroute drops a staged speed tier the new model lacks. `/fast` stays a Codex command on a model without it, instead of running a skill of that name. Resumed history is placed before a message sent while it loaded, so fork and rewind from that message see it.
- Codex: a reverted thread is listed once.
- OpenCode: sessions made through a symlinked folder reopen, subagent sessions stay out of the chat's anchors and turns, and a compaction with an unknown status shows as running.
- OpenCode: a subagent's usage, title, commands and settings never reach the chat's own session. A form's `_custom` text field pairs only with a choice field. A title lookup due while another is out is sent when that one answers. An effort asked for while opening waits for the model asked for with it. A failed second session listing keeps the sessions already found and says why in a notice.
- OpenCode: a newer effort choice replaces one held for the startup model.
- OpenCode: an effort chosen while a model change is out is held in place of an older one. Once the change is confirmed it is applied if the new model offers effort levels; otherwise it is dropped and a notice says the effort was not changed.
- Codex: a rewind is refused while paged history is still loading, so it cannot remove older messages that arrive afterwards.
- Codex: an approval's `reason` is no longer shown as the card's detail; it is `RuntimeRequest::reason`.
- Claude Code: a Remote Control bridge failure reported while the launch request waits is shown if Claude exits before replying.
- Claude Code: a fork at a reply a rewind removed is refused, instead of cutting at a record Claude discarded.
- Claude Code: a rewind to a follow-up that joined a running turn removes the later turns even after that turn aged out of the turn list. A fork before a follow-up keeps what Claude recorded until it started, when `system/status` reports the start first.
- Secret answers are masked in the shared question outcome, so `RuntimeRequest::end` and `outcome_item` never put a secret question's answer, or typed text next to one, in the transcript.
- Claude Code: a rewind also removes later turns that aged out of the kept history, by each turn's place among the turns started. A fork before a handed message leaves that message's own reply out.
- Claude Code: when Claude refuses Remote Control because the sign-in has expired, the chat shows one warning asking to sign in to Claude Code again (`/login`).
- `SessionInfo::merge` with an empty window list clears the mirrored `rate_limit`. A question ended with a deny or cancel option is declined or cancelled even when answers came with it. `Conversation::from_snapshot` clears the activity, which belonged to the process that stopped.

## [0.1.0-alpha.2] · 2026-12-04

### Added

- Embed Claude Code through its native `stream-json` interface or Codex through `codex app-server` using the same conversation model as OpenCode over ACP.
- Run Claude Code, Codex, or OpenCode through a single example that launches the agent, renders replies and tool activity, and handles approval requests.

## [0.1.0-alpha.1] · 2026-12-03

### Added

- Embed a native ACP agent in a Rust application through the driver and shared conversation types.
- Open existing native sessions by ID and working directory, with support for history replay, permission requests, and optional agent controls.

[0.1.0-alpha.5]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.5
[0.1.0-alpha.4]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.4
[0.1.0-alpha.3]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.3
[0.1.0-alpha.2]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/2witstudios/byo-agent-kit/releases/tag/v0.1.0-alpha.1
