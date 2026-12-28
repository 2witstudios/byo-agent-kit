//! Claude Code over `--input-format stream-json --output-format stream-json`.
//!
//! This is the channel Anthropic's own Agent SDK uses to drive the installed
//! `claude` program, so the session runs on whatever login that program has.
//! Permission prompts arrive as `control_request` frames because the agent is
//! launched with `--permission-prompt-tool=stdio`.
//!
//! The recorded sessions in `tests/fixtures/conversation/live` replay through
//! this driver, covering replies, tool calls, permissions, and native controls.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};

use super::PreparedAttachment;
use super::driver::{
    GoalCommand, Turns, content_text, pretty, replace_diff, scoped, slash_command, str_at,
    with_mentions,
};
use super::{
    Account, Capabilities, CommandKind, CompactionStats, CompactionTrigger, Cost, Decision, Driver,
    DriverError, DriverKind, Effect, Event, FailureKind, FileChange, FileChangeKind, Hunk, Item,
    ItemBody, ItemStatus, McpServer, McpServerStatus, ModeOption, ModelOption, NoticeLevel,
    OpenOptions, OptionKind, PermissionMode, PlanEntry, PlanStatus, Question, QuestionOption,
    QueueState, QueuedMessage, RateLimit, RateLimitStatus, RequestKind, RequestOption,
    RequestStatus, RuntimeRequest, SendIds, SessionCommand, SessionInfo, SessionInfoUpdate, Thread,
    TokenCounts, ToolCategory, TurnStatus, Usage, UserMessage, WebResult,
};

const ALLOW: &str = "allow";
const ALLOW_REMEMBER: &str = "allow_remember";
const DENY: &str = "deny";
/// What `compact` sends: Claude's own command, answered without a model call
/// for the summary's turn (`claude-controls:203–219`).
const COMPACT: &str = "/compact";

/// The first Claude Code version tested to take `priority: "next"` input at a
/// tool boundary of the running turn.
const NATIVE_FOLLOW_UP_SINCE: &[u64] = &[2, 1, 332];

enum Block {
    Text { id: String, text: String },
    Reasoning { id: String, text: String },
    Other,
}

#[derive(Default)]
struct Stream {
    message_id: String,
    blocks: HashMap<u64, Block>,
}

struct ToolCall {
    name: String,
    input: Value,
    turn_id: Option<String>,
    /// The subagent item it ran under.
    parent: Option<String>,
    started_at_ms: Option<i64>,
}

struct Pending {
    request: RuntimeRequest,
    /// The agent's own ID for the request, which the reply must carry.
    native_id: String,
    input: Value,
    suggestions: Value,
}

/// A message waiting for the agent: held until the running turn ends, or
/// handed to Claude's own queue by "send now".
struct Outgoing {
    ids: SendIds,
    /// As shown in the transcript and the queue.
    text: String,
    /// The `message.content` blocks to write.
    content: Value,
    /// Whether the person's message item was shown (a compaction has none).
    shown: bool,
    queued: bool,
    /// For a host-owned steer, publish the item only when Claude starts it.
    steered_item: Option<Item>,
    interrupted_previous: bool,
    cancel_requested: bool,
    native_started: bool,
    follow_up_turn: Option<String>,
    native_queued: bool,
    /// The person's message as shown, which rewind and fork go back to.
    item: Option<Item>,
    /// Not the words of the person, in a session with a gate: Claude is to
    /// attach no file they mention, and to take them for no command.
    not_typed: bool,
}

impl Outgoing {
    /// Every message carries its own ID as `uuid`, which Claude keeps as the
    /// record's ID: `rewind_files` and `rewind_conversation` take it
    /// (`claude-rewind:20`).
    fn frame(&self) -> Value {
        let mut frame = json!({
            "type": "user",
            "message": {"role": "user", "content": self.content},
            "uuid": self.ids.message_id,
        });
        if self.not_typed {
            frame["text_not_typed"] = true.into();
        }
        frame
    }
}

/// End the turn of a message the agent never started.
fn never_ran(turn_id: String, queued: Option<String>, error: &str, out: &mut Vec<Effect>) {
    if let Some(id) = queued {
        out.push(Effect::event(Event::Unqueued { id }));
    }
    out.push(Effect::event(Event::TurnStarted {
        started_at_ms: None,
        turn_id: turn_id.clone(),
    }));
    out.push(Effect::event(Event::TurnEnded {
        stop_reason: None,
        ended_at_ms: None,
        failure: Default::default(),
        retry_at_ms: Default::default(),
        turn_id,
        status: TurnStatus::Failed,
        error: Some(error.to_owned()),
        usage: None,
    }));
}

/// A state machine for a Claude Code connection.
pub struct ClaudeDriver {
    options: OpenOptions,
    turns: Turns,
    thread: Thread,
    /// Message the stream events currently belong to.
    streams: HashMap<Option<String>, Stream>,
    /// Messages whose text arrived as stream events, so the full `assistant`
    /// frame that follows must not add it a second time.
    streamed: HashSet<String>,
    unstreamed: u64,
    tools: HashMap<String, ToolCall>,
    pending: HashMap<String, Pending>,
    control_seq: u64,
    /// Control requests this driver sent and is waiting on, by request ID.
    controls: HashMap<String, Value>,
    /// A `bridge_state` failure seen while our `remote_control` request
    /// waits: Claude's reply says the same, but if Claude exits first this
    /// is the only word of it (the reason, if any).
    bridge_failed: Option<Option<String>>,
    initialized: bool,
    /// Why the session was not opened.
    open_error: Option<String>,
    /// Claude has asked the host's gate something, so it does ask it.
    gate_seen: bool,
    /// The last usage-limit notice: whether the request was refused, and when the limit resets.
    limit: Option<(bool, Option<i64>)>,
    /// The agent named a sign-in problem during this turn.
    auth_failed: bool,
    /// Messages held until the agent is free, oldest first (CONV-007).
    held: VecDeque<Outgoing>,
    /// Messages Claude owns that have yet to start.
    handed: Vec<Outgoing>,
    /// The current process advertised both native queue controls.
    steer: bool,
    native_follow_up: bool,
    compactions: u64,
    session: SessionInfo,
    /// `initialize.commands` as Claude listed them.
    commands: Vec<Value>,
    slash_commands: Vec<String>,
    skills: HashSet<String>,
    agents: Vec<SessionCommand>,
    /// `initialize.models`: what `set_model` takes, and what it resolves to.
    models: Vec<(String, String)>,
    /// The configured or confirmed alias, when several resolve to one model.
    model_alias: Option<String>,
    /// The agent's own current model, as it names it.
    model_resolved: Option<String>,
    mode: Option<String>,
    /// The model of the latest call, whose context window applies.
    call_model: Option<String>,
    last_call: Option<TokenCounts>,
    total: Option<TokenCounts>,
    context_used: u64,
    context_window: Option<u64>,
    /// Where Claude compacts by itself (`get_context_usage`
    /// `autoCompactThreshold`); `None` when it has not said or auto-compact
    /// is off.
    compact_at: Option<u64>,
    /// The model and window `compact_at` was last asked for: a change asks
    /// again, since the threshold follows both.
    compact_asked: Option<(Option<String>, Option<u64>)>,
    cost: Option<Cost>,
    /// Subagent items by the native ID of the tool call that started them.
    subagents: HashMap<String, Item>,
    /// `task_id` to the tool call that started the task.
    tasks: HashMap<String, String>,
    /// The compaction item still waiting for its summary.
    compaction: Option<Item>,
    parity: parity::Parity,
}

impl ClaudeDriver {
    /// Create the driver for a new or resumed Claude Code session.
    pub fn new(options: OpenOptions) -> Self {
        let thread = Thread {
            agent_version: options.agent_version.clone(),
            driver: DriverKind::Claude,
            // A fork gets its own ID from Claude, in `system/init`.
            native_session_id: if options.fork.is_some() {
                None
            } else {
                options.resume.clone().or(options.session_id.clone())
            },
            model: options.model.clone(),
        };
        Self {
            model_alias: options.model.clone(),
            options,
            turns: Turns::default(),
            thread,
            streams: HashMap::new(),
            streamed: HashSet::new(),
            unstreamed: 0,
            tools: HashMap::new(),
            pending: HashMap::new(),
            control_seq: 0,
            controls: HashMap::new(),
            bridge_failed: None,
            initialized: false,
            open_error: None,
            gate_seen: false,
            limit: None,
            auth_failed: false,
            held: VecDeque::new(),
            handed: Vec::new(),
            steer: false,
            native_follow_up: false,
            compactions: 0,
            session: SessionInfo::default(),
            commands: Vec::new(),
            slash_commands: Vec::new(),
            skills: HashSet::new(),
            agents: Vec::new(),
            models: Vec::new(),
            model_resolved: None,
            mode: None,
            call_model: None,
            last_call: None,
            total: None,
            context_used: 0,
            context_window: None,
            compact_at: None,
            compact_asked: None,
            cost: None,
            subagents: HashMap::new(),
            tasks: HashMap::new(),
            compaction: None,
            parity: parity::Parity::default(),
        }
    }

    // ----- Controls (protocol 17). The `Driver` trait delegates to these.

    /// Submit a message with images and `@` mentions. Images go as base64
    /// `image` content blocks (`claude-commands:90`); mentions as `@path` in
    /// the text, which Claude expands itself (`claude-commands:77–88`).
    pub fn send_message(
        &mut self,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_message_with_ids(
            SendIds {
                message_id: uuid::Uuid::new_v4().to_string(),
                turn_id: uuid::Uuid::new_v4().to_string(),
            },
            message,
            attachments,
        )
    }

    /// Submit a message using IDs already assigned by the conversation host.
    pub fn send_message_with_ids(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        if matches!(
            slash_command(&message.text).0,
            Some("model" | "permissions" | "effort")
        ) {
            return Err(DriverError::InvalidDecision(
                "Use the model and mode controls in chat.".into(),
            ));
        }
        if slash_command(&message.text).0 == Some("goal")
            && (!message.attachments.is_empty() || !message.mentions.is_empty())
        {
            return Err(DriverError::InvalidDecision("/goal takes text only".into()));
        }
        let (mut outgoing, item) = self.prepare_message(ids, message, attachments)?;
        if slash_command(&message.text).0 == Some("goal") {
            outgoing.content[0]["text"] = message.text.trim().into();
        }
        let mut out = vec![Effect::event(Event::Item { item })];
        outgoing.queued = self.busy();
        if outgoing.queued {
            out.push(Effect::event(Event::Queued {
                message: QueuedMessage {
                    id: outgoing.ids.message_id.clone(),
                    text: outgoing.text.clone(),
                    state: QueueState::Held,
                    sender: message.sender.clone(),
                },
            }));
        }
        self.held.push_back(outgoing);
        self.pump(&mut out);
        self.note_shown(&out);
        Ok(out)
    }

    fn prepare_message(
        &self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<(Outgoing, Item), DriverError> {
        let text = with_mentions(&message.text, &message.mentions);
        if text.trim().is_empty() && message.attachments.is_empty() {
            return Err(DriverError::EmptyMessage);
        }
        let mut content = Vec::new();
        if !text.is_empty() {
            content.push(json!({"type": "text", "text": text}));
        }
        if message.attachments.len() != attachments.len() {
            return Err(DriverError::InvalidDecision(
                "attachment content is missing".into(),
            ));
        }
        for (attachment, prepared) in message.attachments.iter().zip(attachments) {
            let PreparedAttachment::Bytes(bytes) = prepared else {
                return Err(DriverError::InvalidDecision(
                    "attachment needs image bytes".into(),
                ));
            };
            content.push(image_block(&attachment.path, &attachment.mime, bytes)?);
        }
        if !message.text.trim_start().starts_with('/')
            && let Some(context) = message.sender_context()
        {
            content.push(json!({"type": "text", "text": context}));
        }
        let mut item = Item::new(
            ids.message_id.clone(),
            Some(ids.turn_id.clone()),
            ItemStatus::Completed,
            ItemBody::UserMessage {
                text: text.clone(),
                attachments: (!message.attachments.is_empty()).then(|| message.attachments.clone()),
                mentions: (!message.mentions.is_empty()).then(|| message.mentions.clone()),
                rewind: None,
                review: None,
            },
        );
        item.sender.clone_from(&message.sender);
        let outgoing = Outgoing {
            ids,
            text,
            content: Value::Array(content),
            shown: true,
            queued: false,
            steered_item: None,
            interrupted_previous: false,
            cancel_requested: false,
            native_started: false,
            follow_up_turn: None,
            native_queued: false,
            item: Some(item.clone()),
            not_typed: self.options.tool_gate.is_some() && !message.is_the_persons(),
        };
        Ok((outgoing, item))
    }

    fn hand_off(&mut self, message: Outgoing) -> Vec<Effect> {
        let mut frame = message.frame();
        if let Some(item) = &message.item {
            self.note_sent(item);
        }
        frame["priority"] = json!(if message.follow_up_turn.is_some() {
            "next"
        } else {
            "now"
        });
        let title = self.ask_title(&message.ids.message_id, &message.text);
        self.handed.push(message);
        std::iter::once(Effect::Write(frame)).chain(title).collect()
    }

    /// Ask Claude to switch models (`claude-controls:24–27`). The snapshot
    /// changes when Claude confirms (CONV-029).
    pub fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        Ok(vec![self.control("set_model", json!({"model": model}))])
    }

    /// Ask Claude to switch permission mode (`claude-controls:45–47`).
    pub fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        if self.options.tool_gate.is_some() {
            return Err(DriverError::Unsupported("changing the mode"));
        }
        Ok(vec![
            self.control("set_permission_mode", json!({"mode": mode})),
        ])
    }

    /// Send a waiting message now. With a turn running Claude cuts it short
    /// and runs the message next (`priority: "now"`, `claude-steer:27–36`);
    /// with none it simply goes next.
    pub fn send_now(&mut self, queued_id: &str) -> Result<Vec<Effect>, DriverError> {
        if !self.steer {
            return Err(DriverError::Unsupported("sending a queued message now"));
        }
        let mut out = Vec::new();
        if let Some(at) = self.held.iter().position(|m| m.ids.message_id == queued_id) {
            let message = self.held.remove(at).expect("found above");
            out.push(Effect::event(Event::Queued {
                message: QueuedMessage {
                    id: queued_id.to_owned(),
                    text: message.text.clone(),
                    state: QueueState::HandedOver,
                    sender: None,
                },
            }));
            let mut sent = self.hand_off(message);
            sent.append(&mut out);
            return Ok(sent);
        }
        if self.handed.iter().any(|m| m.ids.message_id == queued_id) {
            // Already on its way.
            return Ok(out);
        }
        Err(not_queued(queued_id))
    }

    /// Drop a waiting message: still held, it is simply never sent; handed
    /// to Claude, Claude is asked to drop it (`cancel_async_message`,
    /// `claude-controls:180–184`) and it leaves the queue when Claude says so.
    pub fn cancel_queued(&mut self, queued_id: &str) -> Result<Vec<Effect>, DriverError> {
        if let Some(at) = self.held.iter().position(|m| m.ids.message_id == queued_id) {
            let message = self.held.remove(at).expect("found above");
            let mut out = Vec::new();
            if message.queued {
                out.push(Effect::event(Event::Unqueued {
                    id: message.ids.message_id.clone(),
                }));
            }
            if message.shown {
                out.push(withdrawn(&message));
            }
            return Ok(out);
        }
        if let Some(message) = self
            .handed
            .iter_mut()
            .find(|m| m.ids.message_id == queued_id)
        {
            if !self.steer && message.follow_up_turn.is_none() {
                return Err(DriverError::Unsupported(
                    "cancelling a message queued by Claude",
                ));
            }
            message.cancel_requested = true;
            return Ok(vec![self.control(
                "cancel_async_message",
                json!({"message_uuid": queued_id}),
            )]);
        }
        Err(not_queued(queued_id))
    }

    /// Compact the conversation with Claude's own `/compact`, as a turn of
    /// its own after any running one. Its result is a compaction item.
    pub fn compact(&mut self) -> Result<Vec<Effect>, DriverError> {
        self.held.push_back(Outgoing {
            ids: SendIds {
                message_id: uuid::Uuid::new_v4().to_string(),
                turn_id: uuid::Uuid::new_v4().to_string(),
            },
            text: COMPACT.into(),
            content: json!([{"type": "text", "text": COMPACT}]),
            shown: false,
            queued: false,
            steered_item: None,
            interrupted_previous: false,
            cancel_requested: false,
            native_started: false,
            follow_up_turn: None,
            native_queued: false,
            item: None,
            not_typed: false,
        });
        let mut out = Vec::new();
        self.pump(&mut out);
        self.note_shown(&out);
        Ok(out)
    }

    // ----- Internals

    fn control(&mut self, subtype: &str, mut request: Value) -> Effect {
        self.control_seq += 1;
        let id = format!("pu-{subtype}-{}", self.control_seq);
        request["subtype"] = json!(subtype);
        if matches!(
            subtype,
            "set_model" | "set_permission_mode" | "remote_control"
        ) {
            self.controls.insert(id.clone(), request.clone());
        }
        Effect::Write(json!({
            "type": "control_request",
            "request_id": id,
            "request": request,
        }))
    }

    /// Give the agent the next held message, if it is free. Nothing goes
    /// while a message sent now waits to start: it is the next turn.
    fn pump(&mut self, out: &mut Vec<Effect>) {
        if let Some(error) = self.open_error.clone() {
            for message in std::mem::take(&mut self.held) {
                let handed = message.queued.then_some(message.ids.message_id);
                never_ran(message.ids.turn_id, handed, &error, out);
            }
            return;
        }
        if self.turns.current().is_some()
            || !self.handed.is_empty()
            || (self.initialized
                && self.controls.values().any(|request| {
                    matches!(
                        str_at(request, "subtype"),
                        "set_model" | "set_permission_mode"
                    )
                }))
        {
            return;
        }
        if self
            .held
            .front()
            .is_some_and(|message| slash_command(&message.text).0 == Some("goal"))
            && !self.initialized
        {
            return;
        }
        let Some(message) = self.held.pop_front() else {
            return;
        };
        if let (Some("goal"), argument) = slash_command(&message.text) {
            let error = if !self
                .commands
                .iter()
                .any(|command| command["name"] == "goal" && command["builtin"] == true)
            {
                Some("This Claude Code build did not advertise its native goal command.")
            } else if matches!(
                GoalCommand::parse(argument),
                GoalCommand::Pause | GoalCommand::Resume
            ) {
                Some("Claude Code supports /goal <condition> and /goal clear.")
            } else {
                None
            };
            if let Some(error) = error {
                if message.queued {
                    out.push(Effect::event(Event::Unqueued {
                        id: message.ids.message_id.clone(),
                    }));
                }
                out.push(Effect::event(Event::Item {
                    item: Item::new(
                        self.id("goal-unavailable"),
                        None,
                        ItemStatus::Completed,
                        ItemBody::Notice {
                            level: NoticeLevel::Error,
                            text: error.into(),
                        },
                    ),
                }));
                out.push(Effect::ControlComplete {
                    message_id: message.ids.message_id,
                    error: Some(error.into()),
                });
                return;
            }
        }
        if let Some(turn_id) = self.open_turn(&message) {
            if message.queued {
                out.push(Effect::event(Event::Unqueued {
                    id: message.ids.message_id.clone(),
                }));
            }
            out.push(Effect::event(Event::TurnStarted {
                turn_id,
                started_at_ms: None,
            }));
            if let Some(item) = &message.item {
                self.note_sent(item);
            }
            out.push(Effect::Write(message.frame()));
            out.extend(self.ask_title(&message.ids.message_id, &message.text));
        }
    }

    /// Make the message's turn the current one. Its item was shown when it
    /// was submitted, so the one `Turns` makes is dropped.
    fn open_turn(&mut self, message: &Outgoing) -> Option<String> {
        let text = if message.text.trim().is_empty() {
            "(image)"
        } else {
            &message.text
        };
        self.turns.submit(message.ids.clone(), text).ok()?;
        self.turns.next().map(|(turn_id, _)| turn_id)
    }

    fn id(&self, native: &str) -> String {
        scoped(&self.options.id_scope, native)
    }

    fn turn(&self) -> Option<String> {
        self.turns.current().map(str::to_owned)
    }

    /// Merge into the session info, sending only the fields that changed:
    /// `system/init` repeats on every turn.
    fn publish(&mut self, update: SessionInfoUpdate, out: &mut Vec<Effect>) {
        let s = &self.session;
        fn keep<T: PartialEq>(new: Option<T>, old: &T) -> Option<T> {
            new.filter(|v| v != old)
        }
        fn keep_some<T: PartialEq>(new: Option<T>, old: &Option<T>) -> Option<T> {
            new.filter(|v| old.as_ref() != Some(v))
        }
        let rate_limits = keep(update.rate_limits, &s.rate_limits);
        // New windows without the scalar would make it the most constrained
        // window: keep the one Claude sent, even unchanged.
        let rate_limit = if rate_limits.is_some() {
            update.rate_limit
        } else {
            keep_some(update.rate_limit, &s.rate_limit)
        };
        let changed = SessionInfoUpdate {
            goal: keep_some(update.goal, &s.goal),
            title: keep_some(update.title, &s.title),
            commands: keep(update.commands, &s.commands),
            models: keep(update.models, &s.models),
            current_model: keep_some(update.current_model, &s.current_model),
            modes: keep(update.modes, &s.modes),
            current_mode: keep_some(update.current_mode, &s.current_mode),
            efforts: keep(update.efforts, &s.efforts),
            current_effort: keep_some(update.current_effort, &s.current_effort),
            usage: keep_some(update.usage, &s.usage),
            rate_limit,
            mcp_servers: keep(update.mcp_servers, &s.mcp_servers),
            account: keep_some(update.account, &s.account),
            rate_limits,
            settings: keep(update.settings, &s.settings),
            mode_cycle: keep(update.mode_cycle, &s.mode_cycle),
            rewind_options: keep(update.rewind_options, &s.rewind_options),
            background_tasks: keep(update.background_tasks, &s.background_tasks),
        };
        if self.session.merge(&changed) {
            out.push(Effect::event(Event::SessionInfo {
                session: Box::new(changed),
            }));
        }
    }

    /// `initialize.commands` with each one's kind: a skill when
    /// `system/init.skills` names it, an agent when `initialize.agents` does.
    fn session_commands(&self) -> Vec<SessionCommand> {
        let kind = |name: &str| {
            if self.skills.contains(name) {
                CommandKind::Skill
            } else if self.agents.iter().any(|agent| agent.name == name) {
                CommandKind::Agent
            } else {
                CommandKind::Command
            }
        };
        let mut commands: Vec<_> = self
            .commands
            .iter()
            .filter_map(|c| {
                let name = str_at(c, "name");
                if name.is_empty() || matches!(name, "model" | "permissions" | "effort" | "clear") {
                    return None;
                }
                let hint = str_at(c, "argumentHint");
                Some(SessionCommand {
                    name: name.to_owned(),
                    description: str_at(c, "description").to_owned(),
                    argument_hint: (!hint.is_empty()).then(|| hint.to_owned()),
                    kind: kind(name),
                })
            })
            .collect();
        for agent in &self.agents {
            if !commands.iter().any(|command| command.name == agent.name) {
                commands.push(agent.clone());
            }
        }
        // These commands run locally in stream mode (A2), even when
        // Claude's command list omits one, as it does for /cost.
        for name in self
            .slash_commands
            .iter()
            .map(String::as_str)
            .filter(|name| !matches!(*name, "model" | "permissions" | "effort" | "clear"))
            .chain(["context", "cost", "compact"])
        {
            if !commands.iter().any(|command| command.name == name) {
                commands.push(SessionCommand {
                    name: name.to_owned(),
                    description: String::new(),
                    argument_hint: None,
                    kind: kind(name),
                });
            }
        }
        super::driver::session_commands(&mut commands);
        commands
    }

    /// The modes Shift+Tab steps through, as Claude Code titles them, plus
    /// the current one if Claude runs in a mode of its own.
    fn session_modes(&self) -> Vec<ModeOption> {
        let mut modes: Vec<ModeOption> = self
            .mode_cycle()
            .into_iter()
            .map(|id| ModeOption {
                label: mode_label(&id),
                id,
                description: None,
            })
            .collect();
        // A mode of Claude's own stays on offer once left. Auto does not: the
        // cycle has it whenever the model does.
        for mode in &self.session.modes {
            if mode.id != "auto" && !modes.iter().any(|m| m.id == mode.id) {
                modes.push(mode.clone());
            }
        }
        if let Some(current) = &self.mode
            && !modes.iter().any(|m| m.id == *current)
        {
            modes.push(ModeOption {
                id: current.clone(),
                label: mode_label(current),
                description: None,
            });
        }
        modes
    }

    /// The model option the agent is on: the one asked for when it resolves
    /// to it, else the first listed that does.
    fn current_model(&self) -> Option<String> {
        let resolved = self.model_resolved.as_deref()?;
        let names = |(value, real): &(String, String)| value == resolved || real == resolved;
        if let Some(asked) = &self.model_alias
            && self.models.iter().any(|m| m.0 == *asked && names(m))
        {
            return Some(asked.clone());
        }
        let found = self
            .models
            .iter()
            .find(|m| m.0 == resolved)
            .or_else(|| self.models.iter().find(|m| names(m) && m.0 != "default"))
            .or_else(|| self.models.iter().find(|m| names(m)));
        Some(found.map_or_else(|| resolved.to_owned(), |m| m.0.clone()))
    }

    fn usage(&self) -> Usage {
        Usage {
            total: self.total,
            last: self.last_call,
            context_used: self.context_used,
            context_window: self.context_window,
            compact_at: self.compact_at,
            cost: self.cost.clone(),
        }
    }

    /// The `initialize` reply: commands, agents, models, mode and account
    /// (`claude-startup:10`). Never the account's email.
    fn initialized(&mut self, reply: &Value, out: &mut Vec<Effect>) {
        self.commands = reply["commands"].as_array().cloned().unwrap_or_default();
        self.agents = reply["agents"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|agent| {
                let name = agent.as_str().unwrap_or_else(|| str_at(agent, "name"));
                (!name.is_empty()).then(|| SessionCommand {
                    name: name.to_owned(),
                    description: str_at(agent, "description").to_owned(),
                    argument_hint: None,
                    kind: CommandKind::Agent,
                })
            })
            .collect();
        let listed = reply["models"].as_array().cloned().unwrap_or_default();
        self.models = listed
            .iter()
            .map(|m| {
                (
                    str_at(m, "value").to_owned(),
                    str_at(m, "resolvedModel").to_owned(),
                )
            })
            .filter(|(value, _)| !value.is_empty())
            .collect();
        let models: Vec<ModelOption> = listed
            .iter()
            .filter(|m| !str_at(m, "value").is_empty())
            .map(|m| {
                let label = str_at(m, "displayName");
                let description = str_at(m, "description");
                ModelOption {
                    id: str_at(m, "value").to_owned(),
                    label: if label.is_empty() {
                        str_at(m, "value").to_owned()
                    } else {
                        label.to_owned()
                    },
                    description: (!description.is_empty()).then(|| description.to_owned()),
                }
            })
            .collect();
        let mode = str_at(reply, "current_permission_mode");
        if !mode.is_empty() {
            self.mode = Some(mode.to_owned());
        }
        let plan = str_at(&reply["account"], "subscriptionType");
        let update = SessionInfoUpdate {
            commands: (reply["commands"].is_array() || !self.agents.is_empty())
                .then(|| self.session_commands()),
            models: (!models.is_empty()).then_some(models),
            current_model: self.current_model(),
            current_mode: self.mode.clone(),
            account: (!plan.is_empty()).then(|| Account {
                label: plan.to_owned(),
                plan: Some(plan.to_owned()),
            }),
            ..self.parity_initialized(reply)
        };
        self.publish(update, out);
        out.push(self.read_settings());
        self.refresh_compact_at(out);
    }

    /// `system/init`, sent on every turn (`claude-startup:22`).
    fn init(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let advertised = frame["capabilities"].as_array();
        let has = |capability| {
            advertised
                .is_some_and(|names| names.iter().any(|name| name.as_str() == Some(capability)))
        };
        // The stream protocol does not advertise a "next" contract. Require
        // the first CLI version tested with it, or a later one, and its UUID
        // receipts and cancellation control. An unreadable version is too old.
        self.set_queue_controls(
            has("interrupt_send_now_v1") && has("interrupt_cancel_queued_v1"),
            super::version_parts(str_at(frame, "claude_code_version"))
                .is_some_and(|version| version.as_slice() >= NATIVE_FOLLOW_UP_SINCE)
                && has("msg_lifecycle_v1")
                && has("interrupt_cancel_queued_v1"),
            out,
        );

        let session = str_at(frame, "session_id");
        let model = str_at(frame, "model");
        let mut thread = self.thread.clone();
        if !session.is_empty() {
            thread.native_session_id = Some(session.to_owned());
        }
        if !model.is_empty() {
            thread.model = Some(model.to_owned());
            self.model_resolved = Some(model.to_owned());
        }
        if thread != self.thread {
            self.thread = thread.clone();
            out.push(Effect::event(Event::Thread { thread }));
        }
        if frame["skills"].is_array() {
            self.skills = names(&frame["skills"]);
        }
        if let Some(list) = frame["slash_commands"].as_array() {
            self.slash_commands = list
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        let mode = str_at(frame, "permissionMode");
        if !mode.is_empty() {
            self.mode = Some(mode.to_owned());
        }
        let mcp = frame["mcp_servers"].as_array().map(|list| {
            list.iter()
                .filter_map(|server| {
                    let name = server["name"].as_str()?;
                    Some(McpServer {
                        name: name.to_owned(),
                        status: mcp_status(str_at(server, "status")),
                    })
                })
                .collect()
        });
        let update = SessionInfoUpdate {
            commands: (!self.commands.is_empty() || frame["slash_commands"].is_array())
                .then(|| self.session_commands()),
            current_model: self.current_model(),
            current_mode: self.mode.clone(),
            mcp_servers: mcp,
            ..self.parity_frame(frame)
        };
        self.publish(update, out);
        self.refresh_compact_at(out);
    }

    /// Ask Claude where it compacts (`get_context_usage`) once the session is
    /// initialized, and again whenever the model or its window changes.
    /// `result` asks after every turn.
    fn refresh_compact_at(&mut self, out: &mut Vec<Effect>) {
        if !self.initialized {
            return;
        }
        let key = (self.model_resolved.clone(), self.context_window);
        if self.compact_asked.as_ref() == Some(&key) {
            return;
        }
        // The old point belonged to the old model or window: withdraw it
        // until Claude reports the new one.
        if self.compact_asked.is_some() && self.compact_at.take().is_some() {
            let update = SessionInfoUpdate {
                usage: Some(self.usage()),
                ..Default::default()
            };
            self.publish(update, out);
        }
        self.compact_asked = Some(key);
        out.push(self.ask_compact_at());
    }

    /// `get_context_usage`'s `isAutoCompactEnabled` and `autoCompactThreshold`
    /// (`claude-startup:35`): publishes a changed compaction point, and the
    /// context of a session that has made no call since it was opened.
    fn compact_at_reported(&mut self, reply: &Value, out: &mut Vec<Effect>) {
        let compact_at = match reply["isAutoCompactEnabled"].as_bool() {
            Some(false) => None,
            _ => reply["autoCompactThreshold"].as_u64().filter(|at| *at > 0),
        };
        let before = (self.compact_at, self.context_window, self.context_used);
        self.compact_at = compact_at;
        // A reopened session has made no call here yet: Claude still knows its
        // window and what its last call held.
        if self.context_window.is_none()
            && let Some(window) = reply["maxTokens"].as_u64().filter(|window| *window > 0)
        {
            self.context_window = Some(window);
            // This reply already answers for that window.
            self.compact_asked = Some((self.model_resolved.clone(), self.context_window));
        }
        if self.context_used == 0 && reply["apiUsage"].is_object() {
            self.context_used = context_held(&counts(&reply["apiUsage"], TokenCounts::default()));
        }
        if before != (self.compact_at, self.context_window, self.context_used) {
            let update = SessionInfoUpdate {
                usage: Some(self.usage()),
                ..Default::default()
            };
            self.publish(update, out);
        }
    }

    fn set_queue_controls(&mut self, steer: bool, native_follow_up: bool, out: &mut Vec<Effect>) {
        if self.steer != steer || self.native_follow_up != native_follow_up {
            self.steer = steer;
            self.native_follow_up = native_follow_up;
            out.push(Effect::event(Event::Capabilities {
                capabilities: self.capabilities(),
            }));
        }
    }

    fn control_response(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let response = &frame["response"];
        let id = str_at(response, "request_id");
        if self.parity_answered(id, response, out) {
            self.pump(out);
            return;
        }
        let ours = self.controls.remove(id);
        if ours
            .as_ref()
            .is_some_and(|request| request["subtype"] == "remote_control")
        {
            self.remote_control_answered(id, response, out);
            self.pump(out);
            return;
        }
        if str_at(response, "subtype") != "success" {
            self.pump(out);
            return;
        }
        let reply = &response["response"];
        if id == "pu-init" {
            self.initialized = true;
            self.initialized(reply, out);
            self.pump(out);
            return;
        }
        let Some(request) = ours else {
            return;
        };
        match str_at(&request, "subtype") {
            "set_model" => {
                let model = str_at(reply, "model");
                if !model.is_empty() {
                    self.model_alias = request["model"].as_str().map(str::to_owned);
                    self.model_resolved = Some(model.to_owned());
                    let update = SessionInfoUpdate {
                        current_model: self.current_model(),
                        ..Default::default()
                    };
                    self.publish(update, out);
                    self.parity_model_changed(out);
                }
            }
            "set_permission_mode" => {
                let mode = str_at(reply, "mode");
                if !mode.is_empty() {
                    self.mode = Some(mode.to_owned());
                    let update = SessionInfoUpdate {
                        current_mode: Some(mode.to_owned()),
                        ..self.parity_frame(&Value::Null)
                    };
                    self.publish(update, out);
                }
            }
            _ => {}
        }
        self.pump(out);
    }

    /// A mode Claude reports on `system/status`, whoever changed it: a
    /// confirmed `set_permission_mode`, an approved plan, or Remote Control.
    fn mode_reported(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let mode = str_at(frame, "permissionMode");
        if mode.is_empty() {
            return;
        }
        self.mode = Some(mode.to_owned());
        let update = SessionInfoUpdate {
            current_mode: Some(mode.to_owned()),
            ..self.parity_frame(&Value::Null)
        };
        self.publish(update, out);
    }

    /// Claude's report on a message sent with a `uuid` (`claude-controls:113`).
    fn lifecycle(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let uuid = str_at(frame, "command_uuid");
        let Some(at) = self.handed.iter().position(|m| m.ids.message_id == uuid) else {
            return;
        };
        // A follow-up refreshes its fork boundary in `start_follow_up`,
        // whichever report starts it; a steer does here.
        if str_at(frame, "state") == "started" && self.handed[at].follow_up_turn.is_none() {
            self.sent_started(uuid);
        }
        if str_at(frame, "state") == "started" {
            out.extend(self.resume_title(uuid));
        }
        match str_at(frame, "state") {
            "queued" => self.handed[at].native_queued = true,
            "started" if self.handed[at].follow_up_turn.is_some() => {
                self.start_follow_up(at, out);
            }
            "started" if self.turns.current().is_some() => {
                self.handed[at].native_started = true;
            }
            "started" => self.start_handed(at, out),
            state
                if state == "cancelled"
                    || (state == "discarded" && self.handed[at].follow_up_turn.is_some()) =>
            {
                let message = self.handed.remove(at);
                self.forget_title(uuid);
                if message.follow_up_turn.is_none()
                    && message.steered_item.is_some()
                    && !message.cancel_requested
                {
                    // Back with the host until it is sent again; nothing
                    // to rewind to until Claude runs it.
                    self.forget_sent(uuid);
                    out.push(Effect::Steer {
                        message_id: uuid.to_owned(),
                        outcome: super::SteerOutcome::QueuedForNextTurn,
                        fallback: true,
                    });
                    self.pump(out);
                    return;
                }
                out.push(Effect::event(Event::Unqueued {
                    id: uuid.to_owned(),
                }));
                self.forget_sent(uuid);
                out.push(withdrawn(&message));
                self.pump(out);
            }
            _ => {}
        }
    }

    fn start_follow_up(&mut self, at: usize, out: &mut Vec<Effect>) {
        let mut message = self.handed.remove(at);
        // What Claude recorded before it started the message is what a fork
        // before it keeps (a `system/status` can start it before its
        // lifecycle does).
        self.sent_started(&message.ids.message_id);
        let turn_id = match self.turn() {
            Some(turn) => turn,
            None => {
                let Some(turn_id) = self.open_turn(&message) else {
                    return;
                };
                out.push(Effect::event(Event::TurnStarted {
                    turn_id: turn_id.clone(),
                    started_at_ms: None,
                }));
                if let Some((event, _)) = self.turns.acknowledge() {
                    out.push(event);
                }
                turn_id
            }
        };
        let joined = message.follow_up_turn.as_deref() == Some(turn_id.as_str());
        let message_id = message.ids.message_id;
        out.push(Effect::Steer {
            message_id: message_id.clone(),
            outcome: if joined {
                super::SteerOutcome::JoinedRunningTurn
            } else {
                super::SteerOutcome::QueuedForNextTurn
            },
            fallback: false,
        });
        self.sent_joined(&message_id, &turn_id);
        if let Some(mut item) = message.steered_item.take() {
            item.turn_id = Some(turn_id);
            out.push(Effect::event(Event::Item { item }));
        }
        out.push(Effect::event(Event::Unqueued { id: message_id }));
    }

    fn start_handed(&mut self, at: usize, out: &mut Vec<Effect>) {
        let mut message = self.handed.remove(at);
        let id = message.ids.message_id.clone();
        if let Some(item) = message.steered_item.take() {
            let outcome = if message.interrupted_previous {
                super::SteerOutcome::InterruptedAndSentNext
            } else {
                super::SteerOutcome::QueuedForNextTurn
            };
            out.push(Effect::Steer {
                message_id: id.clone(),
                outcome,
                fallback: false,
            });
            out.push(Effect::event(Event::Item { item }));
        }
        out.push(Effect::event(Event::Unqueued { id }));
        if let Some(turn_id) = self.open_turn(&message) {
            out.push(Effect::event(Event::TurnStarted {
                turn_id,
                started_at_ms: None,
            }));
            if let Some((event, _)) = self.turns.acknowledge() {
                out.push(event);
            }
        }
    }

    fn stream_event(&mut self, event: &Value, parent: Option<String>, out: &mut Vec<Effect>) {
        let index = event.get("index").and_then(Value::as_u64).unwrap_or(0);
        let turn = self.turn();
        let scope = &self.options.id_scope;
        let stream = self.streams.entry(parent.clone()).or_default();
        let item = |id, text, reasoning, status| {
            let mut item = Item::new(id, turn.clone(), status, message_body(text, reasoning));
            item.parent_item_id = parent.clone();
            Effect::event(Event::Item { item })
        };
        match str_at(event, "type") {
            "message_start" => {
                let message = &event["message"];
                stream.blocks.clear();
                stream.message_id = str_at(message, "id").to_owned();
                if !stream.message_id.is_empty() {
                    self.streamed.insert(stream.message_id.clone());
                }
                if parent.is_none() {
                    let model = str_at(message, "model");
                    if !model.is_empty() {
                        self.call_model = Some(model.to_owned());
                    }
                    self.last_call = None;
                    self.call_usage(&message["usage"], out);
                }
            }
            "message_delta" if parent.is_none() => self.call_usage(&event["usage"], out),
            "content_block_start" if !stream.message_id.is_empty() => {
                let block = &event["content_block"];
                let id = scoped(scope, &format!("{}:{index}", stream.message_id));
                let entry = match str_at(block, "type") {
                    "text" => {
                        let text = str_at(block, "text").to_owned();
                        out.push(item(id.clone(), text.clone(), false, ItemStatus::Running));
                        Block::Text { id, text }
                    }
                    "thinking" => {
                        // Empty in stream mode (A7): the item still gives
                        // the thought its duration.
                        let text = str_at(block, "thinking").to_owned();
                        out.push(item(id.clone(), text.clone(), true, ItemStatus::Running));
                        Block::Reasoning { id, text }
                    }
                    _ => Block::Other,
                };
                stream.blocks.insert(index, entry);
            }
            "content_block_delta" => {
                let delta = &event["delta"];
                let piece = match str_at(delta, "type") {
                    "text_delta" => str_at(delta, "text"),
                    "thinking_delta" => str_at(delta, "thinking"),
                    _ => return,
                };
                if let Some(Block::Text { id, text } | Block::Reasoning { id, text }) =
                    stream.blocks.get_mut(&index)
                {
                    text.push_str(piece);
                    out.push(Effect::event(Event::TextDelta {
                        item_id: id.clone(),
                        text: piece.to_owned(),
                    }));
                }
            }
            "content_block_stop" => match stream.blocks.remove(&index) {
                Some(Block::Text { id, text }) => {
                    out.push(item(id, text, false, ItemStatus::Completed));
                }
                Some(Block::Reasoning { id, text }) => {
                    out.push(item(id, text, true, ItemStatus::Completed));
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// One model call's usage (`message_start`, `message_delta`): the
    /// context now holds its input, cache reads and writes, and output.
    fn call_usage(&mut self, usage: &Value, out: &mut Vec<Effect>) {
        if !usage.is_object() {
            return;
        }
        let call = counts(usage, self.last_call.unwrap_or_default());
        self.context_used = context_held(&call);
        self.last_call = Some(call);
        let update = SessionInfoUpdate {
            usage: Some(self.usage()),
            ..Default::default()
        };
        self.publish(update, out);
    }

    fn assistant(&mut self, frame: &Value, parent: Option<String>, out: &mut Vec<Effect>) {
        let message = &frame["message"];
        self.note_assistant(frame);
        if parent.is_none() {
            self.output_resumed(out);
        }
        // An API failure Claude reports as its own message (VIS-E,
        // `claude-errors:17`): an error notice, not something Claude said.
        if str_at(message, "model") == "<synthetic>" && !str_at(frame, "error").is_empty() {
            self.assistant_error(frame);
            let text = content_text(&message["content"]);
            if !text.trim().is_empty() {
                let mut item = Item::new(
                    self.id(&format!("{}:error", str_at(message, "id"))),
                    self.turn(),
                    ItemStatus::Completed,
                    ItemBody::Notice {
                        level: NoticeLevel::Error,
                        text: text.trim().to_owned(),
                    },
                );
                item.parent_item_id = parent;
                item.ended_at_ms = timestamp(frame);
                out.push(Effect::event(Event::Item { item }));
            }
            return;
        }
        self.assistant_error(frame);
        let at = timestamp(frame);
        let message_id = str_at(message, "id").to_owned();
        let streamed = self.streamed.contains(&message_id);
        let Some(blocks) = message["content"].as_array() else {
            return;
        };
        self.assistant_blocks(blocks, &message_id, streamed, at, parent, out);
    }

    fn assistant_error(&mut self, frame: &Value) {
        match str_at(frame, "error") {
            "authentication_failed"
            | "oauth_org_not_allowed"
            | "account_on_hold"
            | "verification_required"
            | "cloud_credential_error" => self.auth_failed = true,
            "rate_limit" | "billing_error" => {
                let resets = self.limit.and_then(|(_, resets)| resets);
                self.limit = Some((true, resets));
            }
            _ => {}
        }
    }

    fn assistant_blocks(
        &mut self,
        blocks: &[Value],
        message_id: &str,
        streamed: bool,
        at: Option<i64>,
        parent: Option<String>,
        out: &mut Vec<Effect>,
    ) {
        for block in blocks {
            match str_at(block, "type") {
                kind @ ("tool_use" | "server_tool_use")
                    if kind == "tool_use" || block["name"] == "web_search" =>
                {
                    let id = str_at(block, "id").to_owned();
                    if id.is_empty() {
                        continue;
                    }
                    let call = ToolCall {
                        name: str_at(block, "name").to_owned(),
                        input: block["input"].clone(),
                        turn_id: self.turn(),
                        parent: parent.clone(),
                        started_at_ms: at,
                    };
                    let item_id = self.id(&id);
                    let mut item =
                        tool_item(&item_id, &call, ItemStatus::Running, "", &Value::Null);
                    if let Some(known) = self.subagents.get(&id) {
                        item.started_at_ms = known.started_at_ms.or(item.started_at_ms);
                    }
                    if matches!(item.body, ItemBody::Subagent { .. }) {
                        self.subagents.insert(id.clone(), item.clone());
                    }
                    out.push(Effect::event(Event::Item { item }));
                    self.tools.insert(id, call);
                }
                "web_search_tool_result" => {
                    let id = str_at(block, "tool_use_id");
                    let Some(call) = self.tools.remove(id) else {
                        continue;
                    };
                    let status = if block["content"].is_object() {
                        ItemStatus::Failed
                    } else {
                        ItemStatus::Completed
                    };
                    let mut item = tool_item(&self.id(id), &call, status, "", block);
                    item.ended_at_ms = at;
                    out.push(Effect::event(Event::Item { item }));
                }
                kind @ ("text" | "thinking") if !streamed => {
                    let text = str_at(block, if kind == "text" { "text" } else { "thinking" });
                    if text.is_empty() && kind == "text" {
                        continue;
                    }
                    self.unstreamed += 1;
                    let id = self.id(&format!("{message_id}:a{}", self.unstreamed));
                    let mut item = Item::new(
                        id,
                        self.turn(),
                        ItemStatus::Completed,
                        message_body(text.to_owned(), kind == "thinking"),
                    );
                    item.parent_item_id = parent.clone();
                    item.started_at_ms = at;
                    item.ended_at_ms = at;
                    out.push(Effect::event(Event::Item { item }));
                }
                _ => {}
            }
        }
    }

    fn user(&mut self, frame: &Value, root: bool, out: &mut Vec<Effect>) {
        if let Value::String(text) = &frame["message"]["content"] {
            if root {
                self.local_text(frame, text, out);
            }
            return;
        }
        self.tool_results(frame, out);
    }

    /// A `user` frame with plain text from Claude itself: the summary after
    /// a compaction, or a local command's output.
    fn local_text(&mut self, frame: &Value, text: &str, out: &mut Vec<Effect>) {
        if frame["isSynthetic"].as_bool() == Some(true)
            && let Some(mut item) = self.compaction.take()
        {
            let stats = match item.body {
                ItemBody::Compaction { stats, .. } => stats,
                _ => None,
            };
            item.body = ItemBody::Compaction {
                summary: Some(text.to_owned()),
                stats,
            };
            out.push(Effect::event(Event::Item { item }));
            return;
        }
        // A replay echoes a control this client sent (set_model, /compact).
        if frame["isReplay"].as_bool() == Some(true) || self.turns.current().is_none() {
            return;
        }
        let Some(output) = text
            .trim()
            .strip_prefix("<local-command-stdout>")
            .and_then(|t| t.strip_suffix("</local-command-stdout>"))
        else {
            return;
        };
        let output = output.trim();
        let uuid = str_at(frame, "uuid");
        if output.is_empty() || uuid.is_empty() {
            return;
        }
        let at = timestamp(frame);
        let mut item = Item::new(
            self.id(uuid),
            self.turn(),
            ItemStatus::Completed,
            ItemBody::AssistantMessage {
                text: output.to_owned(),
            },
        );
        item.started_at_ms = at;
        item.ended_at_ms = at;
        out.push(Effect::event(Event::Item { item }));
    }

    fn tool_results(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let Some(blocks) = frame["message"]["content"].as_array() else {
            return;
        };
        let at = timestamp(frame);
        let results: Vec<&Value> = blocks
            .iter()
            .filter(|b| str_at(b, "type") == "tool_result")
            .collect();
        // `tool_use_result` describes the frame's one result.
        let detail = if results.len() == 1 {
            &frame["tool_use_result"]
        } else {
            &Value::Null
        };
        for block in results {
            let id = str_at(block, "tool_use_id");
            let Some(call) = self.tools.remove(id) else {
                continue;
            };
            let failed = block["is_error"].as_bool().unwrap_or(false);
            let output = content_text(&block["content"]);
            let status = if detail["interrupted"].as_bool() == Some(true) {
                ItemStatus::Cancelled
            } else if failed {
                ItemStatus::Failed
            } else {
                ItemStatus::Completed
            };
            let item_id = self.id(id);
            let mut item = tool_item(&item_id, &call, status, &output, detail);
            item.ended_at_ms = at;
            if let Some(known) = self.subagents.remove(id) {
                item.body = known.body;
                if known.status != ItemStatus::Running {
                    item.status = known.status;
                }
                item.started_at_ms = known.started_at_ms.or(item.started_at_ms);
                item.ended_at_ms = known.ended_at_ms.or(item.ended_at_ms);
            }
            let shows_output =
                matches!(item.body, ItemBody::Command { .. } | ItemBody::Tool { .. });
            out.push(Effect::event(Event::Item { item }));
            if failed && !shows_output && !output.is_empty() {
                let mut notice = Item::new(
                    format!("{item_id}:error"),
                    call.turn_id.clone(),
                    ItemStatus::Completed,
                    ItemBody::Notice {
                        level: NoticeLevel::Error,
                        text: output,
                    },
                );
                notice.parent_item_id = call.parent.clone();
                out.push(Effect::event(Event::Item { item: notice }));
            }
        }
    }

    /// `task_started` / `task_updated` / `task_notification`: a subagent's
    /// card opens and closes with them (`claude-tools:226–236`). Background
    /// shell tasks report the same way and are left to their Bash item.
    fn task(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let task_id = str_at(frame, "task_id").to_owned();
        let tool_use_id = match str_at(frame, "tool_use_id") {
            "" => self.tasks.get(&task_id).cloned().unwrap_or_default(),
            id => id.to_owned(),
        };
        match str_at(frame, "subtype") {
            "task_started" => {
                self.note_task_started(frame, out);
                let is_agent = str_at(frame, "task_type") == "local_agent"
                    || !str_at(frame, "subagent_type").is_empty();
                if !is_agent || tool_use_id.is_empty() {
                    return;
                }
                self.tasks.insert(task_id, tool_use_id.clone());
                let agent = str_at(frame, "subagent_type");
                let mut item = self
                    .subagents
                    .get(&tool_use_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        Item::new(
                            self.id(&tool_use_id),
                            self.turn(),
                            ItemStatus::Running,
                            ItemBody::Unknown,
                        )
                    });
                if item.parent_item_id.is_none() {
                    item.parent_item_id =
                        frame["parent_tool_use_id"].as_str().map(|id| self.id(id));
                }
                item.body = ItemBody::Subagent {
                    title: str_at(frame, "description").to_owned(),
                    agent: (!agent.is_empty()).then(|| agent.to_owned()),
                    progress: None,
                    duration_ms: None,
                };
                item.started_at_ms = written_at(frame).or(item.started_at_ms);
                self.subagents.insert(tool_use_id, item.clone());
                out.push(Effect::event(Event::Item { item }));
            }
            "task_updated" | "task_notification" => {
                if str_at(frame, "subtype") == "task_notification" {
                    self.tasks.remove(&task_id);
                }
                let Some(item) = self.subagents.get_mut(&tool_use_id) else {
                    return;
                };
                let (status, ended) = if str_at(frame, "subtype") == "task_updated" {
                    let patch = &frame["patch"];
                    (str_at(patch, "status"), patch["end_time"].as_i64())
                } else {
                    let ran = frame["usage"]["duration_ms"].as_i64();
                    let ended = item
                        .ended_at_ms
                        .or_else(|| Some(item.started_at_ms? + ran?));
                    (str_at(frame, "status"), ended)
                };
                let status = match status {
                    "completed" => ItemStatus::Completed,
                    "failed" | "error" => ItemStatus::Failed,
                    "killed" | "cancelled" | "stopped" => ItemStatus::Cancelled,
                    _ => return,
                };
                if item.status == status && item.ended_at_ms.is_some() {
                    return;
                }
                item.status = status;
                item.ended_at_ms = item.ended_at_ms.or(ended);
                out.push(Effect::event(Event::Item { item: item.clone() }));
            }
            _ => {}
        }
    }

    /// `compact_boundary` (`claude-controls:216`): a compaction item, whose
    /// summary is the synthetic `user` frame that follows.
    fn compacted(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        self.compactions += 1;
        let uuid = str_at(frame, "uuid");
        let native = if uuid.is_empty() {
            format!("compaction-{}", self.compactions)
        } else {
            uuid.to_owned()
        };
        let mut item = Item::new(
            self.id(&native),
            self.turn(),
            ItemStatus::Completed,
            ItemBody::Compaction {
                summary: None,
                stats: compaction_stats(&frame["compact_metadata"]),
            },
        );
        item.ended_at_ms = written_at(frame);
        out.push(Effect::event(Event::Item { item: item.clone() }));
        self.compaction = Some(item);
        if let Some(after) = frame["compact_metadata"]["post_tokens"].as_u64() {
            self.context_used = after;
            let update = SessionInfoUpdate {
                usage: Some(self.usage()),
                ..Default::default()
            };
            self.publish(update, out);
        }
    }

    fn rate_limit(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let info = &frame["rate_limit_info"];
        let status = str_at(info, "status");
        let resets_at_ms = info["resetsAt"]
            .as_i64()
            .and_then(|seconds| seconds.checked_mul(1000));
        let status = match status {
            "allowed" => RateLimitStatus::Ok,
            "allowed_warning" => RateLimitStatus::Warning,
            "rejected" => RateLimitStatus::Limited,
            _ => return,
        };
        self.limit = Some((status == RateLimitStatus::Limited, resets_at_ms));
        let rate_limits = self.rate_windows(info);
        let update = SessionInfoUpdate {
            rate_limits,
            rate_limit: Some(RateLimit {
                status,
                utilization: info["utilization"].as_f64(),
                resets_at_ms,
            }),
            ..Default::default()
        };
        self.publish(update, out);
    }

    fn permission(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let request_id = str_at(frame, "request_id").to_owned();
        let body = &frame["request"];
        let name = str_at(body, "tool_name");
        // A tool request can be Claude's first response to the active turn.
        let mut stop_held = false;
        if !request_id.is_empty()
            && !name.is_empty()
            && let Some((event, stop)) = self.turns.acknowledge()
        {
            out.push(event);
            stop_held = stop;
        }
        if self.refuse_unlisted(frame, out) {
            if stop_held {
                out.extend(self.interrupt());
            }
            return;
        }
        let input = body["input"].clone();
        let suggestions = body["permission_suggestions"].clone();
        let remembers = suggestions.as_array().is_some_and(|s| !s.is_empty());
        let session_only = suggestions
            .as_array()
            .is_some_and(|list| list.iter().all(|s| str_at(s, "destination") == "session"));
        let mut options = vec![RequestOption {
            id: ALLOW.into(),
            label: "Allow once".into(),
            kind: OptionKind::AllowOnce,
        }];
        if remembers {
            options.push(if session_only {
                RequestOption {
                    id: ALLOW_REMEMBER.into(),
                    label: "Allow for this session".into(),
                    kind: OptionKind::AllowSession,
                }
            } else {
                RequestOption {
                    id: ALLOW_REMEMBER.into(),
                    label: "Always allow".into(),
                    kind: OptionKind::AllowAlways,
                }
            });
        }
        options.push(RequestOption {
            id: DENY.into(),
            label: "Deny".into(),
            kind: OptionKind::Deny,
        });
        let description = str_at(body, "description");
        let (kind, title, detail, options, questions) = match name {
            "AskUserQuestion" => (
                RequestKind::Question,
                "Question".to_owned(),
                String::new(),
                Vec::new(),
                questions(&input),
            ),
            "ExitPlanMode" => (
                RequestKind::Plan,
                "Plan ready for review".to_owned(),
                str_at(&input, "plan").to_owned(),
                vec![
                    RequestOption {
                        id: ALLOW.into(),
                        label: "Approve plan".into(),
                        kind: OptionKind::AllowOnce,
                    },
                    RequestOption {
                        id: DENY.into(),
                        label: "Keep planning".into(),
                        kind: OptionKind::Deny,
                    },
                ],
                Vec::new(),
            ),
            "Bash" => (
                RequestKind::Command,
                "Run a command".to_owned(),
                str_at(&input, "command").to_owned(),
                options,
                Vec::new(),
            ),
            "Edit" | "Write" | "MultiEdit" | "NotebookEdit" => (
                RequestKind::FileChange,
                "Edit a file".to_owned(),
                str_at(&input, "file_path").to_owned(),
                options,
                Vec::new(),
            ),
            _ => {
                let shown = str_at(body, "display_name");
                (
                    RequestKind::Tool,
                    format!("Use {}", if shown.is_empty() { name } else { shown }),
                    if description.is_empty() {
                        tool_title(name, &input)
                    } else {
                        description.to_owned()
                    },
                    options,
                    Vec::new(),
                )
            }
        };
        if self.options.allow_safety_checks
            && self.mode.as_deref() == Some("bypassPermissions")
            && str_at(body, "decision_reason_type") == "safetyCheck"
        {
            self.allow_safety_check(&request_id, input, &detail, body, out);
            if stop_held {
                out.extend(self.interrupt());
            }
            return;
        }
        let reason = match self.ask_reason(body) {
            Some((reason, safety_check)) => {
                if safety_check {
                    // A client that shows only the card's title would not
                    // say why: say it in the transcript too, where every
                    // client shows it.
                    let id = self.id(&format!("{request_id}-why"));
                    out.push(Effect::event(Event::Item {
                        item: Item::new(
                            id,
                            self.turn(),
                            ItemStatus::Completed,
                            ItemBody::Notice {
                                level: NoticeLevel::Warning,
                                text: reason.clone(),
                            },
                        ),
                    }));
                }
                Some(reason)
            }
            None => None,
        };
        let tool_use_id = str_at(body, "tool_use_id");
        let request = RuntimeRequest {
            id: self.id(&request_id),
            turn_id: self.turn(),
            item_id: (!tool_use_id.is_empty()).then(|| self.id(tool_use_id)),
            kind,
            title,
            detail,
            reason,
            options,
            questions,
            status: RequestStatus::Pending,
            server: None,
            url: None,
        };
        out.push(Effect::event(Event::Request {
            request: request.clone(),
        }));
        self.pending.insert(
            request.id.clone(),
            Pending {
                native_id: request_id,
                request,
                input,
                suggestions,
            },
        );
        if stop_held {
            out.extend(self.interrupt());
        }
    }

    /// Allow a safety check the host asked to allow in bypass permissions
    /// (`OpenOptions::allow_safety_checks`): answered at once, unchanged, and
    /// recorded in the transcript as a warning with Claude's reason and what
    /// it allowed.
    fn allow_safety_check(
        &mut self,
        request_id: &str,
        input: Value,
        detail: &str,
        body: &Value,
        out: &mut Vec<Effect>,
    ) {
        let reason = without_escapes(str_at(body, "decision_reason"));
        let reason = reason.trim();
        let mut text = format!("Allowed in {}", mode_label("bypassPermissions"));
        if !reason.is_empty() {
            text.push_str(&format!(": {reason}"));
        }
        if !detail.is_empty() {
            text.push('\n');
            text.push_str(detail);
        }
        let id = self.id(&format!("{request_id}-why"));
        out.push(Effect::event(Event::Item {
            item: Item::new(
                id,
                self.turn(),
                ItemStatus::Completed,
                ItemBody::Notice {
                    level: NoticeLevel::Warning,
                    text,
                },
            ),
        }));
        out.push(Effect::Write(json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": request_id,
                "response": {"behavior": "allow", "updatedInput": input},
            },
        })));
    }

    /// Why Claude asks, for the card: the reason it gives "for the consent
    /// line of the host's dialog". A safety check asks even in bypass
    /// permissions (`classifier_approvable` is set whenever one is
    /// involved, nested in a compound command too), so the card says so.
    fn ask_reason(&self, body: &Value) -> Option<(String, bool)> {
        let reason = without_escapes(str_at(body, "decision_reason"));
        let reason = reason.trim();
        if reason.is_empty() {
            return None;
        }
        let safety_check = body.get("classifier_approvable").is_some()
            || str_at(body, "decision_reason_type") == "safetyCheck";
        let text = if !safety_check {
            reason.to_owned()
        } else if self.mode.as_deref() == Some("bypassPermissions") {
            format!(
                "Claude's safety check asks even in {}: {reason}",
                mode_label("bypassPermissions")
            )
        } else {
            format!("Claude's safety check: {reason}")
        };
        Some((text, safety_check))
    }

    fn result(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        // Cost and window are reported whether or not a turn is open.
        if let Some(amount) = frame["total_cost_usd"].as_f64() {
            self.cost = Some(Cost {
                amount,
                currency: "USD".into(),
            });
        }
        if let Some(models) = frame["modelUsage"].as_object()
            && !models.is_empty()
        {
            let mut total = TokenCounts::default();
            for model in models.values() {
                total.input_tokens += model["inputTokens"].as_u64().unwrap_or(0);
                total.output_tokens += model["outputTokens"].as_u64().unwrap_or(0);
                total.cache_read_tokens += model["cacheReadInputTokens"].as_u64().unwrap_or(0);
                total.cache_write_tokens += model["cacheCreationInputTokens"].as_u64().unwrap_or(0);
                total.reasoning_tokens += model["thinkingTokens"].as_u64().unwrap_or(0);
            }
            self.total = Some(total);
            let current = self
                .call_model
                .as_deref()
                .or(self.model_resolved.as_deref())
                .and_then(|m| models.get(m))
                .or_else(|| {
                    (models.len() == 1)
                        .then(|| models.values().next())
                        .flatten()
                });
            if let Some(window) = current.and_then(|m| m["contextWindow"].as_u64()) {
                self.context_window = Some(window);
            }
        }
        if self.last_call.is_some() || self.total.is_some() || self.cost.is_some() {
            let update = SessionInfoUpdate {
                usage: Some(self.usage()),
                ..Default::default()
            };
            self.publish(update, out);
        }
        let update = self.parity_frame(frame);
        self.publish(update, out);
        if self.compact_asked == Some((self.model_resolved.clone(), self.context_window)) {
            // Also with the same model and window: Claude names its default
            // point until its first turn, and the account's own from then on.
            out.push(self.ask_compact_at());
        } else {
            self.refresh_compact_at(out);
        }

        // Send now can interrupt Claude without an explicit stop request.
        let steered = self
            .handed
            .first()
            .is_some_and(|message| message.follow_up_turn.is_none())
            && frame.get("stop_reason").is_some_and(Value::is_null)
            && frame["duration_api_ms"].as_u64() == Some(0);
        if steered
            && !self.turns.interrupting
            && let Some(message) = self.handed.first_mut()
        {
            message.interrupted_previous = true;
        }
        let interrupted = self.turns.interrupting || steered;
        let Some(turn_id) = self.turns.finish() else {
            return;
        };
        let ended = turn_id.clone();
        let failed =
            frame["is_error"].as_bool().unwrap_or(false) || str_at(frame, "subtype") != "success";
        let limited = self.limit.is_some_and(|(refused, _)| refused);
        let (failure, retry_at_ms) = if interrupted || !failed {
            (None, None)
        } else if limited {
            (
                Some(FailureKind::UsageLimit),
                self.limit.and_then(|(_, resets)| resets),
            )
        } else if self.auth_failed {
            (Some(FailureKind::Auth), None)
        } else {
            (Some(FailureKind::Other), None)
        };
        self.limit = None;
        self.auth_failed = false;
        self.tools.clear();
        let (status, error) = if interrupted {
            (TurnStatus::Interrupted, None)
        } else if failed {
            let text = str_at(frame, "result");
            let text = if text.is_empty() {
                str_at(frame, "subtype")
            } else {
                text
            };
            (TurnStatus::Failed, Some(text.to_owned()))
        } else {
            (TurnStatus::Completed, None)
        };
        self.streams.clear();
        self.streamed.clear();
        self.pending.clear();
        self.parity.elicitations.clear();
        self.compaction = None;
        self.turn_cleared();
        let turn_usage = frame["usage"].is_object().then(|| Usage {
            total: Some(counts(&frame["usage"], TokenCounts::default())),
            ..self.usage()
        });
        out.push(Effect::event(Event::TurnEnded {
            stop_reason: None,
            ended_at_ms: None,
            failure,
            retry_at_ms,
            turn_id,
            status,
            error,
            usage: turn_usage,
        }));
        self.parity_turn_ended(frame, &ended, out);
        if let Some(at) = self
            .handed
            .iter()
            .position(|message| message.native_started)
        {
            self.start_handed(at, out);
        }
        self.pump(out);
    }
}

impl Driver for ClaudeDriver {
    fn kind(&self) -> DriverKind {
        DriverKind::Claude
    }

    fn capabilities(&self) -> Capabilities {
        // All proven live (CHAT-1.1, CONV-025).
        Capabilities {
            streaming: true,
            interrupt: true,
            approvals: true,
            questions: true,
            resume: true,
            set_model: true,
            set_mode: self.options.tool_gate.is_none(),
            // `apply_flag_settings {effortLevel}` (`claude-effort:13–17`).
            set_effort: true,
            attachments: true,
            steer: self.steer,
            native_follow_up: self.native_follow_up,
            compact: true,
            cost: true,
            fork: true,
            rewind: true,
            background_tasks: true,
            context_breakdown: true,
            mcp_actions: true,
            rename: true,
            ..Default::default()
        }
    }

    fn launch_args(&self) -> Vec<String> {
        let mut args: Vec<String> = [
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--permission-prompt-tool=stdio",
        ]
        .map(String::from)
        .into();
        // File checkpoints, for rewind (SES-C), and tool hooks' output (CL-D).
        args.extend(["--settings".into(), parity::CHECKPOINTING.into()]);
        // The flag takes any number of values, so another flag must follow it.
        if let Some(path) = self.options.mcp_servers.file() {
            args.extend(["--mcp-config".into(), path.into()]);
        }
        if let Some(gate) = &self.options.tool_gate {
            // Not the project's: its hooks and variables run what they like.
            args.extend(["--setting-sources".into(), "user".into()]);
            if !gate.has_person_servers() {
                args.push("--strict-mcp-config".into());
            }
        }
        args.push("--include-hook-events".into());
        if let Some(super::SessionOrigin::Fork {
            session_id,
            native_at,
        }) = &self.options.fork
        {
            args.extend([
                "--resume".into(),
                session_id.clone(),
                "--fork-session".into(),
            ]);
            if let Some(at) = native_at {
                args.extend(["--resume-session-at".into(), at.clone()]);
            }
        } else if let Some(id) = &self.options.resume {
            args.extend(["--resume".into(), id.clone()]);
        } else if let Some(id) = &self.options.session_id {
            args.extend(["--session-id".into(), id.clone()]);
        }
        let mode = match self.options.permission {
            PermissionMode::AgentDefault => None,
            PermissionMode::Ask => Some("default"),
            PermissionMode::AcceptEdits => Some("acceptEdits"),
            PermissionMode::Auto => Some("bypassPermissions"),
            PermissionMode::Plan => Some("plan"),
        };
        // Not `dontAsk`: it refuses the agent's own questions too.
        let mode = match &self.options.tool_gate {
            Some(_) => Some("default"),
            None => mode,
        };
        if let Some(mode) = mode {
            args.extend(["--permission-mode".into(), mode.into()]);
        }
        if let Some(model) = &self.options.model {
            args.extend(["--model".into(), model.clone()]);
        }
        if self.options.ephemeral {
            args.push("--no-session-persistence".into());
        }
        args
    }

    fn start(&mut self) -> Vec<Effect> {
        let refused = super::ToolGate::refused(DriverKind::Claude, &self.options)
            .or_else(|| self.options.mcp_servers.refused(DriverKind::Claude));
        if let Some(error) = refused {
            let notice = ItemBody::Notice {
                level: NoticeLevel::Error,
                text: error.clone(),
            };
            self.open_error = Some(error);
            let mut out = vec![
                Effect::event(Event::Thread {
                    thread: self.thread.clone(),
                }),
                Effect::event(Event::Item {
                    item: Item::new(self.id("open-error"), None, ItemStatus::Completed, notice),
                }),
            ];
            self.pump(&mut out);
            return out;
        }
        let mut effects = vec![
            Effect::event(Event::Thread {
                thread: self.thread.clone(),
            }),
            Effect::Write(json!({
                "type": "control_request",
                "request_id": "pu-init",
                "request": self.initialize_request(),
            })),
        ];
        if self.options.permission == PermissionMode::Plan && self.options.tool_gate.is_none() {
            effects.push(self.control("set_permission_mode", json!({"mode": "plan"})));
        }
        effects.extend(self.remote_control_request());
        effects
    }

    fn starting(&self) -> bool {
        !self.initialized && self.open_error.is_none()
    }

    fn broken(&self) -> bool {
        self.open_error.is_some()
    }

    fn session_opened(&self) -> bool {
        self.initialized && self.thread.native_session_id.is_some()
    }

    fn goal_source(&self) -> Option<super::driver::GoalSource> {
        self.commands
            .iter()
            .any(|command| command["name"] == "goal" && command["builtin"] == true)
            .then_some(super::driver::GoalSource::ClaudeTranscript)
    }

    fn handle(&mut self, frame: &Value) -> Vec<Effect> {
        let mut out = Vec::new();
        // Frames from a subagent carry the tool call that spawned it; their
        // items nest under that subagent's item.
        let parent = frame
            .get("parent_tool_use_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(|id| self.id(id));
        let root = parent.is_none();
        let kind = str_at(frame, "type");
        let subtype = str_at(frame, "subtype");
        if root
            && kind == "system"
            && subtype == "status"
            && str_at(frame, "status") == "requesting"
            && let Some(uuids) = frame["user_message_uuids"].as_array()
        {
            for uuid in uuids {
                if let Some(at) = self.handed.iter().position(|message| {
                    message.follow_up_turn.is_some()
                        && uuid.as_str() == Some(message.ids.message_id.as_str())
                }) {
                    self.start_follow_up(at, &mut out);
                }
            }
        }
        if kind == "system" && subtype == "status" {
            self.mode_reported(frame, &mut out);
        }
        let working = root
            && (matches!(kind, "stream_event" | "assistant")
                || (kind == "system" && subtype == "status"));
        if working {
            // Output with no turn open is the agent continuing by itself:
            // a background task reporting back, for example.
            if kind != "system" {
                out.extend(self.turns.begin_unsolicited(&self.options.id_scope));
            }
            // The first sign that the agent took the message.
            if let Some((event, stop_held)) = self.turns.acknowledge() {
                out.push(event);
                if stop_held {
                    out.extend(self.interrupt());
                }
            }
        }
        if working && self.ungated(frame, &mut out) {
            return out;
        }
        match kind {
            "system" => match subtype {
                "init" => self.init(frame, &mut out),
                "compact_boundary" => self.compacted(frame, &mut out),
                "task_started" | "task_updated" | "task_notification" => self.task(frame, &mut out),
                "bridge_state" => self.bridge_state(frame, &mut out),
                _ => self.parity_system(frame, &mut out),
            },
            "rate_limit_event" => self.rate_limit(frame, &mut out),
            "active_goal" if root => {
                let Some(value) = frame.get("value") else {
                    return out;
                };
                let current = value["condition"]
                    .as_str()
                    .filter(|text| !text.is_empty())
                    .map(|objective| super::Goal {
                        objective: objective.to_owned(),
                        status: "active".into(),
                    });
                self.publish(
                    SessionInfoUpdate {
                        goal: Some(super::GoalState { current }),
                        ..Default::default()
                    },
                    &mut out,
                );
            }
            "stream_event" => {
                if root {
                    self.output_resumed(&mut out);
                }
                self.stream_event(&frame["event"], parent, &mut out);
            }
            "assistant" => self.assistant(frame, parent, &mut out),
            "user" => self.user(frame, root, &mut out),
            "command_lifecycle" => self.lifecycle(frame, &mut out),
            "control_response" => self.control_response(frame, &mut out),
            "control_request" => {
                let subtype = str_at(&frame["request"], "subtype");
                if subtype == "can_use_tool" {
                    self.permission(frame, &mut out);
                } else if subtype == "elicitation" {
                    self.elicitation(frame, &mut out);
                } else if subtype == "hook_callback" && self.options.tool_gate.is_some() {
                    self.gated(frame, &mut out);
                } else {
                    // Any other request needs an answer or the agent waits forever.
                    out.push(Effect::Write(json!({
                        "type": "control_response",
                        "response": {
                            "subtype": "error",
                            "request_id": str_at(frame, "request_id"),
                            "error": "not supported by this client",
                        },
                    })));
                }
            }
            "control_cancel_request" => {
                let id = self.id(str_at(frame, "request_id"));
                self.forget_elicitation(&id);
                if let Some(pending) = self.pending.remove(&id) {
                    out.extend(pending.request.end(None).into_iter().map(Effect::event));
                }
            }
            "result" => self.result(frame, &mut out),
            _ => {}
        }
        self.note_shown(&out);
        out
    }

    fn send(&mut self, ids: SendIds, text: &str) -> Result<Vec<Effect>, DriverError> {
        self.send_message_with_ids(
            ids,
            &UserMessage {
                text: text.to_owned(),
                ..Default::default()
            },
            &[],
        )
    }

    fn send_message(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_message_with_ids(ids, message, &[])
    }

    fn send_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_message_with_ids(ids, message, attachments)
    }

    fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        ClaudeDriver::set_model(self, model)
    }
    fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        ClaudeDriver::set_mode(self, mode)
    }
    fn send_now(&mut self, id: &str) -> Result<Vec<Effect>, DriverError> {
        ClaudeDriver::send_now(self, id)
    }
    fn can_steer(&self, message: &UserMessage) -> bool {
        self.steer
            && !matches!(
                slash_command(&message.text).0,
                Some("goal" | "model" | "permissions" | "effort")
            )
            && self.turns.current().is_some()
            && self.turns.acknowledged()
            && !self.turns.interrupting
            && self.handed.is_empty()
    }
    fn can_follow_up(&self, message: &UserMessage) -> bool {
        self.native_follow_up
            && self.turns.current().is_some()
            && self.turns.acknowledged()
            && !self.turns.interrupting
            && !message.text.trim_start().starts_with(['/', '!'])
            && self.handed.iter().all(|pending| {
                pending.follow_up_turn.as_deref() == self.turns.current()
                    && pending.native_queued
                    && !pending.cancel_requested
            })
    }

    fn follow_up_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Option<Vec<Effect>>, DriverError> {
        let Some(turn) = self.turn().filter(|_| self.can_follow_up(message)) else {
            return Ok(None);
        };
        let (mut outgoing, item) = self.prepare_message(ids, message, attachments)?;
        outgoing.steered_item = Some(item);
        outgoing.follow_up_turn = Some(turn);
        Ok(Some(self.hand_off(outgoing)))
    }

    fn follow_up_queued(&self, message_id: &str) -> bool {
        self.handed
            .iter()
            .any(|message| message.ids.message_id == message_id && message.native_queued)
    }

    fn steer_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Option<Vec<Effect>>, DriverError> {
        if !self.can_steer(message) {
            return Ok(None);
        }
        let (mut outgoing, item) = self.prepare_message(ids, message, attachments)?;
        outgoing.steered_item = Some(item);
        Ok(Some(self.hand_off(outgoing)))
    }
    fn cancel_queued(&mut self, id: &str) -> Result<Vec<Effect>, DriverError> {
        ClaudeDriver::cancel_queued(self, id)
    }
    fn compact(&mut self) -> Result<Vec<Effect>, DriverError> {
        ClaudeDriver::compact(self)
    }

    fn interrupt(&mut self) -> Vec<Effect> {
        if self.turns.current().is_none() {
            return Vec::new();
        }
        self.turns.interrupting = true;
        if !self.turns.acknowledged() {
            // Sent as soon as the agent has taken the message.
            self.turns.stop_held = true;
            return Vec::new();
        }
        vec![self.control("interrupt", json!({}))]
    }

    fn respond(
        &mut self,
        request_id: &str,
        decision: &Decision,
    ) -> Result<Vec<Effect>, DriverError> {
        let pending = self
            .pending
            .get(request_id)
            .ok_or_else(|| DriverError::UnknownRequest(request_id.to_owned()))?;
        if let Some(answer) = self.elicitation_answer(request_id, decision) {
            let answer = answer?;
            self.forget_elicitation(request_id);
            let pending = self.pending.remove(request_id).expect("checked above");
            let mut out = vec![Effect::Write(json!({
                "type": "control_response",
                "response": {"subtype": "success", "request_id": pending.native_id, "response": answer},
            }))];
            out.extend(
                pending
                    .request
                    .end(Some(decision))
                    .into_iter()
                    .map(Effect::event),
            );
            // The answer is a transcript item: rewind takes it with its turn.
            self.note_shown(&out);
            return Ok(out);
        }
        let mut denied = None;
        let deny = |text: &str| json!({"behavior": "deny", "message": text});
        let reason = decision
            .text
            .clone()
            .unwrap_or_else(|| "The user declined this request.".into());
        let response = if pending.request.kind == RequestKind::Question {
            if decision.answers.is_empty() {
                match &decision.text {
                    // Typed instead of choosing: hand the text to the agent.
                    Some(text) => deny(&format!("The user replied: {text}")),
                    None => deny("The user dismissed the question."),
                }
            } else {
                let mut answers = serde_json::Map::new();
                for question in &pending.request.questions {
                    if let Some(chosen) = decision.answers.get(&question.id) {
                        answers.insert(question.question.clone(), chosen.join(", ").into());
                    }
                }
                let mut input = pending.input.clone();
                input["answers"] = Value::Object(answers);
                json!({"behavior": "allow", "updatedInput": input})
            }
        } else {
            match decision.option_id.as_deref() {
                Some(ALLOW) => json!({"behavior": "allow", "updatedInput": pending.input}),
                Some(ALLOW_REMEMBER) => json!({
                    "behavior": "allow",
                    "updatedInput": pending.input,
                    "updatedPermissions": pending.suggestions,
                }),
                Some(DENY) => {
                    denied = pending.request.item_id.clone();
                    deny(&reason)
                }
                other => {
                    return Err(DriverError::InvalidDecision(format!(
                        "request {request_id} has no option {other:?}"
                    )));
                }
            }
        };
        if let Some(item_id) = denied {
            // Shown as the denied tool call already: not again at the end (CL-E).
            let scope = format!("{}:", self.options.id_scope);
            let native = item_id.strip_prefix(&scope).unwrap_or(&item_id).to_owned();
            self.note_denied(&native);
        }
        let pending = self.pending.remove(request_id).expect("checked above");
        let mut out = vec![Effect::Write(json!({
            "type": "control_response",
            "response": {"subtype": "success", "request_id": pending.native_id, "response": response},
        }))];
        out.extend(
            pending
                .request
                .end(Some(decision))
                .into_iter()
                .map(Effect::event),
        );
        self.note_shown(&out);
        Ok(out)
    }

    fn closed(&mut self, exit_code: Option<i32>) -> Vec<Effect> {
        let interrupted = self.turns.interrupting;
        // Nothing can answer them now: end each, as when Claude cancels one,
        // including those asked outside any turn (an MCP page to open).
        let mut pending: Vec<_> = self.pending.drain().collect();
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out: Vec<Effect> = pending
            .into_iter()
            .flat_map(|(_, pending)| pending.request.end(None))
            .map(Effect::event)
            .collect();
        self.streams.clear();
        if let Some(notice) = self.remote_control_unanswered() {
            out.push(notice);
        }
        self.controls.clear();
        let reason = match exit_code {
            Some(code) => format!("Claude Code exited with code {code}"),
            None => "Claude Code exited".into(),
        };
        if let Some(turn_id) = self.turns.finish() {
            out.push(Effect::event(Event::TurnEnded {
                stop_reason: None,
                ended_at_ms: None,
                failure: Default::default(),
                retry_at_ms: Default::default(),
                turn_id,
                status: if interrupted {
                    TurnStatus::Interrupted
                } else {
                    TurnStatus::Failed
                },
                error: (!interrupted).then(|| reason.clone()),
                usage: None,
            }));
        }
        // Messages still waiting were never given to the agent, or never
        // started: say so, rather than leave them looking as if they will run.
        let mut unsent: Vec<(String, Option<String>)> = Vec::new();
        let handed: Vec<_> = self.handed.drain(..).collect();
        for message in handed {
            self.forget_sent(&message.ids.message_id);
            if message.steered_item.is_some() {
                continue;
            }
            unsent.push((message.ids.turn_id, Some(message.ids.message_id)));
        }
        self.abandon_asks(&reason, &mut out);
        for message in self.held.drain(..) {
            unsent.push((
                message.ids.turn_id,
                message.queued.then_some(message.ids.message_id),
            ));
        }
        unsent.extend(self.turns.drain().into_iter().map(|turn| (turn, None)));
        for (turn_id, handed) in unsent {
            let error = format!("{reason} before this message was sent");
            never_ran(turn_id, handed, &error, &mut out);
        }
        self.set_queue_controls(false, false, &mut out);
        out
    }

    fn busy(&self) -> bool {
        self.turns.busy() || !self.held.is_empty() || !self.handed.is_empty()
    }

    fn set_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        self.change_effort(effort)
    }

    fn set_setting(&mut self, id: &str, value: &str) -> Result<Vec<Effect>, DriverError> {
        self.change_setting(id, value)
    }

    fn action(
        &mut self,
        token: super::ActionToken,
        action: &super::ConversationAction,
    ) -> Result<Vec<Effect>, DriverError> {
        self.start_action(token, action)
    }
}

fn not_queued(id: &str) -> DriverError {
    DriverError::UnknownQueued(id.to_owned())
}

fn message_body(text: String, reasoning: bool) -> ItemBody {
    if reasoning {
        ItemBody::Reasoning {
            text,
            summary: false,
        }
    } else {
        ItemBody::AssistantMessage { text }
    }
}

/// The person's message item again, marked as never sent.
fn withdrawn(message: &Outgoing) -> Effect {
    Effect::event(Event::Item {
        item: Item::new(
            message.ids.message_id.clone(),
            Some(message.ids.turn_id.clone()),
            ItemStatus::Cancelled,
            ItemBody::UserMessage {
                text: message.text.clone(),
                attachments: None,
                mentions: None,
                rewind: None,
                review: None,
            },
        ),
    })
}

/// An image content block from an uploaded file (`claude-commands:90`). The
/// media type is the file's own when its bytes say, else the one given.
fn image_block(path: &str, mime: &str, bytes: &[u8]) -> Result<Value, DriverError> {
    let media_type = sniff_image(bytes)
        .map(str::to_owned)
        .or_else(|| mime.starts_with("image/").then(|| mime.to_owned()))
        .ok_or_else(|| DriverError::InvalidDecision(format!("{path} is not an image")))?;
    Ok(json!({
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": base64(bytes)},
    }))
}

/// The image types Claude takes, from their magic bytes.
fn sniff_image(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> shift) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn names(list: &Value) -> HashSet<String> {
    list.as_array()
        .map(|list| {
            list.iter()
                .filter_map(|v| v.as_str().or_else(|| v["name"].as_str()))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Text without the terminal escape sequences Claude may put in it.
fn without_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        if chars.next_if_eq(&'[').is_some() {
            // CSI: parameters and intermediates up to a final byte.
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
        } else {
            chars.next();
        }
    }
    out
}

/// A mode's title in Claude Code's own mode table (2.1.335). Bypass
/// permissions and Claude's classifier-run auto mode are different modes:
/// only the first skips Claude's prompts.
pub(super) fn mode_label(id: &str) -> String {
    match id {
        "default" => "Manual",
        "acceptEdits" => "Accept edits",
        "plan" => "Plan",
        "bypassPermissions" => "Bypass Permissions",
        "auto" => "Auto",
        "dontAsk" => "Don't Ask",
        other => other,
    }
    .to_owned()
}

fn mcp_status(status: &str) -> McpServerStatus {
    match status {
        "connected" => McpServerStatus::Connected,
        "failed" => McpServerStatus::Failed,
        "pending" => McpServerStatus::Pending,
        "disabled" => McpServerStatus::Disabled,
        "needs-auth" | "needs_auth" => McpServerStatus::NeedsAuth,
        _ => McpServerStatus::Other,
    }
}

/// What the context holds after a call.
fn context_held(call: &TokenCounts) -> u64 {
    call.input_tokens + call.cache_read_tokens + call.cache_write_tokens + call.output_tokens
}

fn counts(usage: &Value, previous: TokenCounts) -> TokenCounts {
    let n = |key: &str, previous| usage[key].as_u64().unwrap_or(previous);
    TokenCounts {
        input_tokens: n("input_tokens", previous.input_tokens),
        output_tokens: n("output_tokens", previous.output_tokens),
        cache_read_tokens: n("cache_read_input_tokens", previous.cache_read_tokens),
        cache_write_tokens: n("cache_creation_input_tokens", previous.cache_write_tokens),
        reasoning_tokens: usage["output_tokens_details"]["thinking_tokens"]
            .as_u64()
            .unwrap_or(previous.reasoning_tokens),
    }
}

fn rfc3339_ms(text: &str) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|t| t.timestamp_millis())
}

/// The agent's own time on an `assistant` or `user` frame.
fn timestamp(frame: &Value) -> Option<i64> {
    rfc3339_ms(str_at(frame, "timestamp"))
}

/// When Claude wrote a `system` frame.
fn written_at(frame: &Value) -> Option<i64> {
    rfc3339_ms(str_at(frame, "written_at"))
}

fn questions(input: &Value) -> Vec<Question> {
    input["questions"]
        .as_array()
        .map(|list| {
            list.iter()
                .enumerate()
                .map(|(n, q)| Question {
                    id: format!("q{n}"),
                    header: str_at(q, "header").to_owned(),
                    question: str_at(q, "question").to_owned(),
                    options: q["options"]
                        .as_array()
                        .map(|options| {
                            options
                                .iter()
                                .map(|o| QuestionOption {
                                    label: str_at(o, "label").to_owned(),
                                    description: str_at(o, "description").to_owned(),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    multi_select: q["multiSelect"].as_bool().unwrap_or(false),
                    allow_custom: true,
                    secret: false,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn tool_title(name: &str, input: &Value) -> String {
    let key = match name {
        "Read" | "NotebookEdit" => "file_path",
        "Glob" | "Grep" => "pattern",
        "WebFetch" => "url",
        "WebSearch" => "query",
        "Task" | "Agent" => "description",
        _ => [
            "description",
            "file_path",
            "path",
            "query",
            "url",
            "command",
        ]
        .into_iter()
        .find(|k| input.get(*k).is_some_and(Value::is_string))
        .unwrap_or(""),
    };
    str_at(input, key).to_owned()
}

/// Hunks from an edit's `tool_use_result` (`claude-tools:122`); a new file
/// (`type: "create"`, `claude-tools:48`) is one hunk of added lines.
fn hunks(detail: &Value) -> Vec<Hunk> {
    let n = |v: &Value, key: &str| v[key].as_u64().unwrap_or(0) as u32;
    let patch: Vec<Hunk> = detail["structuredPatch"]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|h| Hunk {
                    old_start: n(h, "oldStart"),
                    old_lines: n(h, "oldLines"),
                    new_start: n(h, "newStart"),
                    new_lines: n(h, "newLines"),
                    lines: h["lines"]
                        .as_array()
                        .map(|l| {
                            l.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default(),
                })
                .collect()
        })
        .unwrap_or_default();
    if !patch.is_empty() || str_at(detail, "type") != "create" {
        return patch;
    }
    let lines: Vec<String> = str_at(detail, "content")
        .lines()
        .map(|l| format!("+{l}"))
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }
    vec![Hunk {
        old_start: 0,
        old_lines: 0,
        new_start: 1,
        new_lines: lines.len() as u32,
        lines,
    }]
}

/// Pages a WebSearch found, from its `tool_use_result.results`: blocks of
/// `{title, url}` (strings in the list are the model's own commentary).
fn web_results(detail: &Value) -> Vec<WebResult> {
    let mut found = Vec::new();
    let page = |v: &Value, found: &mut Vec<WebResult>| {
        let url = str_at(v, "url");
        if !url.is_empty() {
            found.push(WebResult {
                title: str_at(v, "title").to_owned(),
                url: url.to_owned(),
                snippet: None,
            });
        }
    };
    for entry in detail["results"].as_array().into_iter().flatten() {
        match entry["content"].as_array() {
            Some(pages) => pages.iter().for_each(|p| page(p, &mut found)),
            None => page(entry, &mut found),
        }
    }
    for entry in detail["content"].as_array().into_iter().flatten() {
        page(entry, &mut found);
    }
    found
}

fn tool_item(id: &str, call: &ToolCall, status: ItemStatus, output: &str, detail: &Value) -> Item {
    let input = &call.input;
    let hunks = hunks(detail);
    let change = |kind, diff: String| {
        let diff = if hunks.is_empty() {
            diff
        } else {
            hunks
                .iter()
                .flat_map(|h| h.lines.iter())
                .map(|l| format!("{l}\n"))
                .collect()
        };
        FileChange {
            path: str_at(input, "file_path").to_owned(),
            kind,
            diff,
            hunks: hunks.clone(),
            diagnostics: Vec::new(),
        }
    };
    let body = match call.name.as_str() {
        "Bash" => ItemBody::Command {
            command: str_at(input, "command").to_owned(),
            output: output.to_owned(),
            exit_code: None,
        },
        "Edit" => ItemBody::FileChange {
            changes: vec![change(
                FileChangeKind::Modify,
                replace_diff(str_at(input, "old_string"), str_at(input, "new_string")),
            )],
        },
        "MultiEdit" => ItemBody::FileChange {
            changes: vec![change(
                FileChangeKind::Modify,
                input["edits"]
                    .as_array()
                    .map(|edits| {
                        edits
                            .iter()
                            .map(|e| replace_diff(str_at(e, "old_string"), str_at(e, "new_string")))
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default(),
            )],
        },
        "Write" => ItemBody::FileChange {
            changes: vec![change(
                if str_at(detail, "type") == "update" {
                    FileChangeKind::Modify
                } else {
                    FileChangeKind::Add
                },
                replace_diff("", str_at(input, "content")),
            )],
        },
        "TodoWrite" => ItemBody::Plan {
            entries: input["todos"]
                .as_array()
                .map(|todos| {
                    todos
                        .iter()
                        .map(|t| PlanEntry {
                            text: str_at(t, "content").to_owned(),
                            status: match str_at(t, "status") {
                                "completed" => PlanStatus::Completed,
                                "in_progress" => PlanStatus::InProgress,
                                _ => PlanStatus::Pending,
                            },
                        })
                        .collect()
                })
                .unwrap_or_default(),
        },
        "WebSearch" | "web_search" => ItemBody::WebSearch {
            query: str_at(input, "query").to_owned(),
            results: web_results(detail),
        },
        "Task" | "Agent" => {
            let agent = str_at(input, "subagent_type");
            ItemBody::Subagent {
                title: str_at(input, "description").to_owned(),
                agent: (!agent.is_empty()).then(|| agent.to_owned()),
                progress: None,
                duration_ms: None,
            }
        }
        name => ItemBody::Tool {
            name: name.to_owned(),
            category: match name {
                "Read" => ToolCategory::Read,
                "Glob" | "Grep" | "LS" => ToolCategory::Search,
                "WebFetch" => ToolCategory::Fetch,
                "BashOutput" | "KillShell" => ToolCategory::Execute,
                "NotebookEdit" => ToolCategory::Edit,
                _ => ToolCategory::Other,
            },
            title: tool_title(name, input),
            input: pretty(input),
            output: output.to_owned(),
        },
    };
    let mut item = Item::new(id, call.turn_id.clone(), status, body);
    item.parent_item_id = call.parent.clone();
    item.started_at_ms = call.started_at_ms;
    item
}

mod gate;
#[cfg(test)]
mod gate_tests;
mod parity;
#[cfg(test)]
mod parity_tests;
mod remote;
pub mod sessions;
#[cfg(test)]
mod tests;

/// `compact_boundary.compact_metadata` (`claude-controls:216`): what started
/// the compaction, tokens before and after, and how long it took.
fn compaction_stats(meta: &Value) -> Option<CompactionStats> {
    let stats = CompactionStats {
        trigger: match meta["trigger"].as_str() {
            Some("auto") => Some(CompactionTrigger::Auto),
            Some("manual") => Some(CompactionTrigger::Manual),
            _ => None,
        },
        tokens_before: meta["pre_tokens"].as_u64(),
        tokens_after: meta["post_tokens"].as_u64(),
        duration_ms: meta["duration_ms"].as_u64(),
    };
    (stats != CompactionStats::default()).then_some(stats)
}
