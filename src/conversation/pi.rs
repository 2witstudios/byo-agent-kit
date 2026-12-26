//! The pi coding agent over its RPC mode (`pi --mode rpc`): one JSON command
//! per line in, responses and session events out. pi has its own protocol,
//! not ACP.
//!
//! pi runs every tool without asking. [`APPROVAL_EXTENSION`] makes it ask: a
//! host writes that file somewhere pi can read and names it in
//! [`OpenOptions::approval_extension`](super::OpenOptions::approval_extension).
//! The extension reports every tool call and this driver decides which need a
//! person, so the mode can change during a session.
//!
//! The extension sees a call as pi hands it over. pi runs extensions in the
//! order they were loaded, this one before the person's own, so another
//! extension can still change a call after it was approved. A person who
//! installs such an extension trusts it with that.
//!
//! Needs pi 0.99.0 or later: the first to say whether a prompt starts a run
//! (`disposition`), without which a turn could wait for a run that never
//! comes. Checked against pi 1.1.0.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use base64::Engine as _;
use serde_json::{Value, json};

use super::action::{ActionReply, ActionResult, ActionToken, ConversationAction, SessionOrigin};
use super::codex::parse_hunks;
use super::driver::{
    PreparedAttachment, Turns, content_text, pretty, replace_diff, scoped, session_commands,
    slash_command, str_at, with_mentions,
};
use super::mcp_servers;
use super::{
    Activity, ActivityKind, Capabilities, CommandKind, CompactionStats, CompactionTrigger, Cost,
    Decision, Driver, DriverError, DriverKind, Effect, EffortOption, Event, FailureKind,
    FileChange, FileChangeKind, Item, ItemBody, ItemStatus, McpServer, McpServerStatus, ModeOption,
    ModelOption, NoticeLevel, OpenOptions, OptionKind, PermissionMode, Question, QuestionOption,
    RequestKind, RequestOption, RequestStatus, RuntimeRequest, SendIds, SessionCommand,
    SessionInfoUpdate, SessionSetting, SessionStats, SettingApplies, SettingKind, Thread,
    TokenCounts, ToolCategory, TurnStatus, Usage, UserMessage,
};

pub mod sessions;

/// The pi extension that asks before tools run. Write it to a file and give
/// its path as `OpenOptions::approval_extension`.
pub const APPROVAL_EXTENSION: &str = include_str!("pi/approvals.ts");

/// How the extension says it is loaded, and marks its questions.
const APPROVALS_STATUS: &str = "byo-agent-kit/approvals";
/// What `pi/mcp_servers.ts` says of the host's servers.
const MCP_STATUS: &str = "byo-agent-kit/mcp";
const MCP_RENAMED_STATUS: &str = "byo-agent-kit/mcp-renamed";
const APPROVE_TITLE: &str = "byo-agent-kit/approve";

const ALLOW: &str = "allow";
const ALLOW_SESSION: &str = "allow_session";
const DENY: &str = "deny";
/// The question ID of a dialog another pi extension opened.
const ANSWER: &str = "answer";
const AUTO_COMPACTION: &str = "auto_compaction";

/// What runs without asking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Approve {
    /// Reading.
    Ask,
    /// Reading, and edits inside the workspace.
    AcceptEdits,
    Auto,
}

impl Approve {
    const ALL: [Self; 3] = [Self::Ask, Self::AcceptEdits, Self::Auto];

    fn id(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::AcceptEdits => "accept_edits",
            Self::Auto => "auto",
        }
    }

    fn option(self) -> ModeOption {
        let (label, description) = match self {
            Self::Ask => ("Ask", "Ask before edits, commands and other tools."),
            Self::AcceptEdits => (
                "Accept edits",
                "Edit files in the workspace freely; ask before the rest.",
            ),
            Self::Auto => ("Auto", "Never ask."),
        };
        ModeOption {
            id: self.id().into(),
            label: label.into(),
            description: Some(description.into()),
        }
    }
}

enum Call {
    /// Cutting a forked copy before the driver looks at it.
    Cut,
    State,
    Models,
    Levels,
    Commands,
    /// Session entries since the last seen one. `users` are the messages sent
    /// since then, in order, to learn pi's own IDs for them.
    Entries {
        users: Vec<String>,
        history: bool,
    },
    /// The person's messages, to know which entry was the last before the
    /// next turn. Far shorter than the entries themselves.
    LastUser,
    Usage,
    Stats(ActionToken),
    Rename(ActionToken),
    Prompt,
    Compact,
    Steer {
        item: Box<Item>,
        message: Value,
    },
    Model,
    Effort(String),
    Setting(bool),
    /// Emptying pi's queue before a stop.
    DropQueue,
    /// Taking back messages pi queued just after its run ended.
    Recover,
    Abort,
}

/// One text or thinking block of the reply being written.
struct Block {
    id: String,
    reasoning: bool,
}

struct Tool {
    name: String,
    args: Value,
    output: String,
}

enum Ask {
    /// The approval extension's question. `key` is what "for this session"
    /// covers.
    Tool {
        key: String,
    },
    Confirm,
    /// Answered with a value: a choice or typed text.
    Value,
}

struct Pending {
    native: String,
    request: RuntimeRequest,
    ask: Ask,
}

/// A state machine for a `pi --mode rpc` connection.
pub struct PiDriver {
    options: OpenOptions,
    turns: Turns,
    thread: Thread,
    /// pi's ID for the session. In `thread` only once pi has saved the
    /// session, which it does with the first reply: an ID that cannot be
    /// reopened must not be kept.
    native: Option<String>,
    opened: bool,
    open_error: Option<String>,
    unsent: Option<(UserMessage, Vec<PreparedAttachment>)>,
    extras: HashMap<String, (UserMessage, Vec<PreparedAttachment>)>,
    /// The message ID behind each turn waiting to be sent.
    turn_users: HashMap<String, String>,
    next_id: u64,
    calls: HashMap<String, Call>,
    /// Between `agent_start` and `agent_settled`.
    running: bool,
    approvals: bool,
    approve: Approve,
    /// What was allowed for the session ([`Ask::Tool`]).
    allowed: HashSet<String>,
    models: Vec<ModelOption>,
    /// pi names a model by provider and ID, and an ID may hold slashes.
    model_names: HashMap<String, (String, String)>,
    efforts: Vec<EffortOption>,
    held_model: Option<String>,
    held_effort: Option<String>,
    auto_compaction: Option<bool>,
    usage: Usage,
    run_usage: Option<TokenCounts>,
    messages: u64,
    blocks: BTreeMap<u64, Block>,
    closed_blocks: HashSet<u64>,
    /// How the last reply ended: a run's outcome is its last reply's.
    last_error: Option<String>,
    last_stop: Option<String>,
    tools: HashMap<String, Tool>,
    pending: HashMap<String, Pending>,
    compactions: u64,
    compacting: Option<(String, i64)>,
    /// Messages pi holds to read during the run, oldest first.
    steered: VecDeque<Value>,
    /// How many of them pi last said it still holds.
    queued: usize,
    entries_seen: Option<String>,
    /// The end of what pi wrote to stderr.
    stderr: String,
    run_users: Vec<String>,
    native_ids: HashMap<String, String>,
    notices: u64,
    reported: Option<Capabilities>,
}

impl PiDriver {
    pub fn new(mut options: OpenOptions) -> Self {
        if let Some(real) = real_path(Path::new(&options.cwd)) {
            options.cwd = real.to_string_lossy().into_owned();
        }
        let approve = match options.permission {
            PermissionMode::Ask | PermissionMode::Plan => Approve::Ask,
            PermissionMode::AcceptEdits => Approve::AcceptEdits,
            // pi's own behaviour is to run everything.
            PermissionMode::AgentDefault | PermissionMode::Auto => Approve::Auto,
        };
        let thread = Thread {
            driver: DriverKind::Pi,
            agent_version: options.agent_version.clone(),
            native_session_id: options.resume.clone().filter(|_| options.fork.is_none()),
            model: options.model.clone(),
        };
        Self {
            options,
            turns: Turns::default(),
            thread,
            native: None,
            opened: false,
            open_error: None,
            unsent: None,
            extras: HashMap::new(),
            turn_users: HashMap::new(),
            next_id: 0,
            calls: HashMap::new(),
            running: false,
            approvals: false,
            approve,
            allowed: HashSet::new(),
            models: Vec::new(),
            model_names: HashMap::new(),
            efforts: Vec::new(),
            held_model: None,
            held_effort: None,
            auto_compaction: None,
            usage: Usage::default(),
            run_usage: None,
            messages: 0,
            blocks: BTreeMap::new(),
            closed_blocks: HashSet::new(),
            last_error: None,
            last_stop: None,
            tools: HashMap::new(),
            pending: HashMap::new(),
            compactions: 0,
            compacting: None,
            steered: VecDeque::new(),
            queued: 0,
            entries_seen: None,
            stderr: String::new(),
            run_users: Vec::new(),
            native_ids: HashMap::new(),
            notices: 0,
            reported: None,
        }
    }

    fn id(&self, id: &str) -> String {
        scoped(&self.options.id_scope, id)
    }

    fn call(&mut self, call: Call, mut command: Value) -> Effect {
        self.next_id += 1;
        let id = format!("byo-{}", self.next_id);
        command["id"] = id.clone().into();
        self.calls.insert(id, call);
        Effect::Write(command)
    }

    fn turn(&self) -> Option<String> {
        self.turns.current().map(str::to_owned)
    }

    fn item(&self, id: String, status: ItemStatus, body: ItemBody) -> Effect {
        Effect::event(Event::Item {
            item: Item::new(id, self.turn(), status, body),
        })
    }

    fn notice(&mut self, level: NoticeLevel, text: String) -> Effect {
        self.notices += 1;
        let id = self.id(&format!("notice:{}", self.notices));
        Effect::event(Event::Item {
            item: Item::new(
                id,
                None,
                ItemStatus::Completed,
                ItemBody::Notice { level, text },
            ),
        })
    }

    fn report_capabilities(&mut self, out: &mut Vec<Effect>) {
        let capabilities = self.capabilities();
        if self.reported != Some(capabilities) {
            self.reported = Some(capabilities);
            out.push(Effect::event(Event::Capabilities { capabilities }));
        }
    }

    fn report_thread(&mut self, change: impl FnOnce(&mut Thread), out: &mut Vec<Effect>) {
        let before = self.thread.clone();
        change(&mut self.thread);
        if self.thread != before {
            out.push(Effect::event(Event::Thread {
                thread: self.thread.clone(),
            }));
        }
    }

    fn open_failed(&mut self, error: String, out: &mut Vec<Effect>) {
        out.push(self.notice(NoticeLevel::Error, error.clone()));
        self.open_error = Some(error);
        // The history of a session that is not the right one is not wanted.
        self.calls
            .retain(|_, call| !matches!(call, Call::Entries { .. }));
        self.pump(out);
    }

    fn end_turn(
        &mut self,
        status: TurnStatus,
        stop_reason: Option<String>,
        error: Option<String>,
        out: &mut Vec<Effect>,
    ) {
        let usage = self.run_usage.take().map(|counts| {
            self.usage.last = Some(counts);
            self.usage.clone()
        });
        if let Some(turn_id) = self.turns.finish() {
            out.push(Effect::event(Event::TurnEnded {
                stop_reason,
                turn_id,
                status,
                ended_at_ms: None,
                failure: (status == TurnStatus::Failed)
                    .then(|| error.as_deref().map_or(FailureKind::Other, failure)),
                error,
                retry_at_ms: None,
                usage,
            }));
        }
    }

    /// Whether something must finish before the next prompt goes out: pi
    /// handles commands concurrently, so a prompt could overtake a change.
    fn waiting(&self) -> bool {
        self.running
            || self.calls.values().any(|call| {
                matches!(
                    call,
                    Call::Model
                        | Call::Effort(_)
                        | Call::Steer { .. }
                        | Call::Recover
                        | Call::Prompt
                        | Call::Compact
                )
            })
    }

    fn pump(&mut self, out: &mut Vec<Effect>) {
        loop {
            if self.unsent.is_none() {
                if self.open_error.is_none() && self.opened && self.waiting() {
                    return;
                }
                let Some((turn_id, text)) = self.turns.next() else {
                    return;
                };
                let (mut message, attachments) = self.extras.remove(&turn_id).unwrap_or_default();
                message.text = text;
                self.run_users.extend(self.turn_users.remove(&turn_id));
                out.push(Effect::event(Event::TurnStarted {
                    turn_id,
                    started_at_ms: None,
                }));
                self.unsent = Some((message, attachments));
            }
            if let Some(error) = self.open_error.clone() {
                self.unsent = None;
                self.end_turn(TurnStatus::Failed, None, Some(error), out);
                continue;
            }
            if self.turns.interrupting {
                // Stopped before it was sent.
                self.unsent = None;
                self.run_users.clear();
                self.end_turn(TurnStatus::Interrupted, None, None, out);
                continue;
            }
            if !self.opened || self.waiting() {
                return;
            }
            let (message, attachments) = self.unsent.take().expect("checked above");
            if let (Some("compact"), instructions) = slash_command(&message.text) {
                let mut command = json!({"type": "compact"});
                if !instructions.is_empty() {
                    command["customInstructions"] = instructions.into();
                }
                self.run_users.clear();
                out.push(self.call(Call::Compact, command));
                self.acknowledge(out);
                return;
            }
            let mut command = self.message(&message, &attachments, out);
            command["type"] = "prompt".into();
            self.last_error = None;
            self.last_stop = None;
            out.push(self.call(Call::Prompt, command));
            return;
        }
    }

    /// `{message, images?}`, as `prompt` and `steer` take it.
    fn message(
        &mut self,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
        out: &mut Vec<Effect>,
    ) -> Value {
        let mut text = with_mentions(&message.text, &message.mentions);
        // A command's arguments run to the end of the message.
        if !text.trim_start().starts_with('/')
            && let Some(context) = message.sender_context()
        {
            text = format!("{text}\n\n{context}");
        }
        let mut images = Vec::new();
        for (attachment, prepared) in message.attachments.iter().zip(attachments) {
            match prepared {
                PreparedAttachment::Bytes(bytes) if attachment.mime.starts_with("image/") => images
                    .push(json!({
                        "type": "image",
                        "mimeType": attachment.mime,
                        "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                    })),
                _ => {
                    let name = attachment.path.rsplit(['/', '\\']).next().unwrap_or("");
                    out.push(self.notice(
                        NoticeLevel::Warning,
                        format!("{name} was not sent: pi takes images only."),
                    ));
                }
            }
        }
        let mut value = json!({"message": text});
        if !images.is_empty() {
            value["images"] = images.into();
        }
        value
    }

    /// pi took the turn's message; a stop held until then goes out now.
    fn acknowledge(&mut self, out: &mut Vec<Effect>) {
        if let Some((event, stop)) = self.turns.acknowledge() {
            out.push(event);
            if stop {
                self.abort(out);
            }
        }
    }

    fn abort(&mut self, out: &mut Vec<Effect>) {
        // `abort` carries on with whatever is queued, so that goes first.
        out.push(self.call(Call::DropQueue, json!({"type": "clear_queue"})));
        out.push(self.call(Call::Abort, json!({"type": "abort"})));
        self.cancel_requests(true, out);
    }

    fn cancel_requests(&mut self, answer: bool, out: &mut Vec<Effect>) {
        for (_, pending) in std::mem::take(&mut self.pending) {
            if answer {
                out.push(Effect::Write(json!({
                    "type": "extension_ui_response", "id": pending.native, "cancelled": true,
                })));
            }
            out.extend(pending.request.end(None).into_iter().map(Effect::event));
        }
    }

    fn response(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let Some(call) = self.calls.remove(str_at(frame, "id")) else {
            return;
        };
        let data = &frame["data"];
        let error = (frame["success"] != true).then(|| match str_at(frame, "error") {
            "" => "request failed".to_owned(),
            error => error.to_owned(),
        });
        self.lost_history(str_at(frame, "id"), out);
        match call {
            Call::Cut => {
                if let Some(error) = error {
                    return self
                        .open_failed(format!("pi could not fork the session: {error}"), out);
                }
                if data["cancelled"] == true {
                    return self
                        .open_failed("A pi extension refused to fork the session.".into(), out);
                }
                self.look(out);
            }
            Call::State => {
                if let Some(error) = error {
                    if !self.opened {
                        self.open_failed(format!("pi could not start: {error}"), out);
                    }
                    return;
                }
                self.state(data, out);
            }
            Call::Models => {
                self.model_names.clear();
                self.models = data["models"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|model| {
                        let id = model_id(model)?;
                        self.model_names.insert(
                            id.clone(),
                            (
                                str_at(model, "provider").to_owned(),
                                str_at(model, "id").to_owned(),
                            ),
                        );
                        Some(ModelOption {
                            label: match str_at(model, "name") {
                                "" => str_at(model, "id").to_owned(),
                                name => name.to_owned(),
                            },
                            description: Some(str_at(model, "provider").to_owned()),
                            id,
                        })
                    })
                    .collect();
                out.push(session(SessionInfoUpdate {
                    models: Some(self.models.clone()),
                    ..Default::default()
                }));
                self.report_capabilities(out);
            }
            Call::Levels => {
                let levels: Vec<&str> = data["levels"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                // A model without reasoning lists only "off".
                self.efforts = if levels.len() > 1 {
                    levels.iter().map(|level| effort(level)).collect()
                } else {
                    Vec::new()
                };
                out.push(session(SessionInfoUpdate {
                    efforts: Some(self.efforts.clone()),
                    ..Default::default()
                }));
                self.report_capabilities(out);
            }
            Call::Commands => {
                let mut commands: Vec<SessionCommand> = data["commands"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|command| !str_at(command, "name").is_empty())
                    .map(|command| SessionCommand {
                        name: str_at(command, "name").to_owned(),
                        description: str_at(command, "description").to_owned(),
                        argument_hint: None,
                        kind: if command["source"] == "skill" {
                            CommandKind::Skill
                        } else {
                            CommandKind::Command
                        },
                    })
                    .collect();
                commands.retain(|command| command.name != "compact");
                commands.push(SessionCommand {
                    name: "compact".into(),
                    description: "Summarize the conversation to free its context".into(),
                    argument_hint: Some("[instructions]".into()),
                    kind: CommandKind::Command,
                });
                if !self.options.require_exact_resume {
                    session_commands(&mut commands);
                }
                out.push(session(SessionInfoUpdate {
                    commands: Some(commands),
                    ..Default::default()
                }));
            }
            Call::Entries { users, history } => match error {
                None => self.entries(data, &users, history, out),
                Some(error) if history => {
                    out.push(self.notice(
                        NoticeLevel::Warning,
                        format!("pi did not return this session's history: {error}"),
                    ));
                    self.look_for_last_user(out);
                }
                Some(_) => {}
            },
            Call::LastUser => {
                // Entries may have come meanwhile, and they are newer.
                if self.entries_seen.is_none()
                    && let Some(last) = data["messages"].as_array().and_then(|m| m.last())
                {
                    self.entries_seen =
                        Some(str_at(last, "entryId").to_owned()).filter(|id| !id.is_empty());
                }
            }
            Call::Usage => {
                if error.is_none() {
                    self.stats_usage(data);
                    out.push(session(SessionInfoUpdate {
                        usage: Some(self.usage.clone()),
                        ..Default::default()
                    }));
                }
            }
            Call::Stats(token) => out.push(Effect::ActionResult {
                token,
                result: match error {
                    Some(error) => Err(error),
                    None => Ok(ActionReply::Result(ActionResult::Stats {
                        stats: SessionStats {
                            period: Some("This session".into()),
                            messages: data["totalMessages"].as_u64(),
                            tokens: Some(token_counts(&data["tokens"])),
                            cost: data["cost"].as_f64().map(dollars),
                            ..Default::default()
                        },
                    })),
                },
            }),
            Call::Rename(token) => out.push(Effect::ActionResult {
                token,
                result: match error {
                    Some(error) => Err(error),
                    None => Ok(ActionReply::Result(ActionResult::Ok)),
                },
            }),
            Call::Prompt => {
                if let Some(error) = error {
                    self.run_users.clear();
                    let (status, error) = if self.turns.interrupting {
                        (TurnStatus::Interrupted, None)
                    } else {
                        (TurnStatus::Failed, Some(error))
                    };
                    self.end_turn(status, None, error, out);
                } else if data["disposition"] == "handled" {
                    // An extension command took it. No run follows, unless
                    // the command itself started one.
                    self.run_users.clear();
                    self.acknowledge(out);
                    if !self.running {
                        let status = if self.turns.interrupting {
                            TurnStatus::Interrupted
                        } else {
                            TurnStatus::Completed
                        };
                        self.end_turn(status, None, None, out);
                    }
                    // The command may have moved pi to another session.
                    out.push(self.call(Call::State, json!({"type": "get_state"})));
                } else if !data["disposition"].is_string() {
                    // Too old to say whether a run follows. Waiting for one
                    // could last for ever.
                    let error = outdated();
                    self.abort(out);
                    self.run_users.clear();
                    self.end_turn(TurnStatus::Failed, None, Some(error.clone()), out);
                    self.open_failed(error, out);
                    self.report_capabilities(out);
                    return;
                }
                self.pump(out);
            }
            Call::Compact => {
                let interrupted = self.turns.interrupting;
                let (status, error) = match error {
                    Some(_) if interrupted => (TurnStatus::Interrupted, None),
                    Some(error) => (TurnStatus::Failed, Some(error)),
                    None => (TurnStatus::Completed, None),
                };
                self.end_turn(status, None, error, out);
                out.push(self.call(Call::Usage, json!({"type": "get_session_stats"})));
                self.pump(out);
            }
            Call::Steer { item, message } => {
                if error.is_some() {
                    // Refused before it was queued: the host still has it.
                    out.push(Effect::Steer {
                        message_id: item.id,
                        outcome: super::SteerOutcome::QueuedForNextTurn,
                        fallback: true,
                    });
                } else {
                    out.push(Effect::NativeInboxAccepted {
                        message_id: item.id.clone(),
                    });
                    out.push(Effect::event(Event::Unqueued {
                        id: item.id.clone(),
                    }));
                    if data["disposition"] != "handled" {
                        self.run_users.push(item.id.clone());
                        self.steered.push_back(message);
                        self.trim_steered();
                    }
                    out.push(Effect::event(Event::Item { item: *item }));
                    self.recover(out);
                }
                self.pump(out);
            }
            Call::Recover => {
                let messages = std::mem::take(&mut self.steered);
                if let Some(error) = error {
                    out.push(self.notice(
                        NoticeLevel::Warning,
                        format!("pi did not read your last message: {error}"),
                    ));
                } else if !messages.is_empty() {
                    let text: Vec<&str> = messages.iter().map(|m| str_at(m, "message")).collect();
                    let images: Vec<Value> = messages
                        .iter()
                        .filter_map(|m| m["images"].as_array())
                        .flatten()
                        .cloned()
                        .collect();
                    let mut command = json!({"type": "prompt", "message": text.join("\n\n")});
                    if !images.is_empty() {
                        command["images"] = images.into();
                    }
                    out.extend(self.turns.begin_unsolicited(&self.options.id_scope));
                    self.last_error = None;
                    self.last_stop = None;
                    out.push(self.call(Call::Prompt, command));
                }
                self.pump(out);
            }
            Call::DropQueue => {
                let dropped = std::mem::take(&mut self.steered).len();
                if dropped > 0 {
                    out.push(self.notice(
                        NoticeLevel::Warning,
                        "pi was stopped before it read your last message. Send it again if you still want it.".into(),
                    ));
                }
            }
            Call::Model => {
                if let Some(error) = error {
                    out.push(self.notice(
                        NoticeLevel::Warning,
                        format!("The model was not changed: {error}"),
                    ));
                } else {
                    self.current_model(data, out);
                    // The new model has its own levels, known only now.
                    out.push(self.call(
                        Call::Levels,
                        json!({"type": "get_available_thinking_levels"}),
                    ));
                    out.push(self.call(Call::State, json!({"type": "get_state"})));
                }
                self.pump(out);
            }
            Call::Effort(level) => {
                match error {
                    Some(error) => out.push(self.notice(
                        NoticeLevel::Warning,
                        format!("The effort was not changed: {error}"),
                    )),
                    None => out.push(session(SessionInfoUpdate {
                        current_effort: Some(level),
                        ..Default::default()
                    })),
                }
                self.pump(out);
            }
            Call::Setting(enabled) => match error {
                Some(error) => out.push(self.notice(
                    NoticeLevel::Warning,
                    format!("Automatic compaction was not changed: {error}"),
                )),
                None => self.report_settings(enabled, out),
            },
            Call::Abort => {}
        }
    }

    /// Ask pi about itself, once the session is the right one.
    fn look(&mut self, out: &mut Vec<Effect>) {
        let history = self.options.import_history || self.options.fork.is_some();
        // A new session has next to no entries. An old one may have very many.
        let entries = if history || self.options.resume.is_none() {
            let call = Call::Entries {
                users: Vec::new(),
                history,
            };
            (call, "get_entries")
        } else {
            (Call::LastUser, "get_fork_messages")
        };
        for (call, kind) in [
            (Call::State, "get_state"),
            (Call::Models, "get_available_models"),
            (Call::Levels, "get_available_thinking_levels"),
            (Call::Commands, "get_commands"),
            entries,
            (Call::Usage, "get_session_stats"),
        ] {
            out.push(self.call(call, json!({"type": kind})));
        }
    }

    fn look_for_last_user(&mut self, out: &mut Vec<Effect>) {
        out.push(self.call(Call::LastUser, json!({"type": "get_fork_messages"})));
    }

    /// pi returns a session's whole history as one line, and a host may drop
    /// a line that long. pi answers these in order, so an answer to a later
    /// command means the history is not coming.
    fn lost_history(&mut self, answered: &str, out: &mut Vec<Effect>) {
        let number = |id: &str| id.strip_prefix("byo-").and_then(|n| n.parse::<u64>().ok());
        let Some(answered) = number(answered) else {
            return;
        };
        let lost = |id: &String, call: &Call| {
            matches!(call, Call::Entries { history: true, .. })
                && number(id).is_some_and(|asked| asked < answered)
        };
        let before = self.calls.len();
        self.calls.retain(|id, call| !lost(id, call));
        if self.calls.len() != before {
            out.push(self.notice(
                NoticeLevel::Warning,
                "This session's earlier messages could not be shown: its history may be too long. pi still has them.".into(),
            ));
            self.look_for_last_user(out);
        }
    }

    fn state(&mut self, state: &Value, out: &mut Vec<Effect>) {
        let native = Some(str_at(state, "sessionId").to_owned()).filter(|id| !id.is_empty());
        // pi takes the start of an ID for the whole, so it can open another
        // session than the one asked for.
        if !self.opened
            && self.options.fork.is_none()
            && let Some(asked) = &self.options.resume
            && native.as_ref() != Some(asked)
        {
            return self.open_failed(
                "pi opened a different session than requested. The session may no longer exist."
                    .into(),
                out,
            );
        }
        let switched = self.opened && native.is_some() && native != self.native;
        self.native = native;
        self.current_model(&state["model"], out);
        let mut update = SessionInfoUpdate::default();
        let level = str_at(state, "thinkingLevel");
        if !level.is_empty() {
            update.current_effort = Some(level.to_owned());
        }
        let name = str_at(state, "sessionName");
        if !name.is_empty() {
            update.title = Some(name.to_owned());
        }
        if update != SessionInfoUpdate::default() {
            out.push(session(update));
        }
        if let Some(enabled) = state["autoCompactionEnabled"].as_bool() {
            self.report_settings(enabled, out);
        }
        if self.opened {
            if switched {
                self.switched(state, out);
            }
            return;
        }
        if self.options.permission == PermissionMode::Plan {
            return self.open_failed("pi has no plan mode.".into(), out);
        }
        // The extension announces itself before pi reads any command.
        if !self.approvals && self.approve != Approve::Auto {
            return self.open_failed(
                "pi runs tools without asking, and the extension that makes it ask is not loaded."
                    .into(),
                out,
            );
        }
        self.opened = true;
        // A host that asked for a new session needs its ID now, though pi
        // writes nothing to disk before the first reply.
        if self.options.persist_fresh || state["messageCount"].as_u64().unwrap_or(0) > 0 {
            self.saved(out);
        }
        if self.approvals {
            out.push(session(SessionInfoUpdate {
                modes: Some(Approve::ALL.map(Approve::option).to_vec()),
                current_mode: Some(self.approve.id().into()),
                mode_cycle: Some(Approve::ALL.map(|mode| mode.id().to_owned()).to_vec()),
                ..Default::default()
            }));
        }
        self.report_capabilities(out);
        if let Some(model) = self.held_model.take() {
            out.extend(self.set_model(&model).unwrap_or_default());
        }
        if let Some(level) = self.held_effort.take() {
            out.extend(self.set_effort(&level).unwrap_or_default());
        }
        self.pump(out);
    }

    /// An extension's command moved pi to another session. What was learned
    /// or allowed in the one before does not hold there.
    fn switched(&mut self, state: &Value, out: &mut Vec<Effect>) {
        self.allowed.clear();
        self.native_ids.clear();
        self.entries_seen = None;
        if state["messageCount"].as_u64().unwrap_or(0) > 0 {
            self.saved(out);
        } else {
            self.report_thread(|thread| thread.native_session_id = None, out);
        }
        out.push(self.notice(
            NoticeLevel::Info,
            "A pi extension moved this chat to another session.".into(),
        ));
        self.look_for_last_user(out);
    }

    /// pi has written the session to disk, so its ID can be reopened.
    fn saved(&mut self, out: &mut Vec<Effect>) {
        if let Some(id) = self.native.clone() {
            self.report_thread(|thread| thread.native_session_id = Some(id), out);
        }
    }

    fn current_model(&mut self, model: &Value, out: &mut Vec<Effect>) {
        let Some(id) = model_id(model) else {
            return;
        };
        self.usage.context_window = model["contextWindow"].as_u64();
        out.push(session(SessionInfoUpdate {
            current_model: Some(id.clone()),
            ..Default::default()
        }));
        self.report_thread(|thread| thread.model = Some(id), out);
    }

    fn report_settings(&mut self, auto_compaction: bool, out: &mut Vec<Effect>) {
        if self.auto_compaction == Some(auto_compaction) {
            return;
        }
        self.auto_compaction = Some(auto_compaction);
        out.push(session(SessionInfoUpdate {
            settings: Some(vec![SessionSetting {
                id: AUTO_COMPACTION.into(),
                label: "Automatic compaction".into(),
                description: Some("Summarize the conversation when its context fills up.".into()),
                kind: SettingKind::Toggle,
                choices: Vec::new(),
                current: Some(auto_compaction.to_string()),
                applies: SettingApplies::Immediately,
            }]),
            ..Default::default()
        }));
    }

    fn stats_usage(&mut self, stats: &Value) {
        self.usage.total = Some(token_counts(&stats["tokens"]));
        self.usage.cost = stats["cost"].as_f64().map(dollars);
        let context = &stats["contextUsage"];
        // Null straight after a compaction, until the next reply.
        if let Some(used) = context["tokens"].as_u64() {
            self.usage.context_used = used;
        }
        if let Some(window) = context["contextWindow"].as_u64() {
            self.usage.context_window = Some(window);
        }
    }

    /// New session entries: pi's IDs for the messages sent, and the history
    /// of a session opened with one.
    fn entries(&mut self, data: &Value, users: &[String], history: bool, out: &mut Vec<Effect>) {
        let entries = data["entries"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        if let Some(last) = entries.last() {
            self.entries_seen = Some(str_at(last, "id").to_owned());
        }
        if history {
            let items = self.history(entries, str_at(data, "leafId"));
            out.push(Effect::NativeHistory {
                items,
                limited: false,
            });
            return;
        }
        let sent: Vec<&str> = entries
            .iter()
            .filter(|entry| entry["message"]["role"] == "user")
            .map(|entry| str_at(entry, "id"))
            .collect();
        // Another extension may have spoken for the person. Then nothing
        // says which entry is whose.
        if sent.len() == users.len() {
            for (item, native) in users.iter().zip(sent) {
                self.native_ids.insert(item.clone(), native.to_owned());
            }
        }
    }

    /// The active branch's items. Entries form a tree: an edited or forked
    /// message leaves its old branch behind.
    fn history(&mut self, entries: &[Value], leaf: &str) -> Vec<Item> {
        let by_id: HashMap<&str, &Value> = entries
            .iter()
            .map(|entry| (str_at(entry, "id"), entry))
            .collect();
        let mut branch = Vec::new();
        let mut at = by_id.get(leaf).copied();
        while let Some(entry) = at {
            // A parent loop would never end.
            if branch.len() >= entries.len() {
                break;
            }
            branch.push(entry);
            at = by_id.get(str_at(entry, "parentId")).copied();
        }
        branch.reverse();
        let mut items = Vec::new();
        let mut calls: HashMap<String, Tool> = HashMap::new();
        for entry in branch {
            let native = str_at(entry, "id");
            let item = |id: String, status, body| Item::new(id, None, status, body);
            let message = &entry["message"];
            match (str_at(entry, "type"), str_at(message, "role")) {
                ("compaction", _) => items.push(item(
                    self.id(&format!("history:{native}")),
                    ItemStatus::Completed,
                    ItemBody::Compaction {
                        summary: text(entry, "summary"),
                        stats: Some(CompactionStats {
                            tokens_before: entry["tokensBefore"].as_u64(),
                            ..Default::default()
                        }),
                    },
                )),
                ("message", "user") => {
                    let id = self.id(&format!("history:{native}"));
                    self.native_ids.insert(id.clone(), native.to_owned());
                    items.push(item(
                        id,
                        ItemStatus::Completed,
                        ItemBody::UserMessage {
                            text: content_text(&message["content"]),
                            attachments: None,
                            mentions: None,
                            rewind: None,
                            review: None,
                        },
                    ));
                }
                ("message", "assistant") => {
                    for (at, block) in message["content"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .enumerate()
                    {
                        if block["type"] == "toolCall" {
                            calls.insert(
                                str_at(block, "id").to_owned(),
                                Tool {
                                    name: str_at(block, "name").to_owned(),
                                    args: block["arguments"].clone(),
                                    output: String::new(),
                                },
                            );
                        } else if let Some((reasoning, text)) = prose(block) {
                            items.push(item(
                                self.id(&format!("history:{native}:{at}")),
                                ItemStatus::Completed,
                                prose_body(reasoning, text),
                            ));
                        }
                    }
                }
                ("message", "toolResult") => {
                    let call = str_at(message, "toolCallId");
                    let tool = calls.remove(call).unwrap_or_else(|| Tool {
                        name: str_at(message, "toolName").to_owned(),
                        args: Value::Null,
                        output: String::new(),
                    });
                    let failed = message["isError"] == true;
                    items.push(item(
                        self.id(call),
                        if failed {
                            ItemStatus::Failed
                        } else {
                            ItemStatus::Completed
                        },
                        tool_body(&tool, Some(message), failed),
                    ));
                }
                ("message", "bashExecution") => items.push(item(
                    self.id(&format!("history:{native}")),
                    ItemStatus::Completed,
                    ItemBody::Command {
                        command: str_at(message, "command").to_owned(),
                        output: str_at(message, "output").to_owned(),
                        exit_code: message["exitCode"].as_i64().map(|code| code as i32),
                    },
                )),
                _ => {}
            }
        }
        items
    }

    /// A streamed piece of the reply.
    fn stream(&mut self, event: &Value, out: &mut Vec<Effect>) {
        let at = event["contentIndex"].as_u64().unwrap_or(0);
        let (reasoning, end) = match str_at(event, "type") {
            "text_delta" => (false, false),
            "thinking_delta" => (true, false),
            "text_end" => (false, true),
            "thinking_end" => (true, true),
            _ => return,
        };
        if end {
            return self.close_block(at, reasoning, str_at(event, "content"), out);
        }
        let delta = str_at(event, "delta");
        if delta.is_empty() {
            return;
        }
        if let Some(block) = self.blocks.get(&at) {
            out.push(Effect::event(Event::TextDelta {
                item_id: block.id.clone(),
                text: delta.to_owned(),
            }));
            return;
        }
        let id = self.block_id(at);
        out.push(self.item(
            id.clone(),
            ItemStatus::Running,
            prose_body(reasoning, delta),
        ));
        self.blocks.insert(at, Block { id, reasoning });
    }

    fn block_id(&self, at: u64) -> String {
        self.id(&format!("msg:{}:{at}", self.messages))
    }

    fn close_block(&mut self, at: u64, reasoning: bool, text: &str, out: &mut Vec<Effect>) {
        let open = self.blocks.remove(&at);
        if !self.closed_blocks.insert(at) || (open.is_none() && text.trim().is_empty()) {
            return;
        }
        let id = open
            .as_ref()
            .map_or_else(|| self.block_id(at), |block| block.id.clone());
        let reasoning = open.map_or(reasoning, |block| block.reasoning);
        out.push(self.item(id, ItemStatus::Completed, prose_body(reasoning, text)));
    }

    /// `message_end`: the reply as it ended, whatever was streamed before.
    fn message_end(&mut self, message: &Value, out: &mut Vec<Effect>) {
        if message["role"] != "assistant" {
            return;
        }
        for (at, block) in message["content"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if let Some((reasoning, text)) = prose(block) {
                self.close_block(at as u64, reasoning, text, out);
            }
        }
        let stop = str_at(message, "stopReason");
        self.last_stop = Some(stop.to_owned()).filter(|stop| !stop.is_empty());
        self.last_error = (stop == "error").then(|| match str_at(message, "errorMessage") {
            "" => "pi's model request failed.".to_owned(),
            error => provider_error(error),
        });
        let counts = token_counts(&message["usage"]);
        if counts != TokenCounts::default() {
            self.run_usage = Some(add(self.run_usage, counts));
        }
        self.saved(out);
    }

    fn tool(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let native = str_at(frame, "toolCallId").to_owned();
        if native.is_empty() {
            return;
        }
        let id = self.id(&native);
        match str_at(frame, "type") {
            "tool_execution_start" => {
                let tool = Tool {
                    name: str_at(frame, "toolName").to_owned(),
                    args: frame["args"].clone(),
                    output: String::new(),
                };
                out.push(self.item(id, ItemStatus::Running, tool_body(&tool, None, false)));
                self.tools.insert(native, tool);
            }
            "tool_execution_update" => {
                let Some(tool) = self.tools.get_mut(&native) else {
                    return;
                };
                let output = content_text(&frame["partialResult"]["content"]);
                if output == tool.output {
                    return;
                }
                let grown = output.strip_prefix(&tool.output).map(str::to_owned);
                tool.output = output;
                let appends = !matches!(tool.name.as_str(), "edit" | "write");
                match grown {
                    Some(text) if appends => {
                        out.push(Effect::event(Event::TextDelta { item_id: id, text }));
                    }
                    // The tool shows a window on its output, not all of it.
                    _ => {
                        let body = tool_body(&self.tools[&native], None, false);
                        out.push(self.item(id, ItemStatus::Running, body));
                    }
                }
            }
            _ => {
                let tool = self.tools.remove(&native).unwrap_or_else(|| Tool {
                    name: str_at(frame, "toolName").to_owned(),
                    args: Value::Null,
                    output: String::new(),
                });
                let failed = frame["isError"] == true;
                let status = if !failed {
                    ItemStatus::Completed
                } else if self.turns.interrupting {
                    ItemStatus::Cancelled
                } else {
                    ItemStatus::Failed
                };
                let body = tool_body(&tool, Some(&frame["result"]), failed);
                out.push(self.item(id, status, body));
            }
        }
    }

    fn settled(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        self.running = false;
        // pi says whether it was stopped since 1.1.0. Its last reply does
        // not: stopping during a tool leaves an ordinary error there.
        let stopped = frame["aborted"]
            .as_bool()
            .unwrap_or(self.turns.interrupting || self.last_stop.as_deref() == Some("aborted"));
        self.blocks.clear();
        self.tools.clear();
        self.cancel_requests(false, out);
        let error = self.last_error.take();
        let stop_reason = self.last_stop.take();
        let (status, error) = if stopped {
            (TurnStatus::Interrupted, None)
        } else if let Some(error) = error {
            (TurnStatus::Failed, Some(error))
        } else if stop_reason.as_deref() == Some("length") {
            (
                TurnStatus::Failed,
                Some("The agent reached its token limit before finishing.".into()),
            )
        } else {
            (TurnStatus::Completed, None)
        };
        self.end_turn(status, stop_reason, error, out);
        out.push(self.call(Call::Usage, json!({"type": "get_session_stats"})));
        let mut command = json!({"type": "get_entries"});
        if let Some(seen) = &self.entries_seen {
            command["since"] = seen.as_str().into();
        }
        let users = std::mem::take(&mut self.run_users);
        out.push(self.call(
            Call::Entries {
                users,
                history: false,
            },
            command,
        ));
        if !stopped {
            self.recover(out);
        }
        self.pump(out);
    }

    fn trim_steered(&mut self) {
        while self.steered.len() > self.queued {
            self.steered.pop_front();
        }
    }

    /// `clear_queue` is not answered yet.
    fn clearing(&self) -> bool {
        self.calls
            .values()
            .any(|call| matches!(call, Call::Recover | Call::DropQueue))
    }

    /// A message that reached pi as its run ended waits there for the next
    /// one, and would then be read after it. Take it back and send it now.
    fn recover(&mut self, out: &mut Vec<Effect>) {
        if !self.running && !self.steered.is_empty() && !self.clearing() {
            out.push(self.call(Call::Recover, json!({"type": "clear_queue"})));
        }
    }

    fn compaction(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let trigger = Some(if frame["reason"] == "manual" {
            CompactionTrigger::Manual
        } else {
            CompactionTrigger::Auto
        });
        if frame["type"] == "compaction_start" {
            self.compactions += 1;
            let id = self.id(&format!("compaction:{}", self.compactions));
            self.compacting = Some((id.clone(), now_ms()));
            out.push(self.item(
                id,
                ItemStatus::Running,
                ItemBody::Compaction {
                    summary: None,
                    stats: Some(CompactionStats {
                        trigger,
                        ..Default::default()
                    }),
                },
            ));
            out.push(activity(
                ActivityKind::Compacting,
                "Compacting the conversation",
            ));
            return;
        }
        let Some((id, started)) = self.compacting.take() else {
            return;
        };
        let result = &frame["result"];
        let status = if result.is_object() {
            ItemStatus::Completed
        } else if frame["aborted"] == true {
            ItemStatus::Cancelled
        } else {
            ItemStatus::Failed
        };
        out.push(self.item(
            id,
            status,
            ItemBody::Compaction {
                summary: text(result, "summary"),
                stats: Some(CompactionStats {
                    trigger,
                    tokens_before: result["tokensBefore"].as_u64(),
                    tokens_after: result["estimatedTokensAfter"].as_u64(),
                    duration_ms: u64::try_from(now_ms() - started).ok(),
                }),
            },
        ));
        out.push(Effect::event(Event::Activity { activity: None }));
        // A failed `/compact` says so as its turn's error.
        if status == ItemStatus::Failed && trigger == Some(CompactionTrigger::Auto) {
            let why = str_at(frame, "errorMessage");
            out.push(self.notice(NoticeLevel::Warning, why.to_owned()));
        }
    }

    /// Something a pi extension shows or asks.
    fn extension_ui(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let method = str_at(frame, "method");
        match method {
            "setStatus" if frame["statusKey"] == APPROVALS_STATUS => {
                self.approvals = true;
            }
            "setStatus" if frame["statusKey"] == MCP_RENAMED_STATUS => {
                let renamed: Vec<(String, String)> =
                    serde_json::from_str(str_at(frame, "statusText")).unwrap_or_default();
                for (from, to) in renamed {
                    out.push(self.notice(NoticeLevel::Info, mcp_servers::renamed(&from, &to)));
                }
            }
            "setStatus" if frame["statusKey"] == MCP_STATUS => {
                let connected: Vec<(String, bool)> =
                    serde_json::from_str(str_at(frame, "statusText")).unwrap_or_default();
                let servers = connected.into_iter().map(|(name, connected)| McpServer {
                    name,
                    status: if connected {
                        McpServerStatus::Connected
                    } else {
                        McpServerStatus::Failed
                    },
                });
                out.push(session(SessionInfoUpdate {
                    mcp_servers: Some(servers.collect()),
                    ..Default::default()
                }));
            }
            "notify" => {
                let level = match str_at(frame, "notifyType") {
                    "error" => NoticeLevel::Error,
                    "warning" => NoticeLevel::Warning,
                    _ => NoticeLevel::Info,
                };
                out.push(self.notice(level, str_at(frame, "message").to_owned()));
            }
            "confirm" if frame["title"] == APPROVE_TITLE => self.approval(frame, out),
            "select" | "confirm" | "input" | "editor" => self.dialog(method, frame, out),
            // The rest decorates pi's own terminal.
            _ => {}
        }
    }

    fn approval(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let native = str_at(frame, "id").to_owned();
        let call: Value = serde_json::from_str(str_at(frame, "message")).unwrap_or_default();
        let tool = str_at(&call, "toolName");
        let input = &call["input"];
        let inside = self.in_workspace(str_at(input, "path"));
        let key = match tool {
            "bash" | "powershell" => format!("{tool}:{}", str_at(input, "command")),
            "edit" | "write" if inside => "edit".to_owned(),
            "edit" | "write" => format!("edit:{}", str_at(input, "path")),
            _ => format!("tool:{tool}"),
        };
        let allowed = match (self.approve, tool) {
            (Approve::Auto, _) => true,
            (_, "read" | "grep" | "find" | "ls") => true,
            (Approve::AcceptEdits, "edit" | "write") if inside => true,
            _ => !tool.is_empty() && self.allowed.contains(&key),
        };
        if allowed {
            out.push(Effect::Write(json!({
                "type": "extension_ui_response", "id": native, "confirmed": true,
            })));
            return;
        }
        let (kind, title, detail, session) = match tool {
            "bash" | "powershell" => (
                RequestKind::Command,
                "Run a command".to_owned(),
                str_at(input, "command").to_owned(),
                "Allow this command for the session",
            ),
            "edit" | "write" => (
                RequestKind::FileChange,
                "Edit a file".to_owned(),
                str_at(input, "path").to_owned(),
                if inside {
                    "Allow edits in this workspace for the session"
                } else {
                    "Allow edits to this file for the session"
                },
            ),
            _ => (
                RequestKind::Tool,
                if tool.is_empty() {
                    "Use a tool".to_owned()
                } else {
                    format!("Use {tool}")
                },
                pretty(input),
                "Allow this tool for the session",
            ),
        };
        let option = |id: &str, label: &str, kind| RequestOption {
            id: id.into(),
            label: label.into(),
            kind,
        };
        let mut options = vec![option(ALLOW, "Allow once", OptionKind::AllowOnce)];
        if !tool.is_empty() {
            options.push(option(ALLOW_SESSION, session, OptionKind::AllowAlways));
        }
        options.push(option(DENY, "Deny", OptionKind::Deny));
        let request = RuntimeRequest {
            item_id: text(&call, "toolCallId").map(|id| self.id(&id)),
            kind,
            title,
            detail,
            options,
            ..self.request(&native)
        };
        self.ask(native, request, Ask::Tool { key }, out);
    }

    fn dialog(&mut self, method: &str, frame: &Value, out: &mut Vec<Effect>) {
        let native = str_at(frame, "id").to_owned();
        let title = str_at(frame, "title").to_owned();
        let choice = |label: &str| QuestionOption {
            label: label.to_owned(),
            description: String::new(),
        };
        let options = match method {
            "confirm" => vec![choice("Yes"), choice("No")],
            _ => frame["options"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(choice)
                .collect(),
        };
        let question = Question {
            id: ANSWER.into(),
            header: String::new(),
            question: match text(frame, "message").or_else(|| text(frame, "placeholder")) {
                Some(more) => format!("{title}\n{more}"),
                None => title.clone(),
            },
            options,
            multi_select: false,
            allow_custom: matches!(method, "input" | "editor"),
            secret: false,
        };
        let request = RuntimeRequest {
            kind: RequestKind::Question,
            title,
            detail: str_at(frame, "prefill").to_owned(),
            questions: vec![question],
            ..self.request(&native)
        };
        let ask = if method == "confirm" {
            Ask::Confirm
        } else {
            Ask::Value
        };
        self.ask(native, request, ask, out);
    }

    fn request(&self, native: &str) -> RuntimeRequest {
        RuntimeRequest {
            id: self.id(&format!("ui-{native}")),
            turn_id: self.turn(),
            item_id: None,
            kind: RequestKind::Tool,
            title: String::new(),
            detail: String::new(),
            reason: None,
            options: Vec::new(),
            questions: Vec::new(),
            status: RequestStatus::Pending,
            server: None,
            url: None,
        }
    }

    fn ask(&mut self, native: String, request: RuntimeRequest, ask: Ask, out: &mut Vec<Effect>) {
        out.push(Effect::event(Event::Request {
            request: request.clone(),
        }));
        self.pending.insert(
            request.id.clone(),
            Pending {
                native,
                request,
                ask,
            },
        );
    }

    /// Whether an edit to `path` stays in the working directory, with links
    /// followed. Unsure counts as outside, and so do the folders whose files
    /// make git or pi run something.
    fn in_workspace(&self, path: &str) -> bool {
        // pi writes to the path with these as plain spaces, which may be
        // another file or a link.
        let plain = path.replace(is_unicode_space, " ");
        self.inside(&plain) && (plain == path || self.inside(path))
    }

    fn inside(&self, path: &str) -> bool {
        // pi expands `~`, drops a leading `@` and reads file URLs.
        if path.is_empty() || path.starts_with(['~', '@']) || path.contains("://") {
            return false;
        }
        let root = Path::new(&self.options.cwd);
        if !root.is_absolute() {
            return false;
        }
        real_path(&root.join(path)).is_some_and(|real| {
            real.strip_prefix(root).is_ok_and(|inside| {
                inside.components().all(|part| {
                    let name = part.as_os_str().to_string_lossy().to_ascii_lowercase();
                    matches!(part, Component::Normal(_))
                        && !matches!(name.as_str(), ".git" | ".pi" | ".agents")
                })
            })
        })
    }

    fn retry(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let why = provider_error(str_at(frame, "errorMessage"));
        let lower = why.to_ascii_lowercase();
        let kind = if lower.contains("overloaded") || lower.contains("529") {
            ActivityKind::Overloaded
        } else if lower.contains("rate limit") || lower.contains("429") {
            ActivityKind::RateLimited
        } else {
            ActivityKind::Retrying
        };
        let count = |key: &str| frame[key].as_u64().and_then(|n| u32::try_from(n).ok());
        out.push(Effect::event(Event::Activity {
            activity: Some(Activity {
                kind,
                message: if why.is_empty() {
                    "Retrying".into()
                } else {
                    why
                },
                attempt: count("attempt"),
                max_attempts: count("maxAttempts"),
                next_retry_at_ms: frame["delayMs"].as_i64().map(|delay| now_ms() + delay),
                since_ms: now_ms(),
            }),
        }));
    }

    /// The prompt-shaped part of `send`, `send_message` and `send_prepared`.
    fn submit(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        if message.attachments.len() != attachments.len() {
            return Err(DriverError::InvalidDecision(
                "attachment content is missing".into(),
            ));
        }
        let turn_id = ids.turn_id.clone();
        let message_id = ids.message_id.clone();
        let mut out = vec![self.turns.submit_message(ids, message)?];
        self.turn_users.insert(turn_id.clone(), message_id);
        self.extras
            .insert(turn_id, (message.clone(), attachments.to_vec()));
        self.pump(&mut out);
        Ok(out)
    }
}

impl Driver for PiDriver {
    fn kind(&self) -> DriverKind {
        DriverKind::Pi
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            streaming: true,
            interrupt: true,
            approvals: self.approvals,
            questions: true,
            resume: true,
            set_model: !self.models.is_empty(),
            set_mode: self.approvals,
            set_effort: !self.efforts.is_empty(),
            attachments: true,
            native_follow_up: self.opened && self.open_error.is_none(),
            compact: true,
            cost: true,
            fork: true,
            rename: true,
            stats: true,
            ..Default::default()
        }
    }

    fn launch_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        let mut arg = |flag: &str, value: &str| args.extend([flag.to_owned(), value.to_owned()]);
        if let Some(path) = &self.options.approval_extension {
            arg("--extension", path);
        }
        if let Some(path) = self.options.mcp_servers.file() {
            arg("--extension", path);
        }
        if let Some(SessionOrigin::Fork { session_id, .. }) = &self.options.fork {
            arg("--fork", session_id);
        } else if let Some(id) = &self.options.resume {
            arg("--session", id);
        } else if let Some(id) = &self.options.session_id {
            arg("--session-id", id);
        }
        if let Some(model) = &self.options.model {
            arg("--model", model);
        }
        if let Some(note) = &self.options.workspace_instructions {
            arg("--append-system-prompt", note);
        }
        if self.options.ephemeral {
            args.push("--no-session".into());
        }
        args
    }

    fn start(&mut self) -> Vec<Effect> {
        let mut out = vec![Effect::event(Event::Thread {
            thread: self.thread.clone(),
        })];
        if let Some(old) =
            self.options.agent_version.as_deref().and_then(|version| {
                super::catalog::agent("pi").and_then(|info| info.outdated(version))
            })
        {
            self.open_failed(old, &mut out);
            return out;
        }
        let refused = super::ToolGate::refused(DriverKind::Pi, &self.options)
            .or_else(|| self.options.mcp_servers.refused(DriverKind::Pi));
        if let Some(error) = refused {
            self.open_failed(error, &mut out);
            return out;
        }
        if let Some(SessionOrigin::Fork {
            native_at: Some(at),
            ..
        }) = self.options.fork.clone()
        {
            out.push(self.call(Call::Cut, json!({"type": "fork", "entryId": at})));
        } else {
            self.look(&mut out);
        }
        out
    }

    fn starting(&self) -> bool {
        !self.opened && self.open_error.is_none()
    }

    fn handle(&mut self, frame: &Value) -> Vec<Effect> {
        let mut out = Vec::new();
        match str_at(frame, "type") {
            "response" => self.response(frame, &mut out),
            "extension_ui_request" => self.extension_ui(frame, &mut out),
            "extension_error" => {
                let text = format!("A pi extension failed: {}", str_at(frame, "error"));
                out.push(self.notice(NoticeLevel::Warning, text));
            }
            "agent_start" => {
                self.running = true;
                out.extend(self.turns.begin_unsolicited(&self.options.id_scope));
                self.acknowledge(&mut out);
            }
            "agent_settled" => self.settled(frame, &mut out),
            "message_start" if frame["message"]["role"] == "assistant" => {
                self.messages += 1;
                self.blocks.clear();
                self.closed_blocks.clear();
            }
            "message_update" => self.stream(&frame["assistantMessageEvent"], &mut out),
            "message_end" => self.message_end(&frame["message"], &mut out),
            "tool_execution_start" | "tool_execution_update" | "tool_execution_end" => {
                self.tool(frame, &mut out)
            }
            "queue_update" => {
                self.queued = frame["steering"].as_array().map_or(0, Vec::len);
                // pi empties the queue before it answers `clear_queue`: those
                // messages were taken back, not read.
                if !self.clearing() {
                    self.trim_steered();
                }
            }
            "compaction_start" | "compaction_end" => self.compaction(frame, &mut out),
            "auto_retry_start" | "summarization_retry_scheduled" => self.retry(frame, &mut out),
            "auto_retry_end" | "summarization_retry_finished" => {
                out.push(Effect::event(Event::Activity { activity: None }))
            }
            "session_info_changed" => out.push(session(SessionInfoUpdate {
                title: Some(str_at(frame, "name").to_owned()),
                ..Default::default()
            })),
            "thinking_level_changed" => out.push(session(SessionInfoUpdate {
                current_effort: Some(str_at(frame, "level").to_owned()),
                ..Default::default()
            })),
            _ => {}
        }
        out
    }

    fn send(&mut self, ids: SendIds, text: &str) -> Result<Vec<Effect>, DriverError> {
        let message = UserMessage {
            text: text.to_owned(),
            ..Default::default()
        };
        self.submit(ids, &message, &[])
    }

    fn send_message(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
    ) -> Result<Vec<Effect>, DriverError> {
        self.submit(ids, message, &[])
    }

    fn send_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.submit(ids, message, attachments)
    }

    fn can_follow_up(&self, message: &UserMessage) -> bool {
        self.running
            && self.open_error.is_none()
            && self.turns.current().is_some()
            && !self.turns.interrupting
            && !self
                .calls
                .values()
                .any(|call| matches!(call, Call::Steer { .. } | Call::Recover))
            && !message.text.trim().is_empty()
            // `steer` refuses commands.
            && !message.text.trim_start().starts_with('/')
    }

    /// `steer`: pi reads it when the tools now running finish.
    fn follow_up_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Option<Vec<Effect>>, DriverError> {
        if !self.can_follow_up(message) || message.attachments.len() != attachments.len() {
            return Ok(None);
        }
        let mut out = Vec::new();
        let native = self.message(message, attachments, &mut out);
        let mut command = native.clone();
        command["type"] = "steer".into();
        let mut item = Item::new(
            ids.message_id,
            None,
            ItemStatus::Completed,
            ItemBody::UserMessage {
                text: message.text.clone(),
                attachments: (!message.attachments.is_empty()).then(|| message.attachments.clone()),
                mentions: (!message.mentions.is_empty()).then(|| message.mentions.clone()),
                rewind: None,
                review: None,
            },
        );
        item.sender.clone_from(&message.sender);
        out.push(self.call(
            Call::Steer {
                item: Box::new(item),
                message: native,
            },
            command,
        ));
        Ok(Some(out))
    }

    fn abandon_steer(&mut self, message_id: &str) {
        self.calls
            .retain(|_, call| !matches!(call, Call::Steer { item, .. } if item.id == message_id));
    }

    fn interrupt(&mut self) -> Vec<Effect> {
        let mut out = Vec::new();
        if self.turns.current().is_none() {
            return out;
        }
        self.turns.interrupting = true;
        if self.unsent.is_some() && self.opened {
            self.pump(&mut out);
        } else if self.turns.acknowledged() {
            self.abort(&mut out);
        } else {
            // pi has no run to stop yet.
            self.turns.stop_held = true;
        }
        out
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
        let answer = decision
            .answers
            .get(ANSWER)
            .and_then(|answers| answers.first())
            .cloned()
            .or_else(|| decision.text.clone());
        let mut allow = None;
        let mut reply = match (&pending.ask, answer) {
            (Ask::Tool { key }, _) => match decision.option_id.as_deref() {
                Some(ALLOW) => json!({"confirmed": true}),
                Some(ALLOW_SESSION) if pending.request.options.len() == 3 => {
                    allow = Some(key.clone());
                    json!({"confirmed": true})
                }
                Some(DENY) => json!({"confirmed": false}),
                other => {
                    return Err(DriverError::InvalidDecision(format!(
                        "request {request_id} has no option {other:?}"
                    )));
                }
            },
            (_, None) => json!({"cancelled": true}),
            (Ask::Confirm, Some(answer)) => match answer.as_str() {
                "Yes" => json!({"confirmed": true}),
                "No" => json!({"confirmed": false}),
                _ => return Err(DriverError::InvalidDecision("Answer Yes or No.".into())),
            },
            (Ask::Value, Some(answer)) => {
                let question = &pending.request.questions[0];
                if !question.allow_custom && !question.options.iter().any(|o| o.label == answer) {
                    return Err(DriverError::InvalidDecision(
                        "The answer is not one of the choices.".into(),
                    ));
                }
                json!({"value": answer})
            }
        };
        self.allowed.extend(allow);
        let pending = self.pending.remove(request_id).expect("checked above");
        reply["type"] = "extension_ui_response".into();
        reply["id"] = pending.native.into();
        let mut out = vec![Effect::Write(reply)];
        out.extend(
            pending
                .request
                .end(Some(decision))
                .into_iter()
                .map(Effect::event),
        );
        Ok(out)
    }

    fn stderr(&mut self, tail: &str) {
        self.stderr = tail.to_owned();
    }

    fn closed(&mut self, exit_code: Option<i32>) -> Vec<Effect> {
        let mut out = Vec::new();
        self.running = false;
        self.calls.clear();
        self.tools.clear();
        self.blocks.clear();
        self.steered.clear();
        self.cancel_requests(false, &mut out);
        let exited = match exit_code {
            Some(code) => format!("The agent exited with code {code}"),
            None => "The agent exited".to_owned(),
        };
        // pi explains itself on stderr and leaves when nobody is signed in or
        // it cannot find the session it was asked for. A host that does not
        // pass stderr on leaves both possible.
        let error = if self.opened {
            exited
        } else if failure(&self.stderr) == FailureKind::Auth {
            format!("{exited}: nobody is signed in. Run `pi` in a terminal and use /login.")
        } else if self.options.resume.is_none() {
            exited
        } else if self.stderr.is_empty() {
            format!(
                "{exited} before it opened the session. The session may no longer exist, or pi may not be signed in."
            )
        } else {
            format!("{exited} before it opened the session. The session may no longer exist.")
        };
        if self.unsent.is_none() && self.turns.current().is_some() {
            let (status, error) = if self.turns.interrupting {
                (TurnStatus::Interrupted, None)
            } else {
                (TurnStatus::Failed, Some(error.clone()))
            };
            self.end_turn(status, None, error, &mut out);
        }
        self.open_error.get_or_insert(error);
        self.pump(&mut out);
        self.report_capabilities(&mut out);
        out
    }

    fn busy(&self) -> bool {
        self.turns.busy()
            || self
                .calls
                .values()
                .any(|call| matches!(call, Call::Steer { .. } | Call::Recover))
    }

    fn broken(&self) -> bool {
        self.open_error.is_some()
    }

    fn session_opened(&self) -> bool {
        // A host that asked for the history takes it when the session opens.
        self.opened
            && self.open_error.is_none()
            && !self
                .calls
                .values()
                .any(|call| matches!(call, Call::Entries { history: true, .. }))
    }

    fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        if !self.opened {
            self.held_model = Some(model.to_owned());
            return Ok(Vec::new());
        }
        let (provider, id) = self
            .model_names
            .get(model)
            .cloned()
            .or_else(|| {
                model
                    .split_once('/')
                    .map(|(provider, id)| (provider.to_owned(), id.to_owned()))
            })
            .ok_or_else(|| DriverError::InvalidDecision(format!("pi has no model {model}")))?;
        Ok(vec![self.call(
            Call::Model,
            json!({"type": "set_model", "provider": provider, "modelId": id}),
        )])
    }

    fn set_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        // pi would set the level on the model it is about to leave.
        if !self.opened {
            self.held_effort = Some(effort.to_owned());
            return Ok(Vec::new());
        }
        Ok(vec![self.call(
            Call::Effort(effort.to_owned()),
            json!({"type": "set_thinking_level", "level": effort}),
        )])
    }

    fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        // A host restores the mode before pi has said whether it can ask.
        // Opening then fails if it cannot (`state`).
        if self.opened && !self.approvals {
            return Err(DriverError::Unsupported("changing the mode"));
        }
        self.approve = Approve::ALL
            .into_iter()
            .find(|known| known.id() == mode)
            .ok_or_else(|| DriverError::InvalidDecision(format!("pi has no mode {mode}")))?;
        if self.approve == Approve::Ask {
            // Asking again means about everything.
            self.allowed.clear();
        }
        if !self.opened {
            return Ok(Vec::new());
        }
        Ok(vec![session(SessionInfoUpdate {
            current_mode: Some(mode.to_owned()),
            ..Default::default()
        })])
    }

    fn set_setting(&mut self, id: &str, value: &str) -> Result<Vec<Effect>, DriverError> {
        match (id, value.parse::<bool>()) {
            (AUTO_COMPACTION, Ok(enabled)) => Ok(vec![self.call(
                Call::Setting(enabled),
                json!({"type": "set_auto_compaction", "enabled": enabled}),
            )]),
            _ => Err(DriverError::Unsupported("changing this setting")),
        }
    }

    fn compact(&mut self) -> Result<Vec<Effect>, DriverError> {
        self.compactions += 1;
        let n = self.compactions;
        self.send(
            SendIds {
                message_id: self.id(&format!("compact-{n}")),
                turn_id: self.id(&format!("compact-turn-{n}")),
            },
            "/compact",
        )
    }

    /// pi's ID for a message the person sent, which `fork` cuts before.
    fn native_id(&self, item_id: &str) -> Option<String> {
        self.native_ids.get(item_id).cloned()
    }

    fn action(
        &mut self,
        token: ActionToken,
        action: &ConversationAction,
    ) -> Result<Vec<Effect>, DriverError> {
        match action {
            ConversationAction::Fork { at_item_id } => {
                let session_id = self
                    .thread
                    .native_session_id
                    .clone()
                    .ok_or(DriverError::Unsupported("forking before the first reply"))?;
                let native_at = match at_item_id {
                    Some(item) => Some(
                        self.native_id(item)
                            .ok_or(DriverError::Unsupported("forking from this message"))?,
                    ),
                    None => None,
                };
                Ok(vec![Effect::ActionResult {
                    token,
                    result: Ok(ActionReply::Spawn(SessionOrigin::Fork {
                        session_id,
                        native_at,
                    })),
                }])
            }
            ConversationAction::Rename { title } => Ok(vec![self.call(
                Call::Rename(token),
                json!({"type": "set_session_name", "name": title}),
            )]),
            ConversationAction::Stats => {
                Ok(vec![self.call(
                    Call::Stats(token),
                    json!({"type": "get_session_stats"}),
                )])
            }
            _ => Err(DriverError::Unsupported("this action")),
        }
    }
}

fn session(update: SessionInfoUpdate) -> Effect {
    Effect::event(Event::SessionInfo {
        session: Box::new(update),
    })
}

fn activity(kind: ActivityKind, message: &str) -> Effect {
    Effect::event(Event::Activity {
        activity: Some(Activity {
            kind,
            message: message.to_owned(),
            attempt: None,
            max_attempts: None,
            next_retry_at_ms: None,
            since_ms: now_ms(),
        }),
    })
}

fn text(value: &Value, key: &str) -> Option<String> {
    Some(str_at(value, key))
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

/// `provider/id`, as pi's `--model` takes it.
fn model_id(model: &Value) -> Option<String> {
    let (provider, id) = (str_at(model, "provider"), str_at(model, "id"));
    (!provider.is_empty() && !id.is_empty()).then(|| format!("{provider}/{id}"))
}

fn effort(level: &str) -> EffortOption {
    EffortOption {
        id: level.to_owned(),
        label: match level {
            "xhigh" => "Extra high".to_owned(),
            _ => {
                let mut chars = level.chars();
                chars
                    .next()
                    .map(|first| first.to_uppercase().chain(chars).collect())
                    .unwrap_or_default()
            }
        },
        description: None,
    }
}

/// A text or thinking block's text, and whether it is thinking.
fn prose(block: &Value) -> Option<(bool, &str)> {
    let (reasoning, text) = match str_at(block, "type") {
        "text" => (false, str_at(block, "text")),
        "thinking" => (true, str_at(block, "thinking")),
        _ => return None,
    };
    (!text.trim().is_empty()).then_some((reasoning, text))
}

fn prose_body(reasoning: bool, text: &str) -> ItemBody {
    let text = text.to_owned();
    if reasoning {
        ItemBody::Reasoning {
            text,
            summary: false,
        }
    } else {
        ItemBody::AssistantMessage { text }
    }
}

/// How a tool shows: `result` holds `content` and `details`, once it ended.
fn tool_body(tool: &Tool, result: Option<&Value>, failed: bool) -> ItemBody {
    let args = &tool.args;
    let path = str_at(args, "path");
    let output = result.map_or_else(
        || tool.output.clone(),
        |result| content_text(&result["content"]),
    );
    let other = |category, title: &str| ItemBody::Tool {
        name: tool.name.clone(),
        category,
        title: title.to_owned(),
        input: pretty(args),
        output: output.clone(),
    };
    match tool.name.as_str() {
        "bash" | "powershell" => ItemBody::Command {
            command: str_at(args, "command").to_owned(),
            exit_code: result
                .and_then(|result| result["structuredContent"]["exit_code"].as_i64())
                .map(|code| code as i32),
            output,
        },
        // A failed edit changed nothing: show why, not a diff.
        "edit" | "write" if failed => other(ToolCategory::Edit, path),
        "edit" => {
            let patch = result.map_or("", |result| str_at(&result["details"], "patch"));
            let hunks = parse_hunks(patch);
            let diff = if hunks.is_empty() {
                args["edits"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|edit| replace_diff(str_at(edit, "oldText"), str_at(edit, "newText")))
                    .collect()
            } else {
                hunks
                    .iter()
                    .flat_map(|hunk| &hunk.lines)
                    .map(|line| format!("{line}\n"))
                    .collect()
            };
            ItemBody::FileChange {
                changes: vec![FileChange {
                    path: path.to_owned(),
                    kind: FileChangeKind::Modify,
                    diff,
                    hunks,
                    diagnostics: Vec::new(),
                }],
            }
        }
        // pi does not say whether the file was there before.
        "write" => ItemBody::FileChange {
            changes: vec![FileChange {
                path: path.to_owned(),
                kind: FileChangeKind::Add,
                diff: replace_diff("", str_at(args, "content")),
                hunks: Vec::new(),
                diagnostics: Vec::new(),
            }],
        },
        "read" => other(ToolCategory::Read, path),
        "ls" => other(ToolCategory::Search, path),
        "grep" | "find" => other(ToolCategory::Search, str_at(args, "pattern")),
        _ => other(ToolCategory::Other, ""),
    }
}

/// pi's `{input, output, cacheRead, cacheWrite}`.
fn token_counts(usage: &Value) -> TokenCounts {
    let n = |key: &str| usage[key].as_u64().unwrap_or(0);
    TokenCounts {
        input_tokens: n("input"),
        output_tokens: n("output"),
        cache_read_tokens: n("cacheRead"),
        cache_write_tokens: n("cacheWrite"),
        reasoning_tokens: n("reasoning"),
    }
}

fn add(total: Option<TokenCounts>, more: TokenCounts) -> TokenCounts {
    let total = total.unwrap_or_default();
    TokenCounts {
        input_tokens: total.input_tokens + more.input_tokens,
        output_tokens: total.output_tokens + more.output_tokens,
        cache_read_tokens: total.cache_read_tokens + more.cache_read_tokens,
        cache_write_tokens: total.cache_write_tokens + more.cache_write_tokens,
        reasoning_tokens: total.reasoning_tokens + more.reasoning_tokens,
    }
}

fn dollars(amount: f64) -> Cost {
    Cost {
        amount,
        currency: "USD".into(),
    }
}

/// An error's HTTP status and the rest: `401: {...}` or `401 {...}`,
/// depending on the provider.
fn http_status(error: &str) -> Option<(&str, &str)> {
    let (status, rest) = error.split_at_checked(3)?;
    let rest = rest.strip_prefix([':', ' '])?;
    status
        .bytes()
        .all(|byte| byte.is_ascii_digit())
        .then_some((status, rest.trim_start()))
}

/// The message inside a provider's JSON error, with its status.
fn provider_error(error: &str) -> String {
    let message = http_status(error).and_then(|(status, body)| {
        let body: Value = serde_json::from_str(body).ok()?;
        let message = [&body["message"], &body["error"]["message"]]
            .into_iter()
            .find_map(Value::as_str)?;
        Some(format!("{status}: {message}"))
    });
    message.unwrap_or_else(|| error.to_owned())
}

fn failure(error: &str) -> FailureKind {
    let lower = error.to_ascii_lowercase();
    let status = http_status(error).map(|(status, _)| status);
    if status == Some("401")
        || lower.contains("no api key")
        || lower.contains("invalid api key")
        || lower.contains("/login")
    {
        FailureKind::Auth
    } else if status == Some("429") || lower.contains("usage limit") || lower.contains("quota") {
        FailureKind::UsageLimit
    } else {
        FailureKind::Other
    }
}

/// The spaces pi turns into plain ones in a path (`UNICODE_SPACES`).
fn is_unicode_space(c: char) -> bool {
    matches!(
        c,
        '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// What to say of a pi that is too old but whose version is not known.
fn outdated() -> String {
    let needed = super::catalog::agent("pi").and_then(|info| info.min_version);
    format!(
        "This version of pi is too old. Update it to {} or later.",
        needed.unwrap_or_default()
    )
}

/// `path` with `.` and `..` resolved and links followed, as far as it exists.
/// None when a link leads nowhere: a write would create its target.
fn real_path(path: &Path) -> Option<PathBuf> {
    let mut real = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                real.pop();
            }
            part => {
                real.push(part);
                match std::fs::canonicalize(&real) {
                    Ok(target) => {
                        real = match target.to_str().and_then(|t| t.strip_prefix(r"\\?\")) {
                            Some(plain) => PathBuf::from(plain),
                            None => target,
                        };
                    }
                    Err(_) if real.is_symlink() => return None,
                    Err(_) => {}
                }
            }
        }
    }
    Some(real)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "pi/tests.rs"]
mod tests;
