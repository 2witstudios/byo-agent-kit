//! Codex over `codex app-server`: JSON-RPC as newline-delimited JSON.
//!
//! The app-server is the interface OpenAI's own clients use, and it runs on
//! the login `codex` already has (ChatGPT plan or API key). Message shapes
//! follow the schema `codex app-server generate-json-schema` prints for
//! codex-cli 0.172, and the live captures in
//! `tests/fixtures/conversation/live/codex-*.ndjson` (codex-cli 0.171).
//!
//! Once the thread is open the driver reads what Codex knows about the
//! session and keeps it current from Codex's own
//! notifications. Those reads carry string IDs (`session-N`) so they never
//! share an ID with a turn, whose calls are numbered.
//!
//! Controls:
//! - model and mode are held and sent on the next `turn/start` (`model` +
//!   `effort`, `approvalPolicy` + `sandboxPolicy`); the snapshot shows them
//!   as current once Codex has started a turn with them (REQ-CONV-025).
//! - permission modes map to the same approval policies on each turn as at
//!   `thread/start`: `ask` →
//!   `untrusted`, `accept_edits` → `on-request`, `auto` → `never`. A configured
//!   sandbox is independent of approval policy. Plan mode restricts it to read-only.
//! - send now is `turn/steer {expectedTurnId}`: the message joins the
//!   running turn and is shown there.
//! - compact is `thread/compact/start`; Codex runs it as a turn of its own,
//!   and nothing else is sent until it ends.
//! - `/review [instructions]` is `review/start`, `/compact` is a compaction,
//!   and `/name` or `$name` for a listed skill sends a `skill` input item.
//! - images are `localImage {path}` items, when the current model takes
//!   images (`model/list` `inputModalities`); mentions are `mention {name,
//!   path}` items.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};

use super::PreparedAttachment;
use super::acp_form::Form;
use super::driver::{
    ClientInfo, GoalCommand, NativeSession, Turns, content_text, native_goal, pretty, scoped,
    slash_command, str_at,
};
use super::input::SENDER_CONTEXT_PREFIX;
use super::mcp_servers;
use super::{
    Account, Capabilities, CodexSandbox, CommandKind, Decision, Driver, DriverError, DriverKind,
    Effect, EffortOption, Event, FailureKind, FileChange, FileChangeKind, GoalState, HookOutcome,
    Hunk, Item, ItemBody, ItemStatus, McpServer, McpServerStatus, ModeOption, ModelOption,
    NoticeLevel, OpenOptions, OptionKind, PermissionMode, PlanEntry, PlanStatus, Question,
    QuestionOption, RateLimit, RateLimitStatus, RequestKind, RequestOption, RequestStatus,
    RuntimeRequest, SendIds, Sender, SessionCommand, SessionInfoUpdate, Thread, TokenCounts,
    ToolCategory, TurnStatus, Usage, UserMessage, WebResult,
};
use super::{
    ActionReply, ActionResult, ActionToken, Activity, ActivityKind, ConversationAction,
    RateLimitWindow, ReviewTarget, RewindOption, SessionOrigin, SessionSetting, SettingApplies,
    SettingChoice, SettingKind,
};

/// What the driver asks Codex about the session once its thread is open,
/// in the order it asks.
const SESSION_READS: [&str; 6] = [
    "model/list",
    "skills/list",
    "account/read",
    "account/rateLimits/read",
    "mcpServerStatus/list",
    "config/read",
];

const MAX_NATIVE_HISTORY_TURNS: usize = 1000;
// Leave one transcript slot for the notice when older history is omitted.
const MAX_NATIVE_HISTORY_ITEMS: usize = super::MAX_TRANSCRIPT_ITEMS - 1;

enum Call {
    Initialize,
    ProbeSandbox {
        open_thread: bool,
    },
    /// The person's own MCP servers, before the host's are added.
    McpNames,
    OpenThread,
    VerifyResumeScope,
    PersistFresh,
    ListSessions(String),
    History,
    Goal {
        message_id: Option<String>,
        clear: bool,
    },
    /// A turn (`turn/start` or `review/start`), with the held settings it
    /// carries.
    StartTurn(Settings),
    /// A held message given to the running turn; put back if Codex refuses.
    Steer {
        waiting: Box<Waiting>,
        turn_id: String,
        expected_native: String,
        host_fallback: bool,
    },
    Compact,
    Read(Read),
    /// `thread/name/set` for a rename action, or for `/rename` (answered
    /// on the message that asked).
    Rename {
        token: Option<ActionToken>,
        message_id: Option<String>,
        name: String,
    },
    /// `thread/revert` for a rewind: the items it removes once Codex agrees.
    Revert {
        token: ActionToken,
        from: usize,
    },
    Other,
}

#[derive(Clone, Copy)]
enum Read {
    Models,
    Skills,
    Account,
    RateLimits,
    Mcp,
    /// The effective config, for Plan's effort (`plan_mode_reasoning_effort`).
    Config,
}

/// Model and mode changes waiting for the next turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Settings {
    model: Option<String>,
    mode: Option<Mode>,
    effort: Option<String>,
    sandbox: Option<CodexSandbox>,
    service_tier: Option<String>,
    summary: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ask,
    AcceptEdits,
    Auto,
    Plan,
}

impl Mode {
    const ALL: [Mode; 3] = [Mode::Ask, Mode::AcceptEdits, Mode::Auto];

    fn id(self) -> &'static str {
        match self {
            Mode::Ask => "ask",
            Mode::AcceptEdits => "accept_edits",
            Mode::Auto => "auto",
            Mode::Plan => "plan",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Mode::Ask => "Ask",
            Mode::AcceptEdits => "Accept edits",
            Mode::Auto => "Auto",
            Mode::Plan => "Plan",
        }
    }

    fn approval_policy(self) -> &'static str {
        match self {
            Mode::Ask => "untrusted",
            Mode::AcceptEdits => "on-request",
            Mode::Auto | Mode::Plan => "never",
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .chain([Self::Plan])
            .find(|m| m.id() == id)
    }

    fn from_permission(permission: PermissionMode) -> Option<Self> {
        match permission {
            PermissionMode::AgentDefault => None,
            PermissionMode::Ask => Some(Mode::Ask),
            PermissionMode::AcceptEdits => Some(Mode::AcceptEdits),
            PermissionMode::Auto => Some(Mode::Auto),
            PermissionMode::Plan => Some(Mode::Plan),
        }
    }

    /// The mode a thread's own policy amounts to, if it is one of ours.
    fn from_policy(approval: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|m| m.approval_policy() == approval)
    }
}

fn reported_sandbox(result: &Value) -> Option<Value> {
    result
        .get("sandbox")
        .filter(|policy| policy.is_object())
        .cloned()
}

struct ModelInfo {
    id: String,
    images: bool,
    selectable: bool,
    efforts: Vec<String>,
    default_effort: Option<String>,
    /// The model's service tiers (`serviceTiers`), such as `priority` "Fast".
    tiers: Vec<SettingChoice>,
}

enum Work {
    Message {
        message: UserMessage,
        paths: Vec<String>,
        /// The mode the message was accepted in, when it names one: an
        /// accepted `/plan <text>` stays a Plan turn whatever is picked
        /// before it is sent.
        mode: Option<Mode>,
    },
    Review {
        /// The `review/start` target.
        target: Value,
        message: UserMessage,
    },
    Compact(UserMessage),
    Goal {
        command: GoalCommand,
        message: UserMessage,
    },
}

struct Waiting {
    ids: SendIds,
    work: Work,
    tracked: bool,
}

struct Pending {
    rpc_id: Value,
    method: String,
    params: Value,
    request: RuntimeRequest,
    /// An MCP server's own form, answered as typed content.
    form: Option<Form>,
}

/// Where a notification came from.
enum Origin {
    /// This conversation's own thread.
    Main,
    /// A sub-agent's thread, shown under its subagent item.
    Child(String),
    Foreign,
}

/// A state machine for a Codex App Server connection.
pub struct CodexDriver {
    options: OpenOptions,
    client_info: ClientInfo,
    turns: Turns,
    thread: Thread,
    thread_id: Option<String>,
    native_cwd: Option<String>,
    goal_supported: bool,
    history_turns: usize,
    history: VecDeque<Item>,
    /// Why the thread could not be opened; every message then fails with it.
    open_error: Option<String>,
    mcp_names_checked: bool,
    native_turn: Option<String>,
    /// Messages not yet sent, oldest first. Shown when they are sent.
    waiting: VecDeque<Waiting>,
    /// A queued message starting its own fallback turn, pending confirmation.
    starting_queued: Option<String>,
    /// The current turn's work, held until the thread is open.
    unsent: Option<Work>,
    interrupt_sent: bool,
    /// Why the turn that is ending failed, from Codex's own error kind.
    failure: Option<FailureKind>,
    limit_reset_at_ms: Option<i64>,
    /// The account's usage limit, merged from Codex's sparse updates.
    limits: Limits,
    limits_reported: bool,
    /// What a rewind can go back to and what it removes.
    ledger: Ledger,
    /// What Codex is doing besides its work (retrying, compacting), if shown.
    activity: Option<ActivityKind>,
    /// Between enteredReviewMode and exitedReviewMode.
    reviewing: bool,
    /// The Codex turn a retry belongs to; only its output clears it.
    retry_turn: Option<String>,
    /// When Codex sent the frame being handled (`emittedAtMs`).
    frame_at_ms: Option<i64>,
    /// The mode the chat works in outside Plan: where Plan returns to.
    work_mode: Option<Mode>,
    /// An effort chosen while in Plan. Plan keeps its own effort, as
    /// Codex's TUI does, so the chat's returns on leaving Plan.
    plan_effort: Option<String>,
    /// The user's `plan_mode_reasoning_effort`, as `config/read` reports it.
    configured_plan_effort: Option<String>,
    /// Plan proposals shown, which `implement_plan` can approve.
    proposals: HashSet<String>,
    /// The thread's service tier and reasoning summary, as Codex last said.
    service_tier: Option<String>,
    summary: Option<String>,
    next_id: u64,
    next_read: u64,
    calls: HashMap<String, Call>,
    pending: HashMap<String, Pending>,
    models: Vec<ModelInfo>,
    current_model: Option<String>,
    initialized: bool,
    models_read: bool,
    skills_read: bool,
    /// The thread's reasoning effort, kept across a model change.
    effort: Option<String>,
    current_mode: Option<Mode>,
    /// The full policy reported by Codex, including writable roots and network access.
    thread_sandbox: Option<Value>,
    held: Settings,
    /// Enabled skills by name, with the path a `skill` item names.
    skills: Vec<(String, String)>,
    skill_descriptions: HashMap<String, String>,
    mcp: Vec<McpServer>,
    /// Sub-agent thread ID to its subagent item.
    children: HashMap<String, Item>,
    /// A compaction asked for while Codex was busy.
    compact_held: bool,
    /// A compaction sent and not yet finished: nothing else is sent.
    compacting: bool,
    own_sends: u64,
    warnings: u64,
}

impl CodexDriver {
    /// Create a driver that identifies this package as the Codex client.
    pub fn new(options: OpenOptions) -> Self {
        Self::with_client(options, ClientInfo::default())
    }

    /// Create a driver that identifies the embedding host as the Codex client.
    pub fn with_client_info(options: OpenOptions, name: &str, title: &str, version: &str) -> Self {
        Self::with_client(options, ClientInfo::new(name, title, version))
    }

    fn with_client(options: OpenOptions, client_info: ClientInfo) -> Self {
        let thread = Thread {
            agent_version: options.agent_version.clone(),
            driver: DriverKind::Codex,
            native_session_id: options.resume.clone(),
            model: options.model.clone(),
        };
        Self {
            current_model: options.model.clone(),
            initialized: false,
            models_read: false,
            skills_read: false,
            current_mode: Mode::from_permission(options.permission),
            options,
            client_info,
            turns: Turns::default(),
            thread,
            thread_id: None,
            native_cwd: None,
            goal_supported: false,
            history_turns: 0,
            history: VecDeque::new(),
            open_error: None,
            mcp_names_checked: false,
            native_turn: None,
            waiting: VecDeque::new(),
            starting_queued: None,
            unsent: None,
            interrupt_sent: false,
            failure: None,
            limit_reset_at_ms: None,
            limits: Limits::default(),
            limits_reported: false,
            ledger: Ledger::default(),
            work_mode: None,
            plan_effort: None,
            configured_plan_effort: None,
            activity: None,
            retry_turn: None,
            reviewing: false,
            frame_at_ms: None,
            proposals: HashSet::new(),
            service_tier: None,
            summary: None,
            next_id: 0,
            next_read: 0,
            calls: HashMap::new(),
            pending: HashMap::new(),
            models: Vec::new(),
            effort: None,
            thread_sandbox: None,
            held: Settings::default(),
            skills: Vec::new(),
            skill_descriptions: HashMap::new(),
            mcp: Vec::new(),
            children: HashMap::new(),
            compact_held: false,
            compacting: false,
            own_sends: 0,
            warnings: 0,
        }
    }

    // ---- controls -------------------------------------------------------

    /// Hold a model for the next turn. Refused for a model Codex did not list.
    pub fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        if !self.models.iter().any(|m| m.id == model && m.selectable) {
            return Err(DriverError::InvalidDecision(format!(
                "Codex does not offer the model {model}"
            )));
        }
        Ok(self.select_model(model))
    }

    fn select_model(&mut self, model: &str) -> Vec<Effect> {
        let before = self.capabilities();
        let next_model = self
            .in_flight_settings()
            .and_then(|settings| settings.model.as_deref())
            .or(self.current_model.as_deref());
        self.held.model = (next_model != Some(model)).then(|| model.to_owned());
        // A staged effort the new model does not take is dropped (EFF-D):
        // the turn then carries what the thread and the new model agree on.
        if let (Some(effort), Some(info)) = (
            &self.held.effort,
            self.models.iter().find(|info| info.id == model),
        ) && !info.efforts.contains(effort)
        {
            self.held.effort = None;
        }
        // So is a staged tier the new model does not list.
        self.drop_unoffered_tier(model);
        let mut out = vec![self.session(SessionInfoUpdate {
            current_model: Some(model.to_owned()),
            // The effort list follows the selected model at once, and so
            // do Speed and its tier commands.
            efforts: Some(self.effort_options()),
            current_effort:
                self.shown_effort(self.next_effort(Some(model), self.held.effort.as_ref())),
            settings: Some(self.settings()),
            commands: Some(self.commands()),
            ..Default::default()
        })];
        self.capabilities_event(&before, &mut out);
        out
    }

    /// Hold a mode (`ask`, `accept_edits` or `auto`) for the next turn.
    pub fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        let mode = Mode::from_id(mode)
            .ok_or_else(|| DriverError::InvalidDecision(format!("no mode {mode}")))?;
        let next_mode = self
            .in_flight_settings()
            .and_then(|settings| settings.mode)
            .or(self.current_mode);
        // Codex's TUI switches to and from Plan only between turns.
        if (mode == Mode::Plan) != (self.selected_mode() == Some(Mode::Plan))
            && self.turns.current().is_some()
        {
            return Err(DriverError::InvalidDecision(
                "Wait for Codex to finish before switching Plan mode.".into(),
            ));
        }
        self.held.mode = (next_mode != Some(mode)).then_some(mode);
        if mode != Mode::Plan {
            self.work_mode = Some(mode);
        }
        // Plan shows its own effort; leaving it shows the chat's again.
        let chat = self.next_effort(self.next_model(), self.held.effort.as_ref());
        Ok(vec![self.session(SessionInfoUpdate {
            current_mode: Some(mode.id().to_owned()),
            mode_cycle: Some(self.mode_cycle()),
            current_effort: self.shown_effort(chat),
            ..Default::default()
        })])
    }

    /// Hold a reasoning effort for the next turn. Validated against the
    /// model that will run next; the staged selection shows at once
    /// (CONV-029) and the agent's own effort list follows that model.
    pub fn set_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        let model = self.next_model().map(str::to_owned);
        self.check_effort(model.as_deref(), effort)?;
        if self.selected_mode() == Some(Mode::Plan) {
            // Chosen in Plan, it is Plan's: the chat's effort waits for Plan to end.
            self.plan_effort = Some(effort.to_owned());
            return Ok(vec![self.session(SessionInfoUpdate {
                current_effort: Some(effort.to_owned()),
                ..Default::default()
            })]);
        }
        let next = self
            .in_flight_settings()
            .and_then(|settings| settings.effort.clone())
            .or_else(|| self.effort.clone());
        self.held.effort = (next.as_deref() != Some(effort)).then(|| effort.to_owned());
        Ok(vec![self.session(SessionInfoUpdate {
            current_effort: Some(effort.to_owned()),
            ..Default::default()
        })])
    }

    /// Whether `model` (when the catalog lists it) takes `effort`.
    fn check_effort(&self, model: Option<&str>, effort: &str) -> Result<(), DriverError> {
        let Some(info) = model.and_then(|model| self.models.iter().find(|info| info.id == model))
        else {
            return Ok(());
        };
        if info.efforts.is_empty() {
            return Err(DriverError::InvalidDecision(format!(
                "the model {model:?} takes no reasoning effort"
            )));
        }
        if !info.efforts.iter().any(|listed| listed == effort) {
            return Err(DriverError::InvalidDecision(format!(
                "Codex does not offer the effort {effort}"
            )));
        }
        Ok(())
    }

    /// The effort options for the model that runs next, as the canonical
    /// choice list; empty when that model takes no efforts.
    fn effort_options(&self) -> Vec<EffortOption> {
        // A held choice is newer than the one a starting turn carries.
        let model = self.next_model().map(str::to_owned);
        let info = model
            .as_deref()
            .and_then(|model| self.models.iter().find(|info| info.id == model));
        info.map(|info| {
            info.efforts
                .iter()
                .map(|id| EffortOption {
                    id: id.clone(),
                    label: effort_label(id),
                    description: None,
                })
                .collect()
        })
        .unwrap_or_default()
    }

    fn in_flight_settings(&self) -> Option<&Settings> {
        self.calls.values().find_map(|call| match call {
            Call::StartTurn(settings) => Some(settings),
            _ => None,
        })
    }

    fn steering(&self) -> bool {
        self.calls
            .values()
            .any(|call| matches!(call, Call::Steer { .. }))
    }

    fn steer_target(&self) -> Option<(String, String, String)> {
        if !self.turns.acknowledged()
            || self.turns.interrupting
            || self.compacting
            || self.steering()
        {
            return None;
        }
        Some((
            self.turn()?,
            self.thread_id.clone()?,
            self.native_turn.clone()?,
        ))
    }

    fn steer_rpc(
        &mut self,
        waiting: Waiting,
        (turn_id, thread_id, native): (String, String, String),
        host_fallback: bool,
    ) -> Effect {
        let Work::Message { message, paths, .. } = &waiting.work else {
            unreachable!("checked before steering");
        };
        let params = json!({
            "threadId": thread_id, "expectedTurnId": native, "input": self.input(message, paths)
        });
        self.call(
            Call::Steer {
                waiting: Box::new(waiting),
                turn_id,
                expected_native: native,
                host_fallback,
            },
            "turn/steer",
            params,
        )
    }

    /// Give a message this driver still holds to the running turn
    /// (`turn/steer`), or send it next when no turn is running. Refused
    /// while the running turn cannot take it yet; the message stays held.
    pub fn send_now(&mut self, queued_id: &str) -> Result<Vec<Effect>, DriverError> {
        let at = self
            .waiting
            .iter()
            .position(|w| w.ids.message_id == queued_id)
            .ok_or_else(|| DriverError::UnknownQueued(queued_id.to_owned()))?;
        self.waiting[at].tracked = true;
        let mut out = Vec::new();
        if self.turn().is_none() {
            let waiting = self.waiting.remove(at).expect("found above");
            self.waiting.push_front(waiting);
            self.pump(&mut out);
            return Ok(out);
        }
        let Some(target) = self
            .steer_target()
            .filter(|_| matches!(self.waiting[at].work, Work::Message { mode: None, .. }))
        else {
            return Err(DriverError::InvalidDecision(
                "the running turn cannot take a message now".into(),
            ));
        };
        let waiting = self.waiting.remove(at).expect("found above");
        out.push(self.steer_rpc(waiting, target, false));
        Ok(out)
    }

    /// Drop a message this driver still holds, so it is never sent.
    pub fn cancel_queued(&mut self, queued_id: &str) -> Result<Vec<Effect>, DriverError> {
        if let Some(at) = self
            .waiting
            .iter()
            .position(|w| w.ids.message_id == queued_id)
        {
            let waiting = self.waiting.remove(at).expect("found above");
            return Ok(waiting.unqueued().into_iter().collect());
        }
        if self.starting_queued.as_deref() == Some(queued_id)
            || self.calls.values().any(|call| {
                matches!(call, Call::Steer { waiting, .. } if waiting.ids.message_id == queued_id)
            })
        {
            return Err(DriverError::QueuedInFlight(queued_id.to_owned()));
        }
        Err(DriverError::UnknownQueued(queued_id.to_owned()))
    }

    /// Compact the conversation (`thread/compact/start`). Held while a turn
    /// runs or before the thread is open, and sent when Codex is free.
    pub fn compact(&mut self) -> Vec<Effect> {
        if self.open_error.is_some() {
            return Vec::new();
        }
        self.compact_held = true;
        let mut out = Vec::new();
        self.pump(&mut out);
        out
    }

    /// Run a skill Codex listed, with no further text.
    pub fn run_skill(&mut self, name: &str) -> Result<Vec<Effect>, DriverError> {
        if !self.skills.iter().any(|(n, _)| n == name) {
            return Err(DriverError::InvalidDecision(format!("no skill {name}")));
        }
        self.send_message(&UserMessage {
            text: format!("${name}"),
            ..Default::default()
        })
    }

    /// Submit a message, numbering it and its turn here.
    pub fn send_message(&mut self, msg: &UserMessage) -> Result<Vec<Effect>, DriverError> {
        self.own_sends += 1;
        let n = self.own_sends;
        let ids = SendIds {
            message_id: scoped(&self.options.id_scope, &format!("user-{n}")),
            turn_id: scoped(&self.options.id_scope, &format!("turn-{n}")),
        };
        self.send_with_ids(ids, msg)
    }

    /// Submit a message under IDs the host chose. It runs as the next turn;
    /// until then it is held here and shown only once sent.
    pub fn send_with_ids(
        &mut self,
        ids: SendIds,
        msg: &UserMessage,
    ) -> Result<Vec<Effect>, DriverError> {
        let paths = msg
            .attachments
            .iter()
            .map(|attachment| self.absolute(&attachment.path))
            .collect();
        self.send_with_paths(ids, msg, paths)
    }

    fn send_with_paths(
        &mut self,
        ids: SendIds,
        msg: &UserMessage,
        paths: Vec<String>,
    ) -> Result<Vec<Effect>, DriverError> {
        let mut out = self.send_untracked(ids, msg, paths)?;
        self.track(&mut out);
        Ok(out)
    }

    fn send_untracked(
        &mut self,
        ids: SendIds,
        msg: &UserMessage,
        paths: Vec<String>,
    ) -> Result<Vec<Effect>, DriverError> {
        if msg.text.trim().is_empty() && msg.attachments.is_empty() && msg.mentions.is_empty() {
            return Err(DriverError::EmptyMessage);
        }
        if !msg.attachments.is_empty() && self.models_read && !self.takes_images() {
            return Err(DriverError::InvalidDecision(format!(
                "{} does not take images",
                self.current_model.as_deref().unwrap_or("this model")
            )));
        }
        let (mut command, mut rest) = slash_command(&msg.text);
        // A Codex command wins over a skill of the same name; `$name` still
        // sends the skill.
        let skill = command.is_some_and(|name| {
            !self.is_codex_command(name) && self.skills.iter().any(|(skill, _)| skill == name)
        });
        let mut before = Vec::new();
        let mut pinned = None;
        let planned;
        let mut msg = msg;
        if let Some(name) = command.filter(|_| !skill) {
            if name == "plan" && !rest.is_empty() {
                // `/plan <text>`: Plan mode, then the text as a Plan turn.
                before = self.set_mode(Mode::Plan.id())?;
                pinned = Some(Mode::Plan);
                planned = UserMessage {
                    text: rest.to_owned(),
                    ..msg.clone()
                };
                msg = &planned;
                command = None;
                rest = "";
            } else if let Some(result) = self.local_command(&ids, name, rest, msg) {
                return result;
            }
        }
        let work = match command {
            Some("goal") => {
                if !msg.attachments.is_empty() || !msg.mentions.is_empty() {
                    return Err(DriverError::InvalidDecision("/goal takes text only".into()));
                }
                Work::Goal {
                    command: GoalCommand::parse(rest),
                    message: msg.clone(),
                }
            }
            Some("compact")
                if msg.attachments.is_empty() && msg.mentions.is_empty() && rest.is_empty() =>
            {
                Work::Compact(msg.clone())
            }
            Some("review") if msg.attachments.is_empty() && msg.mentions.is_empty() => {
                self.ledger.reviews.insert(ids.turn_id.clone());
                Work::Review {
                    target: review_target((!rest.is_empty()).then_some(rest)),
                    message: msg.clone(),
                }
            }
            Some("compact" | "review") => {
                return Err(DriverError::InvalidDecision(
                    "Use /compact or /review [instructions] without attachments or mentions."
                        .into(),
                ));
            }
            Some(name)
                if self.skills_read
                    && !name.contains('/')
                    && !self.skills.iter().any(|(skill, _)| skill == name) =>
            {
                return Err(DriverError::InvalidDecision(format!(
                    "/{name} is not available in Codex managed chat."
                )));
            }
            _ => Work::Message {
                message: msg.clone(),
                paths,
                mode: pinned,
            },
        };
        self.waiting.push_back(Waiting {
            ids,
            work,
            tracked: false,
        });
        let mut out = before;
        self.pump(&mut out);
        Ok(out)
    }

    // ---- plumbing -------------------------------------------------------

    fn call(&mut self, kind: Call, method: &str, params: Value) -> Effect {
        self.next_id += 1;
        self.calls.insert(self.next_id.to_string(), kind);
        Effect::Write(json!({"id": self.next_id, "method": method, "params": params}))
    }

    fn read(&mut self, kind: Read, method: &str, params: Value) -> Effect {
        self.next_read += 1;
        let id = format!("session-{}", self.next_read);
        self.calls.insert(id.clone(), Call::Read(kind));
        Effect::Write(json!({"id": id, "method": method, "params": params}))
    }

    fn turn(&self) -> Option<String> {
        self.turns.current().map(str::to_owned)
    }

    /// The sandbox, service tier and reasoning summary, each showing the
    /// value the next turn runs with (a staged choice, else Codex's own).
    fn settings(&self) -> Vec<SessionSetting> {
        let choice = |id: &str, label: &str, description: &str| SettingChoice {
            id: id.to_owned(),
            label: label.to_owned(),
            description: Some(description.to_owned()),
        };
        let staged = self.in_flight_settings().cloned().unwrap_or_default();
        let sandbox = self
            .held
            .sandbox
            .or(staged.sandbox)
            .or(self.options.codex_sandbox)
            .map(CodexSandbox::thread_value)
            .or_else(|| {
                let kind = self.thread_sandbox.as_ref().map(|p| str_at(p, "type"))?;
                SANDBOXES
                    .into_iter()
                    .find(|sandbox| sandbox.policy_type() == kind)
                    .map(CodexSandbox::thread_value)
            });
        let mut settings = vec![SessionSetting {
            id: "sandbox".into(),
            label: "Sandbox".into(),
            description: Some("What commands Codex runs may touch.".into()),
            kind: SettingKind::Choice,
            choices: vec![
                choice("read-only", "Read only", "Read files; change nothing."),
                choice(
                    "workspace-write",
                    "Workspace write",
                    "Change files in the workspace; no network.",
                ),
                choice(
                    "danger-full-access",
                    "Full access",
                    "No sandbox: any file and the network.",
                ),
            ],
            current: sandbox.map(str::to_owned),
            applies: SettingApplies::NextTurn,
        }];
        let tiers = self
            .next_model()
            .and_then(|model| self.models.iter().find(|info| info.id == model))
            .map(|info| info.tiers.clone())
            .unwrap_or_default();
        if !tiers.is_empty() {
            // Only the catalog's tiers (round-2 decision 1): Codex would take
            // `flex` for any model, but Speed offers what the model lists.
            let current = self
                .held
                .service_tier
                .clone()
                .or(staged.service_tier)
                .or_else(|| self.service_tier.clone())
                .map(|tier| {
                    if tier == "fast" {
                        "priority".to_owned()
                    } else {
                        tier
                    }
                })
                .filter(|tier| tiers.iter().any(|t| t.id == *tier))
                .unwrap_or_else(|| SERVICE_TIER_DEFAULT.to_owned());
            settings.push(SessionSetting {
                id: "service_tier".into(),
                label: "Speed".into(),
                description: Some("The service tier model requests use.".into()),
                kind: SettingKind::Choice,
                choices: std::iter::once(choice(
                    SERVICE_TIER_DEFAULT,
                    "Standard",
                    "The standard tier.",
                ))
                .chain(tiers)
                .collect(),
                current: Some(current),
                applies: SettingApplies::NextTurn,
            });
        }
        settings.push(SessionSetting {
            id: "reasoning_summary".into(),
            label: "Reasoning summary".into(),
            description: Some("How much of its reasoning the model summarizes.".into()),
            kind: SettingKind::Choice,
            choices: vec![
                choice("auto", "Auto", "The model's own default."),
                choice("concise", "Concise", "A short summary."),
                choice("detailed", "Detailed", "A fuller summary."),
                choice("none", "None", "No reasoning summary."),
            ],
            current: self
                .held
                .summary
                .clone()
                .or(staged.summary)
                .or_else(|| self.summary.clone()),
            applies: SettingApplies::NextTurn,
        });
        settings
    }

    /// The model the next turn runs with.
    fn next_model(&self) -> Option<&str> {
        self.held
            .model
            .as_deref()
            .or_else(|| self.in_flight_settings()?.model.as_deref())
            .or(self.current_model.as_deref())
    }

    /// The mode the chat works in outside Plan: the one chosen last, else
    /// Codex's own default approval (`on-request`).
    fn work_mode(&self) -> Mode {
        match self.selected_mode() {
            Some(mode) if mode != Mode::Plan => mode,
            _ => self
                .work_mode
                .or(self.current_mode.filter(|mode| *mode != Mode::Plan))
                .unwrap_or(Mode::AcceptEdits),
        }
    }

    /// Shift+Tab in Codex toggles Default and Plan.
    fn mode_cycle(&self) -> Vec<String> {
        vec![self.work_mode().id().to_owned(), Mode::Plan.id().to_owned()]
    }

    /// Start a review of `target` (`review/start`), shown as the person's
    /// request. Answered once it is queued; the review is the next turn.
    fn review(
        &mut self,
        token: ActionToken,
        target: &ReviewTarget,
    ) -> Result<Vec<Effect>, DriverError> {
        let (native, text) = match target {
            ReviewTarget::Uncommitted => (
                json!({"type": "uncommittedChanges"}),
                "Review the uncommitted changes".to_owned(),
            ),
            ReviewTarget::BaseBranch { branch } => (
                json!({"type": "baseBranch", "branch": branch}),
                format!("Review the changes against {branch}"),
            ),
            ReviewTarget::Commit { sha, title } => {
                let mut native = json!({"type": "commit", "sha": sha});
                if let Some(title) = title {
                    native["title"] = title.clone().into();
                }
                (native, format!("Review commit {sha}"))
            }
            ReviewTarget::Custom { instructions } => (
                json!({"type": "custom", "instructions": instructions}),
                format!("Review: {instructions}"),
            ),
        };
        self.own_sends += 1;
        let n = self.own_sends;
        let ids = SendIds {
            message_id: scoped(&self.options.id_scope, &format!("user-{n}")),
            turn_id: scoped(&self.options.id_scope, &format!("turn-{n}")),
        };
        self.ledger.reviews.insert(ids.turn_id.clone());
        self.waiting.push_back(Waiting {
            ids,
            work: Work::Review {
                target: native,
                message: UserMessage {
                    text,
                    ..Default::default()
                },
            },
            tracked: false,
        });
        let mut out = Vec::new();
        self.pump(&mut out);
        self.track(&mut out);
        out.push(Effect::ActionResult {
            token,
            result: Ok(ActionReply::Result(ActionResult::Ok)),
        });
        Ok(out)
    }

    /// Name the thread (`thread/name/set`); Codex's `thread/name/updated`
    /// then shows it as the title.
    fn rename(
        &mut self,
        token: Option<ActionToken>,
        message_id: Option<String>,
        title: &str,
    ) -> Result<Vec<Effect>, DriverError> {
        let title = title.trim();
        if title.is_empty() {
            return Err(DriverError::InvalidDecision(
                "A session needs a name.".into(),
            ));
        }
        let thread_id = self
            .thread_id
            .clone()
            .ok_or_else(|| DriverError::InvalidDecision("Codex has no thread yet.".into()))?;
        Ok(vec![self.call(
            Call::Rename {
                token,
                message_id,
                name: title.to_owned(),
            },
            "thread/name/set",
            json!({"threadId": thread_id, "name": title}),
        )])
    }

    /// Copy this thread into a new chat: whole, or cut at `at_item_id`
    /// (`thread/fork` `lastTurnId`, opened by the new chat). From a
    /// person's message the copy holds only what came before it, ending at
    /// the turn before, and the host puts the message in the new chat's
    /// composer; before the first message there is nothing to fork. From
    /// any other item, the copy keeps that item's turn.
    fn fork(
        &mut self,
        token: ActionToken,
        at_item_id: Option<&str>,
    ) -> Result<Vec<Effect>, DriverError> {
        let session_id = self
            .thread_id
            .clone()
            .ok_or_else(|| DriverError::InvalidDecision("Codex has no thread yet.".into()))?;
        let native_at = match at_item_id {
            None => None,
            Some(item_id) => Some(self.ledger.fork_point(item_id)?),
        };
        Ok(vec![Effect::ActionResult {
            token,
            result: Ok(ActionReply::Spawn(SessionOrigin::Fork {
                session_id,
                native_at,
            })),
        }])
    }

    /// Approve a plan proposal: back to the working mode, and the message
    /// Codex's TUI sends for "Yes, implement this plan".
    fn implement_plan(
        &mut self,
        token: ActionToken,
        item_id: &str,
    ) -> Result<Vec<Effect>, DriverError> {
        if !self.proposals.contains(item_id) {
            return Err(DriverError::InvalidDecision(
                "There is no such plan to implement.".into(),
            ));
        }
        if self.busy() {
            return Err(DriverError::InvalidDecision(
                "Wait for Codex to finish before implementing the plan.".into(),
            ));
        }
        let mut out = self.set_mode(self.work_mode().id())?;
        out.extend(self.send_message(&UserMessage {
            text: IMPLEMENT_PLAN.into(),
            ..Default::default()
        })?);
        out.push(Effect::ActionResult {
            token,
            result: Ok(ActionReply::Result(ActionResult::Ok)),
        });
        Ok(out)
    }

    /// Stage a sandbox, service tier or reasoning summary for the next turn.
    fn change_setting(&mut self, id: &str, value: &str) -> Result<Vec<Effect>, DriverError> {
        let offered = self
            .settings()
            .into_iter()
            .find(|setting| setting.id == id)
            .ok_or_else(|| DriverError::InvalidDecision(format!("Codex has no setting {id}")))?;
        if !offered.accepts(value) {
            return Err(DriverError::InvalidDecision(format!(
                "{} cannot be {value:?}",
                offered.label
            )));
        }
        match id {
            "sandbox" => self.held.sandbox = CodexSandbox::from_flag(value),
            "service_tier" => self.held.service_tier = Some(value.to_owned()),
            _ => self.held.summary = Some(value.to_owned()),
        }
        Ok(vec![self.session(SessionInfoUpdate {
            settings: Some(self.settings()),
            ..Default::default()
        })])
    }

    /// Codex's own account of what the thread runs with
    /// (`thread/settings/updated`).
    fn thread_settings(&mut self, settings: &Value, out: &mut Vec<Effect>) {
        let before = self.settings();
        // A Plan turn runs read-only by our override; Codex echoing it is not
        // the working policy, which leaving Plan restores. Codex echoes it
        // before it answers turn/start, while Plan is still in flight.
        let running = self
            .in_flight_settings()
            .and_then(|settings| settings.mode)
            .or(self.current_mode);
        let plan_echo = running == Some(Mode::Plan)
            && str_at(&settings["sandboxPolicy"], "type") == CodexSandbox::ReadOnly.policy_type();
        if settings["sandboxPolicy"].is_object() && !plan_echo {
            self.thread_sandbox = Some(settings["sandboxPolicy"].clone());
            // What Codex runs with now is the configured sandbox.
            let kind = str_at(&settings["sandboxPolicy"], "type");
            if let Some(sandbox) = SANDBOXES.into_iter().find(|s| s.policy_type() == kind)
                && self.options.codex_sandbox.is_some()
            {
                self.options.codex_sandbox = Some(sandbox);
            }
        }
        if let Some(tier) = settings.get("serviceTier") {
            self.service_tier = Some(tier.as_str().unwrap_or(SERVICE_TIER_DEFAULT).to_owned());
        }
        if let Some(summary) = settings["summary"].as_str() {
            self.summary = Some(summary.to_owned());
        }
        let now = self.settings();
        if now != before {
            out.push(self.session(SessionInfoUpdate {
                settings: Some(now),
                ..Default::default()
            }));
        }
    }

    /// Note the items these effects show, and offer a rewind on each turn's
    /// opening message once Codex has named that turn.
    fn track(&mut self, out: &mut Vec<Effect>) {
        if let (Some(turn), Some(native)) = (self.turn(), self.native_turn.clone()) {
            self.ledger.name_turn(&turn, &native);
        }
        for effect in out.iter() {
            if let Effect::Event(event) = effect
                && let Event::Item { item } = event.as_ref()
            {
                self.ledger.note(item);
                if matches!(item.body, ItemBody::PlanProposal { .. }) {
                    self.proposals.insert(item.id.clone());
                }
            }
        }
        for item in self.ledger.offerable() {
            out.push(Effect::event(Event::Item { item }));
        }
    }

    /// Rewind Codex's thread to before the turn `item_id` opened
    /// (`thread/revert`). Codex keeps the files as they are.
    fn rewind(
        &mut self,
        token: ActionToken,
        item_id: &str,
        option_id: &str,
    ) -> Result<Vec<Effect>, DriverError> {
        if option_id != REWIND_CONVERSATION {
            return Err(DriverError::InvalidDecision(format!(
                "Codex has no rewind option {option_id:?}"
            )));
        }
        let (from, native) = self.ledger.rewind_point(item_id).ok_or_else(|| {
            DriverError::InvalidDecision("Codex cannot rewind to this message.".into())
        })?;
        // While history is still loading, its older items have yet to go
        // in before this one, which would shift the cut.
        if self.busy()
            || self
                .calls
                .values()
                .any(|c| matches!(c, Call::Revert { .. } | Call::History))
        {
            return Err(DriverError::InvalidDecision(
                "Wait for Codex to finish before rewinding.".into(),
            ));
        }
        let thread_id = self
            .thread_id
            .clone()
            .ok_or_else(|| DriverError::InvalidDecision("Codex has no thread yet.".into()))?;
        Ok(vec![self.call(
            Call::Revert { token, from },
            "thread/revert",
            json!({"threadId": thread_id, "beforeTurnId": native}),
        )])
    }

    fn takes_images(&self) -> bool {
        self.selected_model()
            .and_then(|id| self.models.iter().find(|m| m.id == id))
            .is_some_and(|m| m.images)
    }

    fn selected_model(&self) -> Option<&str> {
        self.held
            .model
            .as_deref()
            .or_else(|| {
                self.in_flight_settings()
                    .and_then(|settings| settings.model.as_deref())
            })
            .or(self.current_model.as_deref())
    }

    fn selected_mode(&self) -> Option<Mode> {
        self.held
            .mode
            .or_else(|| self.in_flight_settings().and_then(|settings| settings.mode))
            .or(self.current_mode)
    }

    fn session(&self, update: SessionInfoUpdate) -> Effect {
        Effect::event(Event::SessionInfo {
            session: Box::new(update),
        })
    }

    /// A capabilities event when anything the client sees has changed. The
    /// images flag alone decided this before; the effort capability follows
    /// the selected model too, so the whole set is compared.
    fn capabilities_event(&self, before: &Capabilities, out: &mut Vec<Effect>) {
        let now = self.capabilities();
        if now != *before {
            out.push(Effect::event(Event::Capabilities { capabilities: now }));
        }
    }

    /// The current model, after a change; tells clients and the thread.
    fn model_changed(&mut self, model: String, out: &mut Vec<Effect>) {
        if self.current_model.as_deref() == Some(model.as_str()) {
            return;
        }
        let before = self.capabilities();
        self.current_model = Some(model.clone());
        // A staged tier the model that runs next does not list is dropped,
        // as choosing that model would.
        if let Some(next) = self.selected_model().map(str::to_owned) {
            self.drop_unoffered_tier(&next);
        }
        // The new model's effort list replaces the old one; the current
        // effort is what the thread and the new model agree on.
        let efforts = self.effort_options();
        out.push(self.session(SessionInfoUpdate {
            current_model: self.selected_model().map(str::to_owned),
            settings: Some(self.settings()),
            commands: Some(self.commands()),
            efforts: Some(efforts),
            current_effort:
                self.shown_effort(self.effort_for(&model).or_else(|| self.effort.clone())),
            ..Default::default()
        }));
        if self.thread.model.as_deref() != Some(model.as_str()) {
            self.thread.model = Some(model);
            out.push(Effect::event(Event::Thread {
                thread: self.thread.clone(),
            }));
        }
        self.capabilities_event(&before, out);
    }

    /// Drop a staged service tier `model` does not list.
    fn drop_unoffered_tier(&mut self, model: &str) {
        if let (Some(tier), Some(info)) = (
            &self.held.service_tier,
            self.models.iter().find(|info| info.id == model),
        ) && tier != SERVICE_TIER_DEFAULT
            && !info.tiers.iter().any(|offered| offered.id == *tier)
        {
            self.held.service_tier = None;
        }
    }

    /// Codex's input items for a message: the text, each image as a
    /// `localImage`, each mention as a `mention`, a listed skill as `skill`.
    fn input(&self, msg: &UserMessage, paths: &[String]) -> Vec<Value> {
        let mut input = Vec::new();
        let (command, rest) = slash_command(&msg.text);
        let slash_skill = command.filter(|name| self.skills.iter().any(|(skill, _)| skill == name));
        let text = match slash_skill {
            Some(name) if rest.is_empty() => format!("${name}"),
            Some(name) => format!("${name} {rest}"),
            None => msg.text.clone(),
        };
        if !text.is_empty() {
            input.push(json!({"type": "text", "text": text, "text_elements": []}));
        }
        for path in paths {
            input.push(json!({"type": "localImage", "path": path}));
        }
        for mention in &msg.mentions {
            let path = self.absolute(&mention.path);
            let name = mention
                .path
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or(&mention.path);
            input.push(json!({"type": "mention", "name": name, "path": path}));
        }
        if let Some(name) = text
            .strip_prefix('$')
            .map(|s| s.split(char::is_whitespace).next().unwrap_or(""))
            && let Some((name, path)) = self.skills.iter().find(|(n, _)| n == name)
        {
            input.push(json!({"type": "skill", "name": name, "path": path}));
        }
        if (command.is_none() || slash_skill.is_some())
            && let Some(context) = msg.sender_context()
        {
            input.push(json!({"type": "text", "text": context, "text_elements": []}));
        }
        input
    }

    fn absolute(&self, path: &str) -> String {
        if path.starts_with('/') || self.options.cwd.is_empty() {
            path.to_owned()
        } else {
            format!("{}/{}", self.options.cwd.trim_end_matches('/'), path)
        }
    }

    fn pump(&mut self, out: &mut Vec<Effect>) {
        if let Some(error) = self.open_error.clone() {
            self.unsent = None;
            self.compact_held = false;
            self.compacting = false;
            if let Some(turn_id) = self.turns.finish() {
                out.push(failed(turn_id, &error));
            }
            while let Some(waiting) = self.waiting.pop_front() {
                out.extend(waiting.unqueued());
                let turn_id = waiting.ids.turn_id.clone();
                out.push(Effect::event(Event::Item {
                    item: waiting.item(),
                }));
                out.push(Effect::event(Event::TurnStarted {
                    started_at_ms: None,
                    turn_id: turn_id.clone(),
                }));
                out.push(failed(turn_id, &error));
            }
            return;
        }
        let Some(thread_id) = self.thread_id.clone() else {
            // Nothing can be sent yet; a message waits as the turn to come.
            self.begin_next(out);
            return;
        };
        // Nothing starts on a thread Codex is reverting: the cut would take
        // the new prompt with it. Waiting work goes once the revert answers.
        // A Plan turn waits for Codex's config, which holds Plan's effort,
        // and for the model list that effort is checked against. A failed
        // read ends the wait; the effort then falls back.
        let next_pinned = self
            .unsent
            .as_ref()
            .or_else(|| self.waiting.front().map(|waiting| &waiting.work))
            .and_then(|work| match work {
                Work::Message { mode, .. } => *mode,
                _ => None,
            });
        let reading_config = (self.selected_mode() == Some(Mode::Plan)
            || next_pinned == Some(Mode::Plan))
            && self
                .calls
                .values()
                .any(|call| matches!(call, Call::Read(Read::Config | Read::Models)));
        if self.steering()
            || self.in_flight_settings().is_some()
            || reading_config
            || self
                .calls
                .values()
                .any(|call| matches!(call, Call::ProbeSandbox { .. } | Call::Revert { .. }))
        {
            return;
        }
        if self.turns.current().is_none() && !self.compacting && self.compact_held {
            self.compact_held = false;
            self.compacting = true;
            out.push(self.call(
                Call::Compact,
                "thread/compact/start",
                json!({"threadId": thread_id}),
            ));
            return;
        }
        if self.compacting {
            return;
        }
        if self.calls.values().any(|call| {
            matches!(
                call,
                Call::Goal {
                    message_id: Some(_),
                    ..
                }
            )
        }) {
            return;
        }
        if self.turn().is_none()
            && let Some(Waiting {
                work: Work::Goal { .. },
                ..
            }) = self.waiting.front()
            && let Some(waiting) = self.waiting.pop_front()
            && let Work::Goal { command, .. } = waiting.work
        {
            out.extend(waiting.tracked.then(|| {
                Effect::event(Event::Unqueued {
                    id: waiting.ids.message_id.clone(),
                })
            }));
            out.push(self.goal_request(&thread_id, command, Some(waiting.ids.message_id)));
            return;
        }
        self.begin_next(out);
        // Stopped before it was ever sent: end it here.
        if self.unsent.is_some() && self.turns.interrupting {
            self.unsent = None;
            self.end_turn(TurnStatus::Interrupted, None, out);
            return;
        }
        match self.unsent.take() {
            Some(Work::Message {
                message: msg,
                paths,
                mode: pinned,
            }) => {
                let slash = slash_command(&msg.text)
                    .0
                    .filter(|name| !name.contains('/'));
                if (!msg.attachments.is_empty() && !self.models_read)
                    || (slash.is_some() && !self.skills_read)
                {
                    self.unsent = Some(Work::Message {
                        message: msg,
                        paths,
                        mode: pinned,
                    });
                    return;
                }
                if let Some(name) = slash
                    && !self.skills.iter().any(|(skill, _)| skill == name)
                {
                    self.end_turn(
                        TurnStatus::Failed,
                        Some(format!("/{name} is not available in Codex managed chat.")),
                        out,
                    );
                    return;
                }
                if !msg.attachments.is_empty() && !self.takes_images() {
                    self.end_turn(
                        TurnStatus::Failed,
                        Some("The model for this turn does not take images.".into()),
                        out,
                    );
                    return;
                }
                let mut params = json!({"threadId": thread_id, "input": self.input(&msg, &paths)});
                let mut settings = std::mem::take(&mut self.held);
                if let Some(pinned) = pinned {
                    // The mode picked since stays held for the work after.
                    let picked = settings.mode.or(self.current_mode);
                    self.held.mode = picked.filter(|picked| *picked != pinned);
                    settings.mode = (self.current_mode != Some(pinned)).then_some(pinned);
                }
                if let Some(model) = &settings.model {
                    params["model"] = model.clone().into();
                }
                let mode = settings.mode.or(self.current_mode);
                let next_model = settings.model.as_deref().or(self.current_model.as_deref());
                // The effort rides the turn that takes it: a staged effort,
                // or what the staged model pairs with. Plan runs at Plan's
                // effort, and the turn leaving Plan brings the chat's back.
                let effort = if mode == Some(Mode::Plan) {
                    self.plan_effort_for(next_model)
                } else if self.current_mode == Some(Mode::Plan) {
                    self.next_effort(next_model, settings.effort.as_ref())
                } else {
                    self.next_effort(settings.model.as_deref(), settings.effort.as_ref())
                };
                if let Some(effort) = &effort {
                    params["effort"] = effort.clone().into();
                }
                if let Some(tier) = &settings.service_tier {
                    params["serviceTier"] = tier.clone().into();
                }
                if let Some(summary) = &settings.summary {
                    params["summary"] = summary.clone().into();
                }
                if let Some(sandbox) = settings.sandbox {
                    // The chosen sandbox is the configured one from now on.
                    self.options.codex_sandbox = Some(sandbox);
                }
                let approval_mode = if self.options.codex_sandbox.is_some() {
                    mode
                } else {
                    settings.mode
                };
                if let Some(mode) = approval_mode {
                    params["approvalPolicy"] = mode.approval_policy().into();
                }
                if let Some(policy) = self.turn_sandbox(mode) {
                    params["sandboxPolicy"] = policy;
                }
                if (mode == Some(Mode::Plan) || self.current_mode == Some(Mode::Plan))
                    && let Some(model) = settings.model.as_ref().or(self.current_model.as_ref())
                {
                    let collaboration = if mode == Some(Mode::Plan) {
                        "plan"
                    } else {
                        "default"
                    };
                    params["collaborationMode"] = json!({
                        "mode": collaboration,
                        "settings": {
                            "model": model,
                            "reasoning_effort": effort,
                        },
                    });
                }
                out.push(self.call(Call::StartTurn(settings), "turn/start", params));
            }
            Some(Work::Review { target, .. }) => {
                let params = json!({"threadId": thread_id, "target": target, "delivery": "inline"});
                out.push(self.call(Call::StartTurn(Settings::default()), "review/start", params));
            }
            Some(Work::Compact(_)) => {
                self.compacting = true;
                out.push(self.call(
                    Call::Compact,
                    "thread/compact/start",
                    json!({"threadId": thread_id}),
                ));
            }
            Some(Work::Goal { .. }) => unreachable!("goals are handled before opening a turn"),
            None => {}
        }
    }

    /// Open the next waiting message's turn, if Codex is free.
    fn begin_next(&mut self, out: &mut Vec<Effect>) {
        if self.unsent.is_some() || self.turns.current().is_some() || self.compacting {
            return;
        }
        if matches!(
            self.waiting.front().map(|waiting| &waiting.work),
            Some(Work::Goal { .. })
        ) {
            return;
        }
        let Some(waiting) = self.waiting.pop_front() else {
            return;
        };
        let item = waiting.item();
        self.turns
            .submit_message(waiting.ids.clone(), waiting.message())
            .expect("validated when submitted");
        if waiting.tracked {
            self.starting_queued = Some(waiting.ids.message_id.clone());
        }
        let (turn_id, _) = self.turns.next().expect("just submitted");
        out.push(Effect::event(Event::Item { item }));
        out.push(Effect::event(Event::TurnStarted {
            turn_id,
            started_at_ms: None,
        }));
        self.unsent = Some(waiting.work);
    }

    /// The effort to send with a new model: the thread's own when the model
    /// takes it, else the model's default.
    fn effort_for(&self, model: &str) -> Option<String> {
        let info = self.models.iter().find(|m| m.id == model);
        match (&self.effort, info) {
            (Some(effort), Some(info)) if info.efforts.contains(effort) => Some(effort.clone()),
            (Some(effort), None) => Some(effort.clone()),
            (_, Some(info)) => info.default_effort.clone(),
            (None, None) => None,
        }
    }

    /// The effort to send with the next turn: the staged selection when one
    /// exists, else what the model and thread agree on.
    fn next_effort(&self, model: Option<&str>, staged: Option<&String>) -> Option<String> {
        staged
            .cloned()
            .or_else(|| model.and_then(|model| self.effort_for(model)))
    }

    /// The effort a Plan turn runs at: one chosen in Plan, else the user's
    /// `plan_mode_reasoning_effort` from `config/read`, else Codex's Plan
    /// preset, medium (the TUI prints "Model changed to … medium for Plan
    /// mode"), or the model's default when the model does not take medium.
    fn plan_effort_for(&self, model: Option<&str>) -> Option<String> {
        let info = model.and_then(|model| self.models.iter().find(|info| info.id == model));
        // Each choice counts only on a model that takes it (or one the
        // catalog does not list); otherwise the next one does.
        let takes = |effort: &str| info.is_none_or(|info| info.efforts.iter().any(|e| e == effort));
        [
            self.plan_effort.as_deref(),
            self.configured_plan_effort.as_deref(),
            Some(PLAN_EFFORT),
        ]
        .into_iter()
        .flatten()
        .find(|effort| takes(effort))
        .map(str::to_owned)
        .or_else(|| info.and_then(|info| info.default_effort.clone()))
    }

    /// The effort the chat shows: Plan's while Plan is selected, else `chat`.
    fn shown_effort(&self, chat: Option<String>) -> Option<String> {
        if self.selected_mode() == Some(Mode::Plan) {
            self.plan_effort_for(self.next_model())
        } else {
            chat
        }
    }

    /// The Codex turn IDs of history turns, inline or paged, so their
    /// items can be rewound to and forked from.
    fn note_history_turns(&mut self, turns: &[Value]) {
        for turn in turns {
            let native = str_at(turn, "id");
            if !native.is_empty() {
                self.ledger
                    .native
                    .insert(scoped(&self.options.id_scope, native), native.to_owned());
            }
        }
    }

    /// History items about to be shown: offered a rewind, known to the
    /// ledger, and their plans implementable, as live items are.
    fn register_history(&mut self, items: &mut [Item]) {
        self.ledger.offer_history(items);
        for item in items.iter() {
            if matches!(item.body, ItemBody::PlanProposal { .. }) {
                self.proposals.insert(item.id.clone());
            }
        }
    }

    fn finish_queued_start(&mut self, out: &mut Vec<Effect>) {
        if let Some(id) = self.starting_queued.take() {
            out.push(Effect::event(Event::Unqueued { id }));
        }
    }

    fn end_turn(&mut self, status: TurnStatus, error: Option<String>, out: &mut Vec<Effect>) {
        self.reviewing = false;
        self.finish_queued_start(out);
        let interrupted = self.turns.interrupting;
        self.interrupt_sent = false;
        self.native_turn = None;
        self.compacting = false;
        self.pending.clear();
        if let Some(turn_id) = self.turns.finish() {
            let status = if interrupted && status != TurnStatus::Completed {
                TurnStatus::Interrupted
            } else {
                status
            };
            let error = if status == TurnStatus::Failed {
                error
            } else {
                None
            };
            let failure = (status == TurnStatus::Failed)
                .then(|| self.failure.take().unwrap_or(FailureKind::Other));
            self.failure = None;
            out.push(Effect::event(Event::TurnEnded {
                stop_reason: None,
                ended_at_ms: None,
                failure,
                retry_at_ms: (failure == Some(FailureKind::UsageLimit))
                    .then_some(self.limit_reset_at_ms)
                    .flatten(),
                turn_id,
                status,
                error,
                usage: None,
            }));
        }
        self.pump(out);
    }

    fn response(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let Some(call) = id_key(&frame["id"]).and_then(|id| self.calls.remove(&id)) else {
            return;
        };
        let error = frame
            .get("error")
            .map(|e| str_at(e, "message").to_owned())
            .map(|m| {
                if m.is_empty() {
                    "request failed".to_owned()
                } else {
                    m
                }
            });
        let result = &frame["result"];
        match call {
            Call::Initialize => {
                if let Some(error) = error {
                    self.open_failed(format!("Codex could not start: {error}"), out);
                    return;
                }
                self.initialized = true;
                out.push(Effect::Write(json!({"method": "initialized"})));
                if self.options.restore_only && self.options.resume.is_none() {
                    out.push(self.offers());
                    out.push(self.read(Read::Models, SESSION_READS[0], json!({})));
                } else {
                    out.push(self.begin_open());
                }
            }
            Call::McpNames => {
                // Without an answer the names stay: opening the thread reads
                // the same settings, and says what is wrong with them.
                self.mcp_names_checked = true;
                let persons = result["config"]["mcp_servers"].as_object();
                let persons: Vec<&str> = persons
                    .into_iter()
                    .flat_map(|servers| servers.keys().map(String::as_str))
                    .collect();
                for (from, to) in self.options.mcp_servers.avoid(&persons) {
                    let id = scoped(&self.options.id_scope, &format!("mcp-renamed-{from}"));
                    let text = mcp_servers::renamed(&from, &to);
                    out.push(self.notice(id, NoticeLevel::Info, &text, None));
                }
                out.push(self.begin_open());
            }
            Call::ProbeSandbox { open_thread } => {
                if error.is_none() {
                    self.thread_sandbox = reported_sandbox(result);
                    let thread_id = str_at(&result["thread"], "id");
                    if !thread_id.is_empty() {
                        out.push(self.call(
                            Call::Other,
                            "thread/unsubscribe",
                            json!({"threadId": thread_id}),
                        ));
                    }
                }
                if open_thread {
                    out.push(self.open_thread());
                } else {
                    self.pump(out);
                }
            }
            Call::OpenThread => {
                if let Some(error) = error {
                    self.open_failed(format!("Codex could not open the session: {error}"), out);
                    return;
                }
                let id = str_at(&result["thread"], "id").to_owned();
                if id.is_empty() {
                    self.open_failed("Codex returned no session id".into(), out);
                    return;
                }
                if self.options.fork.take().is_some() {
                    // The copy is this chat's own thread now; show its history.
                    self.options.resume = Some(id.clone());
                    self.options.import_history = true;
                }
                self.opened(id, result, out);
            }
            Call::VerifyResumeScope => {
                let thread = &result["thread"];
                let cwd = str_at(thread, "cwd");
                if let Some(error) = error {
                    self.open_failed(format!("Codex could not look up the session: {error}"), out);
                } else if cwd.is_empty() || thread["id"].as_str() != self.options.resume.as_deref()
                {
                    self.open_failed("Codex could not confirm the session scope.".into(), out);
                } else {
                    self.native_cwd = Some(cwd.to_owned());
                    out.push(self.open_thread());
                }
            }
            Call::PersistFresh => {
                if let Some(error) = error {
                    self.open_failed(
                        format!("Codex could not save the new session: {error}"),
                        out,
                    );
                }
            }
            Call::ListSessions(request_id) => {
                let result = match (error, result["data"].as_array()) {
                    (Some(error), _) => Err(error),
                    (None, None) => Err("Codex returned an invalid thread list.".into()),
                    (None, Some(threads)) => {
                        Ok(latest_per_thread(threads.iter().filter(|thread| {
                            thread["parentThreadId"].is_null()
                                && thread["agentRole"].is_null()
                                && thread["ephemeral"].as_bool() != Some(true)
                        }))
                        .into_iter()
                        .filter_map(|thread| {
                            Some(NativeSession {
                                id: thread["id"].as_str()?.to_owned(),
                                cwd: thread["cwd"].as_str()?.to_owned(),
                                label: ["name", "preview"]
                                    .into_iter()
                                    .map(|key| str_at(thread, key))
                                    .find(|label| !label.is_empty())
                                    .unwrap_or_default()
                                    .to_owned(),
                                // Codex reports Unix seconds.
                                updated_at_ms: thread["updatedAt"]
                                    .as_i64()
                                    .map(|at| at.saturating_mul(1000)),
                                created_at_ms: thread["createdAt"]
                                    .as_i64()
                                    .map(|at| at.saturating_mul(1000)),
                            })
                        })
                        .collect())
                    }
                };
                out.push(Effect::NativeSessions { request_id, result });
            }
            Call::History => {
                if let Some(error) = error {
                    self.open_failed(
                        format!("Codex could not read the resumed history: {error}"),
                        out,
                    );
                    return;
                }
                let Some(turns) = result["data"].as_array() else {
                    self.open_failed("Codex returned an invalid history page.".into(), out);
                    return;
                };
                self.history_turns += turns.len();
                self.note_history_turns(turns);
                let mut truncated = false;
                let items = history_items(&self.options.id_scope, turns.iter().rev());
                for item in items.into_iter().rev() {
                    if self.history.len() == MAX_NATIVE_HISTORY_ITEMS {
                        truncated = true;
                        break;
                    }
                    self.history.push_front(item);
                }
                let next = result["nextCursor"].as_str().filter(|_| !turns.is_empty());
                if let Some(cursor) = next
                    && self.history_turns < MAX_NATIVE_HISTORY_TURNS
                    && self.history.len() < MAX_NATIVE_HISTORY_ITEMS
                {
                    out.push(self.history_page(Some(cursor)));
                } else {
                    let mut items: Vec<Item> = std::mem::take(&mut self.history).into();
                    self.register_history(&mut items);
                    out.push(Effect::NativeHistory {
                        items,
                        limited: truncated || next.is_some(),
                    });
                }
            }
            Call::Goal { message_id, clear } => {
                let goal = if clear && result["cleared"].is_boolean() {
                    Some(GoalState::default())
                } else {
                    result.get("goal").and_then(native_goal)
                };
                if let Some(goal) = &goal {
                    self.report_goal(goal.clone(), out);
                }
                if let Some(message_id) = message_id {
                    let error = error.or_else(|| {
                        goal.is_none()
                            .then(|| "Codex did not confirm the goal state.".into())
                    });
                    let text = match (&error, goal.and_then(|goal| goal.current)) {
                        (Some(error), _) => error.clone(),
                        (None, Some(goal)) => format!("Goal {}: {}", goal.status, goal.objective),
                        (None, None) => "No goal is set.".into(),
                    };
                    let level = if error.is_some() {
                        NoticeLevel::Error
                    } else {
                        NoticeLevel::Info
                    };
                    out.push(self.notice(message_id.clone(), level, &text, None));
                    out.push(Effect::ControlComplete { message_id, error });
                }
                self.pump(out);
            }
            Call::Rename {
                token,
                message_id,
                name,
            } => {
                let failed =
                    error.map(|error| format!("Codex did not rename the session: {error}"));
                if let Some(message_id) = message_id {
                    let text = failed
                        .clone()
                        .unwrap_or_else(|| format!("Renamed to {name}"));
                    out.extend(self.control_done(message_id, failed.clone().map_or(Ok(text), Err)));
                }
                if let Some(token) = token {
                    let result = match failed {
                        Some(error) => Err(error),
                        None => Ok(ActionReply::Result(ActionResult::Ok)),
                    };
                    out.push(Effect::ActionResult { token, result });
                }
            }
            Call::Revert { token, from } => {
                let result = match error {
                    Some(error) => Err(format!("Codex did not rewind: {error}")),
                    None => {
                        let item_ids = self.ledger.cut(from);
                        self.proposals.retain(|id| !item_ids.contains(id));
                        if !item_ids.is_empty() {
                            out.push(Effect::event(Event::ItemsRemoved { item_ids }));
                        }
                        Ok(ActionReply::Result(ActionResult::Ok))
                    }
                };
                out.push(Effect::ActionResult { token, result });
                self.pump(out);
            }
            Call::StartTurn(settings) => match error {
                Some(error) => {
                    out.push(self.selection());
                    out.push(Effect::event(Event::Capabilities {
                        capabilities: self.capabilities(),
                    }));
                    if settings != Settings::default() {
                        let id =
                            scoped(&self.options.id_scope, &format!("settings-{}", frame["id"]));
                        out.push(self.notice(id, NoticeLevel::Error, &error, None));
                    }
                    self.end_turn(TurnStatus::Failed, Some(error), out);
                }
                None => {
                    self.finish_queued_start(out);
                    let id = str_at(&result["turn"], "id");
                    if self.turns.current().is_some()
                        && self.native_turn.is_none()
                        && !id.is_empty()
                    {
                        self.native_turn = Some(id.to_owned());
                    }
                    self.settings_applied(settings, out);
                    // A stop that arrived before the turn had an ID.
                    if self.turns.interrupting && !self.interrupt_sent {
                        out.extend(self.interrupt());
                    }
                    self.pump(out);
                }
            },
            Call::Steer {
                waiting,
                turn_id,
                expected_native,
                host_fallback,
            } => {
                if frame["error"].is_object() && frame.get("result").is_none() {
                    if host_fallback {
                        out.push(Effect::Steer {
                            message_id: waiting.ids.message_id,
                            outcome: super::SteerOutcome::QueuedForNextTurn,
                            fallback: true,
                        });
                    } else {
                        self.waiting.push_front(*waiting);
                    }
                } else if result["turnId"].as_str() == Some(expected_native.as_str()) {
                    out.extend(waiting.unqueued());
                    let mut item = waiting.item();
                    item.turn_id = Some(turn_id);
                    out.push(Effect::event(Event::Item { item }));
                } else if host_fallback {
                    out.push(Effect::Steer {
                        message_id: waiting.ids.message_id,
                        outcome: super::SteerOutcome::Uncertain,
                        fallback: false,
                    });
                } else {
                    out.extend(waiting.unqueued());
                }
                self.pump(out);
            }
            Call::Compact => {
                if let Some(error) = error {
                    if self.turns.current().is_some() {
                        self.end_turn(TurnStatus::Failed, Some(error), out);
                    } else {
                        self.compacting = false;
                        let id =
                            scoped(&self.options.id_scope, &format!("compact-{}", frame["id"]));
                        out.push(self.notice(id, NoticeLevel::Error, &error, None));
                        self.pump(out);
                    }
                }
            }
            Call::Read(read) => {
                self.models_read |= matches!(read, Read::Models);
                self.skills_read |= matches!(read, Read::Skills);
                if error.is_none() {
                    self.read_result(read, result, out);
                }
                if matches!(read, Read::Models | Read::Skills | Read::Config) {
                    self.pump(out);
                }
            }
            Call::Other => {}
        }
    }

    /// Read the normal policy from an ephemeral thread so a Plan chat can
    /// restore it when leaving the read-only Plan sandbox.
    fn probe_sandbox(&mut self, open_thread: bool) -> Effect {
        let mut params = json!({"cwd": self.options.cwd, "ephemeral": true});
        if let Some(sandbox) = self.options.codex_sandbox {
            params["sandbox"] = sandbox.thread_value().into();
        }
        self.call(Call::ProbeSandbox { open_thread }, "thread/start", params)
    }

    fn begin_open(&mut self) -> Effect {
        if !self.mcp_names_checked && !self.options.mcp_servers.is_empty() {
            return self.call(
                Call::McpNames,
                "config/read",
                json!({"cwd": self.options.cwd}),
            );
        }
        if self.options.permission == PermissionMode::Plan && !self.options.restore_only {
            self.probe_sandbox(true)
        } else {
            self.open_thread()
        }
    }

    fn selection(&self) -> Effect {
        self.session(SessionInfoUpdate {
            current_model: self.selected_model().map(str::to_owned),
            current_mode: self.selected_mode().map(|mode| mode.id().to_owned()),
            ..Default::default()
        })
    }

    fn offers(&self) -> Effect {
        self.session(SessionInfoUpdate {
            current_model: self.selected_model().map(str::to_owned),
            modes: Some(
                Mode::ALL
                    .into_iter()
                    .chain([Mode::Plan])
                    .map(|m| ModeOption {
                        id: m.id().to_owned(),
                        label: m.label().to_owned(),
                        description: None,
                    })
                    .collect(),
            ),
            current_mode: self.selected_mode().map(|m| m.id().to_owned()),
            commands: Some(self.commands()),
            rewind_options: Some(rewind_options()),
            settings: Some(self.settings()),
            mode_cycle: Some(self.mode_cycle()),
            ..Default::default()
        })
    }

    fn open_thread(&mut self) -> Effect {
        // A chat made by a fork opens Codex's copy (codex-sessions:68).
        if let Some(SessionOrigin::Fork {
            session_id,
            native_at,
        }) = self.options.fork.clone()
        {
            let mut params = json!({"threadId": session_id});
            if let Some(turn) = native_at {
                params["lastTurnId"] = turn.into();
            }
            params["excludeTurns"] = true.into();
            if let Some(config) = self.options.mcp_servers.codex_config() {
                params["config"] = config;
            }
            return self.call(Call::OpenThread, "thread/fork", params);
        }
        let mut params = json!({"cwd": self.options.cwd});
        if self.options.ephemeral {
            params["ephemeral"] = true.into();
        }
        if let Some(note) = &self.options.workspace_instructions {
            params["developerInstructions"] = note.clone().into();
        }
        if let Some(config) = self.options.mcp_servers.codex_config() {
            params["config"] = config;
        }
        let mode = Mode::from_permission(self.options.permission);
        if let Some(mode) = mode {
            params["approvalPolicy"] = mode.approval_policy().into();
        }
        let sandbox = if mode == Some(Mode::Plan) {
            Some(CodexSandbox::ReadOnly)
        } else {
            self.options.codex_sandbox
        };
        if let Some(sandbox) = sandbox {
            params["sandbox"] = sandbox.thread_value().into();
        }
        if let Some(model) = &self.options.model {
            params["model"] = model.clone().into();
        }
        match &self.options.resume {
            Some(thread_id) => {
                if self.options.import_history && self.native_cwd.is_none() {
                    return self.call(
                        Call::VerifyResumeScope,
                        "thread/read",
                        json!({
                            "threadId": thread_id, "includeTurns": false,
                        }),
                    );
                }
                params["threadId"] = thread_id.clone().into();
                params["excludeTurns"] = (!self.options.import_history).into();
                self.call(Call::OpenThread, "thread/resume", params)
            }
            None => self.call(Call::OpenThread, "thread/start", params),
        }
    }

    fn turn_sandbox(&self, mode: Option<Mode>) -> Option<Value> {
        if mode == Some(Mode::Plan) {
            return Some(CodexSandbox::ReadOnly.turn_policy());
        }
        if let Some(configured) = self.options.codex_sandbox {
            return Some(
                self.thread_sandbox
                    .as_ref()
                    .filter(|policy| policy["type"] == configured.policy_type())
                    .cloned()
                    .unwrap_or_else(|| configured.turn_policy()),
            );
        }
        // Turn overrides persist on the server. Undo our Plan override with
        // the original policy, if Codex reported one.
        if self.current_mode == Some(Mode::Plan) {
            return self.thread_sandbox.clone();
        }
        None
    }

    /// The thread is open: record what Codex says it runs with, read the
    /// rest of the session, and send what is waiting.
    fn opened(&mut self, id: String, result: &Value, out: &mut Vec<Effect>) {
        self.thread_id = Some(id.clone());
        self.native_cwd = result["thread"]["cwd"].as_str().map(str::to_owned);
        let model = str_at(result, "model");
        let effort = str_at(result, "reasoningEffort");
        if !effort.is_empty() {
            self.effort = Some(effort.to_owned());
        }
        if !model.is_empty() {
            self.current_model = Some(model.to_owned());
        }
        let efforts = self.effort_options();
        if !efforts.is_empty() || self.effort.is_some() {
            out.push(self.session(SessionInfoUpdate {
                efforts: (!efforts.is_empty()).then_some(efforts),
                current_effort: self.shown_effort(self.effort.clone()),
                ..Default::default()
            }));
        }
        let thread = Thread {
            agent_version: self.options.agent_version.clone(),
            driver: DriverKind::Codex,
            native_session_id: Some(id),
            model: self.current_model.clone().or(self.thread.model.clone()),
        };
        if thread != self.thread {
            self.thread = thread.clone();
            out.push(Effect::event(Event::Thread { thread }));
        }
        if self.options.resume.is_some() && self.options.import_history {
            if result["thread"]["historyMode"] == "paginated" {
                out.push(self.history_page(None));
            } else if let Some(turns) = result["thread"]["turns"].as_array() {
                let skipped_turns = turns.len().saturating_sub(MAX_NATIVE_HISTORY_TURNS);
                self.note_history_turns(&turns[skipped_turns..]);
                let mut items = history_items(&self.options.id_scope, &turns[skipped_turns..]);
                let skipped_items = items.len().saturating_sub(MAX_NATIVE_HISTORY_ITEMS);
                items.drain(..skipped_items);
                self.register_history(&mut items);
                out.push(Effect::NativeHistory {
                    items,
                    limited: skipped_turns != 0 || skipped_items != 0,
                });
            }
        }
        if self.options.persist_fresh && self.options.resume.is_none() {
            // Codex has no rollout to resume until its first persisted operation.
            // A native title materializes the thread without writing a message.
            out.push(self.call(
                Call::PersistFresh,
                "thread/name/set",
                json!({
                    "threadId": self.thread_id,
                    "name": "New session",
                }),
            ));
        }
        let approval = result["approvalPolicy"].as_str().unwrap_or("");
        if self.options.permission != PermissionMode::Plan {
            self.thread_sandbox = reported_sandbox(result);
            if let Some(mode) = Mode::from_policy(approval) {
                self.current_mode = Some(mode);
            } else if !approval.is_empty() {
                self.current_mode = None;
            }
        }
        out.push(self.offers());
        let cwd = self.options.cwd.clone();
        out.push(self.read(Read::Models, SESSION_READS[0], json!({})));
        out.push(self.read(Read::Skills, SESSION_READS[1], json!({"cwds": [cwd]})));
        out.push(self.read(Read::Account, SESSION_READS[2], json!({})));
        out.push(self.read(Read::RateLimits, SESSION_READS[3], Value::Null));
        out.push(self.read(Read::Mcp, SESSION_READS[4], json!({})));
        out.push(self.read(Read::Config, SESSION_READS[5], json!({"cwd": cwd})));
        if self
            .options
            .agent_version
            .as_deref()
            .and_then(super::version_parts)
            .is_some_and(|version| version.as_slice() >= &[0, 173, 0])
        {
            let thread_id = self.thread_id.clone().expect("set above");
            out.push(self.goal_request(&thread_id, GoalCommand::Read, None));
        }
        self.pump(out);
    }

    fn history_page(&mut self, cursor: Option<&str>) -> Effect {
        let mut params = json!({
            "threadId": self.thread_id,
            "sortDirection": "desc",
            "itemsView": "full",
            "limit": 100,
        });
        if let Some(cursor) = cursor {
            params["cursor"] = cursor.into();
        }
        self.call(Call::History, "thread/turns/list", params)
    }

    fn goal_request(
        &mut self,
        thread: &str,
        command: GoalCommand,
        message_id: Option<String>,
    ) -> Effect {
        let mut params = json!({"threadId": thread});
        let clear = command == GoalCommand::Clear;
        if command != GoalCommand::Read {
            params["origin"] = "user".into();
        }
        let method = match command {
            GoalCommand::Read => "thread/goal/get",
            GoalCommand::Clear => "thread/goal/clear",
            GoalCommand::Set(objective) => {
                params["objective"] = objective.into();
                params["status"] = "active".into();
                "thread/goal/set"
            }
            GoalCommand::Pause | GoalCommand::Resume => {
                params["status"] = if command == GoalCommand::Pause {
                    "paused"
                } else {
                    "active"
                }
                .into();
                "thread/goal/set"
            }
        };
        self.call(Call::Goal { message_id, clear }, method, params)
    }

    fn report_goal(&mut self, goal: GoalState, out: &mut Vec<Effect>) {
        let commands = if self.goal_supported {
            None
        } else {
            self.goal_supported = true;
            Some(self.commands())
        };
        out.push(self.session(SessionInfoUpdate {
            goal: Some(goal),
            commands,
            ..Default::default()
        }));
    }

    /// Codex started a turn with held settings: they are now current.
    fn settings_applied(&mut self, settings: Settings, out: &mut Vec<Effect>) {
        let staged_setting = settings.service_tier.is_some()
            || settings.summary.is_some()
            || settings.sandbox.is_some();
        if let Some(tier) = settings.service_tier.clone() {
            self.service_tier = Some(tier);
        }
        if let Some(summary) = settings.summary.clone() {
            self.summary = Some(summary);
        }
        if staged_setting {
            out.push(self.session(SessionInfoUpdate {
                settings: Some(self.settings()),
                ..Default::default()
            }));
        }
        // The mode first: the effort shown depends on whether it is Plan.
        if let Some(mode) = settings.mode
            && self.current_mode != Some(mode)
        {
            self.current_mode = Some(mode);
            if mode != Mode::Plan {
                self.work_mode = Some(mode);
            }
            out.push(self.session(SessionInfoUpdate {
                current_mode: self.selected_mode().map(|mode| mode.id().to_owned()),
                ..Default::default()
            }));
        }
        if let Some(model) = settings.model {
            if let Some(effort) = self.effort_for(&model) {
                self.effort = Some(effort);
            }
            self.model_changed(model, out);
        }
        if let Some(effort) = settings.effort
            && self.effort.as_deref() != Some(effort.as_str())
        {
            self.effort = Some(effort.clone());
            out.push(self.session(SessionInfoUpdate {
                current_effort: self.shown_effort(Some(effort)),
                ..Default::default()
            }));
        }
    }

    fn commands(&self) -> Vec<SessionCommand> {
        let mut commands = vec![
            SessionCommand {
                name: "compact".into(),
                description: "Summarize the conversation to free context".into(),
                argument_hint: None,
                kind: CommandKind::Command,
            },
            SessionCommand {
                name: "review".into(),
                description: "Review uncommitted changes, a base branch, a commit, or with your own instructions".into(),
                argument_hint: Some("[base <branch> | commit <sha> | instructions]".into()),
                kind: CommandKind::Command,
            },
        ];
        commands.push(SessionCommand {
            name: "plan".into(),
            description: "Switch to Plan mode, optionally with a request to plan".into(),
            argument_hint: Some("[request]".into()),
            kind: CommandKind::Command,
        });
        commands.push(SessionCommand {
            name: "rename".into(),
            description: "Rename the session".into(),
            argument_hint: Some("<name>".into()),
            kind: CommandKind::Command,
        });
        commands.push(SessionCommand {
            name: "model".into(),
            description: "Choose the model and reasoning effort for the next turn".into(),
            argument_hint: Some("<model> [effort]".into()),
            kind: CommandKind::Command,
        });
        for (name, tier) in self.tier_commands() {
            commands.push(SessionCommand {
                name,
                description: tier
                    .description
                    .unwrap_or_else(|| format!("Turn the {} service tier on or off", tier.label)),
                argument_hint: None,
                kind: CommandKind::Command,
            });
        }
        if self.goal_supported {
            commands.push(SessionCommand {
                name: "goal".into(),
                description: "Show or change the session goal".into(),
                argument_hint: Some("[objective | pause | resume | clear]".into()),
                kind: CommandKind::Command,
            });
        }
        for (name, _) in &self.skills {
            if commands.iter().all(|c| c.name != *name) {
                let description = self
                    .skill_descriptions
                    .get(name)
                    .cloned()
                    .unwrap_or_default();
                commands.push(SessionCommand {
                    name: name.clone(),
                    description,
                    argument_hint: None,
                    kind: CommandKind::Skill,
                });
            }
        }
        super::driver::session_commands(&mut commands);
        commands
    }

    fn read_result(&mut self, read: Read, result: &Value, out: &mut Vec<Effect>) {
        match read {
            Read::Models => {
                let list = result["data"].as_array().cloned().unwrap_or_default();
                let before = self.capabilities();
                let shown: Vec<&Value> = list
                    .iter()
                    .filter(|m| !m["hidden"].as_bool().unwrap_or(false))
                    .collect();
                self.models = list
                    .iter()
                    .map(|m| ModelInfo {
                        id: str_at(m, "id").to_owned(),
                        images: m["inputModalities"]
                            .as_array()
                            .is_some_and(|kinds| kinds.iter().any(|k| k == "image")),
                        selectable: m["hidden"] != true,
                        efforts: m["supportedReasoningEfforts"]
                            .as_array()
                            .map(|efforts| {
                                efforts
                                    .iter()
                                    .map(|e| str_at(e, "reasoningEffort").to_owned())
                                    .collect()
                            })
                            .unwrap_or_default(),
                        default_effort: m["defaultReasoningEffort"].as_str().map(str::to_owned),
                        tiers: m["serviceTiers"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|tier| !str_at(tier, "id").is_empty())
                            .map(|tier| SettingChoice {
                                id: str_at(tier, "id").to_owned(),
                                label: Some(str_at(tier, "name"))
                                    .filter(|name| !name.is_empty())
                                    .unwrap_or(str_at(tier, "id"))
                                    .to_owned(),
                                description: Some(str_at(tier, "description"))
                                    .filter(|d| !d.is_empty())
                                    .map(str::to_owned),
                            })
                            .collect(),
                    })
                    .collect();
                let models = shown
                    .iter()
                    .map(|m| {
                        let id = str_at(m, "id");
                        let label = str_at(m, "displayName");
                        let description = str_at(m, "description");
                        ModelOption {
                            id: id.to_owned(),
                            label: if label.is_empty() { id } else { label }.to_owned(),
                            description: (!description.is_empty()).then(|| description.to_owned()),
                        }
                    })
                    .collect();
                let efforts = self.effort_options();
                out.push(self.session(SessionInfoUpdate {
                    models: Some(models),
                    current_model: self.selected_model().map(str::to_owned),
                    efforts: (!efforts.is_empty()).then_some(efforts),
                    current_effort: self.shown_effort(self.effort.clone()),
                    // The service tiers follow the model.
                    settings: Some(self.settings()),
                    ..Default::default()
                }));
                self.capabilities_event(&before, out);
            }
            Read::Skills => {
                self.skills.clear();
                self.skill_descriptions.clear();
                for group in result["data"].as_array().into_iter().flatten() {
                    for skill in group["skills"].as_array().into_iter().flatten() {
                        let name = str_at(skill, "name");
                        let enabled = skill["enabled"].as_bool().unwrap_or(true);
                        if name.is_empty() || !enabled || self.skills.iter().any(|(n, _)| n == name)
                        {
                            continue;
                        }
                        self.skills
                            .push((name.to_owned(), str_at(skill, "path").to_owned()));
                        self.skill_descriptions
                            .insert(name.to_owned(), str_at(skill, "description").to_owned());
                    }
                }
                out.push(self.session(SessionInfoUpdate {
                    commands: Some(self.commands()),
                    ..Default::default()
                }));
            }
            Read::Account => {
                let account = &result["account"];
                if account.is_object() {
                    out.push(self.session(SessionInfoUpdate {
                        account: Some(Account {
                            label: account_label(str_at(account, "type")),
                            plan: plan(str_at(account, "planType")),
                        }),
                        ..Default::default()
                    }));
                }
            }
            Read::RateLimits => {
                // The multi-bucket view names the account's own limit; the
                // single snapshot is its backward-compatible copy.
                let own = &result["rateLimitsByLimitId"]["codex"];
                let snapshot = if own.is_object() {
                    own
                } else {
                    &result["rateLimits"]
                };
                self.limits = Limits::default();
                self.merge_limits(snapshot, out);
            }
            Read::Config => {
                // Codex 0.173 has no config-file profiles (`--profile` only),
                // so the top-level key is what its TUI uses.
                self.configured_plan_effort = result["config"]["plan_mode_reasoning_effort"]
                    .as_str()
                    .map(str::to_owned);
                if self.configured_plan_effort.is_some() && self.selected_mode() == Some(Mode::Plan)
                {
                    out.push(self.session(SessionInfoUpdate {
                        current_effort: self.plan_effort_for(self.next_model()),
                        ..Default::default()
                    }));
                }
            }
            Read::Mcp => {
                for server in result["data"].as_array().into_iter().flatten() {
                    let name = str_at(server, "name");
                    if name.is_empty() {
                        continue;
                    }
                    let status = if str_at(server, "authStatus") == "notLoggedIn" {
                        McpServerStatus::NeedsAuth
                    } else if !server["toolsError"].is_null() {
                        McpServerStatus::Failed
                    } else if let Some(known) = self.mcp.iter().find(|s| s.name == name) {
                        known.status
                    } else {
                        McpServerStatus::Connected
                    };
                    self.set_mcp(name, status);
                }
                out.push(self.session(SessionInfoUpdate {
                    mcp_servers: Some(self.mcp.clone()),
                    ..Default::default()
                }));
            }
        }
    }

    /// Merge a usage-limit snapshot and report the limit when it changed.
    /// Show or clear what Codex is doing between replies: a reconnect
    /// (`error` with `willRetry`) until the next item, a compaction while
    /// its `contextCompaction` item runs.
    fn activity_from(&mut self, method: &str, params: &Value, out: &mut Vec<Effect>) {
        let compaction = params["item"]["type"] == "contextCompaction";
        let next = match method {
            "error" if params["willRetry"] == true => {
                self.retry_turn = Some(str_at(params, "turnId").to_owned());
                let message = str_at(&params["error"], "message");
                let (attempt, max_attempts) = retry_count(message);
                Some(Activity {
                    kind: ActivityKind::Retrying,
                    message: if message.is_empty() {
                        "Reconnecting to the model…".into()
                    } else {
                        message.to_owned()
                    },
                    attempt,
                    max_attempts,
                    next_retry_at_ms: None,
                    since_ms: self.frame_at_ms.unwrap_or(0),
                })
            }
            "item/started" if compaction => Some(Activity {
                kind: ActivityKind::Compacting,
                message: "Compacting the conversation…".into(),
                attempt: None,
                max_attempts: None,
                next_retry_at_ms: None,
                since_ms: self.frame_at_ms.unwrap_or(0),
            }),
            "item/completed" if compaction && self.activity == Some(ActivityKind::Compacting) => {
                None
            }
            "item/started" | "item/agentMessage/delta"
                if self.activity == Some(ActivityKind::Retrying)
                    && self
                        .retry_turn
                        .as_deref()
                        .is_none_or(|turn| turn.is_empty() || turn == str_at(params, "turnId")) =>
            {
                None
            }
            "turn/completed" => {
                // Every turn end clears it on the client too.
                self.activity = None;
                return;
            }
            _ => return,
        };
        self.activity = next.as_ref().map(|activity| activity.kind);
        out.push(Effect::event(Event::Activity { activity: next }));
    }

    fn merge_limits(&mut self, snapshot: &Value, out: &mut Vec<Effect>) {
        let before = self.limits.clone();
        if !self.limits.merge(snapshot) || (self.limits == before && self.limits_reported) {
            return;
        }
        let Some(limit) = self.limits.rate_limit() else {
            return;
        };
        self.limits_reported = true;
        self.limit_reset_at_ms = limit.resets_at_ms;
        out.push(self.session(SessionInfoUpdate {
            rate_limits: Some(self.limits.windows()),
            rate_limit: Some(limit),
            ..Default::default()
        }));
    }

    fn set_mcp(&mut self, name: &str, status: McpServerStatus) {
        match self.mcp.iter_mut().find(|s| s.name == name) {
            Some(server) => server.status = status,
            None => self.mcp.push(McpServer {
                name: name.to_owned(),
                status,
            }),
        }
    }

    fn open_failed(&mut self, error: String, out: &mut Vec<Effect>) {
        out.push(Effect::event(Event::Item {
            item: Item::new(
                scoped(&self.options.id_scope, "open-error"),
                None,
                ItemStatus::Completed,
                ItemBody::Notice {
                    level: NoticeLevel::Error,
                    text: error.clone(),
                },
            ),
        }));
        self.open_error = Some(error);
        self.pump(out);
    }

    fn origin(&self, params: &Value) -> Origin {
        let thread = str_at(params, "threadId");
        if thread.is_empty() || self.thread_id.as_deref() == Some(thread) {
            Origin::Main
        } else if let Some(item) = self.children.get(thread) {
            Origin::Child(item.id.clone())
        } else {
            Origin::Foreign
        }
    }

    /// A sub-agent thread seen before its start was reported: shown under a
    /// subagent item of its own.
    fn adopt(&mut self, thread: &str, out: &mut Vec<Effect>) {
        let mut item = Item::new(
            scoped(&self.options.id_scope, &format!("subagent-{thread}")),
            self.turn(),
            ItemStatus::Running,
            ItemBody::Subagent {
                title: "Subagent".into(),
                agent: None,
                progress: None,
                duration_ms: None,
            },
        );
        item.started_at_ms = None;
        self.children.insert(thread.to_owned(), item.clone());
        out.push(Effect::event(Event::Item { item }));
    }

    fn subagent_activity(&mut self, native: &Value, parent: Option<String>, out: &mut Vec<Effect>) {
        let child = str_at(native, "agentThreadId").to_owned();
        if child.is_empty() {
            return;
        }
        let at = native["startedAtMs"].as_i64();
        let ended = native["completedAtMs"].as_i64().or(at);
        match str_at(native, "kind") {
            "started" => {
                if self.children.contains_key(&child) {
                    return;
                }
                let path = str_at(native, "agentPath");
                let name = path.trim_end_matches('/').rsplit('/').next().unwrap_or("");
                let mut item = Item::new(
                    scoped(&self.options.id_scope, str_at(native, "id")),
                    self.turn(),
                    ItemStatus::Running,
                    ItemBody::Subagent {
                        title: if name.is_empty() { "Subagent" } else { name }.to_owned(),
                        agent: None,
                        progress: None,
                        duration_ms: None,
                    },
                );
                item.started_at_ms = at;
                item.parent_item_id = parent;
                self.children.insert(child, item.clone());
                out.push(Effect::event(Event::Item { item }));
            }
            "completed" => self.close_child(&child, ItemStatus::Completed, ended, out),
            "failed" | "errored" => self.close_child(&child, ItemStatus::Failed, ended, out),
            "interrupted" | "cancelled" => {
                self.close_child(&child, ItemStatus::Cancelled, ended, out)
            }
            _ => {}
        }
    }

    fn close_child(
        &mut self,
        child: &str,
        status: ItemStatus,
        at: Option<i64>,
        out: &mut Vec<Effect>,
    ) {
        let Some(item) = self.children.get_mut(child) else {
            return;
        };
        if item.status != ItemStatus::Running && item.status != status {
            return;
        }
        item.status = status;
        item.ended_at_ms = at.or(item.ended_at_ms);
        out.push(Effect::event(Event::Item { item: item.clone() }));
    }

    fn notice(
        &mut self,
        id: String,
        level: NoticeLevel,
        text: &str,
        parent: Option<String>,
    ) -> Effect {
        let mut item = Item::new(
            id,
            self.turn(),
            ItemStatus::Completed,
            ItemBody::Notice {
                level,
                text: text.to_owned(),
            },
        );
        item.parent_item_id = parent;
        Effect::event(Event::Item { item })
    }

    /// Answer a slash command the driver ran itself: a notice on the
    /// message that asked, then the control is done.
    fn control_done(&mut self, message_id: String, result: Result<String, String>) -> Vec<Effect> {
        let (level, text, error) = match result {
            Ok(text) => (NoticeLevel::Info, text, None),
            Err(error) => (NoticeLevel::Error, error.clone(), Some(error)),
        };
        vec![
            self.notice(message_id.clone(), level, &text, None),
            Effect::ControlComplete { message_id, error },
        ]
    }

    /// The catalog tiers `/fast` … switch, by command name (Codex's
    /// TUI names them after the tier, lowercased).
    fn tier_commands(&self) -> Vec<(String, SettingChoice)> {
        self.settings()
            .into_iter()
            .find(|setting| setting.id == "service_tier")
            .map(|setting| setting.choices)
            .unwrap_or_default()
            .into_iter()
            .filter(|choice| choice.id != SERVICE_TIER_DEFAULT)
            .map(|choice| (choice.label.to_lowercase(), choice))
            .filter(|(name, _)| !name.contains(char::is_whitespace))
            .collect()
    }

    /// A Codex TUI command the driver runs or refuses (not a skill's name).
    fn is_codex_command(&self, name: &str) -> bool {
        // `/fast` is Codex's whether or not the model offers Fast.
        matches!(
            name,
            "plan" | "rename" | "model" | "goal" | "compact" | "review" | "fast"
        ) || NATIVE_EQUIVALENTS.iter().any(|(native, _)| *native == name)
            || NOT_IN_PUREPOINT.iter().any(|(native, _)| *native == name)
            || self.tier_commands().iter().any(|(tier, _)| tier == name)
    }

    /// Run a native slash command that maps to a driver control. `None`
    /// when `name` is not one; the message is then sent as usual.
    fn local_command(
        &mut self,
        ids: &SendIds,
        name: &str,
        rest: &str,
        msg: &UserMessage,
    ) -> Option<Result<Vec<Effect>, DriverError>> {
        let plain = msg.attachments.is_empty() && msg.mentions.is_empty();
        let message_id = ids.message_id.clone();
        if let Some((_, tier)) = self.tier_commands().into_iter().find(|(n, _)| n == name) {
            if !plain || !rest.is_empty() {
                return Some(Err(DriverError::InvalidDecision(format!(
                    "/{name} takes no arguments."
                ))));
            }
            let current = self
                .settings()
                .into_iter()
                .find(|setting| setting.id == "service_tier")
                .and_then(|setting| setting.current);
            let on = current.as_deref() != Some(tier.id.as_str());
            let value = if on {
                tier.id.as_str()
            } else {
                SERVICE_TIER_DEFAULT
            };
            return Some(self.change_setting("service_tier", value).map(|mut out| {
                let state = if on { "on" } else { "off" };
                out.extend(self.control_done(
                    message_id,
                    Ok(format!("{} is {state} from the next turn.", tier.label)),
                ));
                out
            }));
        }
        match name {
            // Offered, it toggled above; `$fast` still sends a skill.
            "fast" => Some(Err(DriverError::InvalidDecision(format!(
                "Fast is not available for {}.",
                self.next_model().unwrap_or("this model")
            )))),
            "plan" if rest.is_empty() && plain => {
                Some(self.set_mode(Mode::Plan.id()).map(|mut out| {
                    out.extend(self.control_done(message_id, Ok("Plan mode is on.".into())));
                    out
                }))
            }
            "rename" if plain => Some(self.rename(None, Some(message_id), rest)),
            "model" if plain && !rest.is_empty() => {
                let mut words = rest.split_whitespace();
                let model = words.next().unwrap_or_default();
                let effort = words.next();
                Some((|| {
                    // Both checked first: a refused effort stages nothing.
                    if let Some(effort) = effort {
                        if !self.models.iter().any(|m| m.id == model && m.selectable) {
                            return Err(DriverError::InvalidDecision(format!(
                                "Codex does not offer the model {model}"
                            )));
                        }
                        self.check_effort(Some(model), effort)?;
                    }
                    let mut out = self.set_model(model)?;
                    if let Some(effort) = effort {
                        out.extend(self.set_effort(effort)?);
                    }
                    out.extend(
                        self.control_done(
                            message_id,
                            Ok(format!("{model} runs from the next turn.")),
                        ),
                    );
                    Ok(out)
                })())
            }
            "rename" | "model" => Some(Err(DriverError::InvalidDecision(format!(
                "Use /{name} <{}> without attachments or mentions.",
                if name == "rename" { "name" } else { "model" }
            )))),
            _ => NATIVE_EQUIVALENTS
                .iter()
                .find(|(native, _)| *native == name)
                .map(|(_, equivalent)| {
                    Err(DriverError::InvalidDecision(format!(
                        "/{name} is a Codex terminal command. {equivalent}"
                    )))
                })
                .or_else(|| {
                    NOT_IN_PUREPOINT
                        .iter()
                        .find(|(native, _)| *native == name)
                        .map(|(_, reason)| {
                            Err(DriverError::InvalidDecision(format!(
                                "/{name} is a Codex terminal command, not available in PurePoint: {reason}"
                            )))
                        })
                }),
        }
    }

    fn notification(&mut self, method: &str, params: &Value, out: &mut Vec<Effect>) {
        let mut origin = self.origin(params);
        if matches!(origin, Origin::Foreign) && method == "turn/started" {
            let root = str_at(&params["turn"], "rootTurnId");
            if !root.is_empty() && self.native_turn.as_deref() == Some(root) {
                self.adopt(str_at(params, "threadId"), out);
                origin = self.origin(params);
            }
        }
        let parent = match origin {
            Origin::Foreign => return,
            Origin::Main => None,
            Origin::Child(item) => Some(item),
        };
        if parent.is_none() {
            self.activity_from(method, params, out);
        }
        let scope = self.options.id_scope.clone();
        let scope = scope.as_str();
        let delta = |out: &mut Vec<Effect>| {
            let text = str_at(params, "delta");
            if !text.is_empty() {
                out.push(Effect::event(Event::TextDelta {
                    item_id: scoped(scope, str_at(params, "itemId")),
                    text: text.to_owned(),
                }));
            }
        };
        match method {
            "item/started" | "item/completed" => {
                let native = &params["item"];
                if str_at(native, "type") == "subAgentActivity" {
                    self.subagent_activity(native, parent, out);
                    return;
                }
                // Inside review mode the reviewer's raw output (its findings
                // JSON) arrives as an agentMessage Codex never completes; the
                // TUI does not show it, and the review follows as the reply.
                match str_at(native, "type") {
                    "enteredReviewMode" if parent.is_none() => self.reviewing = true,
                    "exitedReviewMode" if parent.is_none() => self.reviewing = false,
                    "agentMessage" if self.reviewing && parent.is_none() => return,
                    _ => {}
                }
                if let Some(mut item) = item(scope, native, method == "item/completed", self.turn())
                {
                    item.parent_item_id = parent;
                    out.push(Effect::event(Event::Item { item }));
                }
            }
            "item/agentMessage/delta"
            | "item/plan/delta"
            | "item/reasoning/summaryTextDelta"
            | "item/reasoning/textDelta"
            | "item/commandExecution/outputDelta" => delta(out),
            // Codex joins finished summary parts with a blank line; stream
            // the same break so the live text matches item/completed.
            "item/reasoning/summaryPartAdded" => {
                if params["summaryIndex"]
                    .as_u64()
                    .is_some_and(|index| index > 0)
                {
                    out.push(Effect::event(Event::TextDelta {
                        item_id: scoped(scope, str_at(params, "itemId")),
                        text: "\n\n".into(),
                    }));
                }
            }
            // Interim output for a running MCP tool; its result replaces it.
            "item/mcpToolCall/progress" => {
                let message = str_at(params, "message");
                if !message.is_empty() {
                    out.push(Effect::event(Event::TextDelta {
                        item_id: scoped(scope, str_at(params, "itemId")),
                        text: format!("{message}\n"),
                    }));
                }
            }
            // An invalidation signal: list the skills again.
            "skills/changed" if parent.is_none() && self.thread_id.is_some() => {
                let cwd = self.options.cwd.clone();
                out.push(self.read(Read::Skills, SESSION_READS[1], json!({"cwds": [cwd]})));
            }
            "hook/started" | "hook/completed" => {
                let run = &params["run"];
                let (status, outcome) = match str_at(run, "status") {
                    "running" => (ItemStatus::Running, None),
                    "completed" => (ItemStatus::Completed, Some(HookOutcome::Success)),
                    "failed" | "blocked" => (ItemStatus::Failed, Some(HookOutcome::Error)),
                    "stopped" => (ItemStatus::Cancelled, Some(HookOutcome::Cancelled)),
                    _ => (ItemStatus::Completed, Some(HookOutcome::Other)),
                };
                let name = Some(str_at(run, "statusMessage"))
                    .filter(|message| !message.is_empty())
                    .or_else(|| str_at(run, "sourcePath").rsplit('/').next())
                    .filter(|name| !name.is_empty())
                    .unwrap_or(str_at(run, "handlerType"));
                let output = run["entries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|entry| str_at(entry, "text"))
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let mut item = Item::new(
                    scoped(scope, &format!("hook-{}", str_at(run, "id"))),
                    self.turn(),
                    status,
                    ItemBody::Hook {
                        event: str_at(run, "eventName").to_owned(),
                        name: name.to_owned(),
                        output,
                        exit_code: None,
                        outcome,
                    },
                );
                item.parent_item_id = parent;
                out.push(Effect::event(Event::Item { item }));
            }
            "serverRequest/resolved" => {
                let id = scoped(scope, &request_key(&params["requestId"]));
                // Resolved without an answer from this client: the turn
                // was stopped, or another client answered.
                if let Some(pending) = self.pending.remove(&id) {
                    out.extend(pending.request.end(None).into_iter().map(Effect::event));
                }
            }
            "warning" => {
                let text = str_at(params, "message");
                if !text.is_empty() && !diagnostic_advisory(text) {
                    self.warnings += 1;
                    let id = scoped(scope, &format!("warning-{}", self.warnings));
                    out.push(self.notice(id, NoticeLevel::Warning, text, parent));
                }
            }
            "guardianWarning" | "configWarning" | "deprecationNotice" => {
                let text = match method {
                    "guardianWarning" => str_at(params, "message").to_owned(),
                    _ => {
                        let summary = str_at(params, "summary").trim_end();
                        match str_at(params, "details") {
                            "" => summary.to_owned(),
                            details => format!("{summary}\n{details}"),
                        }
                    }
                };
                if !text.is_empty() {
                    self.warnings += 1;
                    let id = scoped(scope, &format!("warning-{}", self.warnings));
                    out.push(self.notice(id, NoticeLevel::Warning, &text, parent));
                }
            }
            "turn/diff/updated" if parent.is_none() => {
                // The turn's whole diff so far; it may arrive after the turn.
                let native = str_at(params, "turnId");
                if let Some(turn) = self.ledger.turn_of(native).or_else(|| self.turn()) {
                    let item = Item::new(
                        format!("turn-diff:{turn}"),
                        Some(turn),
                        ItemStatus::Completed,
                        ItemBody::TurnDiff {
                            changes: turn_diff(str_at(params, "diff")),
                        },
                    );
                    out.push(Effect::event(Event::Item { item }));
                }
            }
            "thread/settings/updated" if parent.is_none() => {
                self.thread_settings(&params["threadSettings"], out);
            }
            "thread/goal/updated" if parent.is_none() => {
                if let Some(goal) = params.get("goal").and_then(native_goal) {
                    self.report_goal(goal, out);
                }
            }
            "thread/goal/cleared" if parent.is_none() => {
                self.report_goal(GoalState::default(), out);
            }
            "error" => {
                let text = str_at(&params["error"], "message");
                let retrying = params["willRetry"].as_bool().unwrap_or(false);
                if text.is_empty() {
                    return;
                }
                match self.turn() {
                    // One notice per turn, showing the latest attempt.
                    Some(turn) if retrying => {
                        let id = scoped(scope, &format!("retry-{turn}"));
                        out.push(self.notice(id, NoticeLevel::Warning, text, parent));
                    }
                    _ => {
                        self.warnings += 1;
                        let id = scoped(scope, &format!("error-{}", self.warnings));
                        out.push(self.notice(id, NoticeLevel::Error, text, parent));
                    }
                }
            }
            _ if parent.is_some() => {
                if method == "turn/completed" {
                    let turn = &params["turn"];
                    let status = match str_at(turn, "status") {
                        "completed" => ItemStatus::Completed,
                        "interrupted" => ItemStatus::Cancelled,
                        _ => ItemStatus::Failed,
                    };
                    let at = params["emittedAtMs"].as_i64().or_else(|| {
                        turn["completedAt"]
                            .as_i64()
                            .and_then(|s| s.checked_mul(1000))
                    });
                    self.close_child(str_at(params, "threadId"), status, at, out);
                }
                // A sub-agent's own turn start, usage and plan belong to it.
            }
            "turn/started" => {
                let id = str_at(&params["turn"], "id");
                // A review runs an inner turn whose rootTurnId is the review
                // turn; turn/completed then names the root, so keep it.
                let root = str_at(&params["turn"], "rootTurnId");
                let id = if !root.is_empty() && self.native_turn.as_deref() == Some(root) {
                    root
                } else {
                    id
                };
                if !id.is_empty() {
                    self.native_turn = Some(id.to_owned());
                }
                // A turn Codex opened by itself (a compaction, or a
                // continuation after background work) is still work to show.
                out.extend(self.turns.begin_unsolicited(scope));
                // Codex has registered the turn: a stop can now take effect.
                if let Some((event, _)) = self.turns.acknowledge() {
                    self.finish_queued_start(out);
                    out.push(event);
                }
                if self.turns.interrupting {
                    out.extend(self.interrupt());
                }
            }
            "turn/plan/updated" => {
                let Some(turn_id) = self.turn() else { return };
                let entries = params["plan"]
                    .as_array()
                    .map(|steps| {
                        steps
                            .iter()
                            .map(|s| PlanEntry {
                                text: str_at(s, "step").to_owned(),
                                status: match str_at(s, "status") {
                                    "completed" => PlanStatus::Completed,
                                    "inProgress" => PlanStatus::InProgress,
                                    _ => PlanStatus::Pending,
                                },
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(Effect::event(Event::Item {
                    item: Item::new(
                        format!("plan:{turn_id}"),
                        Some(turn_id),
                        ItemStatus::Completed,
                        ItemBody::Plan { entries },
                    ),
                }));
            }
            "thread/tokenUsage/updated" => {
                out.push(self.session(SessionInfoUpdate {
                    usage: Some(usage(&params["tokenUsage"])),
                    ..Default::default()
                }));
            }
            "account/rateLimits/updated" => self.merge_limits(&params["rateLimits"], out),
            "account/updated" => {
                let mode = str_at(params, "authMode");
                if !mode.is_empty() {
                    out.push(self.session(SessionInfoUpdate {
                        account: Some(Account {
                            label: account_label(mode),
                            plan: plan(str_at(params, "planType")),
                        }),
                        ..Default::default()
                    }));
                }
            }
            "thread/name/updated" => {
                let name = params["threadName"]
                    .as_str()
                    .or_else(|| params["name"].as_str())
                    .unwrap_or("")
                    .trim();
                if !name.is_empty() {
                    out.push(self.session(SessionInfoUpdate {
                        title: Some(name.to_owned()),
                        ..Default::default()
                    }));
                }
            }
            "mcpServer/startupStatus/updated" => {
                let name = str_at(params, "name");
                if name.is_empty() {
                    return;
                }
                let reason = str_at(params, "failureReason").to_ascii_lowercase();
                let status = match str_at(params, "status") {
                    "starting" => McpServerStatus::Pending,
                    "ready" => McpServerStatus::Connected,
                    "failed" if reason.contains("auth") => McpServerStatus::NeedsAuth,
                    "failed" => McpServerStatus::Failed,
                    "cancelled" | "disabled" => McpServerStatus::Disabled,
                    _ => McpServerStatus::Other,
                };
                self.set_mcp(name, status);
                out.push(self.session(SessionInfoUpdate {
                    mcp_servers: Some(self.mcp.clone()),
                    ..Default::default()
                }));
            }
            "model/rerouted" => {
                let to = str_at(params, "toModel");
                if !to.is_empty() {
                    self.model_changed(to.to_owned(), out);
                }
            }
            "turn/completed" => {
                let turn = &params["turn"];
                let native = str_at(turn, "id");
                if self
                    .native_turn
                    .as_deref()
                    .is_some_and(|current| !native.is_empty() && current != native)
                {
                    return;
                }
                self.failure = failure_kind(&turn["error"]["codexErrorInfo"]);
                let (status, error) = match str_at(turn, "status") {
                    "completed" => (TurnStatus::Completed, None),
                    "interrupted" => (TurnStatus::Interrupted, None),
                    _ => {
                        let message = str_at(&turn["error"], "message");
                        (
                            TurnStatus::Failed,
                            Some(if message.is_empty() {
                                "The turn failed.".to_owned()
                            } else {
                                message.to_owned()
                            }),
                        )
                    }
                };
                // Sub-agents still running end with the turn that started them.
                let open: Vec<String> = self
                    .children
                    .iter()
                    .filter(|(_, item)| item.status == ItemStatus::Running)
                    .map(|(thread, _)| thread.clone())
                    .collect();
                let closed = if status == TurnStatus::Completed {
                    ItemStatus::Completed
                } else {
                    ItemStatus::Cancelled
                };
                let at = turn["completedAt"].as_i64().map(|s| s * 1000);
                for thread in open {
                    self.close_child(&thread, closed, at, out);
                }
                self.end_turn(status, error, out);
            }
            _ => {}
        }
    }

    fn server_request(&mut self, method: &str, frame: &Value, out: &mut Vec<Effect>) {
        let rpc_id = frame["id"].clone();
        let params = &frame["params"];
        let option = |id: &str, label: &str, kind| RequestOption {
            id: id.into(),
            label: label.into(),
            kind,
        };
        let approvals = || {
            vec![
                option("accept", "Allow once", OptionKind::AllowOnce),
                option(
                    "acceptForSession",
                    "Allow for this session",
                    OptionKind::AllowSession,
                ),
                option("decline", "Deny", OptionKind::Deny),
                option("cancel", "Deny and stop", OptionKind::Cancel),
            ]
        };
        let reason = str_at(params, "reason");
        let (kind, title, detail, options, questions) = match method {
            "item/commandExecution/requestApproval" => {
                let host = str_at(&params["networkApprovalContext"], "host");
                if host.is_empty() {
                    let command = str_at(params, "command");
                    (
                        RequestKind::Command,
                        "Run a command".to_owned(),
                        command.to_owned(),
                        approvals(),
                        Vec::new(),
                    )
                } else {
                    (
                        RequestKind::Command,
                        "Allow network access".to_owned(),
                        host.to_owned(),
                        approvals(),
                        Vec::new(),
                    )
                }
            }
            "item/fileChange/requestApproval" => (
                RequestKind::FileChange,
                "Edit files".to_owned(),
                String::new(),
                approvals(),
                Vec::new(),
            ),
            "item/tool/requestUserInput" => (
                RequestKind::Question,
                "Question".to_owned(),
                String::new(),
                Vec::new(),
                params["questions"]
                    .as_array()
                    .map(|list| list.iter().map(question).collect())
                    .unwrap_or_default(),
            ),
            "item/permissions/requestApproval" => (
                RequestKind::Tool,
                "Grant extra permissions".to_owned(),
                pretty(&params["permissions"]),
                vec![
                    option("turn", "Allow for this turn", OptionKind::AllowOnce),
                    option(
                        "session",
                        "Allow for this session",
                        OptionKind::AllowSession,
                    ),
                    option("decline", "Deny", OptionKind::Deny),
                ],
                Vec::new(),
            ),
            "mcpServer/elicitation/request" => {
                self.elicitation(rpc_id, params, out);
                return;
            }
            "execCommandApproval" => (
                RequestKind::Command,
                "Run a command".to_owned(),
                params["command"]
                    .as_array()
                    .map(|argv| {
                        argv.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default(),
                legacy_approvals(),
                Vec::new(),
            ),
            "applyPatchApproval" => (
                RequestKind::FileChange,
                "Edit files".to_owned(),
                String::new(),
                legacy_approvals(),
                Vec::new(),
            ),
            _ => {
                out.push(Effect::Write(json!({
                    "id": rpc_id,
                    "error": {"code": -32601, "message": "not supported by this client"},
                })));
                return;
            }
        };
        let item_id = str_at(params, "itemId");
        let request = RuntimeRequest {
            id: scoped(&self.options.id_scope, &request_key(&rpc_id)),
            turn_id: self.turn(),
            item_id: (!item_id.is_empty()).then(|| scoped(&self.options.id_scope, item_id)),
            kind,
            title,
            detail,
            reason: (!reason.is_empty()).then(|| reason.to_owned()),
            options,
            questions,
            status: RequestStatus::Pending,
            server: None,
            url: None,
        };
        self.hold_request(rpc_id, method, params, request, None, out);
    }

    fn hold_request(
        &mut self,
        rpc_id: Value,
        method: &str,
        params: &Value,
        request: RuntimeRequest,
        form: Option<Form>,
        out: &mut Vec<Effect>,
    ) {
        out.push(Effect::event(Event::Request {
            request: request.clone(),
        }));
        self.pending.insert(
            request.id.clone(),
            Pending {
                rpc_id,
                method: method.to_owned(),
                params: params.clone(),
                request,
                form,
            },
        );
    }

    /// An MCP elicitation. Codex asks to run an MCP tool this way
    /// (`_meta.codex_approval_kind: "mcp_tool_call"`, with the scopes it can
    /// remember in `persist`); a server asks for a form or to open a link.
    fn elicitation(&mut self, rpc_id: Value, params: &Value, out: &mut Vec<Effect>) {
        let option = |id: &str, label: &str, kind| RequestOption {
            id: id.into(),
            label: label.into(),
            kind,
        };
        let server = str_at(params, "serverName");
        let message = str_at(params, "message");
        let meta = &params["_meta"];
        let mut form = None;
        let (kind, title, detail, options, questions) =
            if meta["codex_approval_kind"] == "mcp_tool_call" {
                let persist: Vec<&str> = meta["persist"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                let mut options = vec![option("accept", "Allow once", OptionKind::AllowOnce)];
                if persist.contains(&"session") {
                    options.push(option(
                        "accept-session",
                        "Allow for this session",
                        OptionKind::AllowSession,
                    ));
                }
                if persist.contains(&"always") {
                    options.push(option(
                        "accept-always",
                        "Always allow",
                        OptionKind::AllowAlways,
                    ));
                }
                options.push(option("decline", "Deny", OptionKind::Deny));
                options.push(option("cancel", "Deny and stop", OptionKind::Cancel));
                let tool = str_at(meta, "tool_name");
                let arguments = &meta["tool_params"];
                let has_arguments = arguments.as_object().is_some_and(|args| !args.is_empty());
                (
                    RequestKind::Tool,
                    if tool.is_empty() {
                        format!("Run a {server} tool")
                    } else {
                        format!("Run the {server} tool {tool}")
                    },
                    if has_arguments {
                        pretty(arguments)
                    } else {
                        message.to_owned()
                    },
                    options,
                    Vec::new(),
                )
            } else if params["mode"] == "url" {
                (
                    RequestKind::Tool,
                    format!("{server} asks you to open a link"),
                    message.to_owned(),
                    vec![
                        option("accept", "Done", OptionKind::AllowOnce),
                        option("decline", "Decline", OptionKind::Deny),
                        option("cancel", "Cancel", OptionKind::Cancel),
                    ],
                    Vec::new(),
                )
            } else if let Some(parsed) = Form::parse(params) {
                let questions = parsed.questions();
                form = Some(parsed);
                (
                    RequestKind::Question,
                    message.to_owned(),
                    String::new(),
                    Vec::new(),
                    questions,
                )
            } else {
                // A form the question cards cannot hold: it can only be declined.
                (
                    RequestKind::Tool,
                    format!("{server} is asking for input"),
                    message.to_owned(),
                    vec![
                        option("decline", "Decline", OptionKind::Deny),
                        option("cancel", "Cancel", OptionKind::Cancel),
                    ],
                    Vec::new(),
                )
            };
        let request = RuntimeRequest {
            id: scoped(&self.options.id_scope, &request_key(&rpc_id)),
            turn_id: self.turn(),
            item_id: None,
            kind,
            title,
            detail,
            reason: None,
            options,
            questions,
            status: RequestStatus::Pending,
            server: (!server.is_empty()).then(|| server.to_owned()),
            url: Some(str_at(params, "url"))
                .filter(|url| params["mode"] == "url" && !url.is_empty())
                .map(str::to_owned),
        };
        self.hold_request(
            rpc_id,
            "mcpServer/elicitation/request",
            params,
            request,
            form,
            out,
        );
    }
}

impl Waiting {
    fn unqueued(&self) -> Option<Effect> {
        self.tracked.then(|| {
            Effect::event(Event::Unqueued {
                id: self.ids.message_id.clone(),
            })
        })
    }

    fn message(&self) -> &UserMessage {
        match &self.work {
            Work::Message { message, .. }
            | Work::Review { message, .. }
            | Work::Goal { message, .. }
            | Work::Compact(message) => message,
        }
    }

    fn item(&self) -> Item {
        let review = match &self.work {
            Work::Review { target, .. } => review_of(target),
            _ => None,
        };
        user_item(
            &self.ids.message_id,
            Some(self.ids.turn_id.clone()),
            self.message(),
            review,
        )
    }
}

/// The person's message as shown. An image sent alone shows its file name.
fn user_item(
    id: &str,
    turn_id: Option<String>,
    msg: &UserMessage,
    review: Option<ReviewTarget>,
) -> Item {
    let text = if msg.text.trim().is_empty() {
        msg.attachments
            .iter()
            .map(|a| a.path.rsplit('/').next().unwrap_or(&a.path))
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        msg.text.clone()
    };
    let mut item = Item::new(
        id,
        turn_id,
        ItemStatus::Completed,
        ItemBody::UserMessage {
            text,
            attachments: (!msg.attachments.is_empty()).then(|| msg.attachments.clone()),
            mentions: (!msg.mentions.is_empty()).then(|| msg.mentions.clone()),
            rewind: None,
            review,
        },
    );
    item.sender.clone_from(&msg.sender);
    item
}

fn failed(turn_id: String, error: &str) -> Effect {
    Effect::event(Event::TurnEnded {
        stop_reason: None,
        ended_at_ms: None,
        failure: None,
        retry_at_ms: None,
        turn_id,
        status: TurnStatus::Failed,
        error: Some(error.to_owned()),
        usage: None,
    })
}

impl Driver for CodexDriver {
    fn kind(&self) -> DriverKind {
        DriverKind::Codex
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            streaming: true,
            interrupt: true,
            approvals: true,
            questions: true,
            resume: true,
            list_sessions: true,
            set_model: true,
            set_mode: true,
            // The effort control is the current model's own list.
            set_effort: !self.effort_options().is_empty(),
            attachments: self.takes_images(),
            steer: true,
            native_follow_up: true,
            compact: true,
            cost: false,
            // thread/revert; Codex has no way back from it (no redo).
            rewind: true,
            implement_plan: true,
            review_targets: true,
            rename: true,
            fork: true,
            ..Default::default()
        }
    }

    fn launch_args(&self) -> Vec<String> {
        Vec::new()
    }

    fn start(&mut self) -> Vec<Effect> {
        // `collaborationMode` (Plan) and the per-turn settings this driver
        // sends are experimental fields: Codex ignores them without this.
        let params = json!({
            "clientInfo": self.client_info,
            "capabilities": {"experimentalApi": true},
        });
        if let Some(refused) = super::ToolGate::refused(DriverKind::Codex, &self.options) {
            let mut out = vec![Effect::event(Event::Thread {
                thread: self.thread.clone(),
            })];
            self.open_failed(refused, &mut out);
            return out;
        }
        vec![
            Effect::event(Event::Thread {
                thread: self.thread.clone(),
            }),
            self.call(Call::Initialize, "initialize", params),
        ]
    }

    fn starting(&self) -> bool {
        !self.initialized
            || self.calls.values().any(|call| {
                matches!(
                    call,
                    Call::McpNames
                        | Call::OpenThread
                        | Call::VerifyResumeScope
                        | Call::PersistFresh
                        | Call::ProbeSandbox { .. }
                )
            })
    }

    fn activate(&mut self) -> Vec<Effect> {
        if !std::mem::take(&mut self.options.restore_only) || !self.initialized {
            return Vec::new();
        }
        if self.options.resume.is_none() {
            return vec![self.begin_open()];
        }
        if self.options.permission == PermissionMode::Plan && self.options.codex_sandbox.is_none() {
            // Automatic recovery may only resume the saved thread. Restore
            // this policy when there is explicit work and a probe is allowed.
            return vec![self.probe_sandbox(false)];
        }
        Vec::new()
    }

    fn handle(&mut self, frame: &Value) -> Vec<Effect> {
        let mut out = Vec::new();
        self.frame_at_ms = frame["emittedAtMs"].as_i64();
        match (frame.get("method").and_then(Value::as_str), frame.get("id")) {
            (Some(method), Some(_)) => self.server_request(method, frame, &mut out),
            (Some(method), None) => self.notification(method, &frame["params"], &mut out),
            (None, Some(_)) => self.response(frame, &mut out),
            (None, None) => {}
        }
        self.track(&mut out);
        out
    }

    fn send(&mut self, ids: SendIds, text: &str) -> Result<Vec<Effect>, DriverError> {
        self.send_with_ids(
            ids,
            &UserMessage {
                text: text.to_owned(),
                ..Default::default()
            },
        )
    }

    fn send_message(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_prepared(ids, message, &[])
    }

    fn send_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_with_paths(ids, message, private_paths(message, attachments)?)
    }

    fn can_follow_up(&self, message: &UserMessage) -> bool {
        !message.text.trim_start().starts_with(['/', '!']) && self.can_steer(message)
    }

    fn can_steer(&self, message: &UserMessage) -> bool {
        self.steer_target().is_some()
            && !message.text.trim_start().starts_with('!')
            && slash_command(&message.text)
                .0
                .is_none_or(|name| name.contains('/'))
            && (message.attachments.is_empty() || self.takes_images())
    }

    fn follow_up_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Option<Vec<Effect>>, DriverError> {
        if !self.can_follow_up(message) {
            return Ok(None);
        }
        self.steer_prepared(ids, message, attachments)
    }

    fn steer_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Option<Vec<Effect>>, DriverError> {
        let Some(target) = self.steer_target().filter(|_| self.can_steer(message)) else {
            return Ok(None);
        };
        let waiting = Waiting {
            ids,
            work: Work::Message {
                message: message.clone(),
                paths: private_paths(message, attachments)?,
                mode: None,
            },
            tracked: true,
        };
        Ok(Some(vec![self.steer_rpc(waiting, target, true)]))
    }

    fn abandon_steer(&mut self, message_id: &str) {
        self.calls.retain(|_, call| {
            !matches!(
                call, Call::Steer { waiting, host_fallback: true, .. }
                    if waiting.ids.message_id == message_id
            )
        });
    }

    fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        CodexDriver::set_model(self, model)
    }
    fn set_listed_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        if self.models_read {
            self.set_model(model)
        } else {
            Ok(self.select_model(model))
        }
    }
    fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        CodexDriver::set_mode(self, mode)
    }
    fn set_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        CodexDriver::set_effort(self, effort)
    }
    fn send_now(&mut self, id: &str) -> Result<Vec<Effect>, DriverError> {
        let mut out = CodexDriver::send_now(self, id)?;
        self.track(&mut out);
        Ok(out)
    }
    fn cancel_queued(&mut self, id: &str) -> Result<Vec<Effect>, DriverError> {
        let mut out = CodexDriver::cancel_queued(self, id)?;
        self.track(&mut out);
        Ok(out)
    }
    fn compact(&mut self) -> Result<Vec<Effect>, DriverError> {
        let mut out = CodexDriver::compact(self);
        self.track(&mut out);
        Ok(out)
    }

    fn set_setting(&mut self, id: &str, value: &str) -> Result<Vec<Effect>, DriverError> {
        self.change_setting(id, value)
    }

    fn action(
        &mut self,
        token: ActionToken,
        action: &ConversationAction,
    ) -> Result<Vec<Effect>, DriverError> {
        match action {
            ConversationAction::Rewind { item_id, option_id } => {
                self.rewind(token, item_id, option_id)
            }
            ConversationAction::ImplementPlan { item_id } => self.implement_plan(token, item_id),
            ConversationAction::Review { target } => self.review(token, target),
            ConversationAction::Rename { title } => self.rename(Some(token), None, title),
            ConversationAction::Fork { at_item_id } => self.fork(token, at_item_id.as_deref()),
            _ => Err(DriverError::Unsupported("this action")),
        }
    }

    fn interrupt(&mut self) -> Vec<Effect> {
        if self.turns.current().is_none() {
            return Vec::new();
        }
        self.turns.interrupting = true;
        // Held until Codex reports the turn started: a stop sent before
        // that can be ignored.
        if !self.turns.acknowledged() {
            return Vec::new();
        }
        let (Some(thread_id), Some(turn_id)) = (self.thread_id.clone(), self.native_turn.clone())
        else {
            return Vec::new();
        };
        if self.interrupt_sent {
            return Vec::new();
        }
        self.interrupt_sent = true;
        vec![self.call(
            Call::Other,
            "turn/interrupt",
            json!({"threadId": thread_id, "turnId": turn_id}),
        )]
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
        let chosen = decision.option_id.as_deref();
        let known = |id: &str| pending.request.options.iter().any(|o| o.id == id);
        let option = || match chosen {
            Some(id) if known(id) => Ok(id),
            other => Err(DriverError::InvalidDecision(format!(
                "request {request_id} has no option {other:?}"
            ))),
        };
        let result = match pending.method.as_str() {
            "item/tool/requestUserInput" => {
                let answers: serde_json::Map<String, Value> = pending
                    .request
                    .questions
                    .iter()
                    .map(|q| {
                        let chosen = decision
                            .answers
                            .get(&q.id)
                            .cloned()
                            .or_else(|| decision.text.clone().map(|t| vec![t]))
                            .unwrap_or_default();
                        (q.id.clone(), json!({"answers": chosen}))
                    })
                    .collect();
                json!({"answers": answers})
            }
            "item/permissions/requestApproval" => match option()? {
                "decline" => json!({"permissions": {}}),
                scope => json!({"permissions": pending.params["permissions"], "scope": scope}),
            },
            "mcpServer/elicitation/request" => match (&pending.form, chosen) {
                (Some(_), Some(action @ ("decline" | "cancel"))) => {
                    json!({"action": action, "content": null})
                }
                (Some(form), _) => form.answer(decision)?,
                (None, _) => match option()? {
                    "accept-session" => {
                        json!({"action": "accept", "content": null, "_meta": {"persist": "session"}})
                    }
                    "accept-always" => {
                        json!({"action": "accept", "content": null, "_meta": {"persist": "always"}})
                    }
                    action => json!({"action": action, "content": null}),
                },
            },
            "execCommandApproval" | "applyPatchApproval" => match option()? {
                "denied" => json!({"decision": {"denied": {
                    "rejection": decision.text.clone().unwrap_or_default(),
                }}}),
                other => json!({"decision": other}),
            },
            _ => json!({"decision": option()?}),
        };
        let pending = self.pending.remove(request_id).expect("checked above");
        let mut out = vec![Effect::Write(
            json!({"id": pending.rpc_id, "result": result}),
        )];
        // Codex gets the answer; the transcript keeps only that a secret
        // question (`isSecret`) was answered: `end` masks it.
        out.extend(
            pending
                .request
                .end(Some(decision))
                .into_iter()
                .map(Effect::event),
        );
        // The answered question belongs to its turn: rewind and fork find it.
        self.track(&mut out);
        Ok(out)
    }

    fn closed(&mut self, exit_code: Option<i32>) -> Vec<Effect> {
        let mut out = Vec::new();
        self.thread_id = None;
        let error = match exit_code {
            Some(code) => format!("Codex exited with code {code}"),
            None => "Codex exited".into(),
        };
        self.open_error = Some(error.clone());
        for (_, call) in self.calls.drain() {
            if let Call::Steer {
                waiting,
                host_fallback: false,
                ..
            } = call
            {
                self.waiting.push_front(*waiting);
            }
        }
        if self.turns.current().is_some() {
            self.end_turn(TurnStatus::Failed, Some(error), &mut out);
        } else {
            self.pump(&mut out);
        }
        out
    }

    fn busy(&self) -> bool {
        self.turns.busy()
            || !self.waiting.is_empty()
            || self.unsent.is_some()
            || self.compact_held
            || self.compacting
            || self.steering()
            || self.in_flight_settings().is_some()
            || self.calls.values().any(|call| {
                matches!(
                    call,
                    Call::Goal {
                        message_id: Some(_),
                        ..
                    }
                )
            })
    }

    fn broken(&self) -> bool {
        self.open_error.is_some()
    }

    fn session_opened(&self) -> bool {
        self.thread_id.is_some()
            && !self
                .calls
                .values()
                .any(|call| matches!(call, Call::History | Call::PersistFresh))
    }

    fn native_cwd(&self) -> Option<&str> {
        self.native_cwd.as_deref()
    }

    fn list_sessions(&mut self, request_id: String) -> Result<Vec<Effect>, DriverError> {
        let cwd = self.options.cwd.clone();
        Ok(vec![self.call(
            Call::ListSessions(request_id),
            "thread/list",
            json!({
                "cwd": cwd, "limit": 100,
            }),
        )])
    }
}

/// A reasoning effort's label: the agent's token, capitalised per segment
/// (`xhigh` → "Xhigh"), the way OpenCode names its own options.
fn effort_label(id: &str) -> String {
    id.split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn private_paths(
    message: &UserMessage,
    attachments: &[PreparedAttachment],
) -> Result<Vec<String>, DriverError> {
    if message.attachments.len() != attachments.len() {
        return Err(DriverError::InvalidDecision(
            "attachment content is missing".into(),
        ));
    }
    attachments
        .iter()
        .map(|attachment| match attachment {
            PreparedAttachment::PrivatePath(path) => Ok(path.clone()),
            _ => Err(DriverError::InvalidDecision(
                "attachment needs a private local path".into(),
            )),
        })
        .collect()
}

fn diagnostic_advisory(text: &str) -> bool {
    // The frame trace retains these local log-write advisories.
    if matches!(
        text,
        "Codex couldn't save diagnostic logs to its local database. Use /feedback with logs included before closing Codex, or run `codex doctor` for diagnostics."
            | "Codex couldn't save diagnostic logs to its local database. Run `codex doctor` for diagnostics."
    ) {
        return true;
    }

    // Codex already loaded these instructions. Project-file truncation and
    // other warnings still reach the chat.
    let Some((bytes, budget)) = text
        .strip_prefix("Combined user instructions use ")
        .and_then(|text| text.split_once(" bytes, above the "))
        .and_then(|(bytes, rest)| {
            rest.strip_suffix("-byte `project_doc_max_bytes` setting. The total includes global and thread instructions. The limit applies only to project files.")
                .map(|budget| (bytes, budget))
        })
    else {
        return false;
    };
    matches!((bytes.parse::<usize>(), budget.parse::<usize>()), (Ok(bytes), Ok(budget)) if bytes > budget && budget > 0)
}

/// The contract's form of a `review/start` target.
fn review_of(target: &Value) -> Option<ReviewTarget> {
    let text = |key: &str| target[key].as_str().map(str::to_owned);
    Some(match target["type"].as_str()? {
        "uncommittedChanges" => ReviewTarget::Uncommitted,
        "baseBranch" => ReviewTarget::BaseBranch {
            branch: text("branch")?,
        },
        "commit" => ReviewTarget::Commit {
            sha: text("sha")?,
            title: text("title"),
        },
        "custom" => ReviewTarget::Custom {
            instructions: text("instructions")?,
        },
        _ => return None,
    })
}

/// The `review/start` target for `/review [arguments]`, as the TUI's review
/// presets choose it: nothing reviews the uncommitted changes, `base
/// <branch>` the changes against a branch, `commit <sha> [title]` one commit,
/// and anything else is custom instructions.
fn review_target(arguments: Option<&str>) -> Value {
    let arguments = arguments.map(str::trim).unwrap_or("");
    if arguments.is_empty() {
        return json!({"type": "uncommittedChanges"});
    }
    let (word, rest) = arguments
        .split_once(char::is_whitespace)
        .map(|(word, rest)| (word, rest.trim()))
        .unwrap_or((arguments, ""));
    let (name, rest_name) = rest
        .split_once(char::is_whitespace)
        .map(|(name, rest)| (name, rest.trim()))
        .unwrap_or((rest, ""));
    match word.trim_start_matches("--") {
        "base" | "branch" if !name.is_empty() && rest_name.is_empty() => {
            json!({"type": "baseBranch", "branch": name})
        }
        "commit" if !name.is_empty() && name.chars().all(|c| c.is_ascii_hexdigit()) => {
            let mut target = json!({"type": "commit", "sha": name});
            if !rest_name.is_empty() {
                target["title"] = rest_name.into();
            }
            target
        }
        "uncommitted" if rest.is_empty() => json!({"type": "uncommittedChanges"}),
        _ => json!({"type": "custom", "instructions": arguments}),
    }
}

/// One entry per thread id, the most recently updated, where it first
/// appears. After `thread/revert` Codex 0.173 lists both the new rollout and
/// the stale one under the same id.
fn latest_per_thread<'a>(threads: impl Iterator<Item = &'a Value>) -> Vec<&'a Value> {
    let mut kept: Vec<&Value> = Vec::new();
    for thread in threads {
        match kept.iter_mut().find(|seen| seen["id"] == thread["id"]) {
            Some(seen) if thread["updatedAt"].as_i64() > seen["updatedAt"].as_i64() => {
                *seen = thread;
            }
            Some(_) => {}
            None => kept.push(thread),
        }
    }
    kept
}

fn id_key(id: &Value) -> Option<String> {
    match id {
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// What to call the sign-in: never the email.
fn account_label(kind: &str) -> String {
    match kind {
        "chatgpt" => "ChatGPT".into(),
        "apiKey" | "apikey" => "API key".into(),
        "" => "Codex".into(),
        other => other.to_owned(),
    }
}

fn plan(plan: &str) -> Option<String> {
    (!plan.is_empty()).then(|| plan.to_owned())
}

/// Codex's token breakdown. Its input count includes cached input, which is
/// counted apart here.
fn token_counts(value: &Value) -> TokenCounts {
    let n = |key: &str| value[key].as_u64().unwrap_or(0);
    TokenCounts {
        input_tokens: n("inputTokens").saturating_sub(n("cachedInputTokens")),
        output_tokens: n("outputTokens"),
        cache_read_tokens: n("cachedInputTokens"),
        cache_write_tokens: n("cacheWriteInputTokens"),
        reasoning_tokens: n("reasoningOutputTokens"),
    }
}

fn usage(token_usage: &Value) -> Usage {
    let last = &token_usage["last"];
    let context_used = last["totalTokens"].as_u64().unwrap_or_else(|| {
        last["inputTokens"].as_u64().unwrap_or(0) + last["outputTokens"].as_u64().unwrap_or(0)
    });
    Usage {
        total: token_usage["total"]
            .is_object()
            .then(|| token_counts(&token_usage["total"])),
        last: last.is_object().then(|| token_counts(last)),
        context_used,
        context_window: token_usage["modelContextWindow"].as_u64(),
        // Codex's app-server does not report where it compacts: the limit
        // follows the model's full window, its config and scope, none of
        // which it sends, so it is left unknown rather than estimated.
        compact_at: None,
        cost: None,
    }
}

/// One Codex usage window as last reported (`RateLimitWindow`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct LimitWindow {
    used_percent: f64,
    window_mins: Option<i64>,
    resets_at_ms: Option<i64>,
}

impl LimitWindow {
    fn parse(window: &Value) -> Option<Self> {
        Some(Self {
            used_percent: window["usedPercent"].as_f64()?,
            window_mins: window["windowDurationMins"].as_i64(),
            resets_at_ms: window["resetsAt"]
                .as_i64()
                .and_then(|s| s.checked_mul(1000)),
        })
    }
}

/// The account's own (`codex`) usage limit, merged from Codex's sparse
/// updates: a window Codex leaves null keeps its last value, and a snapshot
/// for another bucket (`premium`, …) is not this account's limit.
#[derive(Debug, Clone, Default, PartialEq)]
struct Limits {
    primary: Option<LimitWindow>,
    secondary: Option<LimitWindow>,
    reached: bool,
}

impl Limits {
    /// Merge one `RateLimitSnapshot`; false when it was not this account's.
    fn merge(&mut self, snapshot: &Value) -> bool {
        if !snapshot.is_object() {
            return false;
        }
        let id = str_at(snapshot, "limitId");
        if !id.is_empty() && id != "codex" {
            return false;
        }
        let primary = LimitWindow::parse(&snapshot["primary"]);
        let secondary = LimitWindow::parse(&snapshot["secondary"]);
        let reached = !snapshot["rateLimitReachedType"].is_null();
        if primary.is_some() || secondary.is_some() || reached {
            // A fresh reading says whether the limit is reached now.
            self.reached = reached;
        }
        self.primary = primary.or(self.primary);
        self.secondary = secondary.or(self.secondary);
        true
    }

    /// The fullest window decides the status and the reset time.
    fn rate_limit(&self) -> Option<RateLimit> {
        let fullest = [self.primary, self.secondary]
            .into_iter()
            .flatten()
            .max_by(|a, b| a.used_percent.total_cmp(&b.used_percent));
        if fullest.is_none() && !self.reached {
            return None;
        }
        let utilization = fullest.map(|w| (w.used_percent / 100.0).clamp(0.0, 1.0));
        Some(RateLimit {
            status: RateLimitStatus::derive(
                self.reached.then_some(RateLimitStatus::Limited),
                utilization,
            ),
            utilization,
            resets_at_ms: fullest.and_then(|w| w.resets_at_ms),
        })
    }

    /// Both windows, each with its own status. A reached limit marks the
    /// fullest window limited.
    fn windows(&self) -> Vec<RateLimitWindow> {
        let fullest = [self.primary, self.secondary]
            .into_iter()
            .flatten()
            .map(|w| w.used_percent)
            .max_by(f64::total_cmp);
        [("primary", self.primary), ("secondary", self.secondary)]
            .into_iter()
            .filter_map(|(id, window)| {
                let window = window?;
                let reported = (self.reached && Some(window.used_percent) == fullest)
                    .then_some(RateLimitStatus::Limited);
                let mut shown = RateLimitWindow::new(
                    id,
                    window_label(window.window_mins, id),
                    reported,
                    Some((window.used_percent / 100.0).clamp(0.0, 1.0)),
                );
                shown.resets_at_ms = window.resets_at_ms;
                shown.window_minutes = window.window_mins.and_then(|m| u64::try_from(m).ok());
                Some(shown)
            })
            .collect()
    }
}

/// "5-hour limit", "Weekly limit", … from a window's length.
fn window_label(minutes: Option<i64>, id: &str) -> String {
    match minutes {
        Some(10080) => "Weekly limit".into(),
        Some(m) if m > 0 && m % 1440 == 0 => format!("{}-day limit", m / 1440),
        Some(m) if m > 0 && m % 60 == 0 => format!("{}-hour limit", m / 60),
        Some(m) if m > 0 => format!("{m}-minute limit"),
        _ if id == "primary" => "Usage limit".into(),
        _ => "Secondary usage limit".into(),
    }
}

/// The attempt and the most attempts in Codex's "Reconnecting... 2/5".
fn retry_count(message: &str) -> (Option<u32>, Option<u32>) {
    let counts = message.split_whitespace().rev().find_map(|word| {
        let (attempt, max) = word.split_once('/')?;
        Some((attempt.parse().ok()?, max.parse().ok()?))
    });
    match counts {
        Some((attempt, max)) => (Some(attempt), Some(max)),
        None => (None, None),
    }
}

/// Codex's error kind is a bare name, or an object keyed by the name.
fn failure_kind(info: &Value) -> Option<FailureKind> {
    let name = match info {
        Value::String(name) => name.as_str(),
        Value::Object(map) => {
            let unauthorized = map
                .values()
                .any(|detail| detail["httpStatusCode"].as_i64() == Some(401));
            if unauthorized {
                return Some(FailureKind::Auth);
            }
            map.keys().next().map(String::as_str)?
        }
        _ => return None,
    };
    Some(match name {
        "usageLimitExceeded"
        | "rateLimitExceeded"
        | "sessionBudgetExceeded"
        | "apiKeySpendLimitExceeded"
        | "projectSpendLimitExceeded"
        | "organizationSpendLimitExceeded" => FailureKind::UsageLimit,
        "unauthorized" => FailureKind::Auth,
        _ => FailureKind::Other,
    })
}

fn request_key(rpc_id: &Value) -> String {
    match rpc_id {
        Value::String(s) => format!("rpc-{s}"),
        other => format!("rpc-{other}"),
    }
}

fn legacy_approvals() -> Vec<RequestOption> {
    [
        ("approved", "Allow once", OptionKind::AllowOnce),
        (
            "approved_for_session",
            "Allow for this session",
            OptionKind::AllowSession,
        ),
        ("denied", "Deny", OptionKind::Deny),
        ("abort", "Deny and stop", OptionKind::Cancel),
    ]
    .into_iter()
    .map(|(id, label, kind)| RequestOption {
        id: id.into(),
        label: label.into(),
        kind,
    })
    .collect()
}

/// What a secret answer shows as in the transcript.
fn question(q: &Value) -> Question {
    Question {
        id: str_at(q, "id").to_owned(),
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
        multi_select: false,
        allow_custom: q["isOther"].as_bool().unwrap_or(false)
            || q["options"].as_array().is_none_or(Vec::is_empty),
        secret: q["isSecret"].as_bool().unwrap_or(false),
    }
}

fn lines(value: &Value) -> String {
    value
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("\n\n")
        })
        .unwrap_or_default()
}

/// One change of a `fileChange` item. A new or deleted file carries its
/// content; a modified one a unified diff with `@@` hunk headers.
fn file_change(change: &Value) -> FileChange {
    let kind = match str_at(&change["kind"], "type") {
        "add" => FileChangeKind::Add,
        "delete" => FileChangeKind::Delete,
        _ => FileChangeKind::Modify,
    };
    let raw = str_at(change, "diff");
    let hunks = match kind {
        FileChangeKind::Modify => parse_hunks(raw),
        FileChangeKind::Add | FileChangeKind::Delete
            if raw.contains("\n@@ ") || raw.starts_with("@@ ") =>
        {
            parse_hunks(raw)
        }
        FileChangeKind::Add => whole_file(raw, '+'),
        FileChangeKind::Delete => whole_file(raw, '-'),
    };
    let diff = if hunks.is_empty() {
        raw.to_owned()
    } else {
        hunks
            .iter()
            .flat_map(|h| h.lines.iter())
            .map(|l| format!("{l}\n"))
            .collect()
    };
    FileChange {
        path: str_at(change, "path").to_owned(),
        kind,
        diff,
        hunks,
        diagnostics: Vec::new(),
    }
}

/// A whole file added (`+`) or removed (`-`) as one hunk.
fn whole_file(content: &str, mark: char) -> Vec<Hunk> {
    let lines: Vec<String> = content.lines().map(|l| format!("{mark}{l}")).collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let n = lines.len() as u32;
    let (old, new) = if mark == '+' {
        ((0, 0), (1, n))
    } else {
        ((1, n), (0, 0))
    };
    vec![Hunk {
        old_start: old.0,
        old_lines: old.1,
        new_start: new.0,
        new_lines: new.1,
        lines,
    }]
}

/// Each file of a turn's git diff (`turn/diff/updated`), split at its
/// `diff --git` header so one file's headers stay out of another's hunks.
/// A path as git prints it: C-quoted (`"caf\303\251"`) when it holds
/// unusual bytes, and followed by a tab when it holds a space.
fn git_path(raw: &str) -> String {
    let raw = raw.strip_suffix('\t').unwrap_or(raw);
    let Some(quoted) = raw
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return raw.to_owned();
    };
    let mut bytes = Vec::with_capacity(quoted.len());
    let mut chars = quoted.bytes().peekable();
    while let Some(byte) = chars.next() {
        if byte != b'\\' {
            bytes.push(byte);
            continue;
        }
        match chars.next() {
            Some(digit @ b'0'..=b'7') => {
                let mut value = u32::from(digit - b'0');
                for _ in 0..2 {
                    match chars.peek() {
                        Some(next @ b'0'..=b'7') => {
                            value = value * 8 + u32::from(next - b'0');
                            chars.next();
                        }
                        _ => break,
                    }
                }
                bytes.push(value as u8);
            }
            Some(b'n') => bytes.push(b'\n'),
            Some(b't') => bytes.push(b'\t'),
            Some(b'r') => bytes.push(b'\r'),
            Some(b'a') => bytes.push(0x07),
            Some(b'b') => bytes.push(0x08),
            Some(b'f') => bytes.push(0x0c),
            Some(b'v') => bytes.push(0x0b),
            Some(other) => bytes.push(other),
            None => bytes.push(b'\\'),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn turn_diff(diff: &str) -> Vec<FileChange> {
    let mut sections: Vec<Vec<&str>> = Vec::new();
    for line in diff.lines() {
        if line.starts_with("diff --git ") || sections.is_empty() {
            sections.push(Vec::new());
        }
        sections.last_mut().expect("pushed above").push(line);
    }
    sections
        .into_iter()
        .filter_map(|lines| {
            let body_at = lines
                .iter()
                .position(|line| line.starts_with("@@ "))
                .unwrap_or(lines.len());
            let header = &lines[..body_at];
            let side = |path: String| {
                path.strip_prefix("a/")
                    .or_else(|| path.strip_prefix("b/"))
                    .map(str::to_owned)
                    .unwrap_or(path)
            };
            let path_after = |prefix: &str| {
                header.iter().find_map(|line| {
                    let path = git_path(line.strip_prefix(prefix)?);
                    (path != "/dev/null").then(|| side(path))
                })
            };
            let path = path_after("+++ ")
                .or_else(|| path_after("--- "))
                .or_else(|| {
                    let names = header.first()?.strip_prefix("diff --git ")?;
                    let new = match names.rfind(" \"b/") {
                        Some(at) if names.ends_with('"') => &names[at + 1..],
                        _ => &names[names.rfind(" b/")? + 1..],
                    };
                    Some(side(git_path(new)))
                })?;
            let kind = if header.iter().any(|l| l.starts_with("new file mode")) {
                FileChangeKind::Add
            } else if header.iter().any(|l| l.starts_with("deleted file mode")) {
                FileChangeKind::Delete
            } else {
                FileChangeKind::Modify
            };
            let hunks = parse_hunks(&lines[body_at..].join("\n"));
            let diff = hunks
                .iter()
                .flat_map(|h| h.lines.iter())
                .map(|l| format!("{l}\n"))
                .collect();
            Some(FileChange {
                path,
                kind,
                diff,
                hunks,
                diagnostics: Vec::new(),
            })
        })
        .collect()
}

/// The hunks of a unified diff, from each `@@ -a,b +c,d @@` header.
pub(super) fn parse_hunks(diff: &str) -> Vec<Hunk> {
    let mut hunks: Vec<Hunk> = Vec::new();
    for line in diff.lines() {
        if let Some(header) = line.strip_prefix("@@ ") {
            let Some((ranges, _)) = header.split_once(" @@") else {
                continue;
            };
            let mut parts = ranges.split_whitespace();
            let range = |part: Option<&str>, sign: char| -> Option<(u32, u32)> {
                let part = part?.strip_prefix(sign)?;
                let (start, count) = match part.split_once(',') {
                    Some((s, c)) => (s.parse().ok()?, c.parse().ok()?),
                    None => (part.parse().ok()?, 1),
                };
                Some((start, count))
            };
            let (Some(old), Some(new)) = (range(parts.next(), '-'), range(parts.next(), '+'))
            else {
                continue;
            };
            hunks.push(Hunk {
                old_start: old.0,
                old_lines: old.1,
                new_start: new.0,
                new_lines: new.1,
                lines: Vec::new(),
            });
        } else if let Some(hunk) = hunks.last_mut()
            && (line.starts_with('+') || line.starts_with('-') || line.starts_with(' '))
        {
            hunk.lines.push(line.to_owned());
        } else if let Some(hunk) = hunks.last_mut()
            && line.is_empty()
        {
            // An empty context line whose leading space was trimmed.
            hunk.lines.push(" ".to_owned());
        }
    }
    hunks
}

/// Map one Codex thread item. `None` for items the conversation does not show.
fn history_items<'a>(scope: &str, turns: impl IntoIterator<Item = &'a Value>) -> Vec<Item> {
    let mut out = Vec::new();
    for turn in turns {
        let turn_id = scoped(scope, str_at(turn, "id"));
        for native in turn["items"].as_array().into_iter().flatten() {
            if native["type"] == "userMessage" {
                let parts = native["content"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                // Codex stores the separate host context input alongside
                // the visible text. Keep literal text, including a sole part
                // that happens to begin with the marker.
                let visible = match parts.split_last() {
                    Some((last, visible))
                        if !visible.is_empty()
                            && str_at(last, "text")
                                .strip_prefix(SENDER_CONTEXT_PREFIX)
                                .is_some_and(|json| {
                                    serde_json::from_str::<Sender>(json).is_ok()
                                }) =>
                    {
                        visible
                    }
                    _ => parts,
                };
                let text = visible
                    .iter()
                    .filter_map(|part| part["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                out.push(Item::new(
                    scoped(scope, str_at(native, "id")),
                    Some(turn_id.clone()),
                    ItemStatus::Completed,
                    ItemBody::UserMessage {
                        text,
                        attachments: None,
                        mentions: None,
                        rewind: None,
                        review: None,
                    },
                ));
            } else if let Some(item) = item(scope, native, true, Some(turn_id.clone())) {
                out.push(item);
            }
        }
    }
    out
}

fn item(scope: &str, native: &Value, completed: bool, turn_id: Option<String>) -> Option<Item> {
    let id = str_at(native, "id");
    if id.is_empty() {
        return None;
    }
    let lifecycle = if completed {
        ItemStatus::Completed
    } else {
        ItemStatus::Running
    };
    let own_status = match str_at(native, "status") {
        "inProgress" => Some(ItemStatus::Running),
        "completed" => Some(ItemStatus::Completed),
        "failed" => Some(ItemStatus::Failed),
        "declined" => Some(ItemStatus::Cancelled),
        _ => None,
    };
    let tool = |name: &str, category, title: &str, input: String, output: String| ItemBody::Tool {
        name: name.to_owned(),
        category,
        title: title.to_owned(),
        input,
        output,
    };
    let kind = str_at(native, "type");
    let body = match kind {
        // The person's own message is shown when sent, steered input too.
        "userMessage" | "hookPrompt" | "functionCallOutput" | "subAgentActivity" | "sleep" => {
            return None;
        }
        // A plan Codex writes as prose is kept as its reply text.
        "agentMessage" => ItemBody::AssistantMessage {
            text: str_at(native, "text").to_owned(),
        },
        // A `<proposed_plan>` block from Plan mode, waiting to be approved.
        "plan" => ItemBody::PlanProposal {
            text: str_at(native, "text").to_owned(),
        },
        "reasoning" => {
            let summary = lines(&native["summary"]);
            let content = lines(&native["content"]);
            // Codex streams its reasoning summary unless raw reasoning is
            // turned on, so an item with neither yet is a summary to come.
            let is_summary = !summary.is_empty() || content.is_empty();
            ItemBody::Reasoning {
                text: if summary.is_empty() { content } else { summary },
                summary: is_summary,
            }
        }
        "commandExecution" => ItemBody::Command {
            command: str_at(native, "command").to_owned(),
            output: str_at(native, "aggregatedOutput").to_owned(),
            exit_code: native["exitCode"].as_i64().map(|c| c as i32),
        },
        "fileChange" => ItemBody::FileChange {
            changes: native["changes"]
                .as_array()
                .map(|changes| changes.iter().map(file_change).collect())
                .unwrap_or_default(),
        },
        "mcpToolCall" => {
            let error = str_at(&native["error"], "message");
            tool(
                &format!("{}/{}", str_at(native, "server"), str_at(native, "tool")),
                ToolCategory::Other,
                "",
                pretty(&native["arguments"]),
                if error.is_empty() {
                    content_text(&native["result"]["content"])
                } else {
                    error.to_owned()
                },
            )
        }
        "dynamicToolCall" => tool(
            str_at(native, "tool"),
            ToolCategory::Other,
            "",
            pretty(&native["arguments"]),
            content_text(&native["contentItems"]),
        ),
        "webSearch" => {
            let action = &native["action"];
            let query = [
                str_at(native, "query"),
                str_at(action, "query"),
                str_at(action, "url"),
            ]
            .into_iter()
            .find(|q| !q.is_empty())
            .unwrap_or("")
            .to_owned();
            // Standalone search returns its hits as opaque objects with a
            // `url` (and usually a `title`); a hosted search or page visit
            // has none, so the page it opened stands in.
            let mut results: Vec<WebResult> = native["results"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|hit| {
                    let url = str_at(hit, "url");
                    (!url.is_empty()).then(|| {
                        let title = str_at(hit, "title").trim();
                        WebResult {
                            title: if title.is_empty() { url } else { title }.to_owned(),
                            url: url.to_owned(),
                            snippet: None,
                        }
                    })
                })
                .collect();
            let url = str_at(action, "url");
            if results.is_empty() && !url.is_empty() {
                results.push(WebResult {
                    title: url.to_owned(),
                    url: url.to_owned(),
                    snippet: None,
                });
            }
            ItemBody::WebSearch { query, results }
        }
        "imageView" => tool(
            "view_image",
            ToolCategory::Read,
            str_at(native, "path"),
            String::new(),
            String::new(),
        ),
        "collabAgentToolCall" => {
            let prompt = str_at(native, "prompt");
            tool(
                "agent",
                ToolCategory::Agent,
                if prompt.is_empty() {
                    str_at(native, "tool")
                } else {
                    prompt
                },
                String::new(),
                String::new(),
            )
        }
        // The image is saved under $CODEX_HOME/generated_images; when that
        // write fails Codex leaves savedPath null and the inline base64
        // result is the only copy. An attachment-store `fileId` has neither.
        "imageGeneration" => {
            let non_empty = |key| Some(str_at(native, key)).filter(|v| !v.is_empty());
            let path = non_empty("savedPath").map(str::to_owned);
            ItemBody::GeneratedImage {
                data_base64: path
                    .is_none()
                    .then(|| non_empty("result").map(|r| r.trim().to_owned()))
                    .flatten(),
                path,
                prompt: None,
                revised_prompt: non_empty("revisedPrompt").map(str::to_owned),
            }
        }
        "contextCompaction" => ItemBody::Compaction {
            summary: None,
            stats: None,
        },
        // The banners Codex's TUI shows; the review itself is the reply.
        "enteredReviewMode" => ItemBody::Notice {
            level: NoticeLevel::Info,
            text: format!("Code review started: {}", str_at(native, "review")),
        },
        "exitedReviewMode" => ItemBody::Notice {
            level: NoticeLevel::Info,
            text: "Code review finished".into(),
        },
        other => tool(other, ToolCategory::Other, "", String::new(), String::new()),
    };
    let status = own_status.unwrap_or(lifecycle);
    let mut item = Item::new(scoped(scope, id), turn_id, status, body);
    item.started_at_ms = native["startedAtMs"].as_i64();
    if status != ItemStatus::Running {
        item.ended_at_ms = native["completedAtMs"].as_i64();
    }
    Some(item)
}

/// What Codex's TUI sends for "Yes, implement this plan" (codex-plan:58).
const IMPLEMENT_PLAN: &str = "Implement the plan.";

/// Codex's Plan preset effort: `plan_mode_reasoning_effort`'s default.
const PLAN_EFFORT: &str = "medium";

/// Codex TUI commands (0.173, `tui/src/slash_command.rs`) the driver does
/// not run, with what to use instead. Commands it runs itself: `/compact`,
/// `/review`, `/goal`, `/plan`, `/rename`, `/model` and the tier commands
/// (`/fast` and any other catalog tier); `/new` and `/resume` are the host's.
const NATIVE_EQUIVALENTS: &[(&str, &str)] = &[
    ("fork", "Use Fork on the session or on a message."),
    (
        "side",
        "Use Fork on the session to branch off a side conversation.",
    ),
    (
        "btw",
        "Use Fork on the session to branch off a side conversation.",
    ),
    ("clear", "Use /new to start a new session."),
    (
        "permissions",
        "Choose what Codex may do with the mode picker and the sandbox setting.",
    ),
    ("diff", "Each turn's changes show as a diff in the chat."),
    (
        "status",
        "The model, context use and usage limits show in the session details.",
    ),
    ("usage", "Usage limits show in the session details."),
    ("init", "Ask Codex to write an AGENTS.md in a message."),
    ("cd", "Start a session in the other folder."),
    ("archive", "Close the session from the session list."),
    ("delete", "Close the session from the session list."),
    ("export", "Copy the conversation from the chat."),
    ("copy", "Copy the reply from the chat."),
    ("mention", "Mention a file with @."),
    ("quit", "Close the session."),
    ("exit", "Close the session."),
    ("approve", "Approve requests where they show in the chat."),
    ("worktree", "Start the session in a worktree."),
    ("mcp", "MCP server status shows in the session details."),
    ("skills", "Skills are offered as commands in the composer."),
    ("agents", "Codex's sub-agents show in the chat as they run."),
    (
        "subagents",
        "Codex's sub-agents show in the chat as they run.",
    ),
    (
        "warnings",
        "Codex's warnings show in the chat as they arrive.",
    ),
    ("recap", "Ask Codex for a summary in a message."),
];

/// The rest of Codex 0.173's TUI commands (`codex-slash-commands.md`), which
/// PurePoint has no equivalent for, each with why. Refused, never sent:
/// app-server would hand the text to the model as a prompt.
const NOT_IN_PUREPOINT: &[(&str, &str)] = &[
    ("presets", "saved prompts are a Codex terminal feature."),
    ("daybreak", "it toggles a Codex terminal feature."),
    ("ide", "PurePoint does not connect Codex to an IDE."),
    ("keymap", "it remaps Codex's terminal shortcuts."),
    ("vim", "it sets Codex's terminal composer."),
    (
        "setup-default-sandbox",
        "it sets up Codex's Windows sandbox.",
    ),
    (
        "experimental",
        "Codex's experimental features are set in its config.toml.",
    ),
    (
        "memories",
        "Codex's memory settings are set in its config.toml.",
    ),
    (
        "import",
        "it imports Claude Code setup into Codex's terminal app.",
    ),
    (
        "hooks",
        "Codex's hooks are set in its config; their runs show in the chat.",
    ),
    ("app", "it opens Codex's desktop app."),
    ("config", "Codex's preferences are set in its config.toml."),
    (
        "debug-config",
        "Codex's preferences are set in its config.toml.",
    ),
    ("voice", "PurePoint has no voice input for Codex."),
    ("raw", "it sets Codex's terminal scrollback."),
    ("tui", "it sets Codex's terminal mode."),
    ("daemon", "it manages Codex's own background server."),
    ("rc", "it manages Codex's own background server."),
    ("remote", "it manages Codex's own background server."),
    ("pwd", "the chat runs in its session's folder."),
    ("cwd", "the chat runs in its session's folder."),
    ("title", "it sets Codex's terminal title."),
    ("statusline", "it sets Codex's terminal status line."),
    ("theme", "it sets Codex's terminal theme."),
    ("pets", "it sets Codex's terminal pet."),
    ("pet", "it sets Codex's terminal pet."),
    ("apps", "PurePoint does not manage Codex's apps."),
    ("plugins", "PurePoint does not manage Codex's plugins."),
    ("logout", "sign out with `codex logout` in a terminal."),
    ("feedback", "it sends logs to Codex's maintainers."),
    (
        "ps",
        "PurePoint does not list Codex's background terminals.",
    ),
    (
        "stop",
        "PurePoint does not manage Codex's background terminals.",
    ),
    (
        "clean",
        "PurePoint does not manage Codex's background terminals.",
    ),
    ("rollout", "it is in Codex's debug builds only."),
    ("test-approval", "it is in Codex's debug builds only."),
    ("debug-m-drop", "it is a Codex debug command."),
    ("debug-m-update", "it is a Codex debug command."),
];

/// Codex notifications the driver turns into chat state (CX-I). A test
/// holds every 0.173 notification to this list or [`IGNORED_NOTIFICATIONS`],
/// so none is dropped unreviewed; `notification` falls through for the rest.
#[cfg(test)]
const HANDLED_NOTIFICATIONS: &[&str] = &[
    "item/mcpToolCall/progress",
    "hook/completed",
    "hook/started",
    "item/reasoning/summaryPartAdded",
    "skills/changed",
    "account/rateLimits/updated",
    "account/updated",
    "configWarning",
    "deprecationNotice",
    "error",
    "guardianWarning",
    "item/agentMessage/delta",
    "item/commandExecution/outputDelta",
    "item/completed",
    "item/plan/delta",
    "item/reasoning/summaryTextDelta",
    "item/reasoning/textDelta",
    "item/started",
    "mcpServer/startupStatus/updated",
    "model/rerouted",
    "serverRequest/resolved",
    "thread/goal/cleared",
    "thread/goal/updated",
    "thread/name/updated",
    "thread/settings/updated",
    "thread/tokenUsage/updated",
    "turn/completed",
    "turn/diff/updated",
    "turn/plan/updated",
    "turn/started",
    "warning",
];

/// Codex 0.173 notifications the driver leaves alone on purpose, and why.
#[cfg(test)]
const IGNORED_NOTIFICATIONS: &[(&str, &str)] = &[
    (
        "account/gatewayOAuth/changed",
        "account sign-in is managed outside the chat",
    ),
    ("account/login/completed", "the driver never starts a login"),
    (
        "app/list/updated",
        "apps (connectors) are not managed from the chat",
    ),
    (
        "autoApprovalReview/strictReviewRequired",
        "auto-review is not offered; approvals arrive as requests",
    ),
    (
        "command/exec/outputDelta",
        "only for command/exec, which the driver never calls",
    ),
    (
        "externalAgentConfig/import/completed",
        "the driver never imports agent config",
    ),
    (
        "externalAgentConfig/import/progress",
        "the driver never imports agent config",
    ),
    (
        "fs/changed",
        "only for fs/watch, which the driver never calls",
    ),
    (
        "fuzzyFileSearch/sessionCompleted",
        "the driver never starts a file search",
    ),
    (
        "fuzzyFileSearch/sessionUpdated",
        "the driver never starts a file search",
    ),
    (
        "item/autoApprovalReview/completed",
        "auto-review is not offered; approvals arrive as requests",
    ),
    (
        "item/autoApprovalReview/started",
        "auto-review is not offered; approvals arrive as requests",
    ),
    (
        "item/commandExecution/terminalInteraction",
        "stdin sent to a command; its output still streams",
    ),
    (
        "item/fileChange/outputDelta",
        "the file change shows whole from item/completed",
    ),
    (
        "item/fileChange/patchUpdated",
        "the file change shows whole from item/completed",
    ),
    (
        "mcpServer/event/stream/notification",
        "raw MCP server traffic, not chat state",
    ),
    (
        "mcpServer/oauthLogin/completed",
        "the driver never starts an MCP login",
    ),
    (
        "model/safetyBuffering/updated",
        "a pause in streaming; the reply still arrives",
    ),
    ("model/verification", "account verification, not chat state"),
    (
        "modelProvider/authRecoveryCompleted",
        "the turn retries or fails on its own",
    ),
    (
        "modelProvider/authRecoveryStarted",
        "the turn retries or fails on its own",
    ),
    (
        "process/exited",
        "only for process/spawn, which the driver never calls",
    ),
    (
        "process/outputDelta",
        "only for process/spawn, which the driver never calls",
    ),
    ("project/changed", "project registry, not chat state"),
    ("remoteControl/status/changed", "remote control is not used"),
    ("thread/archived", "archiving happens outside the chat"),
    (
        "thread/attachment/updated",
        "thread attachments are not used",
    ),
    ("thread/closed", "the process exit ends the session"),
    (
        "thread/compacted",
        "compaction shows from its contextCompaction item",
    ),
    ("thread/deleted", "deleting happens outside the chat"),
    (
        "thread/environment/connected",
        "remote environments are not used",
    ),
    (
        "thread/environment/disconnected",
        "remote environments are not used",
    ),
    ("thread/prediction/updated", "prediction is not used"),
    ("thread/project/updated", "project registry, not chat state"),
    ("thread/queue/changed", "the driver keeps its own queue"),
    ("thread/readState/changed", "read state is the host's"),
    ("thread/realtime/closed", "voice (realtime) is not offered"),
    ("thread/realtime/error", "voice (realtime) is not offered"),
    (
        "thread/realtime/item/completed",
        "voice (realtime) is not offered",
    ),
    (
        "thread/realtime/item/started",
        "voice (realtime) is not offered",
    ),
    (
        "thread/realtime/item/transcript/delta",
        "voice (realtime) is not offered",
    ),
    (
        "thread/realtime/itemAdded",
        "voice (realtime) is not offered",
    ),
    (
        "thread/realtime/outputAudio/delta",
        "voice (realtime) is not offered",
    ),
    ("thread/realtime/sdp", "voice (realtime) is not offered"),
    ("thread/realtime/started", "voice (realtime) is not offered"),
    (
        "thread/realtime/transcript/delta",
        "voice (realtime) is not offered",
    ),
    (
        "thread/realtime/transcript/done",
        "voice (realtime) is not offered",
    ),
    (
        "thread/reverted",
        "a rewind is applied when thread/revert answers",
    ),
    ("thread/search/partial", "the driver never searches threads"),
    ("thread/section/changed", "thread sections are not used"),
    (
        "thread/started",
        "the thread/start, resume or fork answer opens the chat",
    ),
    (
        "thread/status/changed",
        "turn/started and turn/completed carry the same state",
    ),
    ("thread/unarchived", "archiving happens outside the chat"),
    (
        "turn/moderationMetadata",
        "moderation metadata, not chat state",
    ),
    (
        "windows/worldWritableWarning",
        "a Windows sandbox scan; PurePoint runs on macOS",
    ),
    (
        "windowsSandbox/setupCompleted",
        "the driver never starts Windows sandbox setup",
    ),
];

/// Codex's sentinel for the standard tier: no service tier on purpose.
const SERVICE_TIER_DEFAULT: &str = "default";

const SANDBOXES: [CodexSandbox; 3] = [
    CodexSandbox::ReadOnly,
    CodexSandbox::WorkspaceWrite,
    CodexSandbox::DangerFullAccess,
];

/// The one rewind Codex offers (`thread/revert`).
const REWIND_CONVERSATION: &str = "conversation";

fn rewind_options() -> Vec<RewindOption> {
    vec![RewindOption {
        id: REWIND_CONVERSATION.into(),
        label: "Rewind conversation".into(),
        description: "Removes this message and everything after it from Codex's history. \
                      Files are not restored."
            .into(),
        restores_files: false,
        rewinds_conversation: true,
    }]
}

/// The items shown, in the order first shown, and the turns a rewind can go
/// back to.
#[derive(Debug, Default)]
struct Ledger {
    items: Vec<String>,
    /// The driver's turn of each item shown.
    item_turns: HashMap<String, String>,
    seen: HashSet<String>,
    /// Codex's turn ID for each of the driver's turns.
    native: HashMap<String, String>,
    /// The person's message that opened each turn, as last shown.
    openers: HashMap<String, Item>,
    /// Turns whose opener or Codex turn changed since the last offer, so
    /// `offerable` looks at those alone rather than every turn per frame.
    dirty: HashSet<String>,
    /// Review turns: Codex keeps no start boundary for them, so
    /// `thread/revert` cannot go back to before one.
    reviews: HashSet<String>,
    /// The person's messages among `items`, where a fork keeps only what
    /// came before.
    asked: HashSet<String>,
    /// Where imported history ends in `items`: it came before any live
    /// turn, even one sent before Codex returned it.
    history_end: usize,
}

impl Ledger {
    fn note(&mut self, item: &Item) {
        self.note_at(item, None);
    }

    /// Note an item, appended or, for history, placed at `at`.
    fn note_at(&mut self, item: &Item, at: Option<usize>) {
        if self.seen.insert(item.id.clone()) {
            match at {
                Some(at) => self.items.insert(at, item.id.clone()),
                None => self.items.push(item.id.clone()),
            }
        }
        if let Some(turn) = &item.turn_id {
            self.item_turns.insert(item.id.clone(), turn.clone());
        }
        if matches!(item.body, ItemBody::UserMessage { .. }) {
            self.asked.insert(item.id.clone());
        }
        if let (ItemBody::UserMessage { .. }, Some(turn)) = (&item.body, &item.turn_id) {
            // A message steered into a running turn is not where it starts.
            match self.openers.get_mut(turn) {
                Some(opener) if opener.id == item.id => {
                    opener.clone_from(item);
                    self.dirty.insert(turn.clone());
                }
                Some(_) => {}
                None => {
                    self.openers.insert(turn.clone(), item.clone());
                    self.dirty.insert(turn.clone());
                }
            }
        }
    }

    /// Opening messages whose turn Codex has named and that do not offer a
    /// rewind yet, marked as offering it.
    fn offerable(&mut self) -> Vec<Item> {
        let mut out = Vec::new();
        for turn in std::mem::take(&mut self.dirty) {
            let Some(opener) = self.openers.get_mut(&turn) else {
                continue;
            };
            if opener.status == ItemStatus::Cancelled
                || !self.native.contains_key(&turn)
                || self.reviews.contains(&turn)
            {
                continue;
            }
            if let ItemBody::UserMessage { rewind, .. } = &mut opener.body
                && rewind.is_none()
            {
                *rewind = Some(vec![REWIND_CONVERSATION.to_owned()]);
                out.push(opener.clone());
            }
        }
        out.sort_by_key(|item| self.items.iter().position(|id| *id == item.id));
        out
    }

    /// Record Codex's ID for one of the driver's turns.
    fn name_turn(&mut self, turn: &str, native: &str) {
        if !self.native.contains_key(turn) {
            self.native.insert(turn.to_owned(), native.to_owned());
            self.dirty.insert(turn.to_owned());
        }
    }

    /// Note resumed history, oldest first, offering a rewind on each turn's
    /// opening message whose Codex turn is known.
    fn offer_history(&mut self, items: &mut [Item]) {
        for item in items {
            if let (ItemBody::UserMessage { rewind, .. }, Some(turn)) =
                (&mut item.body, &item.turn_id)
                && self.native.contains_key(turn)
                && !self.openers.contains_key(turn)
            {
                *rewind = Some(vec![REWIND_CONVERSATION.to_owned()]);
            }
            let fresh = !self.seen.contains(&item.id);
            self.note_at(item, Some(self.history_end));
            if fresh {
                self.history_end += 1;
            }
        }
    }

    /// The Codex turn an item belongs to.
    fn native_turn_of_item(&self, item_id: &str) -> Option<String> {
        self.native.get(self.item_turns.get(item_id)?).cloned()
    }

    /// The Codex turn a fork from `item_id` ends at: that item's own turn,
    /// or for a person's message the turn before it. Codex cuts only
    /// between turns, so a message steered into a running turn also forks
    /// at the turn before the one it joined.
    fn fork_point(&self, item_id: &str) -> Result<String, DriverError> {
        let unknown = || DriverError::InvalidDecision("Codex cannot fork from this item.".into());
        let own = self.native_turn_of_item(item_id).ok_or_else(unknown)?;
        if !self.asked.contains(item_id) {
            return Ok(own);
        }
        // Turns in the order they began: an item a turn sends late (a diff
        // after the next turn opened) does not move its turn.
        let mut began = HashSet::new();
        let order: Vec<String> = self
            .items
            .iter()
            .filter_map(|id| self.native_turn_of_item(id))
            .filter(|native| began.insert(native.clone()))
            .collect();
        let at = order
            .iter()
            .position(|native| *native == own)
            .ok_or_else(unknown)?;
        at.checked_sub(1)
            .map(|before| order[before].clone())
            .ok_or(DriverError::Unsupported(
                "forking before the first message: nothing comes before it",
            ))
    }

    /// The driver's turn for a Codex turn ID.
    fn turn_of(&self, native: &str) -> Option<String> {
        (!native.is_empty())
            .then(|| self.native.iter().find(|(_, id)| *id == native))
            .flatten()
            .map(|(turn, _)| turn.clone())
    }

    /// Where `item_id` sits among the items shown, and the Codex turn it opened.
    fn rewind_point(&self, item_id: &str) -> Option<(usize, String)> {
        let (turn, _) = self
            .openers
            .iter()
            .find(|(_, opener)| opener.id == item_id)?;
        if self.reviews.contains(turn) {
            return None;
        }
        let native = self.native.get(turn)?.clone();
        let from = self.items.iter().position(|id| id == item_id)?;
        Some((from, native))
    }

    /// Forget everything from `from` on, returning those item IDs.
    /// Remove the items from `from` on, except those of turns that began
    /// before it (an earlier turn's late diff stays with its turn).
    fn cut(&mut self, from: usize) -> Vec<String> {
        let from = from.min(self.items.len());
        let surviving: HashSet<&String> = self.items[..from]
            .iter()
            .filter_map(|id| self.item_turns.get(id))
            .collect();
        let (kept, removed): (Vec<String>, Vec<String>) =
            self.items[from..].iter().cloned().partition(|id| {
                self.item_turns
                    .get(id)
                    .is_some_and(|turn| surviving.contains(turn))
            });
        self.items.truncate(from);
        self.items.extend(kept);
        self.history_end = self.history_end.min(from);
        for id in &removed {
            self.seen.remove(id);
            self.item_turns.remove(id);
            self.asked.remove(id);
        }
        self.openers
            .retain(|_, opener| !removed.contains(&opener.id));
        let openers = &self.openers;
        self.native.retain(|turn, _| openers.contains_key(turn));
        self.dirty.retain(|turn| openers.contains_key(turn));
        removed
    }
}

#[cfg(test)]
#[path = "codex_tests.rs"]
mod tests;
