//! Any agent that speaks the Agent Client Protocol (ACP): JSON-RPC 2.0 as
//! newline-delimited JSON over stdio. Every agent in [`AGENTS`](super::AGENTS)
//! that speaks ACP works through this one driver. The agent's own option IDs
//! are passed through unchanged and nothing it does not advertise is emulated.
//!
//! What agents add to the protocol is read where it is offered: OpenCode's
//! child sessions and retries, Cursor's questions and plans, MiniMax's
//! steering, Antigravity's questions.

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use serde_json::{Value, json};

use super::PreparedAttachment;
use super::acp_form::Form;
use super::catalog::AgentInfo;
use super::driver::{
    ClientInfo, GoalCommand, GoalSource, NativeSession, Turns, content_text, native_goal, pretty,
    replace_diff, scoped, slash_command, str_at,
};

/// An option this driver adds when the agent offers no way to say no. The
/// protocol always accepts a cancelled outcome, so every request can be declined.
const DECLINE: &str = "pu:decline";
use super::{
    Activity, ActivityKind, Capabilities, CommandKind, Cost, Decision, Diagnostic,
    DiagnosticSeverity, Driver, DriverError, DriverKind, Effect, EffortOption, Event, FailureKind,
    FileChange, FileChangeKind, Item, ItemBody, ItemStatus, ModeOption, ModelOption, NoticeLevel,
    OpenOptions, OptionKind, PermissionMode, PlanEntry, PlanStatus, Question, QuestionOption,
    RequestKind, RequestOption, RequestStatus, RuntimeRequest, SendIds, SessionCommand,
    SessionInfoUpdate, SessionSetting, SettingApplies, SettingChoice, SettingKind,
    SubagentProgress, Thread, TokenCounts, ToolCategory, TurnStatus, Usage, UserMessage,
    action::{ActionReply, ActionToken, ConversationAction, SessionOrigin},
};

/// The agent's own name for its compaction metadata (OpenCode).
const COMPACTION_META: &str = "opencode/compaction";

/// OpenCode marks every update from a subagent's child session with this
/// `_meta` key: `{id, parentID, depth, title}`.
const CHILD_SESSION_META: &str = "opencode/child-session";
/// The client capability (`_meta`) that asks OpenCode to send child-session
/// updates as [`CHILD_UPDATE`] notifications, with the child's status.
const CHILD_UPDATES_OPT_IN: &str = "opencode/child-session-updates";
/// OpenCode's notification for one child-session event:
/// `{rootSessionId, childSessionId, parentSessionId, depth, title, type}`,
/// with `status` or a session `update` (`opencode-subagent` lines 15–22).
const CHILD_UPDATE: &str = "opencode/session/child_update";
/// OpenCode's retry status on `session_info_update._meta`:
/// `{attempt, nextRetryAt, error: {type, message, status}}` while a retry
/// waits, `null` when the next try starts (`opencode-retry` lines 13–16).
const RETRY_META: &str = "opencode/retry";

/// Errors that mean the agent's service is still starting, not that the
/// session cannot be opened. OpenCode 2.1.3 waits 5 seconds for its plugins
/// to activate and then fails with the first, so an immediate retry gives
/// them another 5 seconds (`opencode-question` lines 3–6).
const STARTING_ERRORS: [&str; 2] = ["ServiceUnavailableError", "ServerUnavailable"];

/// Tries after the first, about 30 seconds of a service still starting.
const OPEN_RETRIES: u8 = 6;

/// Session-list lookups for OpenCode's generated title, one after each turn
/// and as each message goes out. OpenCode titles a session seconds after its
/// first turn; one never titled by then (title generation off or failing)
/// is not looked up for ever.
const TITLE_LOOKUPS: u64 = 6;

/// Sign-in methods that only pick up what an earlier sign-in saved, so they
/// can be used without a person: Cursor and Grok (saved login,
/// `XAI_API_KEY`). Others may open a browser or want a terminal.
const SAVED_SIGN_INS: [&str; 3] = ["cursor_login", "cached_token", "xai.api_key"];
/// Sign-in methods that use the saved one, or open a browser: Antigravity's
/// with Google, and Qoder's. Gemini's has Antigravity's name and always opens
/// one.
const ANTIGRAVITY_SIGN_IN: &str = "oauth-personal";
const QODER_SIGN_IN: &str = "qodercli-login";

/// MiniMax Code's extension list, and its request that adds a message to the
/// running turn: `{sessionId, text, clientRequestId?}`, answered
/// `{turnId, mode: "steered"}` or an error saying nothing was queued.
const MINIMAX_EXTENSIONS: &str = "minimax-code/extensions";
const MINIMAX_STEER: &str = "mcode/session/steer";

/// The question ID of a permission request that is really a question.
const ANSWER: &str = "answer";

enum Call {
    Initialize,
    /// `authenticate`, sent when a session was refused for want of it.
    SignIn,
    /// The host's `session/list`. `also` is the folder as given, listed next
    /// when it differs from the canonical one; `found` holds what the
    /// listing so far returned. `as_given` is that second folder while it
    /// is listed: its failure keeps what the first listing found.
    ListSessions {
        request_id: String,
        also: Option<String>,
        found: Vec<NativeSession>,
        as_given: Option<String>,
    },
    /// `session/fork`, opening this chat on a copy of another session.
    Fork,
    VerifyResumeScope {
        remaining_pages: u8,
        /// The folder listed: the canonical one, then the one as given.
        cwd: String,
    },
    OpenSession {
        loading: bool,
    },
    Prompt,
    Goal {
        command: GoalCommand,
        message_id: Option<String>,
    },
    FollowUp {
        item: Box<Item>,
    },
    Setting {
        setting: Setting,
        legacy_value: Option<String>,
        /// The mode the session must be in before anything is sent.
        required: Option<String>,
    },
    /// One of the agent's own options ([`SessionInfoUpdate::settings`]).
    Option {
        label: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Setting {
    Model,
    Mode,
    Effort,
}

impl Setting {
    fn noun(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Mode => "mode",
            Self::Effort => "effort",
        }
    }
}

/// How the agent takes a model, mode or effort change.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Control {
    /// `session/set_config_option` with this config ID: the agent answers
    /// with every option's new value.
    Config(String),
    /// The older `session/set_model` / `session/set_mode` (Gemini): the
    /// agent answers `{}`, so success confirms the value asked for.
    Legacy,
}

#[derive(Default)]
struct Tool {
    name: String,
    title: String,
    kind: String,
    status: String,
    raw_input: Value,
    raw_output: Value,
    content: Value,
    /// The `diff` content blocks last sent: the result that follows an edit
    /// replaces the content with text and must not lose them.
    diffs: Vec<Value>,
    locations: Value,
    turn_id: Option<String>,
    /// The subagent item this tool ran under (a child session's tool).
    parent_item: Option<String>,
    /// The child session this tool ran in, `None` in the chat's own session.
    session: Option<String>,
    /// For a subagent tool: the child session bound to it, and what it did.
    child: Option<String>,
    progress: Option<SubagentProgress>,
    /// Order seen, to bind a child to the latest subagent when no title matches.
    seq: u64,
}

/// A subagent's child session (OpenCode).
struct Child {
    /// The subagent tool call (a key of `tools`) and its item ID.
    parent_tool: Option<String>,
    parent_item: Option<String>,
    message: Option<OpenMessage>,
    tools: std::collections::HashSet<String>,
}

struct OpenMessage {
    id: String,
    native_id: String,
    reasoning: bool,
    text: String,
    parent: Option<String>,
}

/// How a request is answered.
enum Asked {
    /// With the option picked. `cancel_option` is one this driver added.
    Permission {
        cancel_option: Option<String>,
    },
    /// A question asked as a permission: each choice's label and option ID.
    Choice(Vec<(String, String)>),
    Form(Form),
    /// `cursor/ask_question`.
    CursorQuestions(Vec<CursorQuestion>),
    /// `cursor/create_plan`.
    CursorPlan,
}

struct CursorQuestion {
    id: String,
    /// Each choice's label and ID.
    choices: Vec<(String, String)>,
}

struct Pending {
    rpc_id: Value,
    request: RuntimeRequest,
    asked: Asked,
}

impl Pending {
    /// The answer that ends the request without one.
    fn cancelled(&self) -> Value {
        match self.asked {
            Asked::Form(_) => json!({"action": "cancel"}),
            _ => json!({"outcome": {"outcome": "cancelled"}}),
        }
    }
}

/// How the agent takes instructions of its own for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SystemPrompt {
    /// ACP's `systemPrompt`.
    Standard,
    /// `_meta.antigravity.systemPrompt`.
    Antigravity,
}

/// A state machine for an ACP agent connection.
pub struct AcpDriver {
    options: OpenOptions,
    client_info: ClientInfo,
    turns: Turns,
    thread: Thread,
    session_id: Option<String>,
    open_error: Option<String>,
    /// Set when the agent last refused to open for want of a sign-in.
    open_failure: Option<FailureKind>,
    can_load: bool,
    /// `sessionCapabilities.resume`: reopen without replaying the history.
    can_resume: bool,
    can_list: bool,
    /// `sessionCapabilities.fork`: `session/fork` copies a whole session.
    can_fork: bool,
    /// OpenCode titles a session only in `session/list`, a few seconds after
    /// its first turn: lookups made so far, the one awaiting an answer, and
    /// whether the generated title has been seen.
    title_lookups: u64,
    title_lookup: Option<String>,
    /// A lookup was due while one was out; it goes once that one answers.
    title_recheck: bool,
    /// An effort asked for before the session opened, held until the startup
    /// model change is confirmed: the first model may offer no effort.
    effort_after_model: Option<String>,
    titled: bool,
    /// The agent's own message ID behind each item ([`Self::native_id`]),
    /// and the user item of each turn not yet anchored to one.
    native_ids: HashMap<String, String>,
    turn_users: HashMap<String, String>,
    goal_actions: Vec<String>,
    claude_goal_storage: bool,
    goal_state: Option<super::GoalState>,
    goal_confirmation: Option<(GoalCommand, String)>,
    opencode_goal_plugin: bool,
    /// The agent said it is OpenCode: its own `_meta` (child sessions,
    /// retries) and error names are read, and Shift+Tab cycles its agents.
    opencode: bool,
    verified_resume_cwd: Option<String>,
    /// The folder as the host gave it, when it is not the canonical one.
    /// OpenCode lists a session only under the folder it was made in, so a
    /// session made through a symlink is listed under this path.
    given_cwd: Option<String>,
    can_delete: bool,
    initialized: bool,
    /// Times opening the session was retried while the service started.
    open_retries: u8,
    auth_hint: String,
    auth_methods: Vec<String>,
    /// Signing in was tried, so a second refusal is final.
    signed_in: bool,
    system_prompt: Option<SystemPrompt>,
    antigravity: bool,
    /// The agent reports a model on opening that need not be the one it runs.
    model_unsure: bool,
    /// Options outside the model, mode and effort.
    settings: Vec<SessionSetting>,
    /// Cursor's to-do list, by ID: an update can hold only what changed.
    todos: Vec<(String, PlanEntry)>,
    /// True while the agent replays an earlier session's history on load.
    replaying: bool,
    replay: Option<super::Conversation>,
    /// The current turn's message, held until the session is open.
    unsent: Option<(UserMessage, Vec<PreparedAttachment>)>,
    /// Images and mentions sent with a message, by turn ID. Made into
    /// prompt parts only when sent: before the handshake it is not known
    /// whether the agent takes images.
    extras: HashMap<String, (UserMessage, Vec<PreparedAttachment>)>,
    /// Messages this driver numbered itself (`send_message`, `compact`).
    own_sends: u64,
    /// The agent takes image prompt parts.
    prompt_image: bool,
    prompt_embedded: bool,
    native_follow_up: bool,
    /// Following up goes through [`MINIMAX_STEER`].
    minimax_steer: bool,
    assistant_workspace_context: bool,
    model_control: Option<Control>,
    mode_control: Option<Control>,
    effort_control: Option<Control>,
    models: Vec<ModelOption>,
    modes: Vec<ModeOption>,
    efforts: Vec<EffortOption>,
    commands: Vec<SessionCommand>,
    usage: Usage,
    /// Model and mode changes asked for before the session was open.
    held_settings: Vec<(Setting, String)>,
    /// The mode the host required is not confirmed yet. Until then the
    /// agent's own is kept in `held_mode`, not reported: a host that saved
    /// it would ask for it again on the next open.
    mode_unconfirmed: bool,
    held_mode: Option<String>,
    /// The capabilities last reported, so a change is reported once.
    reported: Option<Capabilities>,
    notices: u64,
    next_id: u64,
    calls: HashMap<u64, Call>,
    tools: HashMap<String, Tool>,
    tool_seq: u64,
    children: HashMap<String, Child>,
    /// Summaries of compactions still running, by compaction ID.
    compactions: HashMap<String, String>,
    message: Option<OpenMessage>,
    message_seq: u64,
    pending: HashMap<String, Pending>,
    request_sequence: u64,
}

impl AcpDriver {
    /// Create a driver that identifies this package as the ACP client.
    pub fn new(options: OpenOptions) -> Self {
        Self::with_client(options, ClientInfo::default())
    }

    /// Create a driver that identifies the embedding host as the ACP client.
    pub fn with_client_info(options: OpenOptions, name: &str, title: &str, version: &str) -> Self {
        Self::with_client(options, ClientInfo::new(name, title, version))
    }

    fn with_client(mut options: OpenOptions, client_info: ClientInfo) -> Self {
        let mode_unconfirmed = !matches!(
            options.permission,
            PermissionMode::AgentDefault | PermissionMode::Auto
        );
        let canonical = canonical_dir(&options.cwd);
        let given_cwd = (canonical != options.cwd).then(|| std::mem::take(&mut options.cwd));
        options.cwd = canonical;
        let thread = Thread {
            agent_version: options.agent_version.clone(),
            driver: DriverKind::Acp,
            native_session_id: options.resume.clone(),
            model: options.model.clone(),
        };
        Self {
            options,
            client_info,
            turns: Turns::default(),
            thread,
            session_id: None,
            open_error: None,
            open_failure: None,
            can_load: false,
            can_resume: false,
            can_list: false,
            can_fork: false,
            title_lookups: 0,
            title_lookup: None,
            title_recheck: false,
            effort_after_model: None,
            titled: false,
            native_ids: HashMap::new(),
            turn_users: HashMap::new(),
            goal_actions: Vec::new(),
            claude_goal_storage: false,
            goal_state: None,
            goal_confirmation: None,
            opencode_goal_plugin: false,
            opencode: false,
            verified_resume_cwd: None,
            given_cwd,
            can_delete: false,
            initialized: false,
            open_retries: 0,
            auth_hint: String::new(),
            auth_methods: Vec::new(),
            signed_in: false,
            system_prompt: None,
            antigravity: false,
            model_unsure: false,
            settings: Vec::new(),
            todos: Vec::new(),
            replaying: false,
            replay: None,
            unsent: None,
            extras: HashMap::new(),
            own_sends: 0,
            prompt_image: false,
            prompt_embedded: false,
            native_follow_up: false,
            minimax_steer: false,
            assistant_workspace_context: false,
            model_control: None,
            mode_control: None,
            effort_control: None,
            models: Vec::new(),
            modes: Vec::new(),
            efforts: Vec::new(),
            commands: Vec::new(),
            usage: Usage::default(),
            held_settings: Vec::new(),
            mode_unconfirmed,
            held_mode: None,
            reported: None,
            notices: 0,
            next_id: 0,
            calls: HashMap::new(),
            tools: HashMap::new(),
            tool_seq: 0,
            children: HashMap::new(),
            compactions: HashMap::new(),
            message: None,
            message_seq: 0,
            pending: HashMap::new(),
            request_sequence: 0,
        }
    }

    fn call(&mut self, kind: Call, method: &str, params: Value) -> Effect {
        self.next_id += 1;
        self.calls.insert(self.next_id, kind);
        Effect::Write(json!({
            "jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params,
        }))
    }

    fn turn(&self) -> Option<String> {
        self.turns.current().map(str::to_owned)
    }

    fn notice(&self, id: &str, level: NoticeLevel, text: String) -> Effect {
        Effect::event(Event::Item {
            item: Item {
                id: id.to_owned(),
                turn_id: None,
                status: ItemStatus::Completed,
                body: ItemBody::Notice { level, text },
                parent_item_id: None,
                sender: None,
                started_at_ms: None,
                ended_at_ms: None,
            },
        })
    }

    fn pump(&mut self, out: &mut Vec<Effect>) {
        if let Some(error) = self.open_error.clone() {
            self.unsent = None;
            self.extras.clear();
            if let Some(turn_id) = self.turns.finish() {
                out.push(Effect::event(Event::TurnEnded {
                    stop_reason: None,
                    ended_at_ms: None,
                    failure: self.open_failure,
                    retry_at_ms: Default::default(),
                    turn_id,
                    status: TurnStatus::Failed,
                    error: Some(error.clone()),
                    usage: None,
                }));
            }
            while let Some((turn_id, _)) = self.turns.next() {
                out.push(Effect::event(Event::TurnStarted {
                    started_at_ms: None,
                    turn_id: turn_id.clone(),
                }));
                self.turns.finish();
                out.push(Effect::event(Event::TurnEnded {
                    stop_reason: None,
                    ended_at_ms: None,
                    failure: self.open_failure,
                    retry_at_ms: Default::default(),
                    turn_id,
                    status: TurnStatus::Failed,
                    error: Some(error.clone()),
                    usage: None,
                }));
            }
            return;
        }
        if self.following_up() {
            return;
        }
        if self.unsent.is_none()
            && let Some((turn_id, text)) = self.turns.next()
        {
            let (mut message, attachments) = self.extras.remove(&turn_id).unwrap_or_default();
            message.text = text;
            out.push(Effect::event(Event::TurnStarted {
                turn_id,
                started_at_ms: None,
            }));
            self.unsent = Some((message, attachments));
        }
        let Some(session_id) = self.session_id.clone() else {
            return;
        };
        // Stopped before it was ever sent: end it here.
        if self.unsent.is_some() && self.turns.interrupting {
            self.unsent = None;
            if let Some(turn_id) = self.turns.finish() {
                out.push(Effect::event(Event::TurnEnded {
                    stop_reason: None,
                    ended_at_ms: None,
                    failure: Default::default(),
                    retry_at_ms: Default::default(),
                    turn_id,
                    status: TurnStatus::Interrupted,
                    error: None,
                    usage: None,
                }));
            }
            return self.pump(out);
        }
        // Wait for any settings requested before this prompt. RPC writes are
        // ordered, but an agent can handle the requests concurrently.
        if self
            .calls
            .values()
            .any(|call| matches!(call, Call::Setting { .. } | Call::Option { .. }))
        {
            return;
        }
        if let Some((mut message, attachments)) = self.unsent.take() {
            if let (Some("goal"), argument) = slash_command(&message.text) {
                let command = GoalCommand::parse(argument);
                if !self.goal_actions.is_empty() {
                    self.goal_control(&session_id, command, None, out);
                    return;
                }
                if self.goal_source() != Some(GoalSource::OpenCodePlugin) {
                    self.finish_goal(
                        Some("This adapter did not advertise a supported goal command.".into()),
                        out,
                    );
                    return;
                }
                if command == GoalCommand::Read {
                    if let Some(turn_id) = self.turn() {
                        out.push(Effect::NativeGoalRead {
                            source: GoalSource::OpenCodePlugin,
                            turn_id,
                        });
                    }
                    self.finish_goal(None, out);
                    return;
                }
                message.text = format!("/goal {argument}");
            }
            let prompt = self.prompt(&message, &attachments, out);
            let params = json!({"sessionId": session_id, "prompt": prompt});
            out.push(self.call(Call::Prompt, "session/prompt", params));
            self.look_up_title(out);
        }
    }

    /// Ask OpenCode for its session list to learn the title it generated.
    /// A lookup has its own string id, outside the numbered calls, and runs
    /// until the generated title is seen: after a turn ends and as the next
    /// message goes out, one at a time, at most [`TITLE_LOOKUPS`] times.
    /// One due while another is out (a short turn ending before the lookup
    /// sent with its message answers) goes when that one answers.
    fn look_up_title(&mut self, out: &mut Vec<Effect>) {
        if !self.opencode
            || !self.can_list
            || self.titled
            || self.title_lookups >= TITLE_LOOKUPS
            || self.session_id.is_none()
        {
            return;
        }
        if self.title_lookup.is_some() {
            self.title_recheck = true;
            return;
        }
        self.title_lookups += 1;
        let id = format!("title-{}", self.title_lookups);
        self.title_lookup = Some(id.clone());
        out.push(Effect::Write(json!({
            "jsonrpc": "2.0", "id": id, "method": "session/list",
            "params": {"cwd": self.list_cwd()},
        })));
    }

    /// This session's title from a lookup, unless it is still OpenCode's
    /// placeholder, "New session - <time>". A failed lookup is retried later.
    fn title_listed(&mut self, result: &Value, out: &mut Vec<Effect>) {
        let title = result["sessions"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|session| session["sessionId"].as_str() == self.session_id.as_deref())
            .map(|session| str_at(session, "title"))
            .filter(|title| !title.is_empty() && !title.starts_with("New session - "));
        if let Some(title) = title {
            self.titled = true;
            out.push(session(SessionInfoUpdate {
                title: Some(title.to_owned()),
                ..Default::default()
            }));
        }
    }

    fn goal_control(
        &mut self,
        session_id: &str,
        command: GoalCommand,
        message_id: Option<String>,
        out: &mut Vec<Effect>,
    ) {
        let (action, objective) = match &command {
            GoalCommand::Read => {
                if self.claude_goal_storage
                    && self.goal_state.is_none()
                    && let Some(turn_id) = self.turn()
                {
                    out.push(Effect::NativeGoalRead {
                        source: GoalSource::ClaudeTranscript,
                        turn_id,
                    });
                    self.finish_goal(None, out);
                    return;
                }
                let text = self.goal_state.as_ref().map_or_else(
                    || "The adapter has not reported its goal state.".into(),
                    |goal| {
                        goal.current.as_ref().map_or_else(
                            || "No goal is set.".into(),
                            |goal| format!("Goal {}: {}", goal.status, goal.objective),
                        )
                    },
                );
                self.notices += 1;
                out.push(self.notice(
                    &scoped(&self.options.id_scope, &format!("goal:{}", self.notices)),
                    NoticeLevel::Info,
                    text,
                ));
                self.finish_goal(None, out);
                return;
            }
            GoalCommand::Set(objective) => ("set", Some(objective)),
            GoalCommand::Pause => ("pause", None),
            GoalCommand::Resume => ("resume", None),
            GoalCommand::Clear => ("clear", None),
        };
        if !self.goal_actions.iter().any(|accepted| accepted == action) {
            self.finish_goal(
                Some(format!("This adapter does not support goal {action}.")),
                out,
            );
            return;
        }
        let mut params = json!({"sessionId": session_id, "action": action});
        if let Some(objective) = objective {
            params["objective"] = objective.as_str().into();
        }
        self.goal_confirmation = None;
        out.push(self.call(
            Call::Goal {
                command,
                message_id,
            },
            "_session/goal",
            params,
        ));
    }

    fn finish_goal(&mut self, error: Option<String>, out: &mut Vec<Effect>) {
        if error.is_none()
            && let Some((event, _)) = self.turns.acknowledge()
        {
            out.push(event);
        }
        if let Some(turn_id) = self.turns.finish() {
            out.push(Effect::event(Event::TurnEnded {
                turn_id,
                status: if error.is_some() {
                    TurnStatus::Failed
                } else {
                    TurnStatus::Completed
                },
                ended_at_ms: None,
                stop_reason: None,
                failure: error.as_ref().map(|_| FailureKind::Other),
                retry_at_ms: None,
                error,
                usage: None,
            }));
        }
        self.pump(out);
    }

    fn report_goal(&mut self, value: &Value, out: &mut Vec<Effect>) {
        if let Some(goal) = native_goal(value) {
            self.goal_state = Some(goal.clone());
            out.push(session(SessionInfoUpdate {
                goal: Some(goal),
                ..Default::default()
            }));
            self.confirm_goal(out);
        }
    }

    fn confirm_goal(&mut self, out: &mut Vec<Effect>) {
        let Some((command, turn_id)) = self.goal_confirmation.as_ref() else {
            return;
        };
        let Some(state) = &self.goal_state else {
            return;
        };
        let confirmed = match (command, &state.current) {
            (GoalCommand::Clear, None) => Some("Goal cleared.".into()),
            (GoalCommand::Set(objective), Some(goal)) if goal.objective == *objective => {
                Some(format!("Goal {}: {}", goal.status, goal.objective))
            }
            (GoalCommand::Pause, Some(goal)) if goal.status == "paused" => {
                Some(format!("Goal paused: {}", goal.objective))
            }
            (GoalCommand::Resume, Some(goal)) if goal.status == "active" => {
                Some(format!("Goal active: {}", goal.objective))
            }
            _ => None,
        };
        if let Some(text) = confirmed {
            out.push(self.notice(&format!("{turn_id}:goal"), NoticeLevel::Info, text));
            self.goal_confirmation = None;
        }
    }

    fn following_up(&self) -> bool {
        self.calls
            .values()
            .any(|call| matches!(call, Call::FollowUp { .. }))
    }

    /// The mode the session has to be in for what the host asked. Taken out
    /// of `settings`: one the person chose meanwhile stands in for the
    /// host's, except that any other than plan leaves plan mode unrequired.
    fn required_mode(&self, settings: &mut Vec<(Setting, String)>) -> Option<String> {
        let mode = match self.options.permission {
            PermissionMode::AgentDefault | PermissionMode::Auto => return None,
            PermissionMode::Plan => "plan",
            asking => self.asking_mode(asking)?,
        };
        let chosen = settings
            .iter()
            .position(|(setting, _)| *setting == Setting::Mode);
        if self.options.permission == PermissionMode::Plan
            && chosen.is_some_and(|at| settings[at].1 != "plan")
        {
            return None;
        }
        Some(chosen.map_or_else(|| mode.to_owned(), |at| settings.remove(at).1))
    }

    /// The agent's own name for `permission`, when it is known.
    fn asking_mode(&self, permission: PermissionMode) -> Option<&'static str> {
        let agent = self.info()?;
        match permission {
            PermissionMode::Ask => agent.ask_mode,
            PermissionMode::AcceptEdits => agent.accept_edits_mode,
            _ => None,
        }
    }

    fn info(&self) -> Option<&'static AgentInfo> {
        super::catalog::agent(self.options.agent.as_deref()?)
    }

    /// Why this agent cannot be opened as asked, known before it starts.
    fn refused(&self) -> Option<String> {
        let info = self.info();
        if let (Some(info), Some(version)) = (info, &self.options.agent_version)
            && let Some(outdated) = info.outdated(version)
        {
            return Some(outdated);
        }
        let permission = self.options.permission;
        let wanted = match permission {
            PermissionMode::Ask => "ask before it edits files or runs commands",
            PermissionMode::AcceptEdits => "ask before it runs commands",
            _ => return None,
        };
        self.asking_mode(permission).is_none().then(|| {
            format!(
                "{} is not known to have a mode that makes it {wanted}, so it was not started. Start it with its own settings instead.",
                info.map_or("This agent", |info| info.name)
            )
        })
    }

    fn open_failed(&mut self, error: String, out: &mut Vec<Effect>) {
        out.push(self.notice(
            &scoped(&self.options.id_scope, "open-error"),
            NoticeLevel::Error,
            error.clone(),
        ));
        self.open_error = Some(error);
        self.pump(out);
    }

    fn close_message(&mut self, out: &mut Vec<Effect>) {
        if let Some(open) = self.message.take() {
            out.push(self.message_item(&open, ItemStatus::Completed));
        }
    }

    fn message_item(&self, open: &OpenMessage, status: ItemStatus) -> Effect {
        let body = if open.reasoning {
            ItemBody::Reasoning {
                text: open.text.clone(),
                summary: false,
            }
        } else {
            ItemBody::AssistantMessage {
                text: open.text.clone(),
            }
        };
        Effect::event(Event::Item {
            item: Item {
                id: open.id.clone(),
                turn_id: self.turn(),
                status,
                body,
                parent_item_id: open.parent.clone(),
                sender: None,
                started_at_ms: None,
                ended_at_ms: None,
            },
        })
    }

    fn chunk(&mut self, update: &Value, reasoning: bool, out: &mut Vec<Effect>) {
        self.chunk_under(update, reasoning, None, out);
    }

    /// A text chunk of the chat's own session, or (`child`: the subagent
    /// item, if bound) of a subagent's child session.
    fn chunk_under(
        &mut self,
        update: &Value,
        reasoning: bool,
        child: Option<Option<String>>,
        out: &mut Vec<Effect>,
    ) {
        let own_session = child.is_none();
        let parent = child.flatten();
        let text = content_text(&update["content"]);
        if text.is_empty() {
            return;
        }
        let native = str_at(update, "messageId");
        let continues = self.message.as_ref().is_some_and(|open| {
            open.reasoning == reasoning && (native.is_empty() || open.native_id == native)
        });
        if continues {
            let open = self.message.as_mut().expect("checked above");
            open.text.push_str(&text);
            out.push(Effect::event(Event::TextDelta {
                item_id: open.id.clone(),
                text,
            }));
            return;
        }
        self.close_message(out);
        self.message_seq += 1;
        let prefix = if reasoning { "think" } else { "msg" };
        let id = scoped(
            &self.options.id_scope,
            &if native.is_empty() {
                format!("{prefix}:{}", self.message_seq)
            } else if self.replaying {
                format!("{prefix}:{}:{native}", self.message_seq)
            } else {
                format!("{prefix}:{native}")
            },
        );
        // A child session's message IDs are not this session's: no action on
        // this session can name them.
        if own_session && !native.is_empty() {
            self.native_ids.insert(id.clone(), native.to_owned());
            // A live turn carries no user message ID, only the reply's.
            if !self.replaying
                && let Some(user) = self.turn().and_then(|turn| self.turn_users.remove(&turn))
            {
                self.native_ids.insert(user, native.to_owned());
            }
        }
        let open = OpenMessage {
            id,
            native_id: native.to_owned(),
            reasoning,
            text,
            parent,
        };
        out.push(self.message_item(&open, ItemStatus::Running));
        self.message = Some(open);
    }

    fn tool_update(&mut self, update: &Value, out: &mut Vec<Effect>) {
        self.tool_update_in(update, None, out);
    }

    /// A tool call in the chat's own session, or (`child`: its session and
    /// subagent item) in a subagent's child session.
    fn tool_update_in(
        &mut self,
        update: &Value,
        child: Option<(String, Option<String>)>,
        out: &mut Vec<Effect>,
    ) {
        let id = str_at(update, "toolCallId").to_owned();
        if id.is_empty() {
            return;
        }
        self.close_message(out);
        let turn_id = self.turn();
        self.tool_seq += 1;
        let seq = self.tool_seq;
        let (session, parent_item) = child.unzip();
        let tool = self.tools.entry(id.clone()).or_insert_with(|| Tool {
            turn_id,
            session,
            parent_item: parent_item.flatten(),
            seq,
            ..Tool::default()
        });
        for (key, slot) in [
            ("name", &mut tool.name),
            ("title", &mut tool.title),
            ("kind", &mut tool.kind),
            ("status", &mut tool.status),
        ] {
            let value = str_at(update, key);
            if !value.is_empty() {
                *slot = value.to_owned();
            }
        }
        for (key, slot) in [
            ("rawInput", &mut tool.raw_input),
            ("rawOutput", &mut tool.raw_output),
            ("content", &mut tool.content),
            ("locations", &mut tool.locations),
        ] {
            match update.get(key) {
                Some(Value::Null) | None => {}
                Some(Value::Object(map)) if map.is_empty() => {}
                Some(Value::Array(list)) if list.is_empty() => {}
                Some(value) => *slot = value.clone(),
            }
        }
        let diffs: Vec<Value> = tool
            .content
            .as_array()
            .into_iter()
            .flatten()
            .filter(|block| str_at(block, "type") == "diff")
            .cloned()
            .collect();
        if !diffs.is_empty() {
            tool.diffs = diffs;
        }
        out.push(Effect::event(Event::Item {
            item: tool_item(&scoped(&self.options.id_scope, &id), tool),
        }));
        if matches!(tool.status.as_str(), "completed" | "failed") {
            let child = tool.child.take();
            self.tools.remove(&id);
            // A subagent's tool ends with its child session's work. Without
            // child status updates nothing else closes the child's reply.
            if let Some(child) = child {
                self.end_child(&child, out);
            }
        }
    }

    fn update(&mut self, params: &Value, out: &mut Vec<Effect>) {
        // While loading, the session is the one being reopened.
        let session_id = match &self.session_id {
            Some(id) => Some(id),
            None if self.replaying => self.options.resume.as_ref(),
            None => None,
        };
        if session_id.map(String::as_str) != Some(str_at(params, "sessionId")) {
            return;
        }
        let update = &params["update"];
        // OpenCode marks a subagent's frames on the chat's own session when
        // the child updates were not opted into. Its usage, settings,
        // commands and title are its own session's, never the chat's.
        let child = if self.opencode {
            &update["_meta"][CHILD_SESSION_META]
        } else {
            &Value::Null
        };
        // Facts about the session, kept even while an earlier session's
        // history is replayed on load. None of them shows the prompt was taken.
        match str_at(update, "sessionUpdate") {
            _ if child.is_object() => {}
            "available_commands_update" => return self.commands_update(update, out),
            "usage_update" => return self.usage_update(update, out),
            "config_option_update" => return self.config_options(&update["configOptions"], out),
            "current_mode_update" => {
                let mode = str_at(update, "currentModeId");
                if !mode.is_empty() {
                    self.confirm(Setting::Mode, mode, out);
                }
                return;
            }
            "session_info_update" => {
                if !self.goal_actions.is_empty()
                    && let Some(value) = update["_meta"].get("goal")
                {
                    self.report_goal(value, out);
                }
                if let Some(title) = update["title"].as_str() {
                    out.push(session(SessionInfoUpdate {
                        title: Some(title.to_owned()),
                        ..Default::default()
                    }));
                }
                if self.opencode
                    && !self.replaying
                    && let Some(retry) = update["_meta"].get(RETRY_META)
                {
                    // Retrying shows the agent took the prompt.
                    self.acknowledge(out);
                    out.push(Effect::event(Event::Activity {
                        activity: retry_activity(retry),
                    }));
                }
                if update["_meta"].get(COMPACTION_META).is_none() {
                    return;
                }
            }
            _ => {}
        }
        if self.replaying {
            // A subagent's frames are not the chat's own history.
            if self.replay.is_some() && !child.is_object() {
                self.replay_update(update);
            }
            return;
        }
        // The first update after a prompt shows the agent has taken it.
        self.acknowledge(out);
        if child.is_object() {
            let child_id = str_at(child, "id").to_owned();
            let parent = str_at(child, "parentID").to_owned();
            let title = str_at(child, "title").to_owned();
            return self.child_update(&child_id, &parent, &title, update, out);
        }
        match str_at(update, "sessionUpdate") {
            "agent_message_chunk" => self.chunk(update, false, out),
            "agent_thought_chunk" => self.chunk(update, true, out),
            "tool_call" | "tool_call_update" => self.tool_update(update, out),
            "session_info_update" => self.compaction(&update["_meta"][COMPACTION_META], out),
            "compaction_update" | "compaction_summary_chunk" => self.compaction_update(update, out),
            "plan" => {
                let Some(turn_id) = self.turn() else { return };
                self.close_message(out);
                let entries = update["entries"]
                    .as_array()
                    .map(|entries| {
                        entries
                            .iter()
                            .map(|e| PlanEntry {
                                text: str_at(e, "content").to_owned(),
                                status: plan_status(e),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(Effect::event(Event::Item {
                    item: Item {
                        id: format!("plan:{turn_id}"),
                        turn_id: Some(turn_id),
                        status: ItemStatus::Completed,
                        body: ItemBody::Plan { entries },
                        parent_item_id: None,
                        sender: None,
                        started_at_ms: None,
                        ended_at_ms: None,
                    },
                }));
            }
            _ => {}
        }
    }

    fn acknowledge(&mut self, out: &mut Vec<Effect>) {
        if let Some((event, stop_held)) = self.turns.acknowledge() {
            out.push(event);
            if stop_held {
                out.extend(self.interrupt());
            }
        }
    }

    /// OpenCode's `opencode/session/child_update` notification.
    fn child_notification(&mut self, params: &Value, out: &mut Vec<Effect>) {
        if self.replaying
            || self.session_id.is_none()
            || self.session_id.as_deref() != params["rootSessionId"].as_str()
        {
            return;
        }
        self.acknowledge(out);
        let child_id = str_at(params, "childSessionId").to_owned();
        let parent = str_at(params, "parentSessionId").to_owned();
        let title = str_at(params, "title").to_owned();
        match str_at(params, "type") {
            "update" => self.child_update(&child_id, &parent, &title, &params["update"], out),
            "status" => {
                self.bind_child(&child_id, &parent, &title);
                if matches!(
                    str_at(params, "status"),
                    "completed" | "failed" | "cancelled"
                ) {
                    self.close_child_message(&child_id, out);
                }
            }
            _ => {}
        }
    }

    /// The subagent item a child session's work goes under. A child is bound
    /// to the subagent tool call in its parent session whose description is
    /// the child's title, else to the latest one not yet bound: OpenCode
    /// names no tool call in child frames, and the tool's
    /// `rawOutput.metadata.sessionID` only arrives once it is done.
    fn bind_child(&mut self, child_id: &str, parent: &str, title: &str) -> Option<String> {
        if child_id.is_empty() {
            return None;
        }
        if let Some(child) = self.children.get(child_id) {
            return child.parent_item.clone();
        }
        let root = self.session_id.as_deref();
        let in_parent = |tool: &Tool| match &tool.session {
            None => root == Some(parent),
            Some(session) => session == parent,
        };
        let open = |tool: &Tool| is_subagent(tool) && tool.child.is_none() && in_parent(tool);
        let candidates = self.tools.iter().filter(|(_, tool)| open(tool));
        let by_title = candidates
            .clone()
            .filter(|(_, tool)| !title.is_empty() && subagent_title(tool) == title)
            .max_by_key(|(_, tool)| tool.seq);
        let bound = by_title
            .or_else(|| candidates.max_by_key(|(_, tool)| tool.seq))
            .map(|(id, _)| id.clone());
        let parent_item = bound.as_ref().map(|id| scoped(&self.options.id_scope, id));
        if let Some(id) = &bound
            && let Some(tool) = self.tools.get_mut(id)
        {
            tool.child = Some(child_id.to_owned());
        }
        self.children.insert(
            child_id.to_owned(),
            Child {
                parent_tool: bound,
                parent_item: parent_item.clone(),
                message: None,
                tools: Default::default(),
            },
        );
        parent_item
    }

    /// One session update from a subagent's child session.
    fn child_update(
        &mut self,
        child_id: &str,
        parent: &str,
        title: &str,
        update: &Value,
        out: &mut Vec<Effect>,
    ) {
        let parent_item = self.bind_child(child_id, parent, title);
        let Some(child) = self.children.get_mut(child_id) else {
            return;
        };
        // The child's own open message stands in for the chat's while its
        // frames are handled, so neither closes the other.
        let own = std::mem::replace(&mut self.message, child.message.take());
        match str_at(update, "sessionUpdate") {
            "agent_message_chunk" => {
                self.chunk_under(update, false, Some(parent_item.clone()), out)
            }
            "agent_thought_chunk" => self.chunk_under(update, true, Some(parent_item.clone()), out),
            "tool_call" | "tool_call_update" => {
                let tool_id = str_at(update, "toolCallId").to_owned();
                self.tool_update_in(
                    update,
                    Some((child_id.to_owned(), parent_item.clone())),
                    out,
                );
                self.child_progress(child_id, &tool_id, update, out);
            }
            // The subagent's prompt is its tool's input. Its usage, retries,
            // commands, settings, plan and compaction are its own session's,
            // not the chat's.
            "user_message_chunk"
            | "usage_update"
            | "session_info_update"
            | "available_commands_update"
            | "config_option_update"
            | "current_mode_update"
            | "plan"
            | "compaction_update"
            | "compaction_summary_chunk" => {}
            // Unknown to this version, as in the chat's own session.
            _ => {}
        }
        let message = std::mem::replace(&mut self.message, own);
        if let Some(child) = self.children.get_mut(child_id) {
            child.message = message;
        }
    }

    /// Count a child's tool call into its subagent's progress.
    fn child_progress(
        &mut self,
        child_id: &str,
        tool_id: &str,
        update: &Value,
        out: &mut Vec<Effect>,
    ) {
        let Some(child) = self.children.get_mut(child_id) else {
            return;
        };
        child.tools.insert(tool_id.to_owned());
        let uses = child.tools.len() as u32;
        let Some(parent) = child.parent_tool.clone() else {
            return;
        };
        let Some(tool) = self.tools.get_mut(&parent) else {
            return;
        };
        let progress = tool.progress.get_or_insert_with(SubagentProgress::default);
        progress.tool_uses = Some(uses);
        let name = str_at(update, "name");
        if !name.is_empty() {
            progress.last_tool = Some(name.to_owned());
        }
        out.push(Effect::event(Event::Item {
            item: tool_item(&scoped(&self.options.id_scope, &parent), tool),
        }));
    }

    /// Close a child session's open reply and forget its binding, so a
    /// later subagent handing it more work binds it afresh.
    fn end_child(&mut self, child_id: &str, out: &mut Vec<Effect>) {
        self.close_child_message(child_id, out);
        self.children.remove(child_id);
    }

    /// End every child session's part in the turn that is ending.
    fn end_children(&mut self, out: &mut Vec<Effect>) {
        let mut children: Vec<String> = self.children.keys().cloned().collect();
        children.sort();
        for child in children {
            self.end_child(&child, out);
        }
    }

    fn close_child_message(&mut self, child_id: &str, out: &mut Vec<Effect>) {
        if let Some(open) = self
            .children
            .get_mut(child_id)
            .and_then(|child| child.message.take())
        {
            out.push(self.message_item(&open, ItemStatus::Completed));
        }
    }

    fn replay_update(&mut self, update: &Value) {
        let mut effects = Vec::new();
        match str_at(update, "sessionUpdate") {
            "user_message_chunk" => {
                self.close_message(&mut effects);
                let content = &update["content"];
                let image = content["type"] == "image";
                let text = if image {
                    "[Image attachment]".to_owned()
                } else {
                    content_text(content)
                };
                if text.is_empty() {
                    return;
                }
                let native = str_at(update, "messageId");
                let id = if native.is_empty() {
                    self.message_seq += 1;
                    format!("history-user:{}", self.message_seq)
                } else {
                    format!("history-user:{native}")
                };
                let id = scoped(&self.options.id_scope, &id);
                if !native.is_empty() {
                    self.native_ids.insert(id.clone(), native.to_owned());
                }
                let replay = self.replay.as_ref().expect("checked by caller");
                if let Some(mut item) = replay
                    .snapshot()
                    .items
                    .iter()
                    .find(|item| item.id == id)
                    .cloned()
                {
                    if let ItemBody::UserMessage { text: previous, .. } = &mut item.body {
                        if image && !previous.is_empty() {
                            previous.push('\n');
                        }
                        previous.push_str(&text);
                    }
                    effects.push(Effect::event(Event::Item { item }));
                } else {
                    effects.push(Effect::event(Event::Item {
                        item: Item::new(
                            id,
                            None,
                            ItemStatus::Completed,
                            ItemBody::UserMessage {
                                text,
                                attachments: None,
                                mentions: None,
                                rewind: None,
                                review: None,
                            },
                        ),
                    }));
                }
            }
            "agent_message_chunk" => self.chunk(update, false, &mut effects),
            "agent_thought_chunk" => self.chunk(update, true, &mut effects),
            "tool_call" | "tool_call_update" => self.tool_update(update, &mut effects),
            "session_info_update" => {
                self.compaction(&update["_meta"][COMPACTION_META], &mut effects)
            }
            _ => {}
        }
        let replay = self.replay.as_mut().expect("checked by caller");
        for effect in effects {
            if let Effect::Event(event) = effect {
                replay.apply(&event, 0);
            }
        }
    }

    /// OpenCode's compaction metadata: `started`, then `completed`, under
    /// the message that holds the summary. One divider item for both.
    fn compaction(&mut self, meta: &Value, out: &mut Vec<Effect>) {
        let status = match str_at(meta, "status") {
            "started" => ItemStatus::Running,
            "completed" => ItemStatus::Completed,
            "failed" | "error" => ItemStatus::Failed,
            _ => return,
        };
        self.close_message(out);
        let native = str_at(meta, "messageId");
        let id = if native.is_empty() {
            format!("compaction:{}", self.turn().unwrap_or_default())
        } else {
            format!("compaction:{native}")
        };
        out.push(Effect::event(Event::Item {
            item: Item::new(
                scoped(&self.options.id_scope, &id),
                self.turn(),
                status,
                ItemBody::Compaction {
                    summary: None,
                    stats: None,
                },
            ),
        }));
    }

    /// `compaction_update {compactionId, status, summary?, error?}` and
    /// `compaction_summary_chunk {compactionId, content}`, sent to a client
    /// that declares `session.compaction` (`opencode-sessions` 22–30).
    fn compaction_update(&mut self, update: &Value, out: &mut Vec<Effect>) {
        let native = str_at(update, "compactionId").to_owned();
        if native.is_empty() {
            return;
        }
        self.close_message(out);
        let status = match (str_at(update, "sessionUpdate"), str_at(update, "status")) {
            ("compaction_summary_chunk", _) => {
                let text = content_text(&update["content"]);
                self.compactions
                    .entry(native.clone())
                    .or_default()
                    .push_str(&text);
                ItemStatus::Running
            }
            (_, "in_progress") => {
                self.compactions.entry(native.clone()).or_default();
                out.push(Effect::event(Event::Activity {
                    activity: Some(Activity {
                        kind: ActivityKind::Compacting,
                        message: "Compacting the conversation".into(),
                        attempt: None,
                        max_attempts: None,
                        next_retry_at_ms: None,
                        since_ms: now_ms(),
                    }),
                }));
                ItemStatus::Running
            }
            (_, end @ ("completed" | "failed" | "cancelled")) => {
                out.push(Effect::event(Event::Activity { activity: None }));
                let streamed = self.compactions.remove(&native).unwrap_or_default();
                let summary = content_text(&update["summary"]);
                let summary = if summary.is_empty() {
                    streamed
                } else {
                    summary
                };
                let status = match end {
                    "completed" => ItemStatus::Completed,
                    "failed" => {
                        let why = str_at(update, "error");
                        out.push(self.warn(if why.is_empty() {
                            "Compaction failed.".to_owned()
                        } else {
                            format!("Compaction failed: {why}")
                        }));
                        ItemStatus::Failed
                    }
                    _ => ItemStatus::Cancelled,
                };
                let summary = (end == "completed" && !summary.is_empty()).then_some(summary);
                return out.push(self.compaction_item(&native, status, summary));
            }
            // A status this version does not know: the compaction is still
            // shown, as running, until a known end or the turn's end.
            _ => {
                self.compactions.entry(native.clone()).or_default();
                ItemStatus::Running
            }
        };
        let summary = self
            .compactions
            .get(&native)
            .filter(|summary| !summary.is_empty())
            .cloned();
        out.push(self.compaction_item(&native, status, summary));
    }

    fn compaction_item(&self, native: &str, status: ItemStatus, summary: Option<String>) -> Effect {
        Effect::event(Event::Item {
            item: Item::new(
                scoped(&self.options.id_scope, &format!("compaction:{native}")),
                self.turn(),
                status,
                ItemBody::Compaction {
                    summary,
                    stats: None,
                },
            ),
        })
    }

    fn commands_update(&mut self, update: &Value, out: &mut Vec<Effect>) {
        self.commands = update["availableCommands"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| !str_at(c, "name").is_empty())
            .map(|c| SessionCommand {
                name: str_at(c, "name").trim_start_matches('/').to_owned(),
                description: str_at(c, "description").to_owned(),
                argument_hint: Some(str_at(&c["input"], "hint"))
                    .filter(|h| !h.is_empty())
                    .map(str::to_owned),
                kind: CommandKind::Command,
            })
            .collect();
        if self.can_load && self.can_list && !self.options.require_exact_resume {
            super::driver::session_commands(&mut self.commands);
        }
        self.commands.retain(|command| {
            command.name != "goal"
                || !self.goal_actions.is_empty()
                || (self.opencode_goal_plugin
                    && command.description
                        == "keep working until an objective is met [pause|resume|clear]")
        });
        if !self.goal_actions.is_empty()
            && !self.commands.iter().any(|command| command.name == "goal")
        {
            self.commands.push(SessionCommand {
                name: "goal".into(),
                description: "Show or change the session goal".into(),
                argument_hint: Some("[objective | clear]".into()),
                kind: CommandKind::Command,
            });
        }
        out.push(session(SessionInfoUpdate {
            commands: Some(self.commands.clone()),
            ..Default::default()
        }));
        self.report_capabilities(out);
    }

    /// `usage_update {used, size, cost}`: how full the context is and what
    /// the session has cost.
    fn usage_update(&mut self, update: &Value, out: &mut Vec<Effect>) {
        if let Some(used) = update["used"].as_u64() {
            self.usage.context_used = used;
        }
        if let Some(size) = update["size"].as_u64() {
            self.usage.context_window = Some(size);
        }
        let cost = &update["cost"];
        if let Some(amount) = cost["amount"].as_f64() {
            self.usage.cost = Some(Cost {
                amount,
                currency: Some(str_at(cost, "currency"))
                    .filter(|c| !c.is_empty())
                    .unwrap_or("USD")
                    .to_owned(),
            });
        }
        out.push(session(SessionInfoUpdate {
            usage: Some(self.usage.clone()),
            ..Default::default()
        }));
        self.report_capabilities(out);
    }

    /// The agent's `configOptions` (from `session/new`, `session/load`,
    /// `session/set_config_option` or `config_option_update`). The `model`,
    /// `mode` and `thought_level` categories become the models, modes and
    /// reasoning efforts (CONV-054).
    fn config_options(&mut self, options: &Value, out: &mut Vec<Effect>) {
        let Some(options) = options.as_array() else {
            return;
        };
        let mut update = SessionInfoUpdate::default();
        let mut current_model = None;
        let mut saw_effort = false;
        let mut settings = Vec::new();
        for option in options {
            let category = match str_at(option, "category") {
                "" => str_at(option, "id"),
                category => category,
            };
            let setting = match category {
                "model" => Setting::Model,
                "mode" => Setting::Mode,
                "thought_level" => Setting::Effort,
                _ => {
                    settings.extend(agent_setting(option));
                    continue;
                }
            };
            let id = str_at(option, "id");
            if id.is_empty() {
                continue;
            }
            let choices = select_options(&option["options"]);
            let current = Some(str_at(option, "currentValue"))
                .filter(|v| !v.is_empty())
                .map(str::to_owned);
            match setting {
                Setting::Model => {
                    self.model_control = Some(Control::Config(id.to_owned()));
                    self.models = choices
                        .into_iter()
                        .map(|(id, label, description)| ModelOption {
                            id,
                            label,
                            description,
                        })
                        .collect();
                    update.models = Some(self.models.clone());
                    update.current_model.clone_from(&current);
                    current_model = current;
                }
                Setting::Mode => {
                    self.mode_control = Some(Control::Config(id.to_owned()));
                    self.modes = choices
                        .into_iter()
                        .map(|(id, label, description)| ModeOption {
                            id,
                            label,
                            description,
                        })
                        .collect();
                    update.modes = Some(self.modes.clone());
                    update.current_mode = current.and_then(|mode| self.reported_mode(mode));
                    // OpenCode's Shift+Tab (`agent.cycle`) steps to the next
                    // primary agent, wrapping, in the order this option lists
                    // them: both come from its agent list without subagents
                    // or hidden agents.
                    if self.opencode {
                        update.mode_cycle =
                            Some(self.modes.iter().map(|mode| mode.id.clone()).collect());
                    }
                }
                Setting::Effort => {
                    saw_effort = true;
                    self.effort_control = Some(Control::Config(id.to_owned()));
                    self.efforts = choices
                        .into_iter()
                        .map(|(id, label, description)| EffortOption {
                            id,
                            label,
                            description,
                        })
                        .collect();
                    update.efforts = Some(self.efforts.clone());
                    update.current_effort = current;
                }
            }
        }
        // A model option without an effort option: the new model has no
        // variants, so the effort list is gone (CONV-054).
        if update.models.is_some() && !saw_effort {
            self.effort_control = None;
            self.efforts.clear();
            update.efforts = Some(Vec::new());
        }
        if settings != self.settings {
            self.settings.clone_from(&settings);
            update.settings = Some(settings);
        }
        if update != SessionInfoUpdate::default() {
            out.push(session(update));
        }
        if let Some(model) = current_model {
            self.set_thread_model(model, out);
        }
        self.report_capabilities(out);
    }

    /// The older `modes` / `models` objects on `session/new` (Gemini), read
    /// only when the agent sent no config option for the same thing.
    fn legacy_settings(&mut self, result: &Value, out: &mut Vec<Effect>) {
        let mut update = SessionInfoUpdate::default();
        let modes = &result["modes"];
        if self.mode_control.is_none() && modes["availableModes"].is_array() {
            self.mode_control = Some(Control::Legacy);
            self.modes = modes["availableModes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| !str_at(m, "id").is_empty())
                .map(|m| ModeOption {
                    id: str_at(m, "id").to_owned(),
                    label: label(m, "id"),
                    description: description(m),
                })
                .collect();
            update.modes = Some(self.modes.clone());
            let current = str_at(modes, "currentModeId");
            if !current.is_empty() {
                update.current_mode = self.reported_mode(current.to_owned());
            }
        }
        let models = &result["models"];
        if self.model_control.is_none() && models["availableModels"].is_array() {
            self.model_control = Some(Control::Legacy);
            self.models = models["availableModels"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| !str_at(m, "modelId").is_empty())
                .map(|m| ModelOption {
                    id: str_at(m, "modelId").to_owned(),
                    label: label(m, "modelId"),
                    description: description(m),
                })
                .collect();
            update.models = Some(self.models.clone());
            let current = str_at(models, "currentModelId");
            if !current.is_empty() {
                update.current_model = Some(current.to_owned());
            }
        }
        if update != SessionInfoUpdate::default() {
            out.push(session(update));
        }
    }

    /// `mode`, unless the one the host required is still to be confirmed.
    fn reported_mode(&mut self, mode: String) -> Option<String> {
        if self.mode_unconfirmed {
            self.held_mode = Some(mode);
            return None;
        }
        Some(mode)
    }

    /// The required mode is confirmed, or none is required after all.
    fn mode_confirmed(&mut self, out: &mut Vec<Effect>) {
        self.mode_unconfirmed = false;
        if let Some(mode) = self.held_mode.take() {
            self.confirm(Setting::Mode, &mode, out);
        }
    }

    /// The agent confirmed a model or mode.
    fn confirm(&mut self, setting: Setting, value: &str, out: &mut Vec<Effect>) {
        match setting {
            Setting::Model => {
                out.push(session(SessionInfoUpdate {
                    current_model: Some(value.to_owned()),
                    ..Default::default()
                }));
                self.set_thread_model(value.to_owned(), out);
            }
            Setting::Mode => {
                if let Some(mode) = self.reported_mode(value.to_owned()) {
                    out.push(session(SessionInfoUpdate {
                        current_mode: Some(mode),
                        ..Default::default()
                    }));
                }
            }
            Setting::Effort => {
                out.push(session(SessionInfoUpdate {
                    current_effort: Some(value.to_owned()),
                    ..Default::default()
                }));
            }
        }
    }

    fn set_thread_model(&mut self, model: String, out: &mut Vec<Effect>) {
        if self.thread.model.as_deref() != Some(model.as_str()) {
            self.thread.model = Some(model);
            out.push(Effect::event(Event::Thread {
                thread: self.thread.clone(),
            }));
        }
    }

    /// Report the capabilities if they changed: some are only known once
    /// the agent has said (its commands, its first cost, its options).
    fn report_capabilities(&mut self, out: &mut Vec<Effect>) {
        let capabilities = self.capabilities();
        if self.reported != Some(capabilities) {
            self.reported = Some(capabilities);
            out.push(Effect::event(Event::Capabilities { capabilities }));
        }
    }

    fn warn(&mut self, text: String) -> Effect {
        self.notices += 1;
        let id = scoped(&self.options.id_scope, &format!("notice:{}", self.notices));
        Effect::event(Event::Item {
            item: Item::new(
                id,
                None,
                ItemStatus::Completed,
                ItemBody::Notice {
                    level: NoticeLevel::Warning,
                    text,
                },
            ),
        })
    }

    /// The frame that asks for a model or mode, or nothing if the agent
    /// offers no way to change it. A value the agent did not list is the
    /// host's to refuse (REQ-CONV-026); the agent refuses it too, and the
    /// lists OpenCode sends can be long, so it is passed through.
    fn setting(&mut self, setting: Setting, value: &str, required: bool) -> Vec<Effect> {
        let control = match setting {
            Setting::Model => self.model_control.clone(),
            Setting::Mode => self.mode_control.clone(),
            Setting::Effort => self.effort_control.clone(),
        };
        if value.is_empty() {
            return Vec::new();
        }
        let Some(session_id) = self.session_id.clone() else {
            // Not open yet: what it offers is not known. Asked again once it is.
            if self.open_error.is_none() {
                self.held_settings.retain(|(s, _)| *s != setting);
                self.held_settings.push((setting, value.to_owned()));
            }
            return Vec::new();
        };
        let Some(control) = control else {
            return Vec::new();
        };
        let legacy_value = (control == Control::Legacy).then(|| value.to_owned());
        if control == Control::Legacy && setting == Setting::Effort {
            // The legacy RPCs have no effort form; nothing to send.
            return Vec::new();
        }
        let (method, params) = match (control, setting) {
            (Control::Config(config_id), _) => (
                "session/set_config_option",
                json!({"sessionId": session_id, "configId": config_id, "value": value}),
            ),
            (Control::Legacy, Setting::Model) => (
                "session/set_model",
                json!({"sessionId": session_id, "modelId": value}),
            ),
            (Control::Legacy, Setting::Mode) => (
                "session/set_mode",
                json!({"sessionId": session_id, "modeId": value}),
            ),
            (Control::Legacy, Setting::Effort) => unreachable!("handled above"),
        };
        let call = Call::Setting {
            setting,
            legacy_value,
            required: required.then(|| value.to_owned()),
        };
        vec![self.call(call, method, params)]
    }

    /// Change the model through the agent's own control
    /// (`session/set_config_option`). The snapshot shows the new model
    /// only when the agent confirms it.
    pub fn set_model(&mut self, model: &str) -> Vec<Effect> {
        self.setting(Setting::Model, model, false)
    }

    /// Change the mode (such as OpenCode's build / plan) through the
    /// agent's own control. Shown once the agent confirms it.
    pub fn set_mode(&mut self, mode: &str) -> Vec<Effect> {
        self.setting(Setting::Mode, mode, false)
    }

    /// Change the reasoning effort through the agent's own control
    /// (`session/set_config_option {configId: effort}`). Shown once the
    /// agent confirms it.
    pub fn set_effort(&mut self, effort: &str) -> Vec<Effect> {
        if !effort.is_empty() {
            // While a model change is out and the current model offers no
            // effort, the choice waits for the new model, in place of any
            // older one held for it.
            let model_change = self.calls.values().any(|call| {
                matches!(
                    call,
                    Call::Setting {
                        setting: Setting::Model,
                        ..
                    }
                )
            });
            if self.session_id.is_some() && self.effort_control.is_none() && model_change {
                self.effort_after_model = Some(effort.to_owned());
                return Vec::new();
            }
            // A newer choice replaces one held for the model change.
            self.effort_after_model = None;
        }
        self.setting(Setting::Effort, effort, false)
    }

    /// Run the agent's own `compact` command, when it lists one. It is
    /// sent as a message and queued like one.
    pub fn compact(&mut self) -> Vec<Effect> {
        if !self.commands.iter().any(|c| c.name == "compact") {
            return Vec::new();
        }
        self.send_message(
            &UserMessage {
                text: "/compact".into(),
                ..Default::default()
            },
            &[],
        )
        .unwrap_or_default()
    }

    /// Submit a message with its images and file mentions, numbering it
    /// and its turn here. Queued like [`Driver::send`].
    pub fn send_message(
        &mut self,
        msg: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.own_sends += 1;
        let n = self.own_sends;
        let ids = SendIds {
            message_id: scoped(&self.options.id_scope, &format!("user-{n}")),
            turn_id: scoped(&self.options.id_scope, &format!("turn-{n}")),
        };
        self.send_with_ids(ids, msg, attachments)
    }

    /// Submit a message under IDs the host chose. Images become `image`
    /// prompt parts, other attachments become embedded resources when supported,
    /// and mentions remain resource links.
    pub fn send_with_ids(
        &mut self,
        ids: SendIds,
        msg: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        if slash_command(&msg.text).0 == Some("goal")
            && (!msg.attachments.is_empty() || !msg.mentions.is_empty())
        {
            return Err(DriverError::InvalidDecision("/goal takes text only".into()));
        }
        if msg.attachments.len() != attachments.len()
            || attachments
                .iter()
                .any(|attachment| !matches!(attachment, PreparedAttachment::Bytes(_)))
        {
            return Err(DriverError::InvalidDecision(
                "attachment content is missing".into(),
            ));
        }
        let turn_id = ids.turn_id.clone();
        self.turn_users
            .insert(ids.turn_id.clone(), ids.message_id.clone());
        let mut out = vec![self.turns.submit_message(ids, msg)?];
        if !msg.attachments.is_empty() || !msg.mentions.is_empty() || msg.sender.is_some() {
            self.extras
                .insert(turn_id, (msg.clone(), attachments.to_vec()));
        }
        self.pump(&mut out);
        Ok(out)
    }

    /// The prompt for a message: its text, then each image as an `image`
    /// part (when the agent takes images), embedded files, and mention links.
    fn prompt(
        &mut self,
        msg: &UserMessage,
        attachments: &[PreparedAttachment],
        out: &mut Vec<Effect>,
    ) -> Vec<Value> {
        let mut parts = Vec::new();
        if !msg.text.is_empty() {
            parts.push(json!({"type": "text", "text": msg.text}));
        }
        for (attachment, prepared) in msg.attachments.iter().zip(attachments) {
            let path = self.absolute(&attachment.path);
            if !attachment.mime.starts_with("image/") {
                if self.prompt_embedded
                    && let PreparedAttachment::Bytes(bytes) = prepared
                {
                    parts.push(json!({
                        "type": "resource",
                        "resource": {
                            "uri": file_uri(&path),
                            "mimeType": attachment.mime,
                            "blob": base64::engine::general_purpose::STANDARD.encode(bytes),
                        },
                    }));
                } else {
                    out.push(self.warn(format!(
                        "{} was not sent: this agent does not take embedded files.",
                        file_name(&path)
                    )));
                }
                continue;
            }
            if !self.prompt_image {
                let text = format!(
                    "{} was not sent: this agent does not take images.",
                    file_name(&path)
                );
                out.push(self.warn(text));
                continue;
            }
            if let PreparedAttachment::Bytes(bytes) = prepared {
                parts.push(json!({
                    "type": "image",
                    "mimeType": attachment.mime,
                    "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                }));
            }
        }
        for mention in &msg.mentions {
            parts.push(resource_link(&self.absolute(&mention.path)));
        }
        // Native slash commands can be accepted before the agent advertises them.
        if msg.text.trim_start().starts_with('/') {
            return parts;
        }
        if let Some(context) = msg.sender_context() {
            parts.push(json!({"type": "text", "text": context}));
        }
        if self.assistant_workspace_context
            && let Some(note) = self.options.workspace_instructions.take()
        {
            parts.push(json!({
                "type": "text",
                "text": note,
                "annotations": {"audience": ["assistant"]},
            }));
        }
        parts
    }

    fn absolute(&self, path: &str) -> String {
        if Path::new(path).is_absolute() || path.starts_with('/') {
            path.to_owned()
        } else {
            Path::new(&self.options.cwd)
                .join(path)
                .to_string_lossy()
                .into_owned()
        }
    }

    fn open_session(&mut self, out: &mut Vec<Effect>) {
        let servers: Vec<Value> = self
            .options
            .host_mcp_servers()
            .map(|server| {
                let env: Vec<Value> = server
                    .env
                    .iter()
                    .map(|(name, value)| json!({"name": name, "value": value}))
                    .collect();
                json!({
                    "name": server.name, "command": server.command,
                    "args": server.args, "env": env,
                })
            })
            .collect();
        let mut params = json!({"cwd": self.options.cwd, "mcpServers": servers});
        if let (Some(channel), Some(note)) =
            (self.system_prompt, &self.options.workspace_instructions)
        {
            match channel {
                SystemPrompt::Standard => {
                    params["systemPrompt"] =
                        json!({"mode": "append", "content": [{"type": "text", "text": note}]});
                }
                SystemPrompt::Antigravity => {
                    params["_meta"] = json!({"antigravity": {"systemPrompt": {"append": note}}});
                }
            }
        }
        if let Some(SessionOrigin::Fork {
            session_id,
            native_at,
        }) = self.options.fork.clone()
        {
            if native_at.is_some() || !self.can_fork || !self.can_load {
                self.open_failed(
                    "This agent can only copy a whole session it can reopen.".into(),
                    out,
                );
                return;
            }
            params["sessionId"] = session_id.into();
            out.push(self.call(Call::Fork, "session/fork", params));
            return;
        }
        if let Some(session_id) = self.options.resume.clone() {
            if self.can_load {
                if self.options.import_history && self.verified_resume_cwd.is_none() {
                    if !self.can_list {
                        self.open_failed("This adapter cannot verify the worktree of an explicitly selected session.".into(), out);
                        return;
                    }
                    let cwd = self.options.cwd.clone();
                    out.push(self.verify_resume_scope(None, 32, cwd));
                    return;
                }
                params["sessionId"] = session_id.into();
                self.replaying = true;
                if self.options.import_history {
                    self.replay = Some(super::Conversation::new(
                        "",
                        self.thread.clone(),
                        self.capabilities(),
                    ));
                }
                out.push(self.call(Call::OpenSession { loading: true }, "session/load", params));
                return;
            }
            if self.can_resume && !self.options.import_history {
                params["sessionId"] = session_id.into();
                out.push(self.call(
                    Call::OpenSession { loading: true },
                    "session/resume",
                    params,
                ));
                return;
            }
            if self.options.require_exact_resume {
                self.open_failed(
                    "This ACP adapter cannot reopen this Point Guard conversation. Start a new conversation to continue.".into(),
                    out,
                );
                return;
            }
            if self.options.restore_only {
                return;
            }
            out.push(self.notice(
                &scoped(&self.options.id_scope, "no-resume"),
                NoticeLevel::Warning,
                "This agent cannot reopen an earlier session, so a new one was started.".into(),
            ));
        }
        if !self.options.restore_only {
            out.push(self.call(Call::OpenSession { loading: false }, "session/new", params));
        }
    }

    fn verify_resume_scope(
        &mut self,
        cursor: Option<&str>,
        remaining_pages: u8,
        cwd: String,
    ) -> Effect {
        let mut params = json!({"cwd": cwd});
        if let Some(cursor) = cursor {
            params["cursor"] = cursor.into();
        }
        self.call(
            Call::VerifyResumeScope {
                remaining_pages,
                cwd,
            },
            "session/list",
            params,
        )
    }

    /// Open the session again when the agent failed only because its service
    /// is still starting ([`STARTING_ERRORS`]), up to [`OPEN_RETRIES`] times.
    fn retry_opening(&mut self, frame: &Value, out: &mut Vec<Effect>) -> bool {
        if frame.get("error").is_none()
            || self.open_retries >= OPEN_RETRIES
            || !STARTING_ERRORS.contains(&str_at(&frame["error"]["data"], "errorName"))
        {
            return false;
        }
        self.open_retries += 1;
        self.replay = None;
        self.open_session(out);
        true
    }

    /// Sign in when the agent refuses a session for want of it (-32000), and
    /// open the session after. Tried once. Only the host's own choice, or a
    /// method known to use a saved sign-in, is used: a session can open with
    /// nobody there to finish a new one.
    fn sign_in(&mut self, frame: &Value, out: &mut Vec<Effect>) -> bool {
        let error = &frame["error"];
        let refused = error["code"].as_i64() == Some(-32000)
            || str_at(error, "message").starts_with("Authentication required");
        self.open_failure = refused.then_some(FailureKind::Auth);
        if self.signed_in || !refused {
            return false;
        }
        let offered = |id: &str| self.auth_methods.iter().any(|method| method == id);
        let method = match self.options.auth_method.as_deref() {
            Some(chosen) => Some(chosen).filter(|id| offered(id)),
            None => SAVED_SIGN_INS
                .into_iter()
                .find(|id| offered(id))
                .or_else(|| {
                    let own = if self.antigravity {
                        ANTIGRAVITY_SIGN_IN
                    } else {
                        QODER_SIGN_IN
                    };
                    Some(own).filter(|id| !self.options.restore_only && offered(id))
                }),
        };
        let Some(method) = method.map(str::to_owned) else {
            return false;
        };
        self.signed_in = true;
        self.replay = None;
        let mut params = json!({"methodId": method});
        if matches!(method.as_str(), "cached_token" | "xai.api_key") {
            params["_meta"] = json!({"headless": true});
        }
        let browser = match method.as_str() {
            ANTIGRAVITY_SIGN_IN => Some("with Google"),
            QODER_SIGN_IN => Some("to Qoder"),
            _ => None,
        };
        if let Some(to) = browser {
            out.push(self.notice(
                &scoped(&self.options.id_scope, "sign-in"),
                NoticeLevel::Info,
                format!("Signing in {to}. If your browser opens, finish there."),
            ));
        }
        out.push(self.call(Call::SignIn, "authenticate", params));
        true
    }

    /// The folder OpenCode lists this chat's session under: where a reopened
    /// session was found, else the canonical folder it was made in.
    fn list_cwd(&self) -> String {
        self.verified_resume_cwd
            .clone()
            .unwrap_or_else(|| self.options.cwd.clone())
    }

    fn sign_in_hint(&self) -> String {
        if self.auth_hint.is_empty() {
            String::new()
        } else {
            format!(" ({})", self.auth_hint)
        }
    }

    fn response(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        if frame["id"].as_str().is_some() && frame["id"].as_str() == self.title_lookup.as_deref() {
            self.title_lookup = None;
            self.title_listed(&frame["result"], out);
            if std::mem::take(&mut self.title_recheck) {
                self.look_up_title(out);
            }
            return;
        }
        let Some(call) = frame["id"].as_u64().and_then(|id| self.calls.remove(&id)) else {
            return;
        };
        let error = frame.get("error").map(|e| {
            let message = str_at(e, "message");
            if message.is_empty() {
                "request failed".to_owned()
            } else {
                message.to_owned()
            }
        });
        let result = &frame["result"];
        match call {
            Call::Initialize => {
                if let Some(error) = error {
                    self.open_failed(format!("The agent could not start: {error}"), out);
                    return;
                }
                if self.options.require_exact_resume
                    && result["protocolVersion"].as_u64() != Some(1)
                {
                    self.open_failed(
                        "Point Guard needs an adapter that speaks ACP v1 over stdio.".into(),
                        out,
                    );
                    return;
                }
                let agent = &result["agentCapabilities"];
                self.initialized = true;
                self.can_load = agent["loadSession"].as_bool().unwrap_or(false);
                self.can_resume = agent["sessionCapabilities"]["resume"].is_object();
                self.can_list = agent["sessionCapabilities"]["list"].is_object();
                self.can_fork = agent["sessionCapabilities"]["fork"].is_object();
                self.can_delete = agent["sessionCapabilities"]["delete"].is_object();
                self.prompt_image = agent["promptCapabilities"]["image"]
                    .as_bool()
                    .unwrap_or(false);
                self.prompt_embedded = agent["promptCapabilities"]["embeddedContext"]
                    .as_bool()
                    .unwrap_or(false);
                // ACP's embeddedContext alone says nothing about audience
                // handling. OpenCode documents an assistant-only text part.
                let info = &result["agentInfo"];
                let goal = &result["_meta"]["goal"];
                if goal["version"] == 1 && goal["controlMethod"] == "_session/goal" {
                    self.goal_actions = goal["actions"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .filter(|action| matches!(*action, "set" | "clear" | "pause" | "resume"))
                        .map(str::to_owned)
                        .collect();
                }
                self.claude_goal_storage = info["name"] == "@agentclientprotocol/claude-agent-acp"
                    && !self.goal_actions.is_empty();
                self.opencode = info["name"] == "OpenCode";
                let antigravity = &agent["_meta"]["antigravity"];
                self.antigravity = antigravity.is_object()
                    || str_at(info, "name")
                        .to_ascii_lowercase()
                        .contains("antigravity");
                self.model_unsure = info["name"] == "Copilot";
                self.system_prompt = if agent["sessionCapabilities"]["systemPrompt"].is_object() {
                    Some(SystemPrompt::Standard)
                } else if antigravity["systemPrompt"]["append"] == true {
                    Some(SystemPrompt::Antigravity)
                } else {
                    None
                };
                self.opencode_goal_plugin = info["name"] == "OpenCode"
                    && info["version"]
                        .as_str()
                        .and_then(super::version_parts)
                        .is_some_and(|version| {
                            version.as_slice() >= &[2, 3, 0] && version.first() == Some(&2)
                        });
                self.assistant_workspace_context = self.system_prompt.is_none()
                    && self.prompt_embedded
                    && info["name"].as_str() == Some("OpenCode")
                    && info["version"]
                        .as_str()
                        .and_then(super::version_parts)
                        .is_some_and(|version| {
                            version.first() == Some(&2) && version.as_slice() >= &[2, 1, 3]
                        });
                self.native_follow_up = !self.options.require_exact_resume
                    && result["protocolVersion"] == 1
                    && matches!(
                        info["name"].as_str(),
                        Some("OpenCode" | "openma-pi-acp" | "pi-acp")
                    )
                    && result["_meta"]["steering"]["supported"].as_bool() == Some(true);
                self.minimax_steer = !self.options.require_exact_resume
                    && [&result["_meta"], &agent["_meta"]].iter().any(|meta| {
                        meta[MINIMAX_EXTENSIONS]["methods"]
                            .as_array()
                            .is_some_and(|methods| methods.iter().any(|m| m == MINIMAX_STEER))
                    });
                self.native_follow_up |= self.minimax_steer;
                // Only now is it known what this agent can do.
                self.report_capabilities(out);
                self.auth_hint = result["authMethods"]
                    .as_array()
                    .and_then(|methods| methods.first())
                    .map(|m| str_at(m, "description").to_owned())
                    .unwrap_or_default();
                self.auth_methods = result["authMethods"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|method| method["id"].as_str())
                    .map(str::to_owned)
                    .collect();
                self.open_session(out);
            }
            Call::SignIn => {
                if let Some(error) = error {
                    let hint = self.sign_in_hint();
                    self.open_failed(format!("The agent could not sign in: {error}{hint}"), out);
                    return;
                }
                self.open_session(out);
            }
            Call::ListSessions {
                request_id,
                also,
                mut found,
                as_given,
            } => {
                if let (Some(folder), Some(error)) = (&as_given, &error) {
                    // The canonical folder's sessions stand; the failure is
                    // said apart from them.
                    let text =
                        format!("Sessions saved under {folder} could not be listed: {error}");
                    out.push(self.warn(text));
                    out.push(Effect::NativeSessions {
                        request_id,
                        result: Ok(found),
                    });
                    return;
                }
                let result = match (error, result["sessions"].as_array()) {
                    (Some(error), _) => Err(error),
                    (None, None) => Err("The adapter returned an invalid session list.".into()),
                    (None, Some(sessions)) => Ok(sessions
                        .iter()
                        .filter_map(|session| {
                            Some(NativeSession {
                                id: session["sessionId"].as_str()?.to_owned(),
                                cwd: session["cwd"].as_str()?.to_owned(),
                                label: str_at(session, "title").to_owned(),
                                // ACP's `SessionInfo` has an ISO 8601 `updatedAt` only.
                                updated_at_ms: session["updatedAt"]
                                    .as_str()
                                    .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok())
                                    .map(|at| at.timestamp_millis()),
                                created_at_ms: None,
                            })
                        })
                        .collect::<Vec<_>>()),
                };
                let result = result.map(|sessions| {
                    for session in sessions {
                        if !found.iter().any(|seen| seen.id == session.id) {
                            found.push(session);
                        }
                    }
                    found
                });
                match (result, also) {
                    (Ok(found), Some(cwd)) => {
                        let call = Call::ListSessions {
                            request_id,
                            also: None,
                            found,
                            as_given: Some(cwd.clone()),
                        };
                        out.push(self.call(call, "session/list", json!({"cwd": cwd})));
                    }
                    (result, _) => out.push(Effect::NativeSessions { request_id, result }),
                }
            }
            Call::Fork => {
                let id = str_at(result, "sessionId");
                if self.retry_opening(frame, out) || self.sign_in(frame, out) {
                    return;
                }
                if let Some(error) = error {
                    self.open_failed(
                        format!("The agent could not copy the session: {error}"),
                        out,
                    );
                    return;
                }
                if id.is_empty() {
                    self.open_failed("The agent returned no session id for the copy".into(), out);
                    return;
                }
                // Load the copy, made here, to show its history.
                self.options.fork = None;
                self.options.resume = Some(id.to_owned());
                self.options.import_history = true;
                self.verified_resume_cwd = Some(self.options.cwd.clone());
                self.open_session(out);
            }
            Call::VerifyResumeScope {
                remaining_pages,
                cwd: listed,
            } => {
                if self.sign_in(frame, out) {
                    return;
                }
                let cwd = result["sessions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|session| session["sessionId"].as_str() == self.options.resume.as_deref())
                    .and_then(|session| session["cwd"].as_str())
                    .filter(|cwd| !cwd.is_empty());
                if let Some(error) = error {
                    self.open_failed(
                        format!("The adapter could not verify the session scope: {error}"),
                        out,
                    );
                } else if let Some(cwd) = cwd {
                    self.verified_resume_cwd = Some(cwd.to_owned());
                    self.open_session(out);
                } else if let Some(cursor) = result["nextCursor"].as_str().filter(|_| {
                    remaining_pages > 1
                        && result["sessions"]
                            .as_array()
                            .is_some_and(|sessions| !sessions.is_empty())
                }) {
                    out.push(self.verify_resume_scope(Some(cursor), remaining_pages - 1, listed));
                } else if listed == self.options.cwd
                    && let Some(given) = self.given_cwd.clone()
                {
                    // Made through a symlink: listed under the path as given.
                    out.push(self.verify_resume_scope(None, 32, given));
                } else {
                    self.open_failed(
                        "The adapter did not list this session in the current worktree.".into(),
                        out,
                    );
                }
            }
            Call::OpenSession { loading } => {
                self.replaying = false;
                if self.retry_opening(frame, out) || self.sign_in(frame, out) {
                    return;
                }
                if let Some(error) = error {
                    let hint = self.sign_in_hint();
                    self.open_failed(
                        format!("The agent could not open a session: {error}{hint}"),
                        out,
                    );
                    return;
                }
                if self.options.require_exact_resume && !result.is_object() {
                    self.open_failed(
                        "The Point Guard adapter returned an invalid ACP session response.".into(),
                        out,
                    );
                    return;
                }
                let id = if loading {
                    self.options.resume.clone().unwrap_or_default()
                } else {
                    str_at(result, "sessionId").to_owned()
                };
                if loading
                    && result["sessionId"]
                        .as_str()
                        .is_some_and(|actual| actual != id)
                {
                    self.open_failed(
                        "The adapter opened a different session than requested.".into(),
                        out,
                    );
                    return;
                }
                if id.is_empty() {
                    self.open_failed("The agent returned no session id".into(), out);
                    return;
                }
                self.session_id = Some(id.clone());
                if let Some(mut replay) = self.replay.take() {
                    let mut effects = Vec::new();
                    self.close_message(&mut effects);
                    for effect in effects {
                        if let Effect::Event(event) = effect {
                            replay.apply(&event, 0);
                        }
                    }
                    self.tools.clear();
                    out.push(Effect::NativeHistory {
                        items: super::Conversation::from_snapshot(replay.snapshot().clone())
                            .snapshot()
                            .items
                            .clone(),
                        limited: false,
                    });
                }
                if !self.goal_actions.is_empty() {
                    if let Some(value) = result["_meta"].get("goal") {
                        self.report_goal(value, out);
                    } else if !loading {
                        self.report_goal(&Value::Null, out);
                    }
                }
                let model = result["configOptions"]
                    .as_array()
                    .and_then(|options| {
                        options
                            .iter()
                            .find(|o| str_at(o, "category") == "model")
                            .map(|o| str_at(o, "currentValue"))
                    })
                    .filter(|m| !m.is_empty())
                    .or_else(|| {
                        Some(str_at(&result["models"], "currentModelId")).filter(|m| !m.is_empty())
                    });
                let thread = Thread {
                    agent_version: self.options.agent_version.clone(),
                    driver: DriverKind::Acp,
                    native_session_id: Some(id),
                    model: model.map(str::to_owned).or(self.thread.model.clone()),
                };
                if thread != self.thread {
                    self.thread = thread.clone();
                    out.push(Effect::event(Event::Thread { thread }));
                }
                self.config_options(&result["configOptions"], out);
                self.legacy_settings(result, out);
                self.report_capabilities(out);
                if loading {
                    // A reopened session may have been titled long ago.
                    self.look_up_title(out);
                }
                // The configured model, then anything asked for while the
                // session was opening, before the first prompt.
                let mut settings = std::mem::take(&mut self.held_settings);
                if let Some(model) = self.options.model.clone()
                    && (self.model_unsure || model != model_now(result))
                    && !settings.iter().any(|(s, _)| *s == Setting::Model)
                {
                    settings.insert(0, (Setting::Model, model));
                }
                if let Some(mode) = self.required_mode(&mut settings) {
                    let plan = self.options.permission == PermissionMode::Plan;
                    // An agent may take a mode it does not have and change
                    // nothing, so it has to be one it offers.
                    let offered = plan || self.modes.iter().any(|option| option.id == mode);
                    let request = if offered {
                        self.setting(Setting::Mode, &mode, true)
                    } else {
                        Vec::new()
                    };
                    if request.is_empty() {
                        self.open_failed(
                            if plan {
                                "The agent does not offer plan mode.".into()
                            } else {
                                format!(
                                    "The agent does not offer its {mode} mode, so it may act without asking."
                                )
                            },
                            out,
                        );
                        return;
                    }
                    out.extend(request);
                } else {
                    self.mode_confirmed(out);
                }
                let model_change = self.model_control.is_some()
                    && settings
                        .iter()
                        .any(|(setting, _)| *setting == Setting::Model);
                for (setting, value) in settings {
                    if setting == Setting::Effort && model_change && self.effort_control.is_none() {
                        self.effort_after_model = Some(value);
                        continue;
                    }
                    out.extend(self.setting(setting, &value, false));
                }
                self.pump(out);
            }
            Call::FollowUp { item } => {
                let owned = error.is_none()
                    && (result["outcome"] == "injected"
                        || (self.minimax_steer && result["mode"] == "steered"));
                let method_missing = frame.get("result").is_none()
                    && frame["error"]["code"].as_i64() == Some(-32601);
                let fallback = method_missing
                    || (self.minimax_steer
                        && (frame["error"]["code"].as_i64() == Some(-32602)
                            || error
                                .as_ref()
                                .is_some_and(|error| error.contains("nothing was queued"))))
                    || (error.is_none()
                        && result["outcome"] == "promptRequired"
                        && result["reason"] == "noRunningTurn");
                // Some Pi adapters also return "turnEnded" after a failed
                // downstream RPC. That reason does not prove non-delivery.
                if method_missing {
                    self.native_follow_up = false;
                    self.report_capabilities(out);
                }
                if owned {
                    out.push(Effect::NativeInboxAccepted {
                        message_id: item.id.clone(),
                    });
                    out.push(Effect::event(Event::Unqueued {
                        id: item.id.clone(),
                    }));
                    out.push(Effect::event(Event::Item { item: *item }));
                } else {
                    out.push(Effect::Steer {
                        message_id: item.id,
                        outcome: if fallback {
                            super::SteerOutcome::QueuedForNextTurn
                        } else {
                            super::SteerOutcome::Uncertain
                        },
                        fallback,
                    });
                }
                self.pump(out);
            }
            Call::Goal {
                command,
                message_id,
            } => {
                if error.is_none()
                    && let Some(id) = message_id.clone().or_else(|| self.turn())
                {
                    self.goal_confirmation = Some((command, id));
                    self.confirm_goal(out);
                }
                if let Some(message_id) = message_id {
                    out.push(Effect::ControlComplete { message_id, error });
                } else {
                    self.finish_goal(error, out);
                }
            }
            Call::Prompt => {
                self.close_message(out);
                self.end_children(out);
                if let Some(turn) = self.turn() {
                    // A turn with no text of its own leaves its user unanchored.
                    self.turn_users.remove(&turn);
                }
                let interrupted = self.turns.interrupting;
                // -32000 is the protocol's "authentication required"; OpenCode
                // also says so when the model's provider is not signed in.
                let error_name = if self.opencode {
                    str_at(&frame["error"]["data"], "errorName")
                } else {
                    ""
                };
                let failure = error.as_ref().map(|message| {
                    if frame["error"]["code"].as_i64() == Some(-32000)
                        || message.starts_with("Authentication required")
                        || error_name == "provider.auth"
                    {
                        FailureKind::Auth
                    } else if matches!(
                        error_name,
                        "provider.free-limit" | "provider.quota" | "provider.rate-limit"
                    ) {
                        FailureKind::UsageLimit
                    } else {
                        FailureKind::Other
                    }
                });
                // OpenCode wraps a provider's own message as an internal error.
                let error = error.map(|message| {
                    if error_name.starts_with("provider.") {
                        message
                            .strip_prefix("Internal error: ")
                            .unwrap_or(&message)
                            .to_owned()
                    } else {
                        message
                    }
                });
                if self.options.require_exact_resume
                    && failure == Some(FailureKind::Auth)
                    && !interrupted
                {
                    out.push(self.warn("Sign in to the Point Guard adapter or its provider on this computer. Check history before submitting again.".into()));
                }
                let stop_reason = result["stopReason"].as_str().map(str::to_owned);
                if stop_reason.is_some()
                    && let Some((acknowledged, _)) = self.turns.acknowledge()
                {
                    out.push(acknowledged);
                }
                let (status, error) = match (error, stop_reason.as_deref().unwrap_or_default()) {
                    (Some(_), _) if interrupted => (TurnStatus::Interrupted, None),
                    (Some(error), _) => (TurnStatus::Failed, Some(error)),
                    (None, "cancelled") => (TurnStatus::Interrupted, None),
                    (None, "refusal") => (
                        TurnStatus::Failed,
                        Some("The agent declined to continue.".to_owned()),
                    ),
                    (None, "max_tokens") => (
                        TurnStatus::Failed,
                        Some("The agent reached its token limit before finishing.".into()),
                    ),
                    (None, "max_turn_requests") => (
                        TurnStatus::Failed,
                        Some("The agent reached its request limit before finishing.".into()),
                    ),
                    (None, "end_turn") => (TurnStatus::Completed, None),
                    (None, _) => (
                        TurnStatus::Failed,
                        Some("The agent returned an unrecognized stop reason.".into()),
                    ),
                };
                self.tools.clear();
                self.pending.clear();
                // `PromptResponse.usage`: what this turn used.
                // ACP has no session total, so it is the sum of every turn
                // since the chat opened the session (OpenCode sums a turn's
                // steps into `PromptResponse.usage`).
                let usage = token_counts(&result["usage"]).map(|counts| {
                    self.usage.last = Some(counts);
                    self.usage.total = Some(add_counts(self.usage.total, counts));
                    out.push(session(SessionInfoUpdate {
                        usage: Some(self.usage.clone()),
                        ..Default::default()
                    }));
                    Usage {
                        total: self.usage.total,
                        last: Some(counts),
                        context_used: self.usage.context_used,
                        context_window: self.usage.context_window,
                        ..Default::default()
                    }
                });
                if let Some(turn_id) = self.turns.finish() {
                    out.push(Effect::event(Event::TurnEnded {
                        stop_reason,
                        ended_at_ms: None,
                        failure: if status == TurnStatus::Failed {
                            failure.or(Some(FailureKind::Other))
                        } else {
                            None
                        },
                        retry_at_ms: None,
                        turn_id,
                        status,
                        error,
                        usage,
                    }));
                }
                self.look_up_title(out);
                self.pump(out);
            }
            Call::Option { label } => {
                if let Some(error) = error {
                    out.push(self.warn(format!("{label} was not changed: {error}")));
                } else {
                    self.config_options(&result["configOptions"], out);
                }
                self.pump(out);
            }
            Call::Setting {
                setting,
                legacy_value,
                required,
            } => {
                if let Some(error) = error {
                    if let Some(mode) = required {
                        self.open_failed(
                            format!("The agent could not enter {mode} mode: {error}"),
                            out,
                        );
                        return;
                    }
                    let text = format!("The {} was not changed: {error}", setting.noun());
                    out.push(self.warn(text));
                } else if let Some(value) = legacy_value {
                    // The legacy RPC confirms the requested value with an empty result.
                    self.confirm(setting, &value, out);
                    if required.is_some() {
                        self.mode_confirmed(out);
                    }
                } else {
                    let options = &result["configOptions"];
                    self.config_options(options, out);
                    if let Some(mode) = required {
                        let confirmed = options.as_array().is_some_and(|options| {
                            options.iter().any(|option| {
                                first(option, &["category", "id"]) == "mode"
                                    && str_at(option, "currentValue") == mode
                            })
                        });
                        if !confirmed {
                            self.open_failed(
                                format!("The agent did not confirm {mode} mode."),
                                out,
                            );
                            return;
                        }
                        self.mode_confirmed(out);
                    }
                }
                if setting == Setting::Model
                    && let Some(effort) = self.effort_after_model.take()
                {
                    if self.effort_control.is_some() {
                        out.extend(self.setting(Setting::Effort, &effort, false));
                    } else {
                        let text =
                            "The effort was not changed: the model does not offer effort levels.";
                        out.push(self.warn(text.into()));
                    }
                }
                self.pump(out);
            }
        }
    }

    /// An adapter can recycle a JSON-RPC ID after replying. Each visible request
    /// keeps a unique ID so a delayed answer cannot authorize a different tool.
    fn point_guard_request_id(&mut self, rpc_id: &Value) -> Option<String> {
        if !(rpc_id.is_string() || rpc_id.is_number())
            || self
                .pending
                .values()
                .any(|pending| pending.rpc_id == *rpc_id)
        {
            return None;
        }
        self.request_sequence += 1;
        Some(scoped(
            &self.options.id_scope,
            &format!("request-{}", self.request_sequence),
        ))
    }

    fn permission(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let rpc_id = frame["id"].clone();
        let params = &frame["params"];
        if self.options.require_exact_resume
            && (self.replaying
                || self.session_id.as_deref() != params["sessionId"].as_str()
                || self.session_id.is_none()
                || self.turn().is_none())
        {
            out.push(Effect::Write(json!({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {"outcome": {"outcome": "cancelled"}},
            })));
            return;
        }
        let id = if self.options.require_exact_resume {
            let Some(id) = self.point_guard_request_id(&rpc_id) else {
                return;
            };
            id
        } else {
            let id = rpc_id
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| rpc_id.to_string());
            scoped(&self.options.id_scope, &format!("rpc-{id}"))
        };
        let mut stop_held = false;
        // Some agents ask for permission before emitting any session update.
        // The request itself proves the active prompt reached this session.
        if params["sessionId"].as_str() == self.session_id.as_deref()
            && self.calls.values().any(|call| matches!(call, Call::Prompt))
            && let Some((event, stop)) = self.turns.acknowledge()
        {
            out.push(event);
            stop_held = stop;
        }
        let call = &params["toolCall"];
        let tool_id = str_at(call, "toolCallId");
        if !tool_id.is_empty() {
            self.tool_update(call, out);
        }
        let kind = match str_at(call, "kind") {
            "execute" => RequestKind::Command,
            "edit" | "delete" | "move" => RequestKind::FileChange,
            _ => RequestKind::Tool,
        };
        let command = command_of(&call["rawInput"]);
        let path = str_at(&call["locations"][0], "path");
        let title = str_at(call, "title");
        let request = RuntimeRequest {
            id,
            turn_id: self.turn(),
            item_id: (!tool_id.is_empty()).then(|| scoped(&self.options.id_scope, tool_id)),
            kind,
            title: match kind {
                RequestKind::Command => "Run a command".to_owned(),
                RequestKind::FileChange => "Edit a file".to_owned(),
                _ if title.is_empty() => "Use a tool".to_owned(),
                _ => title.to_owned(),
            },
            detail: [command.as_str(), path, title]
                .into_iter()
                .find(|s| !s.is_empty())
                .unwrap_or("")
                .to_owned(),
            // Antigravity warns when an "always" would cover too much.
            reason: params["options"]
                .as_array()
                .into_iter()
                .flatten()
                .find_map(|option| option["_meta"]["agy.security.warning"].as_str())
                .map(str::to_owned),
            options: params["options"]
                .as_array()
                .map(|options| {
                    options
                        .iter()
                        .map(|o| RequestOption {
                            id: str_at(o, "optionId").to_owned(),
                            label: str_at(o, "name").to_owned(),
                            kind: match str_at(o, "kind") {
                                "allow_once" => OptionKind::AllowOnce,
                                "allow_always" => OptionKind::AllowAlways,
                                "reject_once" | "reject_always" => OptionKind::Deny,
                                _ => OptionKind::Other,
                            },
                        })
                        .collect()
                })
                .unwrap_or_default(),
            questions: Vec::new(),
            status: RequestStatus::Pending,
            server: None,
            url: None,
        };
        let mut request = request;
        // Antigravity asks its questions as permissions, one option per answer.
        if self.antigravity && tool_id.starts_with("interaction_") {
            let choices = labelled(
                request
                    .options
                    .drain(..)
                    .map(|option| (option.label, option.id)),
            );
            request.kind = RequestKind::Question;
            request.title = title.to_owned();
            request.questions = vec![question(ANSWER, title, &choices, false)];
            self.ask(rpc_id, request, Asked::Choice(choices), out);
            if stop_held {
                out.extend(self.interrupt());
            }
            return;
        }
        let cancel_option =
            (!request.options.iter().any(|o| o.kind == OptionKind::Deny)).then(|| {
                let mut id = DECLINE.to_owned();
                while request.options.iter().any(|option| option.id == id) {
                    id.push(':');
                }
                request.options.push(RequestOption {
                    id: id.clone(),
                    label: "Decline".into(),
                    kind: OptionKind::Cancel,
                });
                id
            });
        self.ask(rpc_id, request, Asked::Permission { cancel_option }, out);
        if stop_held {
            out.extend(self.interrupt());
        }
    }

    fn ask(&mut self, rpc_id: Value, request: RuntimeRequest, asked: Asked, out: &mut Vec<Effect>) {
        out.push(Effect::event(Event::Request {
            request: request.clone(),
        }));
        self.pending.insert(
            request.id.clone(),
            Pending {
                rpc_id,
                request,
                asked,
            },
        );
    }

    /// `cursor/ask_question {toolCallId, title?, questions: [{id, prompt,
    /// options: [{id, label}], allowMultiple?}]}` and `cursor/create_plan
    /// {toolCallId, name?, overview?, plan}`. The turn waits for the answer.
    fn cursor_request(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let params = &frame["params"];
        let rpc_id = frame["id"].clone();
        let asking = frame["method"] == "cursor/ask_question";
        let mut questions = Vec::new();
        let mut asked = Vec::new();
        for native in params["questions"].as_array().into_iter().flatten() {
            let id = str_at(native, "id");
            let choices = labelled(
                native["options"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|option| !str_at(option, "id").is_empty())
                    .map(|option| {
                        (
                            first(option, &["label", "id"]).to_owned(),
                            str_at(option, "id").to_owned(),
                        )
                    }),
            );
            if id.is_empty() || choices.is_empty() {
                continue;
            }
            questions.push(question(
                id,
                str_at(native, "prompt"),
                &choices,
                native["allowMultiple"] == true,
            ));
            asked.push(CursorQuestion {
                id: id.to_owned(),
                choices,
            });
        }
        let plan = str_at(params, "plan");
        let usable = if asking {
            !questions.is_empty()
        } else {
            !plan.is_empty()
        };
        if self.replaying || self.session_id.is_none() || self.turn().is_none() || !usable {
            out.push(Effect::Write(json!({
                "jsonrpc": "2.0", "id": rpc_id, "result": {"outcome": {"outcome": "cancelled"}},
            })));
            return;
        }
        let Some(id) = self.point_guard_request_id(&rpc_id) else {
            return;
        };
        let option = |id: &str, label: &str, kind| RequestOption {
            id: id.into(),
            label: label.into(),
            kind,
        };
        let title = first(params, &["title", "name"]);
        let request = RuntimeRequest {
            id,
            turn_id: self.turn(),
            item_id: params["toolCallId"]
                .as_str()
                .map(|id| scoped(&self.options.id_scope, id)),
            kind: if asking {
                RequestKind::Question
            } else {
                RequestKind::Plan
            },
            title: if !title.is_empty() {
                title.to_owned()
            } else if asking {
                "Cursor has a question".into()
            } else {
                "Approve the plan".into()
            },
            detail: plan.to_owned(),
            reason: None,
            options: if asking {
                Vec::new()
            } else {
                vec![
                    option("accept", "Approve", OptionKind::AllowOnce),
                    option("reject", "Reject", OptionKind::Deny),
                ]
            },
            questions,
            status: RequestStatus::Pending,
            server: None,
            url: None,
        };
        let asked = if asking {
            Asked::CursorQuestions(asked)
        } else {
            Asked::CursorPlan
        };
        self.ask(rpc_id, request, asked, out);
        self.acknowledge_request(out);
    }

    /// Cursor's `cursor/update_todos`, `cursor/task` and
    /// `cursor/generate_image`. Its documentation calls them notifications;
    /// it sends them as requests.
    fn cursor_update(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        if let Some(id) = frame.get("id") {
            out.push(Effect::Write(
                json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            ));
        }
        let Some(turn_id) = self.turn().filter(|_| !self.replaying) else {
            return;
        };
        // Cursor is at work on the turn: a held stop can go out.
        self.acknowledge(out);
        let params = &frame["params"];
        let call = str_at(params, "toolCallId");
        match str_at(frame, "method") {
            "cursor/update_todos" => {
                if params["merge"] != true {
                    self.todos.clear();
                }
                for todo in params["todos"].as_array().into_iter().flatten() {
                    let id = str_at(todo, "id");
                    let dropped = matches!(str_at(todo, "status"), "cancelled" | "canceled");
                    let at = self.todos.iter().position(|(known, _)| known == id);
                    match at {
                        Some(at) if dropped => {
                            self.todos.remove(at);
                        }
                        Some(at) => {
                            let entry = &mut self.todos[at].1;
                            entry.status = plan_status(todo);
                            let text = str_at(todo, "content");
                            if !text.is_empty() {
                                entry.text = text.to_owned();
                            }
                        }
                        None if dropped => {}
                        None => self.todos.push((
                            id.to_owned(),
                            PlanEntry {
                                text: str_at(todo, "content").to_owned(),
                                status: plan_status(todo),
                            },
                        )),
                    }
                }
                let entries = self.todos.iter().map(|(_, entry)| entry.clone()).collect();
                out.push(Effect::event(Event::Item {
                    item: Item::new(
                        format!("plan:{turn_id}"),
                        Some(turn_id),
                        ItemStatus::Completed,
                        ItemBody::Plan { entries },
                    ),
                }));
            }
            // A subagent ran: say so on the tool call that started it.
            "cursor/task" if !call.is_empty() => {
                let agent = params["subagentType"]
                    .as_str()
                    .or_else(|| params["subagentType"]["custom"].as_str())
                    .filter(|agent| *agent != "unspecified")
                    .unwrap_or("subagent");
                let status = match self.tools.get(call) {
                    Some(tool) if !tool.status.is_empty() => tool.status.clone(),
                    _ => "completed".to_owned(),
                };
                let update = json!({
                    "toolCallId": call,
                    "kind": "think",
                    "status": status,
                    "rawInput": {
                        "agent": agent,
                        "description": params["description"],
                        "prompt": params["prompt"],
                    },
                });
                self.tool_update(&update, out);
            }
            "cursor/generate_image" => {
                let text = |key: &str| {
                    Some(str_at(params, key))
                        .filter(|text| !text.is_empty())
                        .map(str::to_owned)
                };
                out.push(Effect::event(Event::Item {
                    item: Item::new(
                        scoped(&self.options.id_scope, &format!("image:{call}")),
                        Some(turn_id),
                        ItemStatus::Completed,
                        ItemBody::GeneratedImage {
                            path: text("filePath"),
                            prompt: text("description"),
                            revised_prompt: None,
                            data_base64: None,
                        },
                    ),
                }));
            }
            _ => {}
        }
    }

    fn acknowledge_request(&mut self, out: &mut Vec<Effect>) {
        if let Some((event, stop_held)) = self.turns.acknowledge() {
            out.push(event);
            if stop_held {
                out.extend(self.interrupt());
            }
        }
    }

    fn elicit(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let params = &frame["params"];
        let rpc_id = frame["id"].clone();
        if self.replaying
            || self.session_id.is_none()
            || self.session_id.as_deref() != params["sessionId"].as_str()
            || self.turn().is_none()
        {
            out.push(Effect::Write(
                json!({"jsonrpc": "2.0", "id": rpc_id, "result": {"action": "cancel"}}),
            ));
            return;
        }
        let Some(form) = Form::parse(params) else {
            out.push(Effect::Write(json!({
                "jsonrpc": "2.0", "id": rpc_id,
                "error": {"code": -32602, "message": "The client supports session-scoped text, choice and boolean ACP forms."},
            })));
            return;
        };
        let Some(id) = self.point_guard_request_id(&rpc_id) else {
            return;
        };
        let request = RuntimeRequest {
            id,
            turn_id: self.turn(),
            item_id: params["toolCallId"]
                .as_str()
                .map(|id| scoped(&self.options.id_scope, id)),
            kind: RequestKind::Question,
            title: str_at(params, "message").to_owned(),
            detail: String::new(),
            reason: None,
            options: Vec::new(),
            questions: form.questions(),
            status: RequestStatus::Pending,
            server: None,
            url: None,
        };
        self.ask(rpc_id, request, Asked::Form(form), out);
        self.acknowledge_request(out);
    }
}

impl Driver for AcpDriver {
    fn kind(&self) -> DriverKind {
        DriverKind::Acp
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            streaming: true,
            interrupt: true,
            approvals: true,
            questions: true,
            resume: self.can_load || self.can_resume,
            list_sessions: self.can_list,
            // The copy is loaded to show its history.
            fork: self.can_fork && self.can_load,
            set_model: self.model_control.is_some(),
            set_mode: self.mode_control.is_some(),
            set_effort: self.effort_control.is_some(),
            attachments: self.prompt_image,
            // A second prompt while one runs is refused: messages queue.
            steer: false,
            native_follow_up: self.native_follow_up,
            compact: self.commands.iter().any(|c| c.name == "compact"),
            cost: self.usage.cost.is_some(),
            ..Default::default()
        }
    }

    fn launch_args(&self) -> Vec<String> {
        Vec::new()
    }

    fn start(&mut self) -> Vec<Effect> {
        let params = json!({
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": false, "writeTextFile": false},
                "terminal": false,
                // OpenCode asks its question tool's questions only of a
                // client that declares form elicitation; otherwise it
                // cancels them and tells the model to guess.
                "elicitation": {"form": {}},
                // OpenCode: subagent activity as `CHILD_UPDATE` notifications
                // with the child's status. Other agents ignore the key.
                "_meta": {CHILD_UPDATES_OPT_IN: true},
                // Compaction progress and its summary (`compaction_update`,
                // `compaction_summary_chunk`) instead of a bare divider, and
                // on/off options among the agent's `configOptions`.
                "session": {"compaction": {}, "configOptions": {"boolean": {}}},
            },
            "clientInfo": self.client_info,
        });
        if let Some(refused) = self.refused() {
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

    fn activate(&mut self) -> Vec<Effect> {
        let mut out = Vec::new();
        if std::mem::take(&mut self.options.restore_only)
            && self.initialized
            && self.session_id.is_none()
            && !self
                .calls
                .values()
                .any(|call| matches!(call, Call::OpenSession { .. } | Call::SignIn))
        {
            self.open_session(&mut out);
        }
        out
    }

    fn discard_unused_session(&mut self) -> Option<Value> {
        let session_id = self.session_id.as_ref().filter(|_| self.can_delete)?;
        self.next_id += 1;
        Some(json!({
            "jsonrpc": "2.0", "id": self.next_id, "method": "session/delete",
            "params": {"sessionId": session_id},
        }))
    }

    fn starting(&self) -> bool {
        (!self.initialized && self.open_error.is_none())
            || self.calls.values().any(|call| {
                matches!(
                    call,
                    Call::OpenSession { .. }
                        | Call::VerifyResumeScope { .. }
                        | Call::Fork
                        | Call::SignIn
                )
            })
    }

    fn handle(&mut self, frame: &Value) -> Vec<Effect> {
        let mut out = Vec::new();
        match (frame.get("method").and_then(Value::as_str), frame.get("id")) {
            (Some("session/request_permission"), Some(_)) => self.permission(frame, &mut out),
            (Some("elicitation/create"), Some(_)) => self.elicit(frame, &mut out),
            (Some("cursor/ask_question" | "cursor/create_plan"), Some(_)) => {
                self.cursor_request(frame, &mut out)
            }
            (Some("cursor/update_todos" | "cursor/task" | "cursor/generate_image"), _) => {
                self.cursor_update(frame, &mut out)
            }
            (Some(_), Some(id)) => out.push(Effect::Write(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": "not supported by this client"},
            }))),
            (Some("session/update"), None) => self.update(&frame["params"], &mut out),
            (Some(CHILD_UPDATE), None) if self.opencode => {
                self.child_notification(&frame["params"], &mut out)
            }
            (Some(_), None) => {}
            (None, Some(_)) => self.response(frame, &mut out),
            (None, None) => {}
        }
        out
    }

    fn send(&mut self, ids: SendIds, text: &str) -> Result<Vec<Effect>, DriverError> {
        self.send_with_ids(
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
        self.send_with_ids(ids, message, &[])
    }

    fn send_prepared(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
        attachments: &[PreparedAttachment],
    ) -> Result<Vec<Effect>, DriverError> {
        self.send_with_ids(ids, message, attachments)
    }

    fn can_follow_up(&self, message: &UserMessage) -> bool {
        self.native_follow_up
            && self.session_id.is_some()
            && self.turns.current().is_some()
            && self.turns.acknowledged()
            && !self.turns.interrupting
            && !self.following_up()
            && !message.text.trim().is_empty()
            && !message.text.trim_start().starts_with(['/', '!'])
            // MiniMax's takes text alone.
            && (!self.minimax_steer
                || (message.attachments.is_empty() && message.mentions.is_empty()))
    }

    fn can_mutate_active_goal(&self, message: &UserMessage) -> bool {
        let (name, argument) = slash_command(&message.text);
        if name != Some("goal")
            || self.turns.interrupting
            || self.session_id.is_none()
            || self.goal_confirmation.is_some()
            || !self.calls.values().any(|call| matches!(call, Call::Prompt))
            || self
                .calls
                .values()
                .any(|call| matches!(call, Call::Goal { .. }))
        {
            return false;
        }
        let action = match GoalCommand::parse(argument) {
            GoalCommand::Set(_) => "set",
            GoalCommand::Clear => "clear",
            GoalCommand::Pause => "pause",
            GoalCommand::Resume => "resume",
            GoalCommand::Read => return false,
        };
        self.goal_actions
            .iter()
            .any(|supported| supported == action)
    }

    fn mutate_active_goal(
        &mut self,
        ids: SendIds,
        message: &UserMessage,
    ) -> Result<Vec<Effect>, DriverError> {
        if !self.can_mutate_active_goal(message) {
            return Err(DriverError::Unsupported("changing an active goal"));
        }
        if !message.attachments.is_empty() || !message.mentions.is_empty() {
            return Err(DriverError::InvalidDecision("/goal takes text only".into()));
        }
        let mut out = Vec::new();
        let session_id = self.session_id.clone().expect("checked above");
        self.goal_control(
            &session_id,
            GoalCommand::parse(slash_command(&message.text).1),
            Some(ids.message_id),
            &mut out,
        );
        Ok(out)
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
        let mut out = Vec::new();
        let (method, params) = if self.minimax_steer {
            let text = match message.sender_context() {
                Some(context) => format!("{}\n\n{context}", message.text),
                None => message.text.clone(),
            };
            (
                MINIMAX_STEER,
                json!({
                    "sessionId": self.session_id,
                    "text": text,
                    "clientRequestId": ids.message_id,
                }),
            )
        } else {
            let prompt = self.prompt(message, attachments, &mut out);
            (
                "_session/steering",
                json!({"sessionId": self.session_id, "prompt": prompt}),
            )
        };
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
            Call::FollowUp {
                item: Box::new(item),
            },
            method,
            params,
        ));
        Ok(Some(out))
    }

    fn abandon_steer(&mut self, message_id: &str) {
        self.calls
            .retain(|_, call| !matches!(call, Call::FollowUp { item } if item.id == message_id));
    }

    fn set_model(&mut self, model: &str) -> Result<Vec<Effect>, DriverError> {
        Ok(AcpDriver::set_model(self, model))
    }

    fn set_mode(&mut self, mode: &str) -> Result<Vec<Effect>, DriverError> {
        Ok(AcpDriver::set_mode(self, mode))
    }

    fn set_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        Ok(AcpDriver::set_effort(self, effort))
    }

    fn compact(&mut self) -> Result<Vec<Effect>, DriverError> {
        Ok(AcpDriver::compact(self))
    }

    fn set_setting(&mut self, id: &str, value: &str) -> Result<Vec<Effect>, DriverError> {
        let (Some(session_id), Some(setting)) = (
            &self.session_id,
            self.settings.iter().find(|setting| setting.id == id),
        ) else {
            return Err(DriverError::Unsupported("changing this setting"));
        };
        let mut params = json!({"sessionId": session_id, "configId": id, "value": value});
        if setting.kind == SettingKind::Toggle {
            params["type"] = "boolean".into();
            params["value"] = (value == "true").into();
        }
        let label = setting.label.clone();
        Ok(vec![self.call(
            Call::Option { label },
            "session/set_config_option",
            params,
        )])
    }

    fn interrupt(&mut self) -> Vec<Effect> {
        if self.turns.current().is_none() {
            return Vec::new();
        }
        self.turns.interrupting = true;
        let Some(session_id) = self.session_id.clone() else {
            return Vec::new();
        };
        // Held until the agent shows it has the prompt: a cancel sent before
        // that can be ignored.
        if !self.turns.acknowledged() {
            self.turns.stop_held = true;
            return Vec::new();
        }
        let mut out = vec![Effect::Write(json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": session_id},
        }))];
        // The protocol requires every open permission request to be answered
        // as cancelled when the turn is cancelled.
        for (_, pending) in self.pending.drain() {
            out.push(Effect::Write(json!({
                "jsonrpc": "2.0",
                "id": pending.rpc_id,
                "result": pending.cancelled(),
            })));
            out.extend(pending.request.end(None).into_iter().map(Effect::event));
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
        let option = || {
            decision
                .option_id
                .as_deref()
                .filter(|id| pending.request.options.iter().any(|o| o.id == *id))
                .ok_or_else(|| {
                    DriverError::InvalidDecision(format!(
                        "request {request_id} has no option {:?}",
                        decision.option_id
                    ))
                })
        };
        let result = match &pending.asked {
            Asked::Form(form) => form.answer(decision)?,
            Asked::Permission { cancel_option } => {
                let option = option()?;
                if cancel_option.as_deref() == Some(option) {
                    pending.cancelled()
                } else {
                    json!({"outcome": {"outcome": "selected", "optionId": option}})
                }
            }
            Asked::Choice(choices) => match picked(decision, ANSWER, choices, false)?.first() {
                Some(id) => json!({"outcome": {"outcome": "selected", "optionId": id}}),
                None => pending.cancelled(),
            },
            Asked::CursorQuestions(questions) => {
                let mut answers = Vec::new();
                for (question, shown) in questions.iter().zip(&pending.request.questions) {
                    let ids = picked(
                        decision,
                        &question.id,
                        &question.choices,
                        shown.multi_select,
                    )?;
                    if !ids.is_empty() {
                        answers.push(json!({"questionId": question.id, "selectedOptionIds": ids}));
                    }
                }
                if answers.is_empty() {
                    json!({"outcome": {"outcome": "skipped"}})
                } else {
                    json!({"outcome": {"outcome": "answered", "answers": answers}})
                }
            }
            Asked::CursorPlan => {
                if option()? == "accept" {
                    json!({"outcome": {"outcome": "accepted"}})
                } else {
                    let mut outcome = json!({"outcome": "rejected"});
                    if let Some(reason) = decision.text.as_deref().filter(|text| !text.is_empty()) {
                        outcome["reason"] = reason.into();
                    }
                    json!({"outcome": outcome})
                }
            }
        };
        let pending = self.pending.remove(request_id).expect("checked above");
        let mut out = vec![Effect::Write(json!({
            "jsonrpc": "2.0",
            "id": pending.rpc_id,
            "result": result,
        }))];
        out.extend(
            pending
                .request
                .end(Some(decision))
                .into_iter()
                .map(Effect::event),
        );
        Ok(out)
    }

    fn closed(&mut self, exit_code: Option<i32>) -> Vec<Effect> {
        let mut out = Vec::new();
        self.close_message(&mut out);
        self.session_id = None;
        if std::mem::take(&mut self.native_follow_up) {
            self.report_capabilities(&mut out);
        }
        self.pending.clear();
        self.tools.clear();
        self.held_settings.clear();
        let mut error = match exit_code {
            Some(code) => format!("The agent exited with code {code}"),
            None => "The agent exited".into(),
        };
        // An older version does not know the flag that starts ACP. One known
        // to be new enough left for another reason.
        let version = self.options.agent_version.as_deref();
        if !self.initialized
            && version.and_then(super::version_parts).is_none()
            && let Some(AgentInfo {
                name,
                min_version: Some(needed),
                ..
            }) = self.info()
        {
            error = format!("{error} before it answered. {name} {needed} or later is needed.");
        }
        self.calls.retain(|_, call| {
            if let Call::Goal {
                message_id: Some(message_id),
                ..
            } = call
            {
                out.push(Effect::ControlComplete {
                    message_id: message_id.clone(),
                    error: Some(error.clone()),
                });
                false
            } else {
                true
            }
        });
        let interrupted = self.turns.interrupting;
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
                error: (!interrupted).then(|| error.clone()),
                usage: None,
            }));
        }
        self.open_error = Some(error);
        self.pump(&mut out);
        out
    }

    fn busy(&self) -> bool {
        self.turns.busy()
            || self.following_up()
            || self
                .calls
                .values()
                .any(|call| matches!(call, Call::Goal { .. }))
    }

    fn broken(&self) -> bool {
        self.open_error.is_some()
    }

    fn session_opened(&self) -> bool {
        self.session_id.is_some() && !self.broken()
    }

    /// The agent's own message ID anchoring an item, for a route that acts
    /// on the agent's session (OpenCode undo through its server API). A reply
    /// or reasoning item gives its own message ID. A user item gives its own
    /// when the session was replayed, and otherwise the first reply's of its
    /// turn in this session (not a subagent's), because ACP sends no user
    /// message ID on a live turn. OpenCode's IDs are time-ordered, so that
    /// turn's user message is the greatest user ID below it. None for a
    /// subagent's items, when the turn sent no text of its own, or for items
    /// from an earlier process whose history was not replayed.
    fn native_id(&self, item_id: &str) -> Option<String> {
        self.native_ids.get(item_id).cloned()
    }

    /// `fork` answers at once: the host opens a new chat whose driver copies
    /// this session with `session/fork` (see `OpenOptions::fork`). ACP
    /// copies whole sessions, so a fork from a message is refused.
    fn action(
        &mut self,
        token: ActionToken,
        action: &ConversationAction,
    ) -> Result<Vec<Effect>, DriverError> {
        match action {
            ConversationAction::Fork { at_item_id: None } if self.capabilities().fork => {
                let session_id = self
                    .session_id
                    .clone()
                    .ok_or(DriverError::Unsupported("forking before the session opens"))?;
                Ok(vec![Effect::ActionResult {
                    token,
                    result: Ok(ActionReply::Spawn(SessionOrigin::Fork {
                        session_id,
                        native_at: None,
                    })),
                }])
            }
            ConversationAction::Fork { .. } if self.capabilities().fork => {
                Err(DriverError::Unsupported("forking from a message"))
            }
            _ => Err(DriverError::Unsupported("this action")),
        }
    }

    fn list_sessions(&mut self, request_id: String) -> Result<Vec<Effect>, DriverError> {
        if !self.can_list {
            return Err(DriverError::Unsupported("listing native sessions"));
        }
        let cwd = self.options.cwd.clone();
        let call = Call::ListSessions {
            request_id,
            also: self.given_cwd.clone(),
            found: Vec::new(),
            as_given: None,
        };
        Ok(vec![self.call(call, "session/list", json!({"cwd": cwd}))])
    }

    fn goal_source(&self) -> Option<GoalSource> {
        if self.claude_goal_storage {
            return Some(GoalSource::ClaudeTranscript);
        }
        (self.opencode_goal_plugin && self.commands.iter().any(|command| command.name == "goal"))
            .then_some(GoalSource::OpenCodePlugin)
    }

    fn native_cwd(&self) -> Option<&str> {
        self.verified_resume_cwd.as_deref()
    }
}

/// The directory with symlinks resolved, as the agent should see it: OpenCode
/// keeps file snapshots (undo, revert) only for a session opened in the
/// canonical path, and a sidecar on the same session must name the same one.
/// A path that cannot be resolved is kept as given.
fn canonical_dir(cwd: &str) -> String {
    if cwd.is_empty() {
        return String::new();
    }
    std::fs::canonicalize(cwd)
        .map(|path| {
            let path = path.to_string_lossy();
            path.strip_prefix(r"\\?\").unwrap_or(&path).to_owned()
        })
        .unwrap_or_else(|_| cwd.to_owned())
}

/// What a language server found in `path` after the change: OpenCode
/// 1.19.6's `rawOutput.metadata.diagnostics`, LSP diagnostics keyed by
/// absolute path (0-based positions, severity 1-4). OpenCode 2.1.3 has no
/// language-server client and sends none.
fn lsp_diagnostics(raw_output: &Value, path: &str) -> Vec<Diagnostic> {
    let Some(by_path) = raw_output["metadata"]["diagnostics"].as_object() else {
        return Vec::new();
    };
    by_path
        .get(path)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|found| {
            let message = found["message"].as_str()?.to_owned();
            let start = &found["range"]["start"];
            let position = |key: &str| start[key].as_u64().and_then(|n| u32::try_from(n + 1).ok());
            Some(Diagnostic {
                severity: match found["severity"].as_u64() {
                    Some(2) => DiagnosticSeverity::Warning,
                    Some(3) => DiagnosticSeverity::Info,
                    Some(4) => DiagnosticSeverity::Hint,
                    _ => DiagnosticSeverity::Error,
                },
                message,
                line: position("line"),
                column: position("character"),
                source: found["source"]
                    .as_str()
                    .filter(|source| !source.is_empty())
                    .map(str::to_owned),
            })
        })
        .collect()
}

/// An option of the agent's own, when it is one a person can pick from.
fn agent_setting(option: &Value) -> Option<SessionSetting> {
    let id = Some(str_at(option, "id")).filter(|id| !id.is_empty())?;
    let (kind, choices, current) = if let Some(on) = option["currentValue"].as_bool() {
        (SettingKind::Toggle, Vec::new(), Some(on.to_string()))
    } else {
        let choices: Vec<SettingChoice> = select_options(&option["options"])
            .into_iter()
            .map(|(id, label, description)| SettingChoice {
                id,
                label,
                description,
            })
            .collect();
        if choices.is_empty() {
            return None;
        }
        let current = option["currentValue"].as_str().map(str::to_owned);
        (SettingKind::Choice, choices, current)
    };
    Some(SessionSetting {
        id: id.to_owned(),
        label: label(option, "id"),
        description: description(option),
        kind,
        choices,
        current,
        applies: SettingApplies::NextTurn,
    })
}

/// Choices with labels of their own: answers come back as labels.
fn labelled(choices: impl Iterator<Item = (String, String)>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (label, id) in choices {
        let mut label = if label.is_empty() { id.clone() } else { label };
        while out.iter().any(|(known, _)| *known == label) {
            label = format!("{label} ({id})");
        }
        out.push((label, id));
    }
    out
}

fn question(id: &str, text: &str, choices: &[(String, String)], multi_select: bool) -> Question {
    Question {
        id: id.to_owned(),
        header: String::new(),
        question: text.to_owned(),
        options: choices
            .iter()
            .map(|(label, _)| QuestionOption {
                label: label.clone(),
                description: String::new(),
            })
            .collect(),
        multi_select,
        allow_custom: false,
        secret: false,
    }
}

/// The IDs of the choices picked for a question; none when it was skipped.
fn picked(
    decision: &Decision,
    question: &str,
    choices: &[(String, String)],
    multi_select: bool,
) -> Result<Vec<String>, DriverError> {
    let labels = decision
        .answers
        .get(question)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let ids: Option<Vec<String>> = labels
        .iter()
        .map(|label| {
            choices
                .iter()
                .find(|(known, _)| known == label)
                .map(|(_, id)| id.clone())
        })
        .collect();
    ids.filter(|ids| multi_select || ids.len() <= 1)
        .ok_or_else(|| DriverError::InvalidDecision("The answer is not one of the choices.".into()))
}

fn plan_status(entry: &Value) -> PlanStatus {
    match str_at(entry, "status") {
        "completed" => PlanStatus::Completed,
        "in_progress" => PlanStatus::InProgress,
        _ => PlanStatus::Pending,
    }
}

/// The command a tool runs. Antigravity spells the key its own way, and some
/// agents send the program and its arguments apart.
fn command_of(input: &Value) -> String {
    if let Some(parts) = input["command"].as_array() {
        return parts
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" ");
    }
    first(
        input,
        &["command", "CommandLine", "command_line", "commandLine"],
    )
    .to_owned()
}

fn session(update: SessionInfoUpdate) -> Effect {
    Effect::event(Event::SessionInfo {
        session: Box::new(update),
    })
}

/// The current model a `session/new` or `session/load` result names.
fn model_now(result: &Value) -> String {
    result["configOptions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|o| str_at(o, "category") == "model")
        .map(|o| str_at(o, "currentValue"))
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| str_at(&result["models"], "currentModelId"))
        .to_owned()
}

/// A select option's choices as (value, label, description), with grouped
/// choices (`{group, name, options}`) flattened.
fn select_options(options: &Value) -> Vec<(String, String, Option<String>)> {
    let mut out = Vec::new();
    for option in options.as_array().into_iter().flatten() {
        if option["options"].is_array() {
            out.extend(select_options(&option["options"]));
            continue;
        }
        let value = str_at(option, "value");
        if !value.is_empty() {
            out.push((
                value.to_owned(),
                label(option, "value"),
                description(option),
            ));
        }
    }
    out
}

fn label(value: &Value, id_key: &str) -> String {
    first(value, &["name", id_key]).to_owned()
}

fn description(value: &Value) -> Option<String> {
    Some(str_at(value, "description"))
        .filter(|d| !d.is_empty())
        .map(str::to_owned)
}

/// ACP's `Usage`: `{inputTokens, outputTokens, totalTokens, thoughtTokens,
/// cachedReadTokens, cachedWriteTokens}`.
fn token_counts(usage: &Value) -> Option<TokenCounts> {
    if !usage.is_object() {
        return None;
    }
    let n = |key: &str| usage[key].as_u64().unwrap_or(0);
    Some(TokenCounts {
        input_tokens: n("inputTokens"),
        output_tokens: n("outputTokens"),
        cache_read_tokens: n("cachedReadTokens"),
        cache_write_tokens: n("cachedWriteTokens"),
        reasoning_tokens: n("thoughtTokens"),
    })
}

fn add_counts(total: Option<TokenCounts>, turn: TokenCounts) -> TokenCounts {
    let total = total.unwrap_or_default();
    TokenCounts {
        input_tokens: total.input_tokens + turn.input_tokens,
        output_tokens: total.output_tokens + turn.output_tokens,
        cache_read_tokens: total.cache_read_tokens + turn.cache_read_tokens,
        cache_write_tokens: total.cache_write_tokens + turn.cache_write_tokens,
        reasoning_tokens: total.reasoning_tokens + turn.reasoning_tokens,
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// A `resource_link` prompt part for a file on this machine.
fn resource_link(path: &str) -> Value {
    json!({"type": "resource_link", "uri": file_uri(path), "name": file_name(path)})
}

/// A `file://` URI, with anything outside a path's plain characters
/// percent-encoded. Windows paths (`C:\\x`) get forward slashes.
fn file_uri(path: &str) -> String {
    let path = path.replace('\\', "/");
    let mut uri = String::from("file://");
    if !path.starts_with('/') {
        uri.push('/');
    }
    for byte in path.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' | b':' => {
                uri.push(byte as char)
            }
            other => uri.push_str(&format!("%{other:02X}")),
        }
    }
    uri
}

fn first<'a>(value: &'a Value, keys: &[&str]) -> &'a str {
    keys.iter()
        .map(|k| str_at(value, k))
        .find(|s| !s.is_empty())
        .unwrap_or("")
}

/// A web search tool (OpenCode `websearch`, Gemini `google_web_search`)
/// with the query it ran.
fn is_web_search(tool: &Tool) -> bool {
    let name = tool.name.to_ascii_lowercase().replace(['_', '-', ' '], "");
    matches!(tool.kind.as_str(), "search" | "fetch" | "other" | "")
        && name.ends_with("websearch")
        && !first(&tool.raw_input, &["query", "q"]).is_empty()
}

/// What OpenCode's `_meta["opencode/retry"]` says the agent is doing:
/// waiting to retry, or (`null`) nothing any more.
fn retry_activity(retry: &Value) -> Option<Activity> {
    if !retry.is_object() {
        return None;
    }
    let error = &retry["error"];
    let message = str_at(error, "message");
    let kind = match error["status"].as_u64() {
        Some(429) => ActivityKind::RateLimited,
        Some(529) => ActivityKind::Overloaded,
        _ if message.to_ascii_lowercase().contains("overloaded") => ActivityKind::Overloaded,
        _ => ActivityKind::Retrying,
    };
    Some(Activity {
        kind,
        message: if message.is_empty() {
            "Retrying".to_owned()
        } else {
            message.to_owned()
        },
        attempt: retry["attempt"].as_u64().map(|attempt| attempt as u32),
        max_attempts: None,
        next_retry_at_ms: retry["nextRetryAt"]
            .as_str()
            .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok())
            .map(|at| at.timestamp_millis()),
        since_ms: now_ms(),
    })
}

/// Wall-clock milliseconds, for when an activity began.
fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or_default()
}

/// A tool that hands work to a subagent: OpenCode's `subagent` (its task
/// tool, kind `think`, `rawInput {agent, description, prompt}`).
fn is_subagent(tool: &Tool) -> bool {
    tool.name == "subagent"
        || (tool.kind == "think"
            && !str_at(&tool.raw_input, "prompt").is_empty()
            && !first(&tool.raw_input, &["agent", "subagent_type"]).is_empty())
}

fn subagent_title(tool: &Tool) -> &str {
    let description = str_at(&tool.raw_input, "description");
    if description.is_empty() {
        &tool.title
    } else {
        description
    }
}

fn tool_item(id: &str, tool: &Tool) -> Item {
    let status = match tool.status.as_str() {
        "completed" => ItemStatus::Completed,
        "failed" => ItemStatus::Failed,
        _ => ItemStatus::Running,
    };
    let output = {
        let shown = content_text(&tool.content);
        if shown.is_empty() {
            first(
                &tool.raw_output,
                &[
                    "output",
                    "stdout",
                    "text",
                    "combinedOutput",
                    "combined_output",
                ],
            )
            .to_owned()
        } else {
            shown
        }
    };
    let path = {
        let from_input = first(&tool.raw_input, &["filePath", "file_path", "path"]);
        if from_input.is_empty() {
            str_at(&tool.locations[0], "path")
        } else {
            from_input
        }
    };
    let body = match tool.kind.as_str() {
        "execute" => {
            let command = command_of(&tool.raw_input);
            ItemBody::Command {
                command: if command.is_empty() {
                    tool.title.clone()
                } else {
                    command
                },
                output,
                exit_code: tool.raw_output["metadata"]["exit"]
                    .as_i64()
                    .or_else(|| tool.raw_output["exitCode"].as_i64())
                    .or_else(|| tool.raw_output["exit_code"].as_i64())
                    .map(|c| c as i32),
            }
        }
        "edit" | "delete" | "move" => {
            let deleted = tool.kind == "delete";
            let mut changes: Vec<FileChange> = tool
                .diffs
                .iter()
                .map(|block| {
                    let old = block["oldText"].as_str();
                    let new = str_at(block, "newText");
                    FileChange {
                        path: str_at(block, "path").to_owned(),
                        kind: match old {
                            _ if deleted => FileChangeKind::Delete,
                            None => FileChangeKind::Add,
                            Some(_) => FileChangeKind::Modify,
                        },
                        diff: replace_diff(old.unwrap_or(""), new),
                        hunks: Vec::new(),
                        diagnostics: Vec::new(),
                    }
                })
                .collect();
            if changes.is_empty() && !path.is_empty() {
                let old = first(&tool.raw_input, &["oldString", "old_string", "oldText"]);
                let new = first(
                    &tool.raw_input,
                    &["newString", "new_string", "newText", "content"],
                );
                changes.push(FileChange {
                    path: path.to_owned(),
                    kind: if deleted {
                        FileChangeKind::Delete
                    } else if old.is_empty() {
                        FileChangeKind::Add
                    } else {
                        FileChangeKind::Modify
                    },
                    diff: replace_diff(old, new),
                    hunks: Vec::new(),
                    diagnostics: Vec::new(),
                });
            }
            for change in &mut changes {
                change.diagnostics = lsp_diagnostics(&tool.raw_output, &change.path);
            }
            ItemBody::FileChange { changes }
        }
        _ if is_subagent(tool) => ItemBody::Subagent {
            title: subagent_title(tool).to_owned(),
            agent: Some(first(&tool.raw_input, &["agent", "subagent_type"]))
                .filter(|agent| !agent.is_empty())
                .map(str::to_owned),
            progress: tool.progress.clone(),
            duration_ms: None,
        },
        _ if is_web_search(tool) => ItemBody::WebSearch {
            query: first(&tool.raw_input, &["query", "q"]).to_owned(),
            results: Vec::new(),
        },
        kind => ItemBody::Tool {
            name: if tool.title.is_empty() {
                kind.to_owned()
            } else {
                tool.title.clone()
            },
            category: match kind {
                "read" => ToolCategory::Read,
                "search" => ToolCategory::Search,
                "fetch" => ToolCategory::Fetch,
                "think" => ToolCategory::Think,
                _ => ToolCategory::Other,
            },
            title: path.to_owned(),
            input: pretty(&tool.raw_input),
            output,
        },
    };
    Item {
        id: id.to_owned(),
        turn_id: tool.turn_id.clone(),
        status,
        body,
        parent_item_id: tool.parent_item.clone(),
        sender: None,
        started_at_ms: None,
        ended_at_ms: None,
    }
}

#[cfg(test)]
#[path = "acp_tests.rs"]
mod tests;
