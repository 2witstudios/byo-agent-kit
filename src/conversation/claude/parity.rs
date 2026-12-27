//! What Claude Code 2.1.335 offers beyond the core loop: effort, settings,
//! the Shift+Tab mode cycle, rewind, forks, background tasks, hooks,
//! denials, rate-limit windows, activity, titles, MCP actions and MCP
//! questions (elicitation). Every behaviour here was proven live; the
//! captures are `tests/fixtures/conversation/live/claude-{effort,rewind,
//! sessions,fork,errors,background,hooks,mcp}.ndjson`, and the findings are in
//! PurePoint's `docs/research/cli-parity-audits/claude-captures.md`.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};

use super::super::acp_form::Form;
use super::super::driver::{slash_command, str_at};
use super::{ClaudeDriver, tool_title, written_at};
use crate::conversation::{
    ActionReply, ActionResult, ActionToken, Activity, ActivityKind, BackgroundTask,
    BackgroundTaskKind, BackgroundTaskStatus, ContextCategory, ConversationAction, Decision,
    Driver, DriverError, Effect, EffortOption, Event, HookOutcome, Item, ItemBody, ItemStatus,
    MAX_TRANSCRIPT_ITEMS, NoticeLevel, OptionKind, PermissionMode, RateLimitStatus,
    RateLimitWindow, RequestKind, RequestOption, RequestStatus, RewindOption, RuntimeRequest,
    SessionInfoUpdate, SessionOrigin, SessionSetting, SettingApplies, SettingChoice, SettingKind,
    SubagentProgress,
};

/// Rewind choices (SES-C, SES-F). File restore needs file checkpointing,
/// which [`CHECKPOINTING`] turns on at launch.
pub(super) const REWIND_FILES: &str = "files";
pub(super) const REWIND_CONVERSATION: &str = "conversation";
pub(super) const REWIND_BOTH: &str = "files_and_conversation";

/// `--settings` that turns on the SDK's file checkpointing. 2.1.335 has no
/// flag for it, and the env var takes effect from the settings env block
/// (`claude-rewind-settings`); without it `rewind_files` answers "File
/// rewinding is not enabled." (`claude-rewind-off:56`).
pub(super) const CHECKPOINTING: &str =
    r#"{"env":{"CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING":"1"}}"#;

pub(super) const OUTPUT_STYLE: &str = "output_style";
/// The effort option that clears the session's own choice.
pub(super) const EFFORT_DEFAULT: &str = "default";
pub(super) const FAST_MODE: &str = "fast_mode";

/// Top-level frame types this driver reads.
#[cfg(test)]
pub(super) const HANDLED_TYPES: &[&str] = &[
    "system",
    "stream_event",
    "assistant",
    "user",
    "result",
    "rate_limit_event",
    "active_goal",
    "command_lifecycle",
    "control_request",
    "control_response",
    "control_cancel_request",
];

/// `control_request` subtypes Claude sends this client, all answered.
#[cfg(test)]
pub(super) const HANDLED_REQUESTS: &[&str] = &["can_use_tool", "elicitation"];

/// `system` subtypes this driver reads.
#[cfg(test)]
pub(super) const HANDLED_SYSTEM: &[&str] = &[
    "init",
    "status",
    "compact_boundary",
    "task_started",
    "task_updated",
    "task_notification",
    "task_progress",
    "background_tasks_changed",
    "api_retry",
    "hook_started",
    "hook_progress",
    "hook_response",
    "permission_denied",
    "session_title_changed",
];

/// `system` subtypes deliberately not shown, and why.
#[cfg(test)]
pub(super) const IGNORED_SYSTEM: &[(&str, &str)] = &[
    (
        "thinking_tokens",
        "a running estimate during thinking; the thinking item shows it ran",
    ),
    (
        "per_turn_effort_changed",
        "only says an effort change now rewrites the prompt cache",
    ),
    (
        "elicitation_complete",
        "a URL elicitation was already answered when the person finished",
    ),
    (
        "session_state_changed",
        "idle/running mirrors turns this driver already tracks",
    ),
    (
        "stop_hook_summary",
        "hook_response already carries each Stop hook's output",
    ),
    (
        "turn_duration",
        "the turn's own start and end times carry it",
    ),
];

/// How many characters of a message a title is asked for from: its opening
/// says what it is about, and a pasted log needs no second reading.
const TITLE_TEXT: usize = 2_000;

/// What a control request this driver sent is waiting for.
pub(super) enum Ask {
    /// `get_settings`: the applied effort, output style and fast mode.
    Settings,
    /// `apply_flag_settings`; re-read the settings once it is in.
    Flags,
    /// `apply_flag_settings {effortLevel}`: true when back to the default.
    Effort(bool),
    /// `generate_session_title` from a message's text.
    Title,
    /// `mcp_status` after an MCP action.
    McpStatus,
    /// `get_context_usage` for where Claude compacts by itself.
    CompactAt,
    Action(ActionToken, ActionAsk),
}

pub(super) enum ActionAsk {
    Rewind {
        item_id: String,
        option: String,
        /// Still to do after the files: the conversation.
        then_conversation: bool,
        /// Where the conversation is cut, as it stood when the rewind was
        /// asked for.
        cutoff: Box<Cutoff>,
    },
    StopTask,
    ContextBreakdown,
    McpReconnect,
    McpAuthenticate,
    Rename,
}

/// An MCP server's question (CL-J): a form or a page to open.
pub(super) struct Elicitation {
    pub form: Option<Form>,
}

/// A message Claude has, which a rewind or a fork can go back to.
#[derive(Clone)]
struct Sent {
    item: Item,
    /// The `uuid` of Claude's last assistant record before it: where a fork
    /// "before this message" resumes (`--resume-session-at`).
    before: Option<String>,
    /// Its turn's place among every turn the session started, once that
    /// turn starts. Kept when the turn leaves the turns the driver keeps.
    turn: Option<usize>,
}

/// Where a conversation rewind cuts, fixed when it is asked for, so it
/// holds even if the transcript drops the message before Claude replies.
/// Positions count from the session's start.
pub(super) struct Cutoff {
    /// The message rewound to.
    sent: Sent,
    /// Its position among the shown items: earlier items of its turn (a
    /// follow-up's prompt and replies) stay.
    item_at: usize,
    /// Its turn's place among the started turns: later turns go.
    turn_at: Option<usize>,
    /// How many shown items and started turns there were: a message sent
    /// while the rewind runs stays.
    shown_before: usize,
    turns_before: usize,
}

/// A hook Claude started: its event, its name and what it last said.
#[derive(Clone)]
struct Hook {
    event: String,
    name: String,
    said: Option<String>,
}

#[derive(Default)]
pub(super) struct Parity {
    /// `initialize.models` by `value` and by `resolvedModel`.
    models: HashMap<String, Value>,
    /// `get_settings.applied.effort`: what the next turn runs at.
    effort: Option<String>,
    /// The person chose the default effort, whatever level it is.
    effort_default: bool,
    output_styles: Vec<String>,
    output_style: Option<String>,
    /// The SDK opt-in sent with `apply_flag_settings {fastMode}`.
    fast_mode: bool,
    /// `fast_mode_disabled_reason` from the latest frame that carried it.
    fast_blocked: Option<String>,
    fast_state: Option<String>,
    /// Claude reported `auto` as the mode, so auto mode is on for the account.
    auto_seen: bool,
    windows: Vec<RateLimitWindow>,
    activity: Option<ActivityKind>,
    background: Vec<BackgroundTask>,
    /// `task_started` facts `background_tasks_changed` lacks.
    task_facts: HashMap<String, (Option<i64>, Option<String>)>,
    pub asks: HashMap<String, Ask>,
    seq: u64,
    /// The driver's own `get_context_usage` asks, numbered apart from `seq` so
    /// they never shift the IDs of the requests a client makes.
    compact_at_seq: u64,
    /// Messages handed to Claude that rewind and fork can go back to. One
    /// rewound away or older than the transcript keeps is dropped.
    sent: HashMap<String, Sent>,
    /// Sent messages not yet offered rewind, in the order sent.
    order: VecDeque<String>,
    /// The `uuid` of each assistant record, by the rendered item it holds
    /// (`<message>:<block>`), its tool call ID and (the latest) its message
    /// ID; and those IDs oldest first so the map stays as long as a
    /// transcript.
    native_uuid: HashMap<String, String>,
    native_order: VecDeque<String>,
    /// The API message the last assistant record belonged to, and how many
    /// of its content blocks Claude has recorded: Claude writes one record
    /// per block, in order (`claude-background` 72, 83, 92).
    blocks_recorded: Option<(String, usize)>,
    last_assistant_uuid: Option<String>,
    /// Tool calls already shown as denied this turn.
    denied: HashSet<String>,
    hooks: HashMap<String, Hook>,
    /// A `generate_session_title` is waiting on Claude.
    title_asked: bool,
    /// The latest message sent while it waits, asked about next if the
    /// answer is that there is nothing to title.
    title_next: Option<(String, String)>,
    /// Turns in the order they started, and every item shown with its turn:
    /// what a conversation rewind takes away. Each keeps as many as a
    /// transcript does; the counts dropped from the front keep a rewind's
    /// positions true while it waits on Claude.
    turn_order: VecDeque<String>,
    turn_ids: HashSet<String>,
    turns_dropped: usize,
    /// Each item shown: its ID, its turn, and that turn's place among every
    /// turn started, which holds after the turn leaves `turn_order`.
    shown: VecDeque<(String, Option<String>, Option<usize>)>,
    shown_ids: HashSet<String>,
    shown_dropped: usize,
    pub elicitations: HashMap<String, Elicitation>,
}

impl Parity {
    /// A kept turn's place among every turn the session started.
    fn turn_place(&self, turn: &str) -> Option<usize> {
        self.turn_order
            .iter()
            .rposition(|t| t == turn)
            .map(|at| self.turns_dropped + at)
    }
}

fn effort_label(id: &str) -> String {
    match id {
        "low" => "Low".into(),
        "medium" => "Medium".into(),
        "high" => "High".into(),
        "xhigh" => "Extra high".into(),
        "max" => "Max".into(),
        other => other.to_owned(),
    }
}

fn fast_reason(reason: &str) -> String {
    match reason {
        "sdk_opt_in_required" => "Off. Turn it on to use fast mode where it is available.".into(),
        "extra_usage_disabled" => "Fast mode needs extra usage, which this account has off.".into(),
        "model_not_allowed" => "Your organization does not allow fast mode on this model.".into(),
        "free" => "Fast mode is not part of this plan.".into(),
        "not_first_party" | "disabled_by_env" => {
            "Fast mode is not available with this provider.".into()
        }
        "preference" => "Fast mode is turned off by a policy.".into(),
        "network_error" | "unknown" | "pending" => {
            "Claude could not confirm fast mode is available.".into()
        }
        other => format!("Fast mode is unavailable ({other})."),
    }
}

/// The rewind choices, each saying exactly what it restores (SES-F).
pub(super) fn rewind_options() -> Vec<RewindOption> {
    vec![
        RewindOption {
            id: REWIND_FILES.into(),
            label: "Restore files".into(),
            description: "Put back the files Claude changed with its edit tools since before this \
                          message. Changes made by shell commands are not undone, and the \
                          conversation is kept."
                .into(),
            restores_files: true,
            rewinds_conversation: false,
        },
        RewindOption {
            id: REWIND_CONVERSATION.into(),
            label: "Rewind conversation".into(),
            description: "Claude forgets this message and everything after it. Files on disk are \
                          not changed."
                .into(),
            restores_files: false,
            rewinds_conversation: true,
        },
        RewindOption {
            id: REWIND_BOTH.into(),
            label: "Restore files and rewind conversation".into(),
            description: "Put back the files Claude's edit tools changed since before this \
                          message, and make Claude forget this message and everything after it. \
                          Changes made by shell commands are not undone."
                .into(),
            restores_files: true,
            rewinds_conversation: true,
        },
    ]
}

fn window_label(id: &str) -> (&'static str, Option<u64>) {
    match id {
        "five_hour" => ("5-hour limit", Some(300)),
        "seven_day" => ("Weekly limit", Some(10_080)),
        "seven_day_opus" => ("Weekly Opus limit", Some(10_080)),
        "seven_day_sonnet" => ("Weekly Sonnet limit", Some(10_080)),
        "seven_day_overage_included" => ("Weekly limit with extra usage", Some(10_080)),
        "overage" => ("Extra usage", None),
        _ => ("Usage limit", None),
    }
}

fn limit_status(status: &str) -> Option<RateLimitStatus> {
    match status {
        "allowed" => Some(RateLimitStatus::Ok),
        "allowed_warning" => Some(RateLimitStatus::Warning),
        "rejected" => Some(RateLimitStatus::Limited),
        _ => None,
    }
}

fn window(id: &str, status: Option<RateLimitStatus>, info: &Value) -> RateLimitWindow {
    let (label, minutes) = window_label(id);
    let mut window = RateLimitWindow::new(id, label, status, info["utilization"].as_f64());
    window.resets_at_ms = info["resetsAt"]
        .as_i64()
        .and_then(|seconds| seconds.checked_mul(1000));
    window.window_minutes = minutes;
    window
}

impl ClaudeDriver {
    // ----- Session info

    /// The effort levels the current model lists (`initialize.models[]
    /// .supportedEffortLevels`, `claude-effort:10`).
    fn efforts(&self) -> Vec<EffortOption> {
        let Some(model) = self.model_value() else {
            return Vec::new();
        };
        let levels: Vec<EffortOption> = model["supportedEffortLevels"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|id| EffortOption {
                id: id.to_owned(),
                label: effort_label(id),
                description: None,
            })
            .collect();
        if levels.is_empty() {
            return levels;
        }
        // Back to what the settings say: `effortLevel: null`
        // (`claude-effort:60–63`).
        let mut efforts = vec![EffortOption {
            id: EFFORT_DEFAULT.into(),
            label: "Default".into(),
            description: Some("The effort your Claude Code settings choose for this model.".into()),
        }];
        efforts.extend(levels);
        efforts
    }

    fn model_value(&self) -> Option<&Value> {
        let parity = &self.parity;
        self.current_model()
            .and_then(|id| parity.models.get(&id))
            .or_else(|| {
                self.model_resolved
                    .as_ref()
                    .and_then(|id| parity.models.get(id))
            })
    }

    fn model_flag(&self, key: &str) -> bool {
        self.model_value()
            .is_some_and(|model| model[key].as_bool() == Some(true))
    }

    /// The order Shift+Tab steps through modes in Claude Code's own TUI
    /// (KEY-A, `claude-tui-shift-tab`): default, acceptEdits, plan, then
    /// bypassPermissions only when launched with it, then auto when the
    /// model offers it (`models[].supportsAutoMode`) or Claude already
    /// reported being in it.
    pub(super) fn mode_cycle(&self) -> Vec<String> {
        let mut cycle: Vec<String> = ["default", "acceptEdits", "plan"].map(String::from).into();
        if self.options.permission == PermissionMode::Auto {
            cycle.push("bypassPermissions".into());
        }
        if self.parity.auto_seen || self.model_flag("supportsAutoMode") {
            cycle.push("auto".into());
        }
        cycle
    }

    fn settings(&self) -> Vec<SessionSetting> {
        let mut settings = Vec::new();
        if !self.parity.output_styles.is_empty() {
            settings.push(SessionSetting {
                id: OUTPUT_STYLE.into(),
                label: "Output style".into(),
                description: Some("How Claude writes its replies.".into()),
                kind: SettingKind::Choice,
                choices: self
                    .parity
                    .output_styles
                    .iter()
                    .map(|style| SettingChoice {
                        id: style.clone(),
                        label: if style == "default" {
                            "Default".into()
                        } else {
                            style.clone()
                        },
                        description: None,
                    })
                    .collect(),
                current: self.parity.output_style.clone(),
                applies: SettingApplies::NextTurn,
            });
        }
        if self.model_flag("supportsFastMode") {
            // Off until opted in is no obstacle; any other reason is
            // (`claude-background:157`).
            let blocked = self
                .parity
                .fast_blocked
                .as_deref()
                .filter(|reason| *reason != "sdk_opt_in_required");
            let description = match (blocked, self.parity.fast_state.as_deref()) {
                (_, Some("cooldown")) => {
                    "Paused after a rate limit; Claude goes back to fast mode by itself.".into()
                }
                (Some(reason), _) => fast_reason(reason),
                _ => "Faster replies on this model, billed as extra usage.".into(),
            };
            settings.push(SessionSetting {
                id: FAST_MODE.into(),
                label: "Fast mode".into(),
                description: Some(description),
                kind: SettingKind::Toggle,
                choices: Vec::new(),
                current: Some(self.parity.fast_mode.to_string()),
                applies: SettingApplies::NextTurn,
            });
        }
        settings
    }

    /// Everything this module adds to the session, for one update. The modes
    /// and their Shift+Tab order go together: a host refuses a step to a
    /// mode that is not listed.
    pub(super) fn parity_info(&self) -> SessionInfoUpdate {
        SessionInfoUpdate {
            efforts: Some(self.efforts()),
            current_effort: self.parity.effort.clone(),
            settings: Some(self.settings()),
            modes: Some(self.session_modes()),
            mode_cycle: Some(self.mode_cycle()),
            rewind_options: Some(rewind_options()),
            ..Default::default()
        }
    }

    pub(super) fn publish_parity(&mut self, out: &mut Vec<Effect>) {
        let update = self.parity_info();
        self.publish(update, out);
    }

    /// A control request this module answers itself. Its own sequence keeps
    /// the IDs of the core controls (`pu-set_model-1`, …) as they were.
    fn ask(&mut self, subtype: &str, mut request: Value, ask: Ask) -> Effect {
        self.parity.seq += 1;
        let id = format!("pu-{subtype}-{}", self.parity.seq);
        request["subtype"] = json!(subtype);
        self.parity.asks.insert(id.clone(), ask);
        Effect::Write(json!({
            "type": "control_request",
            "request_id": id,
            "request": request,
        }))
    }

    /// Ask for a title from a message just handed to Claude, until the
    /// session has one. Claude answers while the turn runs, and answers
    /// `null` for a message with nothing to title, such as a greeting. For a
    /// resumed session that has a title, it answers with that title.
    pub(super) fn ask_title(&mut self, message_id: &str, text: &str) -> Option<Effect> {
        let text = text.trim();
        // A bare command, such as `/compact`, says nothing about the topic.
        if text.is_empty()
            || self.options.ephemeral
            || self.session.title.is_some()
            || matches!(slash_command(text), (Some(_), ""))
        {
            return None;
        }
        if self.parity.title_asked {
            self.parity.title_next = Some((message_id.to_owned(), text.to_owned()));
            return None;
        }
        self.parity.title_asked = true;
        let text: String = text.chars().take(TITLE_TEXT).collect();
        Some(self.ask(
            "generate_session_title",
            json!({"description": text, "persist": true}),
            Ask::Title,
        ))
    }

    /// Claude dropped the message unread, so the chat is not about it.
    pub(super) fn forget_title(&mut self, message_id: &str) {
        self.parity.title_next.take_if(|(id, _)| id == message_id);
    }

    /// Claude reads the message after all: its cancellation came too late.
    pub(super) fn resume_title(&mut self, message_id: &str) -> Option<Effect> {
        if self.parity.title_asked {
            return None;
        }
        let (id, text) = self.parity.title_next.take_if(|(id, _)| id == message_id)?;
        self.ask_title(&id, &text)
    }

    fn cancelling(&self, message_id: &str) -> bool {
        self.handed
            .iter()
            .any(|message| message.ids.message_id == message_id && message.cancel_requested)
    }

    pub(super) fn ask_compact_at(&mut self) -> Effect {
        self.parity.compact_at_seq += 1;
        let id = format!("pu-compact-at-{}", self.parity.compact_at_seq);
        self.parity.asks.insert(id.clone(), Ask::CompactAt);
        Effect::Write(json!({
            "type": "control_request",
            "request_id": id,
            "request": {"subtype": "get_context_usage"},
        }))
    }

    pub(super) fn read_settings(&mut self) -> Effect {
        self.ask("get_settings", json!({}), Ask::Settings)
    }

    /// The `initialize` reply: models, output styles, fast mode. The
    /// caller publishes the update and then reads the settings.
    pub(super) fn parity_initialized(&mut self, reply: &Value) -> SessionInfoUpdate {
        for model in reply["models"].as_array().into_iter().flatten() {
            for key in ["value", "resolvedModel"] {
                let id = str_at(model, key);
                if !id.is_empty() {
                    self.parity
                        .models
                        .entry(id.to_owned())
                        .or_insert_with(|| model.clone());
                }
            }
        }
        if let Some(styles) = reply["available_output_styles"].as_array() {
            self.parity.output_styles = styles
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        let style = str_at(reply, "output_style");
        if !style.is_empty() {
            self.parity.output_style = Some(style.to_owned());
        }
        self.parity_frame(reply)
    }

    /// `system/init`, `result` and a confirmed mode: the output style and
    /// fast mode they carry (`claude-background:157`), and whether auto
    /// mode is on.
    pub(super) fn parity_frame(&mut self, frame: &Value) -> SessionInfoUpdate {
        let style = str_at(frame, "output_style");
        if !style.is_empty() {
            self.parity.output_style = Some(style.to_owned());
        }
        self.fast_frame(frame);
        if self.mode.as_deref() == Some("auto") {
            self.parity.auto_seen = true;
        }
        self.parity_info()
    }

    fn fast_frame(&mut self, frame: &Value) {
        if let Some(state) = frame["fast_mode_state"].as_str() {
            self.parity.fast_state = Some(state.to_owned());
            self.parity.fast_blocked = frame["fast_mode_disabled_reason"]
                .as_str()
                .map(str::to_owned);
        }
    }

    /// A confirmed model change: its own effort levels and fast mode, and
    /// Claude's own clamp of the effort (`claude-effort:69–81`).
    pub(super) fn parity_model_changed(&mut self, out: &mut Vec<Effect>) {
        self.publish_parity(out);
        out.push(self.read_settings());
    }

    // ----- Controls

    /// Change the effort for the next turn (EFF-B):
    /// `apply_flag_settings {effortLevel}`, then read back what Claude
    /// applied (`claude-effort:13–17`). The selection shows once Claude
    /// confirms it.
    pub(super) fn change_effort(&mut self, effort: &str) -> Result<Vec<Effect>, DriverError> {
        if !self.efforts().iter().any(|e| e.id == effort) {
            return Err(DriverError::InvalidDecision(format!(
                "this model has no effort level {effort:?}"
            )));
        }
        let level = if effort == EFFORT_DEFAULT {
            Value::Null
        } else {
            json!(effort)
        };
        Ok(vec![self.ask(
            "apply_flag_settings",
            json!({"settings": {"effortLevel": level}}),
            Ask::Effort(effort == EFFORT_DEFAULT),
        )])
    }

    pub(super) fn change_setting(
        &mut self,
        id: &str,
        value: &str,
    ) -> Result<Vec<Effect>, DriverError> {
        let setting = self
            .settings()
            .into_iter()
            .find(|setting| setting.id == id)
            .ok_or(DriverError::Unsupported("changing this setting"))?;
        if !setting.accepts(value) {
            return Err(DriverError::InvalidDecision(format!(
                "{id} does not take {value:?}"
            )));
        }
        let settings = match id {
            OUTPUT_STYLE => json!({"outputStyle": value}),
            FAST_MODE => json!({"fastMode": value == "true"}),
            _ => return Err(DriverError::Unsupported("changing this setting")),
        };
        Ok(vec![self.ask(
            "apply_flag_settings",
            json!({"settings": settings}),
            Ask::Flags,
        )])
    }

    /// The answer to a control request this module sent. True when it was.
    pub(super) fn parity_answered(
        &mut self,
        id: &str,
        response: &Value,
        out: &mut Vec<Effect>,
    ) -> bool {
        let Some(ask) = self.parity.asks.remove(id) else {
            return false;
        };
        let ok = str_at(response, "subtype") == "success";
        let reply = &response["response"];
        let error = || {
            let text = str_at(response, "error");
            if text.is_empty() {
                "Claude Code refused this.".to_owned()
            } else {
                text.to_owned()
            }
        };
        match ask {
            Ask::Settings if ok => {
                let applied = &reply["applied"];
                // The model the next turn runs on, known before any
                // `system/init` (`claude-effort:12`).
                if let Some(model) = applied["model"].as_str().filter(|m| !m.is_empty())
                    && self.model_resolved.as_deref() != Some(model)
                {
                    self.model_resolved = Some(model.to_owned());
                    let update = SessionInfoUpdate {
                        current_model: self.current_model(),
                        ..Default::default()
                    };
                    self.publish(update, out);
                }
                if applied.get("effort").is_some() {
                    self.parity.effort = applied["effort"].as_str().map(|level| {
                        // Chosen as the default, it stays the default
                        // whatever level that is for this model.
                        if self.parity.effort_default {
                            EFFORT_DEFAULT.to_owned()
                        } else {
                            level.to_owned()
                        }
                    });
                }
                let effective = &reply["effective"];
                if let Some(style) = effective["outputStyle"].as_str() {
                    self.parity.output_style = Some(style.to_owned());
                }
                if let Some(fast) = effective["fastMode"].as_bool() {
                    self.parity.fast_mode = fast;
                }
                // `null`: this model takes no effort (`claude-effort:81`).
                if self.parity.effort.is_none() {
                    let update = SessionInfoUpdate {
                        efforts: Some(Vec::new()),
                        ..Default::default()
                    };
                    self.publish(update, out);
                }
                self.publish_parity(out);
            }
            Ask::Flags if ok => out.push(self.read_settings()),
            Ask::Effort(default) if ok => {
                self.parity.effort_default = default;
                out.push(self.read_settings());
            }
            Ask::Flags | Ask::Effort(_) => out.push(notice_effect(
                self.id(&format!("{id}:error")),
                self.turn(),
                format!("Claude Code did not change the setting: {}", error()),
            )),
            Ask::Title => {
                self.parity.title_asked = false;
                let next = self.parity.title_next.take();
                let title = reply["title"].as_str().unwrap_or_default().trim();
                // A title given meanwhile, such as the person's own, stays.
                if ok && !title.is_empty() && self.session.title.is_none() {
                    let update = SessionInfoUpdate {
                        title: Some(title.to_owned()),
                        ..Default::default()
                    };
                    self.publish(update, out);
                }
                if let Some((message_id, text)) = next {
                    if self.cancelling(&message_id) {
                        // Claude has yet to say whether it reads this one.
                        self.parity.title_next = Some((message_id, text));
                    } else {
                        out.extend(self.ask_title(&message_id, &text));
                    }
                }
            }
            Ask::McpStatus if ok => {
                let servers = reply["mcpServers"].as_array().map(|list| {
                    list.iter()
                        .filter_map(|server| {
                            Some(crate::conversation::McpServer {
                                name: server["name"].as_str()?.to_owned(),
                                status: super::mcp_status(str_at(server, "status")),
                            })
                        })
                        .collect()
                });
                let update = SessionInfoUpdate {
                    mcp_servers: servers,
                    ..Default::default()
                };
                self.publish(update, out);
            }
            // Only the latest ask's reply: an earlier one answers for a model
            // or window that no longer applies.
            Ask::CompactAt
                if ok && id == format!("pu-compact-at-{}", self.parity.compact_at_seq) =>
            {
                self.compact_at_reported(reply, out)
            }
            Ask::Settings | Ask::McpStatus | Ask::CompactAt => {}
            Ask::Action(token, action) => {
                let files_restored = files_restored(&action);
                let mut result = if ok {
                    self.action_reply(token, action, reply, out)
                } else {
                    Err(error())
                };
                if let (Some(item_id), Err(error)) = (files_restored, &mut result) {
                    *error = self.rewind_half_done(&item_id, error, out);
                }
                if let Some(result) = result.transpose() {
                    out.push(Effect::ActionResult { token, result });
                }
            }
        }
        true
    }

    /// `Ok(None)`: more to do before the answer.
    fn action_reply(
        &mut self,
        token: ActionToken,
        action: ActionAsk,
        reply: &Value,
        out: &mut Vec<Effect>,
    ) -> Result<Option<ActionReply>, String> {
        let done = Ok(Some(ActionReply::Result(ActionResult::Ok)));
        match action {
            ActionAsk::Rewind {
                item_id,
                option,
                then_conversation,
                cutoff,
            } => {
                if reply.get("canRewind").is_some() {
                    if reply["canRewind"].as_bool() != Some(true) {
                        let error = str_at(reply, "error");
                        return Err(if error.is_empty() {
                            "Claude Code cannot restore files to before this message.".into()
                        } else {
                            error.to_owned()
                        });
                    }
                    if then_conversation {
                        return self.rewind_conversation_after_files(
                            token,
                            ActionAsk::Rewind {
                                item_id,
                                option,
                                then_conversation: false,
                                cutoff,
                            },
                            out,
                        );
                    }
                    self.files_restored(&item_id, out);
                    return done;
                }
                if reply["rewound"].as_bool() != Some(true) {
                    let reason = str_at(reply, "reason");
                    return Err(format!(
                        "{CONVERSATION_NOT_REWOUND}{}",
                        if reason.is_empty() {
                            ".".to_owned()
                        } else {
                            format!(": {}", reason.replace('_', " "))
                        }
                    ));
                }
                // The record the conversation now ends at, as Claude says
                // (`claude-rewind:169`); null when nothing is left before it.
                let preceding = reply
                    .get("precedingAssistantUuid")
                    .map(|uuid| uuid.as_str().filter(|u| !u.is_empty()).map(str::to_owned));
                self.conversation_rewound(&item_id, &option, cutoff, preceding, out);
                done
            }
            ActionAsk::StopTask => done,
            ActionAsk::ContextBreakdown => {
                self.compact_at_reported(reply, out);
                let categories = reply["categories"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|category| {
                        Some(ContextCategory {
                            name: category["name"].as_str()?.to_owned(),
                            tokens: category["tokens"].as_u64()?,
                            color_hint: category["color"].as_str().map(str::to_owned),
                        })
                    })
                    .collect();
                Ok(Some(ActionReply::Result(ActionResult::ContextBreakdown {
                    categories,
                    total: reply["totalTokens"].as_u64().unwrap_or(0),
                    window: reply["maxTokens"].as_u64(),
                })))
            }
            ActionAsk::McpReconnect => {
                out.push(self.ask("mcp_status", json!({}), Ask::McpStatus));
                done
            }
            ActionAsk::McpAuthenticate => {
                out.push(self.ask("mcp_status", json!({}), Ask::McpStatus));
                match reply["authUrl"].as_str() {
                    Some(url) if reply["requiresUserAction"].as_bool() != Some(false) => {
                        Ok(Some(ActionReply::Result(ActionResult::AuthUrl {
                            url: url.to_owned(),
                        })))
                    }
                    _ => done,
                }
            }
            ActionAsk::Rename => done,
        }
    }

    /// Files restored; now the conversation, answered when Claude is done.
    fn rewind_conversation_after_files(
        &mut self,
        token: ActionToken,
        rewind: ActionAsk,
        out: &mut Vec<Effect>,
    ) -> Result<Option<ActionReply>, String> {
        let ActionAsk::Rewind { item_id, .. } = &rewind else {
            unreachable!("only a rewind continues");
        };
        let params = json!({"target_message_uuid": item_id});
        // The token travels on the follow-up request.
        out.push(self.ask("rewind_conversation", params, Ask::Action(token, rewind)));
        Ok(None)
    }

    fn files_restored(&mut self, item_id: &str, out: &mut Vec<Effect>) {
        out.push(notice_effect(
            self.id(&format!("rewind:{item_id}:files")),
            None,
            "Restored the files Claude edited to how they were before this message.".into(),
        ));
    }

    /// The files of a both-rewind came back but the conversation did not:
    /// say so, as the files are not put back.
    fn rewind_half_done(&mut self, item_id: &str, error: &str, out: &mut Vec<Effect>) -> String {
        self.files_restored(item_id, out);
        let detail = error
            .strip_prefix(CONVERSATION_NOT_REWOUND)
            .map_or_else(|| format!(": {error}"), str::to_owned);
        format!("Restored the files Claude edited, but {CONVERSATION_NOT_REWOUND}{detail}")
    }

    /// Claude exited: answer every action still waiting on it, so the host
    /// is not left to time out, and drop its other questions.
    pub(super) fn abandon_asks(&mut self, reason: &str, out: &mut Vec<Effect>) {
        let mut asks: Vec<_> = self.parity.asks.drain().collect();
        asks.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, ask) in asks {
            if let Ask::Action(token, action) = ask {
                let mut error = format!("{reason} before it answered.");
                if let Some(item_id) = files_restored(&action) {
                    error = self.rewind_half_done(&item_id, &error, out);
                }
                out.push(Effect::ActionResult {
                    token,
                    result: Err(error),
                });
            }
        }
        self.parity.elicitations.clear();
    }

    /// A rewind asked of Claude and not yet answered.
    fn rewinding(&self) -> bool {
        self.parity
            .asks
            .values()
            .any(|ask| matches!(ask, Ask::Action(_, ActionAsk::Rewind { .. })))
    }

    fn conversation_rewound(
        &mut self,
        item_id: &str,
        option: &str,
        cutoff: Box<Cutoff>,
        preceding: Option<Option<String>>,
        out: &mut Vec<Effect>,
    ) {
        let text = match &cutoff.sent.item.body {
            ItemBody::UserMessage { text, .. } => text.clone(),
            _ => String::new(),
        };
        // The message, what followed it in its turn and every turn after
        // it: Claude no longer has them (`claude-rewind:169`).
        // A fork after this point resumes from what Claude still has: the
        // record Claude names, else the one seen before the message.
        self.parity.last_assistant_uuid = preceding.unwrap_or_else(|| cutoff.sent.before.clone());
        let parity = &self.parity;
        let target_turn = cutoff.sent.item.turn_id.as_ref();
        let shown_before = cutoff
            .shown_before
            .saturating_sub(parity.shown_dropped)
            .min(parity.shown.len());
        // By turn place, so turns that left `turn_order` still count: every
        // turn after the target's that started before the rewind was asked
        // for, and the target's own from the target on.
        let item_ids: Vec<String> = parity
            .shown
            .range(..shown_before)
            .enumerate()
            .filter(|(n, (id, turn, place))| {
                let at = parity.shown_dropped + n;
                let place = place.or_else(|| turn.as_ref().and_then(|t| parity.turn_place(t)));
                let later = match (cutoff.turn_at, place) {
                    (Some(target), Some(place)) => place > target && place < cutoff.turns_before,
                    _ => false,
                };
                let own = match (cutoff.turn_at, place) {
                    (Some(target), Some(place)) => place == target,
                    _ => turn.is_some() && turn.as_ref() == target_turn,
                };
                id == item_id || later || (own && at >= cutoff.item_at)
            })
            .map(|(_, (id, _, _))| id.clone())
            .collect();
        let removed: HashSet<&String> = item_ids.iter().collect();
        // Claude no longer has them: nothing to rewind or fork to.
        for id in &item_ids {
            self.parity.sent.remove(id);
        }
        self.parity.order.retain(|id| !removed.contains(id));
        self.parity.shown.retain(|(id, _, _)| !removed.contains(id));
        self.parity.shown_ids.retain(|id| !removed.contains(id));
        let forgotten = self.forget_records(&item_ids);
        // A message sent while the rewind ran came after a record it
        // discarded: a fork before it cuts where the conversation now ends.
        let boundary = self.parity.last_assistant_uuid.clone();
        for sent in self.parity.sent.values_mut() {
            if sent
                .before
                .as_ref()
                .is_some_and(|uuid| forgotten.contains(uuid))
            {
                sent.before = boundary.clone();
            }
        }
        out.push(Effect::event(Event::ItemsRemoved { item_ids }));
        let files = if option == REWIND_BOTH {
            " and restored the files Claude edited"
        } else {
            ""
        };
        let quoted = one_line(&text, 80);
        out.push(notice_effect(
            self.id(&format!("rewind:{item_id}:conversation")),
            None,
            format!(
                "Rewound the conversation to before \u{201c}{quoted}\u{201d}{files}. Claude no \
                 longer sees that message or anything after it."
            ),
        ));
    }

    /// Forget the records removed items came from, so a fork cannot cut at
    /// a record Claude discarded: each item's record (and its message's
    /// latest one, at or after any block of it that went) is resolved to its
    /// `uuid` first, then every key pointing at one of those is dropped, its
    /// API message ID and block keys included (a record of tool calls only is
    /// removed by its tool IDs). Records before the cutoff keep their keys.
    /// The `uuid`s forgotten.
    fn forget_records(&mut self, item_ids: &[String]) -> HashSet<String> {
        let scope = format!("{}:", self.options.id_scope);
        let parity = &mut self.parity;
        let mut uuids: HashSet<String> = HashSet::new();
        for id in item_ids {
            let native = id.strip_prefix(&scope).unwrap_or(id);
            let message = native.rsplit_once(':').map(|(message, _)| message);
            for key in std::iter::once(native).chain(message) {
                if let Some(uuid) = parity.native_uuid.get(key) {
                    uuids.insert(uuid.clone());
                }
            }
        }
        parity.native_uuid.retain(|_, uuid| !uuids.contains(uuid));
        let kept = &parity.native_uuid;
        parity.native_order.retain(|key| kept.contains_key(key));
        uuids
    }

    /// Note the items and turns these effects show, in order.
    pub(super) fn note_shown(&mut self, effects: &[Effect]) {
        for effect in effects {
            let Effect::Event(event) = effect else {
                continue;
            };
            match event.as_ref() {
                Event::TurnStarted { turn_id, .. }
                    if self.parity.turn_ids.insert(turn_id.clone()) =>
                {
                    let place = self.parity.turns_dropped + self.parity.turn_order.len();
                    self.parity.turn_order.push_back(turn_id.clone());
                    // What was noted before its turn started takes its place.
                    for sent in self.parity.sent.values_mut() {
                        if sent.turn.is_none() && sent.item.turn_id.as_ref() == Some(turn_id) {
                            sent.turn = Some(place);
                        }
                    }
                    for (_, turn, at) in self.parity.shown.iter_mut() {
                        if at.is_none() && turn.as_ref() == Some(turn_id) {
                            *at = Some(place);
                        }
                    }
                    if self.parity.turn_order.len() > MAX_TRANSCRIPT_ITEMS
                        && let Some(old) = self.parity.turn_order.pop_front()
                    {
                        self.parity.turn_ids.remove(&old);
                        self.parity.turns_dropped += 1;
                    }
                }
                Event::Item { item } if self.parity.shown_ids.insert(item.id.clone()) => {
                    let place = item
                        .turn_id
                        .as_ref()
                        .and_then(|turn| self.parity.turn_place(turn));
                    self.parity
                        .shown
                        .push_back((item.id.clone(), item.turn_id.clone(), place));
                    if self.parity.shown.len() > MAX_TRANSCRIPT_ITEMS
                        && let Some((old, _, _)) = self.parity.shown.pop_front()
                    {
                        // Gone from the transcript too: nothing to rewind or
                        // fork to.
                        self.parity.shown_ids.remove(&old);
                        self.parity.shown_dropped += 1;
                        if self.parity.sent.remove(&old).is_some() {
                            self.parity.order.retain(|id| *id != old);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Start an action (`Driver::action`).
    pub(super) fn start_action(
        &mut self,
        token: ActionToken,
        action: &ConversationAction,
    ) -> Result<Vec<Effect>, DriverError> {
        use ConversationAction as A;
        let ask = |kind| Ask::Action(token, kind);
        let effect = match action {
            A::Fork { at_item_id } => {
                let reply = self
                    .fork(at_item_id.as_deref())
                    .map_err(DriverError::InvalidDecision)?;
                return Ok(vec![Effect::ActionResult {
                    token,
                    result: Ok(ActionReply::Spawn(reply)),
                }]);
            }
            A::Rewind { item_id, option_id } => {
                if !self.parity.sent.contains_key(item_id) {
                    return Err(DriverError::InvalidDecision(
                        "Claude cannot rewind to this message.".into(),
                    ));
                }
                if self.busy() || self.rewinding() {
                    return Err(DriverError::InvalidDecision(
                        "Wait for Claude to finish before rewinding.".into(),
                    ));
                }
                let parity = &self.parity;
                let sent = parity.sent[item_id].clone();
                let shown_before = parity.shown_dropped + parity.shown.len();
                let turns_before = parity.turns_dropped + parity.turn_order.len();
                let item_at = parity
                    .shown
                    .iter()
                    .position(|(id, _, _)| id == item_id)
                    .map_or(shown_before, |at| parity.shown_dropped + at);
                // A message with no turn leaves the turns alone.
                let turn_at = sent.turn.or_else(|| {
                    sent.item
                        .turn_id
                        .as_ref()
                        .and_then(|turn| parity.turn_place(turn))
                });
                let cutoff = Box::new(Cutoff {
                    sent,
                    item_at,
                    turn_at,
                    shown_before,
                    turns_before,
                });
                match option_id.as_str() {
                    REWIND_FILES | REWIND_BOTH => self.ask(
                        "rewind_files",
                        json!({"user_message_id": item_id}),
                        ask(ActionAsk::Rewind {
                            item_id: item_id.clone(),
                            option: option_id.clone(),
                            then_conversation: option_id == REWIND_BOTH,
                            cutoff,
                        }),
                    ),
                    REWIND_CONVERSATION => self.ask(
                        "rewind_conversation",
                        json!({"target_message_uuid": item_id}),
                        ask(ActionAsk::Rewind {
                            item_id: item_id.clone(),
                            option: option_id.clone(),
                            then_conversation: false,
                            cutoff,
                        }),
                    ),
                    other => {
                        return Err(DriverError::InvalidDecision(format!(
                            "Claude has no rewind option {other:?}"
                        )));
                    }
                }
            }
            A::StopTask { task_id } => {
                // Claude answers success even for a task it does not have
                // (`claude-background:53–55`), so check first.
                if !self
                    .parity
                    .background
                    .iter()
                    .any(|task| task.id == *task_id)
                {
                    return Err(DriverError::InvalidDecision(
                        "No background task with that ID is running.".into(),
                    ));
                }
                self.ask(
                    "stop_task",
                    json!({"task_id": task_id}),
                    ask(ActionAsk::StopTask),
                )
            }
            A::ContextBreakdown => self.ask(
                "get_context_usage",
                json!({}),
                ask(ActionAsk::ContextBreakdown),
            ),
            A::McpReconnect { server } => self.ask(
                "mcp_reconnect",
                json!({"serverName": server}),
                ask(ActionAsk::McpReconnect),
            ),
            A::McpAuthenticate { server } => self.ask(
                "mcp_authenticate",
                json!({"serverName": server}),
                ask(ActionAsk::McpAuthenticate),
            ),
            A::Rename { title } => {
                let title = title.trim();
                if title.is_empty() {
                    return Err(DriverError::InvalidDecision(
                        "A title cannot be empty.".into(),
                    ));
                }
                self.ask(
                    "rename_session",
                    json!({"title": title, "source": "host"}),
                    ask(ActionAsk::Rename),
                )
            }
            _ => return Err(DriverError::Unsupported("this action")),
        };
        Ok(vec![effect])
    }

    /// A fork opens as a new chat: `--resume <id> --fork-session`, and
    /// `--resume-session-at` to cut it (SES-B, `claude-fork`,
    /// `claude-fork-at`). At a person's message it keeps what came before
    /// it; at one of Claude's, everything up to it.
    fn fork(&self, at: Option<&str>) -> Result<SessionOrigin, String> {
        let session_id = self
            .thread
            .native_session_id
            .clone()
            .filter(|_| self.session_opened())
            .ok_or("Claude has not opened a session to fork yet.")?;
        let Some(at) = at else {
            return Ok(SessionOrigin::Fork {
                session_id,
                native_at: self.parity.last_assistant_uuid.clone(),
            });
        };
        if let Some(sent) = self.parity.sent.get(at) {
            let before = sent
                .before
                .clone()
                .ok_or("Nothing comes before the first message to fork from.")?;
            return Ok(SessionOrigin::Fork {
                session_id,
                native_at: Some(before),
            });
        }
        let scope = format!("{}:", self.options.id_scope);
        let native = at.strip_prefix(&scope).unwrap_or(at);
        // The item's own record; an item not rendered from one block (such
        // as a whole message) at its message's latest record.
        let message = native.split(':').next().unwrap_or(native);
        let uuid = self
            .parity
            .native_uuid
            .get(native)
            .or_else(|| self.parity.native_uuid.get(message))
            .cloned()
            .ok_or("Claude cannot fork at this item.")?;
        Ok(SessionOrigin::Fork {
            session_id,
            native_at: Some(uuid),
        })
    }

    // ----- Frames

    /// An `assistant` record: where a fork can cut.
    pub(super) fn note_assistant(&mut self, frame: &Value) {
        let uuid = str_at(frame, "uuid");
        if uuid.is_empty() || !frame["parent_tool_use_id"].is_null() {
            return;
        }
        let message = &frame["message"];
        let id = str_at(message, "id");
        let blocks: Vec<&Value> = message["content"]
            .as_array()
            .into_iter()
            .flatten()
            .collect();
        // The rendered item of each block is `<message>:<block index>`.
        let first = match &self.parity.blocks_recorded {
            Some((message, count)) if message == id => *count,
            _ => 0,
        };
        self.parity.blocks_recorded = Some((id.to_owned(), first + blocks.len()));
        let rendered = (first..first + blocks.len()).map(|index| format!("{id}:{index}"));
        let tools = blocks.iter().map(|block| str_at(block, "id").to_owned());
        let keys: Vec<String> = std::iter::once(id.to_owned())
            .chain(rendered.filter(|_| !id.is_empty()))
            .chain(tools)
            .collect();
        for key in &keys {
            let key = key.as_str();
            if key.is_empty() {
                continue;
            }
            let parity = &mut self.parity;
            if parity
                .native_uuid
                .insert(key.to_owned(), uuid.to_owned())
                .is_none()
            {
                parity.native_order.push_back(key.to_owned());
                if parity.native_order.len() > MAX_TRANSCRIPT_ITEMS
                    && let Some(old) = parity.native_order.pop_front()
                {
                    parity.native_uuid.remove(&old);
                }
            }
        }
        self.parity.last_assistant_uuid = Some(uuid.to_owned());
    }

    /// A message handed to Claude: rewind and fork can go back to it once
    /// its turn is over.
    pub(super) fn note_sent(&mut self, item: &Item) {
        let before = self.parity.last_assistant_uuid.clone();
        self.parity.order.push_back(item.id.clone());
        self.parity.sent.insert(
            item.id.clone(),
            Sent {
                turn: item
                    .turn_id
                    .as_ref()
                    .and_then(|turn| self.parity.turn_place(turn)),
                item: item.clone(),
                before,
            },
        );
    }

    /// A handed-over message Claude never ran (cancelled, discarded, or
    /// left when it exited): nothing to rewind or fork to.
    pub(super) fn forget_sent(&mut self, id: &str) {
        self.parity.sent.remove(id);
        self.parity.order.retain(|sent| sent != id);
    }

    /// How many messages, items and turns rewind keeps track of.
    #[cfg(test)]
    pub(super) fn bookkeeping(&self) -> (usize, usize, usize) {
        let parity = &self.parity;
        (
            parity.sent.len().max(parity.order.len()),
            parity.shown.len().max(parity.shown_ids.len()),
            parity.turn_order.len().max(parity.turn_ids.len()),
        )
    }

    /// Claude started a handed message: a fork "before" it keeps whatever
    /// Claude recorded since it was handed over.
    pub(super) fn sent_started(&mut self, id: &str) {
        let latest = self.parity.last_assistant_uuid.clone();
        if let Some(sent) = self.parity.sent.get_mut(id) {
            sent.before = latest;
        }
    }

    /// A follow-up that joined a running turn belongs to that turn, its
    /// place in the turn order included: once the turn ages out of the turn
    /// list, the place is what a rewind to the follow-up removes after.
    pub(super) fn sent_joined(&mut self, id: &str, turn_id: &str) {
        let place = self.parity.turn_place(turn_id);
        if let Some(sent) = self.parity.sent.get_mut(id) {
            sent.item.turn_id = Some(turn_id.to_owned());
            sent.turn = place;
        }
    }

    /// The turn is over: its message can be rewound to.
    pub(super) fn parity_turn_ended(
        &mut self,
        frame: &Value,
        turn_id: &str,
        out: &mut Vec<Effect>,
    ) {
        let options: Vec<String> = rewind_options().into_iter().map(|o| o.id).collect();
        // In the order sent; a message still in Claude's queue has not run.
        for id in &self.parity.order {
            if self.handed.iter().any(|m| m.ids.message_id == *id) {
                continue;
            }
            let Some(sent) = self.parity.sent.get_mut(id) else {
                continue;
            };
            if let ItemBody::UserMessage { rewind, .. } = &mut sent.item.body
                && rewind.is_none()
            {
                *rewind = Some(options.clone());
                out.push(Effect::event(Event::Item {
                    item: sent.item.clone(),
                }));
            }
        }
        // Only a message still in Claude's queue waits for a later turn.
        let handed = &self.handed;
        self.parity
            .order
            .retain(|id| handed.iter().any(|m| m.ids.message_id == *id));
        // Denials Claude did not report on their own (CL-E).
        for denial in frame["permission_denials"].as_array().into_iter().flatten() {
            let tool_use_id = str_at(denial, "tool_use_id");
            if tool_use_id.is_empty() || !self.parity.denied.insert(tool_use_id.to_owned()) {
                continue;
            }
            let tool = str_at(denial, "tool_name");
            let summary = tool_title(tool, &denial["tool_input"]);
            out.push(denied_item(
                self.id(&format!("denied:{tool_use_id}")),
                Some(turn_id.to_owned()),
                tool,
                None,
                summary,
            ));
        }
        // A tool call is denied within its turn.
        self.parity.denied.clear();
    }

    /// A tool call the person denied in a prompt is already shown as denied.
    pub(super) fn note_denied(&mut self, tool_use_id: &str) {
        if !tool_use_id.is_empty() {
            self.parity.denied.insert(tool_use_id.to_owned());
        }
    }

    pub(super) fn parity_system(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        match str_at(frame, "subtype") {
            "status" => self.status(frame, out),
            "api_retry" => self.retrying(frame, out),
            "task_progress" => self.task_progress(frame, out),
            "background_tasks_changed" => self.background_changed(frame, out),
            "hook_started" | "hook_progress" | "hook_response" => self.hook(frame, out),
            "permission_denied" => {
                let tool_use_id = str_at(frame, "tool_use_id");
                if !tool_use_id.is_empty() && !self.parity.denied.insert(tool_use_id.to_owned()) {
                    return;
                }
                let tool = str_at(frame, "tool_name");
                let message = str_at(frame, "message");
                out.push(denied_item(
                    self.id(&format!("denied:{tool_use_id}")),
                    self.turn(),
                    tool,
                    (!message.is_empty()).then(|| message.to_owned()),
                    String::new(),
                ));
            }
            "session_title_changed" => {
                let title = str_at(frame, "title").trim();
                if !title.is_empty() {
                    let update = SessionInfoUpdate {
                        title: Some(title.to_owned()),
                        ..Default::default()
                    };
                    self.publish(update, out);
                }
            }
            _ => {}
        }
    }

    fn set_activity(&mut self, activity: Option<Activity>, out: &mut Vec<Effect>) {
        let kind = activity.as_ref().map(|a| a.kind);
        if kind.is_none() && self.parity.activity.is_none() {
            return;
        }
        self.parity.activity = kind;
        out.push(Effect::event(Event::Activity { activity }));
    }

    /// `system/status`: compacting starts and ends (`claude-controls:205, 214`).
    fn status(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        match frame["status"].as_str() {
            Some("compacting") => {
                let activity = Activity {
                    kind: ActivityKind::Compacting,
                    message: "Compacting the conversation…".into(),
                    attempt: None,
                    max_attempts: None,
                    next_retry_at_ms: None,
                    since_ms: written_at(frame).unwrap_or(0),
                };
                self.set_activity(Some(activity), out);
            }
            _ if self.parity.activity == Some(ActivityKind::Compacting) => {
                self.set_activity(None, out);
                if str_at(frame, "compact_result") == "failed" {
                    let error = str_at(frame, "compact_error");
                    out.push(notice_effect(
                        self.id(&format!("{}:compact-failed", str_at(frame, "uuid"))),
                        self.turn(),
                        if error.is_empty() {
                            "Compaction failed.".into()
                        } else {
                            format!("Compaction failed: {error}")
                        },
                    ));
                }
            }
            _ => {}
        }
    }

    /// `system/api_retry` (VIS-C, `claude-errors:15–16`).
    fn retrying(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let status = frame["error_status"].as_u64();
        let error = str_at(frame, "error");
        let (kind, what) = match (status, error) {
            (Some(529), _) | (_, "overloaded") => {
                (ActivityKind::Overloaded, "Claude's servers are overloaded")
            }
            (Some(429), _) | (_, "rate_limit") => (
                ActivityKind::RateLimited,
                "Claude's API is rate limiting requests",
            ),
            (None, _) => (ActivityKind::Retrying, "Could not reach Claude's API"),
            _ => (ActivityKind::Retrying, "Claude's API returned an error"),
        };
        let attempt = frame["attempt"].as_u64().map(|n| n as u32);
        let max = frame["max_retries"].as_u64().map(|n| n as u32);
        let since = written_at(frame).unwrap_or(0);
        let tries = match (attempt, max) {
            (Some(attempt), Some(max)) => format!(" (attempt {attempt} of {max})"),
            _ => String::new(),
        };
        let activity = Activity {
            kind,
            message: format!("{what}. Retrying{tries}…"),
            attempt,
            max_attempts: max,
            next_retry_at_ms: frame["retry_delay_ms"]
                .as_i64()
                .filter(|_| since > 0)
                .and_then(|delay| since.checked_add(delay)),
            since_ms: since,
        };
        self.set_activity(Some(activity), out);
    }

    /// Output arrived: a retry is over.
    pub(super) fn output_resumed(&mut self, out: &mut Vec<Effect>) {
        if matches!(
            self.parity.activity,
            Some(ActivityKind::Retrying | ActivityKind::Overloaded | ActivityKind::RateLimited)
        ) {
            self.set_activity(None, out);
        }
    }

    pub(super) fn turn_cleared(&mut self) {
        self.parity.activity = None;
    }

    /// `rate_limit_event`: every window it reports (VIS-A,
    /// `claude-startup:31`).
    pub(super) fn rate_windows(&mut self, info: &Value) -> Option<Vec<RateLimitWindow>> {
        let mut seen = Vec::new();
        if let Some(windows) = info["unifiedWindows"].as_object() {
            for (id, data) in windows {
                let reported = data["status"].as_str().and_then(limit_status);
                seen.push(window(id, reported, data));
            }
        }
        let main = str_at(info, "rateLimitType");
        if !main.is_empty() && !seen.iter().any(|w| w.id == main) {
            seen.push(window(main, limit_status(str_at(info, "status")), info));
        }
        if seen.is_empty() {
            return None;
        }
        for new in seen {
            match self.parity.windows.iter_mut().find(|w| w.id == new.id) {
                Some(old) => *old = new,
                None => self.parity.windows.push(new),
            }
        }
        Some(self.parity.windows.clone())
    }

    /// `task_progress`: a subagent's tokens, tools and last tool (CL-C).
    fn task_progress(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let task_id = str_at(frame, "task_id");
        let tool_use_id = match str_at(frame, "tool_use_id") {
            "" => self.tasks.get(task_id).cloned().unwrap_or_default(),
            id => id.to_owned(),
        };
        let Some(item) = self.subagents.get_mut(&tool_use_id) else {
            return;
        };
        let usage = &frame["usage"];
        if let ItemBody::Subagent {
            title,
            progress,
            duration_ms,
            ..
        } = &mut item.body
        {
            // What it is doing now: Claude's summary, else the description
            // when it says more than the title (`claude-tools:229`).
            let summary = [str_at(frame, "summary"), str_at(frame, "description")]
                .into_iter()
                .find(|text| !text.is_empty() && *text != title.as_str())
                .map(str::to_owned);
            // `SubagentHandback` is Claude returning the answer, not a tool
            // the subagent chose (`claude-tools:232`).
            let last = match str_at(frame, "last_tool_name") {
                "" | "SubagentHandback" => progress.as_ref().and_then(|p| p.last_tool.clone()),
                name => Some(name.to_owned()),
            };
            *progress = Some(SubagentProgress {
                tokens: usage["total_tokens"].as_u64(),
                tool_uses: usage["tool_uses"].as_u64().map(|n| n as u32),
                last_tool: last,
                summary,
            });
            *duration_ms = usage["duration_ms"].as_u64();
            out.push(Effect::event(Event::Item { item: item.clone() }));
        }
    }

    /// `task_started`: when a task began and the command it runs, which
    /// `background_tasks_changed` leaves out. It can come just after that
    /// frame (`claude-background:30–31`), so a listed task is filled in.
    pub(super) fn note_task_started(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let task_id = str_at(frame, "task_id");
        let command = self
            .tools
            .get(str_at(frame, "tool_use_id"))
            .and_then(|call| call.input["command"].as_str())
            .map(str::to_owned);
        let started = written_at(frame);
        self.parity
            .task_facts
            .insert(task_id.to_owned(), (started, command.clone()));
        let Some(task) = self.parity.background.iter_mut().find(|t| t.id == task_id) else {
            return;
        };
        task.started_at_ms = task.started_at_ms.or(started);
        task.command = task.command.take().or(command);
        let update = SessionInfoUpdate {
            background_tasks: Some(self.parity.background.clone()),
            ..Default::default()
        };
        self.publish(update, out);
    }

    /// `background_tasks_changed`: the whole set, replacing the last one
    /// (CL-A, `claude-background:30, 51`).
    fn background_changed(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let Some(tasks) = frame["tasks"].as_array() else {
            return;
        };
        self.parity.background = tasks
            .iter()
            .filter_map(|task| {
                let id = task["task_id"].as_str()?.to_owned();
                let (started, command) = self
                    .parity
                    .task_facts
                    .get(&id)
                    .cloned()
                    .unwrap_or((None, None));
                Some(BackgroundTask {
                    kind: match str_at(task, "task_type") {
                        "local_bash" => BackgroundTaskKind::Shell,
                        "local_agent" => BackgroundTaskKind::Agent,
                        _ => BackgroundTaskKind::Other,
                    },
                    description: str_at(task, "description").to_owned(),
                    status: BackgroundTaskStatus::Running,
                    started_at_ms: started,
                    command,
                    id,
                })
            })
            .collect();
        let live: HashSet<&str> = self
            .parity
            .background
            .iter()
            .map(|t| t.id.as_str())
            .collect();
        self.parity
            .task_facts
            .retain(|id, _| live.contains(id.as_str()));
        let update = SessionInfoUpdate {
            background_tasks: Some(self.parity.background.clone()),
            ..Default::default()
        };
        self.publish(update, out);
    }

    /// Hook output (CL-D, `claude-hooks:25–43`). A hook that ran clean and
    /// said nothing is not shown.
    fn hook(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let hook_id = str_at(frame, "hook_id");
        let event = str_at(frame, "hook_event").to_owned();
        let name = str_at(frame, "hook_name").to_owned();
        if str_at(frame, "subtype") == "hook_started" {
            let hook = Hook {
                event,
                name,
                said: None,
            };
            self.parity.hooks.insert(hook_id.to_owned(), hook);
            return;
        }
        let Hook { event, name, said } = self.parity.hooks.get(hook_id).cloned().unwrap_or(Hook {
            event,
            name,
            said: None,
        });
        let mut output = str_at(frame, "output").trim().to_owned();
        if output.is_empty() {
            output = [str_at(frame, "stdout"), str_at(frame, "stderr")]
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
        }
        let done = str_at(frame, "subtype") == "hook_response";
        let exit_code = frame["exit_code"].as_i64().map(|n| n as i32);
        let outcome = done.then(|| match str_at(frame, "outcome") {
            "success" => HookOutcome::Success,
            "error" => HookOutcome::Error,
            "cancelled" => HookOutcome::Cancelled,
            _ => HookOutcome::Other,
        });
        let failed = outcome.is_some_and(|o| o != HookOutcome::Success)
            || exit_code.is_some_and(|code| code != 0);
        // Shown running, it ends as what it last said.
        if output.is_empty()
            && let Some(said) = said
        {
            output = said;
        }
        if done {
            self.parity.hooks.remove(hook_id);
        } else if let Some(hook) = self.parity.hooks.get_mut(hook_id)
            && !output.is_empty()
        {
            hook.said = Some(output.clone());
        }
        if output.is_empty() && !failed {
            return;
        }
        let status = match (done, failed) {
            (false, _) => ItemStatus::Running,
            (true, true) => ItemStatus::Failed,
            (true, false) => ItemStatus::Completed,
        };
        let mut item = Item::new(
            self.id(&format!("hook:{hook_id}")),
            self.turn(),
            status,
            ItemBody::Hook {
                event,
                name,
                output,
                exit_code,
                outcome,
            },
        );
        item.ended_at_ms = done.then(|| written_at(frame)).flatten();
        out.push(Effect::event(Event::Item { item }));
    }

    // ----- MCP questions (CL-J)

    /// `control_request {subtype: elicitation}` (`claude-mcp:43`): a form
    /// becomes questions; a page to open becomes a request with its URL.
    pub(super) fn elicitation(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        let native_id = str_at(frame, "request_id").to_owned();
        let body = &frame["request"];
        let server = str_at(body, "mcp_server_name").to_owned();
        let message = str_at(body, "message").to_owned();
        let url = (str_at(body, "mode") == "url")
            .then(|| str_at(body, "url").to_owned())
            .filter(|url| !url.is_empty());
        let form = if url.is_some() {
            None
        } else {
            let adapted = json!({"mode": "form", "requestedSchema": body["requested_schema"]});
            match Form::parse(&adapted) {
                Some(form) => Some(form),
                None => {
                    // A schema the shared question card cannot show: say so
                    // and decline, so the server is not left waiting.
                    out.push(answer(&native_id, json!({"action": "decline"})));
                    out.push(notice_effect(
                        self.id(&format!("elicitation:{native_id}")),
                        self.turn(),
                        format!(
                            "The MCP server {server} asked a question this app cannot show, so it \
                             was declined: {message}"
                        ),
                    ));
                    return;
                }
            }
        };
        let title = str_at(body, "title");
        let options = if url.is_some() {
            vec![
                RequestOption {
                    id: "accept".into(),
                    label: "Done".into(),
                    kind: OptionKind::AllowOnce,
                },
                RequestOption {
                    id: "decline".into(),
                    label: "Decline".into(),
                    kind: OptionKind::Deny,
                },
                RequestOption {
                    id: "cancel".into(),
                    label: "Cancel".into(),
                    kind: OptionKind::Cancel,
                },
            ]
        } else {
            Vec::new()
        };
        let request = RuntimeRequest {
            id: self.id(&native_id),
            turn_id: self.turn(),
            item_id: None,
            kind: RequestKind::Question,
            title: if title.is_empty() {
                message.clone()
            } else {
                title.to_owned()
            },
            detail: if title.is_empty() {
                String::new()
            } else {
                message
            },
            reason: None,
            options,
            questions: form.as_ref().map(Form::questions).unwrap_or_default(),
            status: RequestStatus::Pending,
            server: Some(server),
            url,
        };
        out.push(Effect::event(Event::Request {
            request: request.clone(),
        }));
        self.parity
            .elicitations
            .insert(request.id.clone(), Elicitation { form });
        self.pending.insert(
            request.id.clone(),
            super::Pending {
                native_id,
                request,
                input: Value::Null,
                suggestions: Value::Null,
            },
        );
    }

    /// The answer to an MCP question: `accept` with the form's content,
    /// `decline` (no answers) or `cancel` (`claude-mcp:44–45, 68–69`).
    pub(super) fn elicitation_answer(
        &self,
        request_id: &str,
        decision: &Decision,
    ) -> Option<Result<Value, DriverError>> {
        let elicitation = self.parity.elicitations.get(request_id)?;
        Some(match (&elicitation.form, decision.option_id.as_deref()) {
            (_, Some("cancel")) => Ok(json!({"action": "cancel"})),
            (_, Some("decline")) => Ok(json!({"action": "decline"})),
            (None, Some("accept")) => Ok(json!({"action": "accept"})),
            (Some(form), None) => form.answer(decision),
            (_, other) => Err(DriverError::InvalidDecision(format!(
                "request {request_id} has no option {other:?}"
            ))),
        })
    }

    pub(super) fn forget_elicitation(&mut self, request_id: &str) {
        self.parity.elicitations.remove(request_id);
    }
}

const CONVERSATION_NOT_REWOUND: &str = "Claude Code did not rewind the conversation";

/// The message a both-rewind's conversation step is for: its files are
/// already restored.
fn files_restored(action: &ActionAsk) -> Option<String> {
    match action {
        ActionAsk::Rewind {
            item_id,
            option,
            then_conversation: false,
            ..
        } if option == REWIND_BOTH => Some(item_id.clone()),
        _ => None,
    }
}

fn one_line(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() > most {
        let cut: String = line.chars().take(most - 1).collect();
        format!("{cut}…")
    } else {
        line
    }
}

fn answer(native_id: &str, response: Value) -> Effect {
    Effect::Write(json!({
        "type": "control_response",
        "response": {"subtype": "success", "request_id": native_id, "response": response},
    }))
}

fn notice_effect(id: String, turn_id: Option<String>, text: String) -> Effect {
    Effect::event(Event::Item {
        item: Item::new(
            id,
            turn_id,
            ItemStatus::Completed,
            ItemBody::Notice {
                level: NoticeLevel::Info,
                text,
            },
        ),
    })
}

fn denied_item(
    id: String,
    turn_id: Option<String>,
    tool: &str,
    reason: Option<String>,
    summary: String,
) -> Effect {
    Effect::event(Event::Item {
        item: Item::new(
            id,
            turn_id,
            ItemStatus::Completed,
            ItemBody::PermissionDenied {
                tool: tool.to_owned(),
                reason,
                input_summary: (!summary.is_empty()).then_some(summary),
            },
        ),
    })
}
