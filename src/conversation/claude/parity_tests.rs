//! The CLI-parity behaviour of the Claude driver against the captures made
//! for it (`tests/fixtures/conversation/live/claude-{effort,rewind,sessions,
//! fork,errors,background,hooks,mcp}.ndjson`, Claude Code 2.1.335).
//!
//! Those captures were made by a probe client, not this driver, so frames are
//! not matched one for one as `tests.rs` does. Instead each control request
//! the driver writes is paired with the probe's request of the same subtype
//! at the same point, and the recorded reply is fed back under the driver's
//! own request ID. A probe request the driver did not make has its reply
//! dropped; the probe's client calls become the driver calls they stand for.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};

use super::parity::{
    EFFORT_DEFAULT, FAST_MODE, HANDLED_REQUESTS, HANDLED_SYSTEM, HANDLED_TYPES, IGNORED_SYSTEM,
    OUTPUT_STYLE, REWIND_BOTH, REWIND_CONVERSATION, REWIND_FILES,
};
use super::*;
use crate::conversation::{
    ActionReply, ActionResult, ActionToken, ActivityKind, BackgroundTaskKind, Conversation,
    ConversationAction, HookOutcome, HostMcpServer, McpServers, QuestionOutcome, RemoteControl,
    SessionOrigin, SettingApplies, SettingKind, Snapshot,
};

macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!(
            "../../../tests/fixtures/conversation/live/",
            $name,
            ".ndjson"
        ))
    };
}

const EFFORT: &str = fixture!("claude-effort");
const EFFORT_LAUNCH: &str = fixture!("claude-effort-launch");
const REWIND: &str = fixture!("claude-rewind");
const REWIND_OFF: &str = fixture!("claude-rewind-off");
const REWIND_SETTINGS: &str = fixture!("claude-rewind-settings");
const SESSIONS: &str = fixture!("claude-sessions");
const FORK: &str = fixture!("claude-fork");
const FORK_AT: &str = fixture!("claude-fork-at");
const ERRORS: &str = fixture!("claude-errors");
const BACKGROUND: &str = fixture!("claude-background");
const HOOKS: &str = fixture!("claude-hooks");
const MCP: &str = fixture!("claude-mcp");

/// Every Claude capture, for the frame catalogue.
const ALL: &[&str] = &[
    EFFORT,
    EFFORT_LAUNCH,
    REWIND,
    REWIND_OFF,
    REWIND_SETTINGS,
    SESSIONS,
    FORK,
    FORK_AT,
    ERRORS,
    BACKGROUND,
    HOOKS,
    MCP,
    fixture!("claude-startup"),
    fixture!("claude-commands"),
    fixture!("claude-tools"),
    fixture!("claude-permissions"),
    fixture!("claude-controls"),
    fixture!("claude-steer"),
];

fn lines(fixture: &str) -> Vec<Value> {
    fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("fixture line is JSON"))
        .collect()
}

fn options() -> OpenOptions {
    OpenOptions {
        cwd: "/work".into(),
        id_scope: "s".into(),
        ..OpenOptions::default()
    }
}

/// What a probe call turned into.
#[derive(Debug, Clone, PartialEq)]
enum Outcome {
    /// Refused by the driver before anything was sent.
    Refused(String),
    /// Answered, now or when Claude replied.
    Answered(Result<ActionReply, String>),
    /// Sent, and never answered.
    Waiting,
}

struct Replay {
    driver: ClaudeDriver,
    conversation: Conversation,
    events: Vec<Event>,
    writes: Vec<Value>,
    /// Control requests the driver wrote that no probe request matched yet.
    unpaired: VecDeque<Value>,
    /// Probe request ID to the driver's.
    ids: HashMap<String, String>,
    dropped: HashSet<String>,
    script: VecDeque<Value>,
    tokens: u64,
    /// Each action call, by the probe's call name, in order.
    calls: Vec<(String, ActionToken)>,
    answers: HashMap<ActionToken, Result<ActionReply, String>>,
    refused: HashMap<ActionToken, String>,
    /// Probe calls the driver refused that are not actions.
    refusals: Vec<(String, String)>,
    now_ms: i64,
}

impl Replay {
    fn new(fixture: &str, options: OpenOptions) -> Self {
        let mut driver = ClaudeDriver::new(options);
        let conversation =
            Conversation::new("ag-parity", driver.thread.clone(), driver.capabilities());
        let started = driver.start();
        let mut replay = Self {
            driver,
            conversation,
            events: Vec::new(),
            writes: Vec::new(),
            unpaired: VecDeque::new(),
            ids: HashMap::new(),
            dropped: HashSet::new(),
            script: lines(fixture).into(),
            tokens: 0,
            calls: Vec::new(),
            answers: HashMap::new(),
            refused: HashMap::new(),
            refusals: Vec::new(),
            now_ms: 1_000,
        };
        replay.absorb(started);
        replay
    }

    fn play(fixture: &str) -> Self {
        Self::new(fixture, options()).finish()
    }

    fn finish(mut self) -> Self {
        while self.step() {}
        self
    }

    fn absorb(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Write(frame) => {
                    if frame["type"] == "control_request" {
                        self.unpaired.push_back(frame.clone());
                    }
                    self.writes.push(frame);
                }
                Effect::Event(event) => {
                    self.now_ms += 10;
                    self.conversation.apply(&event, self.now_ms);
                    self.events.push(*event);
                }
                Effect::ActionResult { token, result } => {
                    assert!(
                        self.answers.insert(token, result).is_none(),
                        "an action is answered once"
                    );
                }
                _ => {}
            }
        }
    }

    fn act(&mut self, call: &str, action: ConversationAction) {
        self.tokens += 1;
        let token = ActionToken(self.tokens);
        self.calls.push((call.to_owned(), token));
        match self.driver.action(token, &action) {
            Ok(effects) => self.absorb(effects),
            Err(error) => {
                self.refused.insert(token, error.to_string());
            }
        }
    }

    fn step(&mut self) -> bool {
        let Some(line) = self.script.pop_front() else {
            return false;
        };
        if line["dir"] == "in" {
            // A probe request pairs with what the driver wrote since Claude
            // last spoke, never with an older one.
            self.unpaired.clear();
        }
        if let Some(call) = line["call"].as_str() {
            self.call(call, &line);
        } else if line["dir"] == "out" {
            let frame = &line["frame"];
            if frame["type"] == "control_response" {
                self.answer_like(frame);
            }
            if frame["type"] == "control_request" {
                let subtype = &frame["request"]["subtype"];
                let probe = frame["request_id"].as_str().unwrap().to_owned();
                match self
                    .unpaired
                    .iter()
                    .position(|w| w["request"]["subtype"] == *subtype)
                {
                    Some(at) => {
                        let ours = self.unpaired.remove(at).unwrap();
                        self.ids
                            .insert(probe, ours["request_id"].as_str().unwrap().to_owned());
                    }
                    None => {
                        self.dropped.insert(probe);
                    }
                }
            }
        } else {
            let mut frame = line["frame"].clone();
            if frame["type"] == "control_response" {
                let probe = frame["response"]["request_id"].as_str().unwrap().to_owned();
                match self.ids.get(&probe) {
                    Some(ours) => frame["response"]["request_id"] = json!(ours),
                    None => {
                        assert!(
                            self.dropped.contains(&probe),
                            "a reply to a request nobody made: {probe}"
                        );
                        return true;
                    }
                }
            }
            let effects = self.driver.handle(&frame);
            self.absorb(effects);
        }
        true
    }

    /// The probe answered a permission prompt with no call line of its own
    /// (`claude-background:97`): give the driver the same decision.
    fn answer_like(&mut self, frame: &Value) {
        let native = frame["response"]["request_id"].as_str().unwrap_or_default();
        let answered = self
            .writes
            .iter()
            .any(|w| w["type"] == "control_response" && w["response"]["request_id"] == native);
        let behavior = frame["response"]["response"]["behavior"].as_str();
        let Some(option) = behavior.filter(|_| !answered).map(|b| match b {
            "allow" => "allow",
            _ => "deny",
        }) else {
            return;
        };
        let request = format!("s:{native}");
        let decision = Decision {
            option_id: Some(option.into()),
            ..Default::default()
        };
        let effects = self.driver.respond(&request, &decision).unwrap();
        self.absorb(effects);
    }

    fn call(&mut self, call: &str, line: &Value) {
        use ConversationAction as A;
        let text = |key: &str| line[key].as_str().unwrap_or_default().to_owned();
        let effects = match call {
            "send" => {
                let out = self.script.front().map(|l| l["frame"].clone());
                let uuid = out
                    .as_ref()
                    .and_then(|f| f["uuid"].as_str())
                    .map(str::to_owned);
                let n = self.calls.len() + self.writes.len();
                let ids = SendIds {
                    message_id: uuid.unwrap_or_else(|| format!("user-{n}")),
                    turn_id: format!("turn-{n}"),
                };
                self.driver.send(ids, &text("text")).expect("send accepted")
            }
            "set_model" => self.driver.set_model(&text("model")).unwrap(),
            "set_mode" => self.driver.set_mode(&text("mode")).unwrap(),
            "apply_flag_settings" => {
                let result = if let Some(effort) = line.get("effortLevel") {
                    // `null` is back to the settings default.
                    self.driver
                        .set_effort(effort.as_str().unwrap_or(EFFORT_DEFAULT))
                } else if let Some(style) = line["outputStyle"].as_str() {
                    self.driver.set_setting(OUTPUT_STYLE, style)
                } else if let Some(fast) = line["fastMode"].as_bool() {
                    self.driver.set_setting(FAST_MODE, &fast.to_string())
                } else {
                    panic!("unknown flag settings call: {line}")
                };
                match result {
                    Ok(effects) => effects,
                    Err(error) => {
                        // The probe may set what this driver does not offer
                        // here, such as fast mode on a model without it.
                        self.refusals.push((call.to_owned(), error.to_string()));
                        return;
                    }
                }
            }
            "rewind_files" if line["dry_run"] == true => return,
            "rewind_files" => {
                let item_id = text("user_message_id");
                return self.act(
                    call,
                    A::Rewind {
                        item_id,
                        option_id: REWIND_FILES.into(),
                    },
                );
            }
            "rewind_conversation" => {
                let item_id = text("target_message_uuid");
                return self.act(
                    call,
                    A::Rewind {
                        item_id,
                        option_id: REWIND_CONVERSATION.into(),
                    },
                );
            }
            "stop_task" => {
                let task_id = text("task_id");
                return self.act(call, A::StopTask { task_id });
            }
            "get_context_usage" => return self.act(call, A::ContextBreakdown),
            "mcp_reconnect" => {
                let server = text("serverName");
                return self.act(call, A::McpReconnect { server });
            }
            "mcp_authenticate" => {
                let server = text("serverName");
                return self.act(call, A::McpAuthenticate { server });
            }
            "rename_session" => {
                let title = text("title");
                return self.act(call, A::Rename { title });
            }
            "respond" => {
                let request = self.snapshot().requests[0].id.clone();
                let decision = Decision {
                    option_id: line["decision"].as_str().map(str::to_owned),
                    ..Default::default()
                };
                self.driver.respond(&request, &decision).unwrap()
            }
            "respond_elicitation" => {
                let request = self.snapshot().requests[0].clone();
                let mut decision = Decision::default();
                if line["action"] == "accept" {
                    for question in &request.questions {
                        let value = &line["content"][&question.id];
                        let answer = match value {
                            Value::Bool(true) => "Yes".to_owned(),
                            Value::Bool(false) => "No".to_owned(),
                            Value::String(text) => text.clone(),
                            other => other.to_string(),
                        };
                        decision.answers.insert(question.id.clone(), vec![answer]);
                    }
                }
                self.driver.respond(&request.id, &decision).unwrap()
            }
            // Probe requests with no driver call of their own: reads the
            // driver makes by itself where it needs them, and controls no
            // contract action stands for.
            "get_settings"
            | "mcp_status"
            | "generate_session_title"
            | "fork_conversation"
            | "get_task_output"
            | "mcp_toggle"
            | "list_models"
            | "file_suggestions"
            | "get_session_cost" => return,
            // How the daemon launched Claude: the options say it here.
            "launch" => return,
            other => panic!("unknown probe call: {other}"),
        };
        self.absorb(effects);
    }

    fn snapshot(&self) -> &Snapshot {
        self.conversation.snapshot()
    }

    /// What each call of this name became, in order.
    fn outcomes(&self, call: &str) -> Vec<Outcome> {
        self.calls
            .iter()
            .filter(|(name, _)| name == call)
            .map(|(_, token)| {
                if let Some(error) = self.refused.get(token) {
                    Outcome::Refused(error.clone())
                } else if let Some(answer) = self.answers.get(token) {
                    Outcome::Answered(answer.clone())
                } else {
                    Outcome::Waiting
                }
            })
            .collect()
    }

    fn item(&self, id: &str) -> &Item {
        self.snapshot()
            .items
            .iter()
            .find(|i| i.id == id)
            .unwrap_or_else(|| panic!("no item {id}"))
    }

    fn notices(&self) -> Vec<(NoticeLevel, String)> {
        self.snapshot()
            .items
            .iter()
            .filter_map(|i| match &i.body {
                ItemBody::Notice { level, text } => Some((*level, text.clone())),
                _ => None,
            })
            .collect()
    }

    fn written(&self, subtype: &str) -> Vec<&Value> {
        self.writes
            .iter()
            .filter(|w| w["request"]["subtype"] == subtype)
            .collect()
    }
}

fn ok() -> Outcome {
    Outcome::Answered(Ok(ActionReply::Result(ActionResult::Ok)))
}

fn failed(error: &str) -> Outcome {
    Outcome::Answered(Err(error.into()))
}

// ----- Launch

#[test]
fn given_any_launch_should_turn_on_file_checkpoints_and_hook_events() {
    let args = ClaudeDriver::new(options()).launch_args();
    let at = args.iter().position(|a| a == "--settings").unwrap();
    let settings: Value = serde_json::from_str(&args[at + 1]).unwrap();
    assert_eq!(
        settings,
        json!({"env": {"CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING": "1"}})
    );
    assert!(args.contains(&"--include-hook-events".to_owned()));
}

#[test]
fn given_a_fork_should_resume_a_copy_cut_where_it_says() {
    // given
    let fork = |native_at: Option<&str>| OpenOptions {
        resume: Some("source".into()),
        fork: Some(SessionOrigin::Fork {
            session_id: "source".into(),
            native_at: native_at.map(str::to_owned),
        }),
        ..options()
    };

    // when
    let whole = ClaudeDriver::new(fork(None));
    let cut = ClaudeDriver::new(fork(Some("a-uuid")));

    // then
    let tail = |driver: &ClaudeDriver| {
        let args = driver.launch_args();
        let at = args.iter().position(|a| a == "--resume").unwrap();
        args[at..].to_vec()
    };
    assert_eq!(tail(&whole), ["--resume", "source", "--fork-session"]);
    assert_eq!(
        tail(&cut),
        [
            "--resume",
            "source",
            "--fork-session",
            "--resume-session-at",
            "a-uuid"
        ]
    );
    assert_eq!(
        whole.thread.native_session_id, None,
        "the copy is named by Claude"
    );
}

#[test]
fn given_a_forked_launch_should_take_the_new_session_id_from_claude() {
    // given: `claude-fork`, launched with --resume <source> --fork-session
    let source = "5b56bb87-5a54-4c0f-83cb-d22f6b1f8fe5";
    let replay = Replay::new(
        FORK,
        OpenOptions {
            resume: Some(source.into()),
            fork: Some(SessionOrigin::Fork {
                session_id: source.into(),
                native_at: None,
            }),
            ..options()
        },
    )
    .finish();

    // then
    let init = lines(FORK)
        .into_iter()
        .find(|l| l["frame"]["subtype"] == "init")
        .unwrap();
    let id = init["frame"]["session_id"].as_str().unwrap();
    assert_ne!(id, source);
    assert_eq!(
        replay.snapshot().thread.native_session_id.as_deref(),
        Some(id)
    );
}

// ----- Capabilities

#[test]
fn given_claude_should_offer_the_parity_actions_it_was_proven_to_take() {
    let caps = ClaudeDriver::new(options()).capabilities();
    assert!(caps.set_effort);
    assert!(caps.fork && caps.rewind && caps.rename);
    assert!(caps.background_tasks && caps.context_breakdown && caps.mcp_actions);
    assert!(!caps.redo, "Claude Code has no undo for a rewind");
    assert!(
        !caps.list_sessions,
        "the host lists Claude's sessions from disk (`sessions`)"
    );
}

// ----- EFF-B, EFF-D: effort

#[test]
fn given_the_effort_capture_should_offer_the_models_levels_and_show_what_claude_applied() {
    // when
    let replay = Replay::play(EFFORT);

    // then: Claude clamps by itself, and the driver shows what it applied
    let applied: Vec<Option<String>> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::SessionInfo { session } => Some(session.current_effort.clone()),
            _ => None,
        })
        .flatten()
        .map(Some)
        .collect();
    assert_eq!(
        applied,
        [
            Some("medium".into()),
            Some("low".into()),
            Some("max".into()),
            // Back to the settings default (line 60), which is medium here.
            Some("default".into()),
            Some("xhigh".into()),
            // Opus 4.6 has no xhigh: Claude ran it at high.
            Some("high".into()),
            // Haiku 4.5 none at all; back on Haiku 5.5, xhigh again.
            Some("xhigh".into()),
        ]
    );
    let session = &replay.snapshot().session;
    assert_eq!(session.current_effort.as_deref(), Some("xhigh"));
    let levels: Vec<(&str, &str)> = session
        .efforts
        .iter()
        .map(|e| (e.id.as_str(), e.label.as_str()))
        .collect();
    assert_eq!(
        levels,
        [
            ("default", "Default"),
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
            ("xhigh", "Extra high"),
            ("max", "Max")
        ]
    );
    // Every change was read back.
    // Every change was read back: at start, after each of four effort
    // changes and after each of three model changes.
    assert_eq!(replay.written("apply_flag_settings").len(), 4);
    assert_eq!(
        replay.written("apply_flag_settings")[2]["request"]["settings"],
        json!({"effortLevel": null})
    );
    assert_eq!(replay.written("get_settings").len(), 8);
}

#[test]
fn given_a_model_without_effort_should_offer_none_and_clear_the_selection() {
    // given: the effort capture up to Haiku 4.5's settings (line 81)
    let mut replay = Replay::new(EFFORT, options());
    for _ in 0..81 {
        replay.step();
    }

    // then
    let session = &replay.snapshot().session;
    assert_eq!(
        session.current_model.as_deref(),
        Some("claude-haiku-4-5-20251001")
    );
    assert!(session.efforts.is_empty());
    assert_eq!(session.current_effort, None);
    assert!(replay.driver.set_effort("high").is_err());
}

#[test]
fn given_opus_4_6_should_offer_its_levels_without_extra_high() {
    let mut replay = Replay::new(EFFORT, options());
    for _ in 0..74 {
        replay.step();
    }
    let session = &replay.snapshot().session;
    let ids: Vec<&str> = session.efforts.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, ["default", "low", "medium", "high", "max"]);
    assert_eq!(session.current_effort.as_deref(), Some("high"));
}

#[test]
fn given_an_effort_the_model_lacks_should_refuse_it_and_send_nothing() {
    let mut replay = Replay::new(EFFORT, options());
    for _ in 0..12 {
        replay.step();
    }
    assert!(matches!(
        replay.driver.set_effort("ludicrous"),
        Err(DriverError::InvalidDecision(_))
    ));
    let sent = replay.driver.set_effort("low").unwrap();
    assert_eq!(
        sent.len(),
        1,
        "one request; the selection shows when Claude confirms"
    );
}

#[test]
fn given_the_launch_effort_should_read_it_before_any_message() {
    let replay = Replay::play(EFFORT_LAUNCH);
    assert!(replay.snapshot().session.current_effort.is_some());
}

// ----- Settings: output style and fast mode

#[test]
fn given_output_styles_should_offer_them_and_show_the_one_applied() {
    // when
    let replay = Replay::play(BACKGROUND);

    // then
    let setting = replay
        .snapshot()
        .session
        .settings
        .iter()
        .find(|s| s.id == OUTPUT_STYLE)
        .unwrap()
        .clone();
    assert_eq!(setting.kind, SettingKind::Choice);
    let choices: Vec<&str> = setting.choices.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        choices,
        ["default", "Proactive", "Concise", "Explanatory", "Learning"]
    );
    assert_eq!(setting.current.as_deref(), Some("Concise"));
    assert_eq!(setting.applies, SettingApplies::NextTurn);
}

#[test]
fn given_a_model_with_fast_mode_should_offer_the_toggle_and_say_why_it_is_unavailable() {
    // given: the background capture on Haiku, which has no fast mode
    // (line 146), then on Opus (154), where this account's extra usage is
    // off (157)
    let mut replay = Replay::new(BACKGROUND, options());
    for _ in 0..146 {
        replay.step();
    }
    assert!(
        replay
            .snapshot()
            .session
            .settings
            .iter()
            .all(|s| s.id != FAST_MODE)
    );
    assert_eq!(replay.refusals.len(), 1, "{:?}", replay.refusals);
    for _ in 146..168 {
        replay.step();
    }

    // then
    let fast = |replay: &Replay| {
        replay
            .snapshot()
            .session
            .settings
            .iter()
            .find(|s| s.id == FAST_MODE)
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                    "Opus 5.5 supports fast mode: {:?}",
                    replay.snapshot().session.current_model
                )
            })
    };
    let toggle = fast(&replay);
    assert_eq!(toggle.kind, SettingKind::Toggle);
    assert_eq!(toggle.current.as_deref(), Some("false"));
    assert_eq!(
        toggle.description.as_deref(),
        Some("Fast mode needs extra usage, which this account has off.")
    );

    // when: turned on, and read back (`claude-background:150`)
    let sent = replay.driver.set_setting(FAST_MODE, "true").unwrap();
    assert_eq!(
        writes(&sent)[0]["request"],
        json!({"subtype": "apply_flag_settings", "settings": {"fastMode": true}})
    );
    let id = writes(&sent)[0]["request_id"].clone();
    let acknowledged = replay.driver.handle(&json!({"type": "control_response",
        "response": {"subtype": "success", "request_id": id}}));
    let read = writes(&acknowledged)[0]["request_id"].clone();
    assert_eq!(
        writes(&acknowledged)[0]["request"]["subtype"],
        "get_settings"
    );
    replay.absorb(acknowledged);
    assert_eq!(
        fast(&replay).current.as_deref(),
        Some("false"),
        "not on the acknowledgement: only once Claude's settings say so"
    );
    let mut reply = lines(BACKGROUND)[149]["frame"].clone();
    reply["response"]["request_id"] = read;
    // Recorded on Haiku; here the session is on Opus.
    reply["response"]["response"]["applied"]["model"] = json!("claude-opus-5-5");
    let effects = replay.driver.handle(&reply);
    replay.absorb(effects);

    // then
    assert_eq!(fast(&replay).current.as_deref(), Some("true"));
}

#[test]
fn given_a_setting_value_it_does_not_take_should_refuse_it() {
    let mut replay = Replay::new(BACKGROUND, options());
    for _ in 0..12 {
        replay.step();
    }
    assert!(replay.driver.set_setting(OUTPUT_STYLE, "Pirate").is_err());
    assert!(
        replay.driver.set_setting(FAST_MODE, "true").is_err(),
        "Haiku has no fast mode"
    );
    assert!(replay.driver.set_setting("nope", "x").is_err());
}

// ----- KEY-A: the Shift+Tab cycle

#[test]
fn given_a_session_should_cycle_modes_as_claude_codes_own_tui_does() {
    // given: launched in auto mode (`claude-startup`)
    let replay = Replay::play(fixture!("claude-startup"));

    // then: bypassPermissions only with it at launch; auto because Claude
    // reported it
    assert_eq!(
        replay.snapshot().session.mode_cycle,
        ["default", "acceptEdits", "plan", "auto"]
    );
    let bypass = ClaudeDriver::new(OpenOptions {
        permission: PermissionMode::Auto,
        ..options()
    });
    assert_eq!(
        bypass.mode_cycle(),
        ["default", "acceptEdits", "plan", "bypassPermissions"]
    );
}

/// One launch in `claude-tui-shift-tab`: its extra flags, then each
/// (from, to) the footer showed per Shift+Tab.
type TuiLaunch = (Vec<String>, Vec<(String, String)>);

fn tui_presses() -> Vec<TuiLaunch> {
    let mut launches: Vec<TuiLaunch> = Vec::new();
    let mut shown: Option<String> = None;
    for line in lines(fixture!("claude-tui-shift-tab")) {
        match line["call"].as_str() {
            Some("launch") => {
                let flags = line["argv"].as_array().unwrap()[3..]
                    .iter()
                    .map(|f| f.as_str().unwrap().to_owned())
                    .collect();
                launches.push((flags, Vec::new()));
                shown = None;
            }
            Some("screen") => {
                let mode = line["mode"].as_str().unwrap().to_owned();
                if let Some(from) = shown.replace(mode.clone()) {
                    launches.last_mut().unwrap().1.push((from, mode));
                }
            }
            _ => {}
        }
    }
    launches
}

#[test]
fn given_auto_mode_on_for_the_model_should_step_through_auto_as_claudes_tui_does_from_launch() {
    // given: Claude's TUI launched plain, in default and with bypass allowed
    let launches = tui_presses();
    assert_eq!(launches.len(), 3);
    for (flags, presses) in launches {
        let bypass = flags
            .iter()
            .any(|f| f == "--allow-dangerously-skip-permissions");
        // `claude-permissions` launches in default, never enters auto, and
        // its models say `supportsAutoMode: true`
        let replay = Replay::new(
            fixture!("claude-permissions"),
            OpenOptions {
                permission: if bypass {
                    PermissionMode::Auto
                } else {
                    PermissionMode::default()
                },
                ..options()
            },
        )
        .finish();
        let cycle = &replay.snapshot().session.mode_cycle;

        // then: every press goes where the TUI's did
        assert!(presses.len() >= 4, "{flags:?}");
        for (from, to) in presses {
            let at = cycle
                .iter()
                .position(|m| *m == from)
                .unwrap_or_else(|| panic!("{flags:?}: {from} is not in {cycle:?}"));
            assert_eq!(cycle[(at + 1) % cycle.len()], to, "{flags:?}: from {from}");
        }
    }
}

#[test]
fn given_a_session_before_its_first_turn_should_offer_every_mode_shift_tab_steps_to() {
    for permission in [PermissionMode::default(), PermissionMode::Auto] {
        // given: only the `initialize` reply, whose second model has auto mode
        let mut driver = ClaudeDriver::new(OpenOptions {
            permission,
            ..options()
        });
        let mut out = Vec::new();
        driver.initialized(
            &json!({
                "models": [
                    {"value": "plain", "resolvedModel": "claude-plain"},
                    {"value": "able", "resolvedModel": "claude-able", "supportsAutoMode": true},
                ],
                "current_permission_mode": "default",
            }),
            &mut out,
        );
        let ids = |driver: &ClaudeDriver| -> Vec<String> {
            driver.session.modes.iter().map(|m| m.id.clone()).collect()
        };
        assert_eq!(ids(&driver), driver.session.mode_cycle);

        // when: the model changes to the one with auto mode
        driver.model_alias = Some("able".into());
        driver.model_resolved = Some("claude-able".into());
        driver.parity_model_changed(&mut out);

        // then: Shift+Tab steps to auto, and auto is one of the modes
        assert!(driver.session.mode_cycle.iter().any(|m| m == "auto"));
        assert_eq!(ids(&driver), driver.session.mode_cycle);

        // when: it changes back
        driver.model_alias = Some("plain".into());
        driver.model_resolved = Some("claude-plain".into());
        driver.parity_model_changed(&mut out);

        // then: auto is in neither
        assert!(!driver.session.mode_cycle.iter().any(|m| m == "auto"));
        assert_eq!(ids(&driver), driver.session.mode_cycle);
    }
}

#[test]
fn given_a_model_with_auto_mode_at_launch_should_offer_auto_before_the_first_turn() {
    // given: launched with bypass permissions on a model with auto mode
    let mut driver = ClaudeDriver::new(OpenOptions {
        permission: PermissionMode::Auto,
        ..options()
    });
    driver.model_resolved = Some("claude-able".into());

    // when: Claude answers `initialize`, and no turn has run
    driver.initialized(
        &json!({
            "models": [{"value": "able", "resolvedModel": "claude-able", "supportsAutoMode": true}],
            "current_permission_mode": "bypassPermissions",
        }),
        &mut Vec::new(),
    );

    // then
    let modes: Vec<&str> = driver.session.modes.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        modes,
        [
            "default",
            "acceptEdits",
            "plan",
            "bypassPermissions",
            "auto"
        ]
    );
    assert_eq!(modes, driver.session.mode_cycle);
}

/// The picker's modes as (id, label).
fn picker(replay: &Replay) -> Vec<(String, String)> {
    replay
        .snapshot()
        .session
        .modes
        .iter()
        .map(|m| (m.id.clone(), m.label.clone()))
        .collect()
}

#[test]
fn given_a_bypass_launch_should_offer_bypass_and_claudes_auto_under_the_titles_claudes_tui_gives_them()
 {
    // given: `claude-permissions`, whose models say `supportsAutoMode: true`,
    // launched with bypass permissions and without
    let bypass = Replay::new(
        fixture!("claude-permissions"),
        OpenOptions {
            permission: PermissionMode::Auto,
            ..options()
        },
    )
    .finish();
    let plain = Replay::play(fixture!("claude-permissions"));

    // then: the picker offers what Shift+Tab steps through, each under
    // the title Claude Code 2.1.335's own mode table gives it
    let titled = |ids: &[&str]| -> Vec<(String, String)> {
        ids.iter()
            .map(|id| {
                let title = match *id {
                    "default" => "Manual",
                    "acceptEdits" => "Accept edits",
                    "plan" => "Plan",
                    "bypassPermissions" => "Bypass Permissions",
                    "auto" => "Auto",
                    other => panic!("{other}"),
                };
                ((*id).to_owned(), title.to_owned())
            })
            .collect()
    };
    assert_eq!(
        picker(&bypass),
        titled(&[
            "default",
            "acceptEdits",
            "plan",
            "bypassPermissions",
            "auto"
        ])
    );
    assert_eq!(
        picker(&plain),
        titled(&["default", "acceptEdits", "plan", "auto"])
    );
    for replay in [&bypass, &plain] {
        let ids: Vec<String> = picker(replay).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, replay.snapshot().session.mode_cycle);
    }
}

#[test]
fn given_the_live_bypass_launch_should_show_the_real_mode_why_claude_asked_and_the_remote_control_link()
 {
    // given: `claude-modes`, a chat agent the daemon launched from the
    // launchArgs `--dangerously-skip-permissions --chrome --rc`
    let replay = Replay::new(
        fixture!("claude-modes"),
        OpenOptions {
            permission: PermissionMode::Auto,
            remote_control: Some(RemoteControl { name: None }),
            ..options()
        },
    )
    .finish();
    let notices = replay.notices();

    // then: Remote Control went on through Claude's request, and the chat
    // shows its link
    assert!(
        notices.contains(&(
            NoticeLevel::Info,
            "Remote Control is on: https://claude.ai/code/session_01Scrubbed".to_owned()
        )),
        "{notices:?}"
    );

    // and: the plain command asked nothing; the one Claude's safety check
    // stopped asked in bypass, and both the card and the chat say why
    let why = "Claude's safety check asks even in Bypass Permissions: ";
    let asked: Vec<&RuntimeRequest> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Request { request } if request.status == RequestStatus::Pending => Some(request),
            _ => None,
        })
        .collect();
    assert_eq!(asked.len(), 2, "the safety check, then the plan");
    assert_eq!(asked[0].kind, RequestKind::Command);
    assert!(asked[0].detail.starts_with("rm -rf $(cat stale.txt)"));
    assert_eq!(asked[0].title, "Run a command");
    assert!(
        asked[0]
            .reason
            .as_deref()
            .is_some_and(|r| r.starts_with(why))
    );
    assert!(
        notices
            .iter()
            .any(|(level, text)| *level == NoticeLevel::Warning && text.starts_with(why))
    );
    assert_eq!(asked[1].kind, RequestKind::Plan);

    // and: the person chose only Plan; approving the plan put Claude back in
    // bypass by itself, and the header followed it
    let ours: Vec<&str> = replay
        .writes
        .iter()
        .filter(|w| w["request"]["subtype"] == "set_permission_mode")
        .filter_map(|w| w["request"]["mode"].as_str())
        .collect();
    assert_eq!(ours, ["plan"]);
    let shown: Vec<&str> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::SessionInfo { session } => session.current_mode.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(shown, ["bypassPermissions", "plan", "bypassPermissions"]);
    assert_eq!(
        picker(&replay),
        [
            ("default", "Manual"),
            ("acceptEdits", "Accept edits"),
            ("plan", "Plan"),
            ("bypassPermissions", "Bypass Permissions"),
            ("auto", "Auto"),
        ]
        .map(|(id, label)| (id.to_owned(), label.to_owned()))
    );
}

#[test]
fn given_claudes_other_modes_should_label_them_as_claudes_tui_does() {
    assert_eq!(mode_label("dontAsk"), "Don't Ask");
    assert_eq!(mode_label("someNewMode"), "someNewMode");
}

#[test]
fn given_a_model_without_auto_mode_should_leave_auto_out_of_the_cycle() {
    // given: a session whose models do not offer auto mode
    let recording = fixture!("claude-permissions")
        .replace("\"supportsAutoMode\":true", "\"supportsAutoMode\":false");
    assert!(!recording.contains("\"supportsAutoMode\":true"));
    let replay = Replay::new(&recording, options()).finish();

    // then
    assert_eq!(
        replay.driver.mode_cycle(),
        ["default", "acceptEdits", "plan"]
    );
}

// ----- VIS-A: rate-limit windows

#[test]
fn given_the_same_limit_while_another_window_moves_should_keep_the_limit_claude_sent() {
    // given: Claude repeats an allowed five-hour limit while the weekly
    // window moves to a warning
    let mut driver = ClaudeDriver::new(options());
    let mut conversation =
        Conversation::new("ag-limits", driver.thread.clone(), driver.capabilities());
    let event = |weekly: &str, used: f64| {
        json!({"type": "rate_limit_event", "rate_limit_info": {
            "status": "allowed", "resetsAt": 1_796_605_200, "rateLimitType": "five_hour",
            "utilization": 0.2,
            "unifiedWindows": {"seven_day": {"status": weekly, "utilization": used,
                "resetsAt": 1_797_000_000}},
        }})
    };

    // when
    for frame in [event("allowed", 0.3), event("allowed_warning", 0.8)] {
        for effect in driver.handle(&frame) {
            if let Effect::Event(event) = effect {
                conversation.apply(&event, 1);
            }
        }
    }

    // then: the limit is the one Claude reported; the weekly window warns
    let session = &conversation.snapshot().session;
    assert_eq!(
        session.rate_limit.as_ref().map(|limit| limit.status),
        Some(RateLimitStatus::Ok)
    );
    assert!(
        session
            .rate_limits
            .iter()
            .any(|w| w.id == "seven_day" && w.status == RateLimitStatus::Warning),
        "{:?}",
        session.rate_limits
    );
}

#[test]
fn given_a_rate_limit_event_should_keep_each_window_it_names() {
    // given
    let mut driver = ClaudeDriver::new(options());
    let hour = |status, utilization| {
        json!({"type": "rate_limit_event", "rate_limit_info": {
            "status": status, "resetsAt": 1_796_605_200, "rateLimitType": "five_hour",
            "utilization": utilization,
        }})
    };

    // when
    driver.handle(&hour("allowed", 0.2));
    let weekly = driver.handle(&json!({"type": "rate_limit_event", "rate_limit_info": {
        "status": "allowed_warning", "resetsAt": 1_797_000_000,
        "rateLimitType": "seven_day_opus", "utilization": 0.85,
    }}));

    // then
    let update = weekly
        .iter()
        .find_map(|e| match e {
            Effect::Event(event) => match event.as_ref() {
                Event::SessionInfo { session } => session.rate_limits.clone(),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    let windows: Vec<(&str, &str, RateLimitStatus, Option<u64>)> = update
        .iter()
        .map(|w| (w.id.as_str(), w.label.as_str(), w.status, w.window_minutes))
        .collect();
    assert_eq!(
        windows,
        [
            ("five_hour", "5-hour limit", RateLimitStatus::Ok, Some(300)),
            (
                "seven_day_opus",
                "Weekly Opus limit",
                RateLimitStatus::Warning,
                Some(10_080)
            ),
        ]
    );
    assert_eq!(update[0].resets_at_ms, Some(1_796_605_200_000));
}

#[test]
fn given_the_startup_capture_should_show_its_window() {
    let replay = Replay::play(fixture!("claude-startup"));
    let windows = &replay.snapshot().session.rate_limits;
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].id, "seven_day");
    assert_eq!(windows[0].label, "Weekly limit");
    assert_eq!(windows[0].utilization, Some(0.93));
    assert_eq!(windows[0].status, RateLimitStatus::Warning);
}

// ----- VIS-C, VIS-D, VIS-E: activity and API errors

#[test]
fn given_overloaded_retries_should_show_them_and_then_the_error() {
    // when
    let replay = Replay::play(ERRORS);

    // then: each retry, as Claude reported it (`claude-errors:15–16`)
    let activity: Vec<_> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Activity { activity } => Some(activity.clone()),
            _ => None,
        })
        .collect();
    let first = activity[0].as_ref().unwrap();
    assert_eq!(first.kind, ActivityKind::Overloaded);
    assert_eq!(
        first.message,
        "Claude's servers are overloaded. Retrying (attempt 1 of 2)…"
    );
    assert_eq!((first.attempt, first.max_attempts), (Some(1), Some(2)));
    assert_eq!(
        first.next_retry_at_ms,
        Some(first.since_ms + 623),
        "Claude's own delay"
    );
    assert_eq!(activity[1].as_ref().unwrap().attempt, Some(2));
    assert_eq!(
        replay.snapshot().session.activity,
        None,
        "cleared at the turn's end"
    );

    // and: the synthetic message is an error, not something Claude said
    let errors: Vec<String> = replay
        .notices()
        .into_iter()
        .filter(|(level, _)| *level == NoticeLevel::Error)
        .map(|(_, text)| text)
        .collect();
    assert_eq!(errors.len(), 2);
    assert!(errors[0].starts_with("API Error: 529"), "{}", errors[0]);
    assert!(replay.snapshot().items.iter().all(|i| !matches!(
        &i.body,
        ItemBody::AssistantMessage { text } if text.starts_with("API Error")
    )));
    let ends: Vec<TurnStatus> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::TurnEnded { status, .. } => Some(*status),
            _ => None,
        })
        .collect();
    assert_eq!(ends, [TurnStatus::Failed, TurnStatus::Failed]);
}

#[test]
fn given_compaction_should_show_it_running_until_claude_says_it_is_done() {
    // given: `claude-controls`, compacting (205) then done (214)
    let controls = fixture!("claude-controls");
    let mut driver = ClaudeDriver::new(options());
    let frame = |n: usize| lines(controls)[n - 1]["frame"].clone();

    // when
    let started = driver.handle(&frame(205));
    let done = driver.handle(&frame(214));

    // then
    let activity = |effects: &[Effect]| {
        effects.iter().find_map(|e| match e {
            Effect::Event(event) => match event.as_ref() {
                Event::Activity { activity } => Some(activity.clone()),
                _ => None,
            },
            _ => None,
        })
    };
    assert_eq!(
        activity(&started).unwrap().unwrap().kind,
        ActivityKind::Compacting
    );
    assert_eq!(activity(&done), Some(None));
}

// ----- VIS-F: titles

#[test]
fn given_the_sessions_capture_should_show_claudes_titles_and_rename_it() {
    // when
    let replay = Replay::play(SESSIONS);

    // then: the title Claude gave it (line 10), then the host's (32)
    assert_eq!(replay.outcomes("rename_session"), [ok()]);
    assert_eq!(
        replay.written("rename_session")[0]["request"],
        json!({"subtype": "rename_session", "title": "Renamed by host", "source": "host"})
    );
    assert_eq!(
        replay.snapshot().session.title.as_deref(),
        Some("Renamed by host")
    );
}

/// The title requests among these effects: each one's ID and description.
fn title_asks(effects: &[Effect]) -> Vec<(String, String)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Write(frame) if frame["request"]["subtype"] == "generate_session_title" => {
                assert_eq!(frame["request"]["persist"], true);
                Some((
                    frame["request_id"].as_str().unwrap().to_owned(),
                    frame["request"]["description"].as_str().unwrap().to_owned(),
                ))
            }
            _ => None,
        })
        .collect()
}

fn title_reply(driver: &mut ClaudeDriver, id: &str, title: Value) -> Vec<Effect> {
    driver.handle(&json!({"type": "control_response", "response": {
        "subtype": "success", "request_id": id, "response": {"title": title},
    }}))
}

fn titles(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Event(event) => match event.as_ref() {
                Event::SessionInfo { session } => session.title.clone(),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn send_ids(n: u32) -> SendIds {
    SendIds {
        message_id: format!("m{n}"),
        turn_id: format!("t{n}"),
    }
}

fn end_turn(driver: &mut ClaudeDriver) -> Vec<Effect> {
    driver.handle(&json!({"type": "result", "subtype": "success", "is_error": false}))
}

#[test]
fn given_a_first_message_should_ask_for_a_title_from_its_text_at_once() {
    // given: a message from another agent, whose identity goes to Claude
    // beside the text
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    let message = UserMessage {
        text: "Fix the login redirect loop".into(),
        sender: Some(crate::conversation::Sender::from_source(
            crate::conversation::SenderSource::Cli,
        )),
        ..Default::default()
    };

    // when
    let sent = Driver::send_message(&mut driver, send_ids(1), &message).unwrap();

    // then: asked right after the message, about its text alone
    let writes: Vec<&Value> = sent
        .iter()
        .filter_map(|effect| match effect {
            Effect::Write(frame) => Some(frame),
            _ => None,
        })
        .collect();
    assert_eq!(writes[0]["type"], "user");
    let asked = title_asks(&sent);
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].1, "Fix the login redirect loop");

    // and: the answer becomes the title while the turn still runs, and is
    // never asked for again
    let answered = title_reply(&mut driver, &asked[0].0, json!("Login redirect loop"));
    assert_eq!(titles(&answered), ["Login redirect loop"]);
    assert!(driver.busy());
    assert!(title_asks(&end_turn(&mut driver)).is_empty());
    assert!(title_asks(&driver.send(send_ids(2), "And the logout").unwrap()).is_empty());
}

#[test]
fn given_no_title_for_a_message_should_ask_again_on_the_next() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    let asked = title_asks(&driver.send(send_ids(1), "hey").unwrap());
    assert!(titles(&title_reply(&mut driver, &asked[0].0, Value::Null)).is_empty());
    assert!(title_asks(&end_turn(&mut driver)).is_empty());

    // when: the next is refused
    let asked = title_asks(&driver.send(send_ids(2), "Fix the login").unwrap());
    assert_eq!(asked[0].1, "Fix the login");
    let refused = driver.handle(&json!({"type": "control_response", "response": {
        "subtype": "error", "request_id": asked[0].0, "error": "overloaded",
    }}));
    assert!(refused.is_empty(), "a failed title is never shown");
    end_turn(&mut driver);

    // then
    let asked = title_asks(&driver.send(send_ids(3), "Still the login").unwrap());
    assert_eq!(asked[0].1, "Still the login");
}

#[test]
fn given_a_message_sent_while_a_title_is_awaited_should_ask_about_it_only_if_needed() {
    for (title, asked_again) in [(Value::Null, true), (json!("Greeting"), false)] {
        // given
        let mut driver = ClaudeDriver::new(options());
        driver.start();
        let first = title_asks(&driver.send(send_ids(1), "hey").unwrap());
        end_turn(&mut driver);
        assert!(title_asks(&driver.send(send_ids(2), "Fix the login").unwrap()).is_empty());

        // when
        let answered = title_reply(&mut driver, &first[0].0, title);

        // then
        assert_eq!(!title_asks(&answered).is_empty(), asked_again);
    }
}

#[test]
fn given_a_cancelled_message_should_not_title_the_chat_from_it() {
    for (cancelled, confirmed, asked_again) in [
        (false, false, true),
        (true, false, false),
        (true, true, false),
    ] {
        // given: a message handed to Claude while a title is awaited
        let mut driver = ClaudeDriver::new(options());
        driver.start();
        driver.handle(&json!({
            "type": "system", "subtype": "init", "session_id": "s1",
            "capabilities": ["msg_lifecycle_v1", "interrupt_send_now_v1", "interrupt_cancel_queued_v1"],
        }));
        let first = title_asks(&driver.send(send_ids(1), "hey").unwrap());
        driver.send(send_ids(2), "Delete the database").unwrap();
        assert!(title_asks(&driver.send_now("m2").unwrap()).is_empty());

        // when
        if cancelled {
            driver.cancel_queued("m2").unwrap();
        }
        if confirmed {
            let gone = driver.handle(&json!({
                "type": "command_lifecycle", "command_uuid": "m2", "state": "cancelled",
            }));
            assert!(!gone.is_empty(), "Claude's report was not read");
        }

        // then
        let answered = title_reply(&mut driver, &first[0].0, Value::Null);
        assert_eq!(!title_asks(&answered).is_empty(), asked_again);
    }
}

#[test]
fn given_a_cancellation_that_came_too_late_should_ask_for_the_messages_title() {
    // given: no title for the first message, and a second being cancelled
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    driver.handle(&json!({
        "type": "system", "subtype": "init", "session_id": "s1",
        "capabilities": ["msg_lifecycle_v1", "interrupt_send_now_v1", "interrupt_cancel_queued_v1"],
    }));
    let first = title_asks(&driver.send(send_ids(1), "hey").unwrap());
    driver.send(send_ids(2), "Fix the login").unwrap();
    driver.send_now("m2").unwrap();
    driver.cancel_queued("m2").unwrap();
    assert!(title_asks(&title_reply(&mut driver, &first[0].0, Value::Null)).is_empty());

    // when: Claude reads it all the same
    let started = json!({"type": "command_lifecycle", "command_uuid": "m2", "state": "started"});
    let asked = title_asks(&driver.handle(&started));

    // then
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].1, "Fix the login");
}

#[test]
fn given_a_bare_command_should_not_ask_for_a_title() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    assert!(title_asks(&driver.send(send_ids(1), "/context").unwrap()).is_empty());
    end_turn(&mut driver);
    assert!(title_asks(&driver.compact().unwrap()).is_empty());
}

#[test]
fn given_an_ephemeral_session_should_save_nothing_and_ask_for_no_title() {
    let mut driver = ClaudeDriver::new(OpenOptions {
        ephemeral: true,
        ..options()
    });
    assert!(
        driver
            .launch_args()
            .contains(&"--no-session-persistence".to_owned())
    );
    driver.start();
    assert!(title_asks(&driver.send(send_ids(1), "Fix the login").unwrap()).is_empty());
}

#[test]
fn given_a_title_set_while_one_is_awaited_should_keep_it() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    let asked = title_asks(&driver.send(send_ids(1), "Fix the login").unwrap());
    driver
        .handle(&json!({"type": "system", "subtype": "session_title_changed", "title": "Chosen"}));

    // when
    let late = title_reply(&mut driver, &asked[0].0, json!("Generated"));

    // then
    assert!(titles(&late).is_empty());
}

#[test]
fn given_an_empty_title_should_refuse_it() {
    let mut driver = ClaudeDriver::new(options());
    assert!(
        driver
            .action(
                ActionToken(1),
                &ConversationAction::Rename { title: "  ".into() }
            )
            .is_err()
    );
}

// ----- SES-C, SES-F: rewind

#[test]
fn given_rewind_options_should_say_exactly_what_each_restores() {
    // given
    let replay = Replay::play(REWIND);

    // then: each option's words, and what it restores, exactly
    let options: Vec<(&str, &str, &str, bool, bool)> = replay
        .snapshot()
        .session
        .rewind_options
        .iter()
        .map(|o| {
            (
                o.id.as_str(),
                o.label.as_str(),
                o.description.as_str(),
                o.restores_files,
                o.rewinds_conversation,
            )
        })
        .collect();
    assert_eq!(
        options,
        [
            (
                REWIND_FILES,
                "Restore files",
                "Put back the files Claude changed with its edit tools since before this \
                 message. Changes made by shell commands are not undone, and the \
                 conversation is kept.",
                true,
                false,
            ),
            (
                REWIND_CONVERSATION,
                "Rewind conversation",
                "Claude forgets this message and everything after it. Files on disk are not \
                 changed.",
                false,
                true,
            ),
            (
                REWIND_BOTH,
                "Restore files and rewind conversation",
                "Put back the files Claude's edit tools changed since before this message, \
                 and make Claude forget this message and everything after it. Changes made \
                 by shell commands are not undone.",
                true,
                true,
            ),
        ]
    );
}

#[test]
fn given_the_rewind_capture_should_restore_files_then_rewind_the_conversation() {
    // when
    let mut replay = Replay::play(REWIND);

    // then: the second message's files (line 162), an unknown message
    // refused before asking Claude, then the conversation (168)
    let first = "6fd43051-677b-4a1a-9378-edef526cd0ba";
    let second = "48b4c2d7-cb09-4700-85c5-e99404e47423";
    assert_eq!(
        replay.outcomes("rewind_files"),
        [
            ok(),
            Outcome::Refused("Claude cannot rewind to this message.".into()),
        ]
    );
    assert_eq!(
        replay.written("rewind_files")[0]["request"],
        json!({"subtype": "rewind_files", "user_message_id": second})
    );
    assert_eq!(replay.outcomes("rewind_conversation"), [ok()]);
    assert_eq!(
        replay.written("rewind_conversation")[0]["request"],
        json!({"subtype": "rewind_conversation", "target_message_uuid": second})
    );
    let notices = replay.notices();
    assert!(
        notices
            .iter()
            .any(|(_, t)| t.starts_with("Restored the files"))
    );
    assert!(
        notices
            .iter()
            .any(|(_, t)| t.starts_with("Rewound the conversation"))
    );

    // and: what was cut cannot be rewound to again; what was kept, and what
    // came after, can
    let rewind = |id: &str| match &replay.item(id).body {
        ItemBody::UserMessage { rewind, .. } => rewind.clone(),
        _ => panic!("a user message"),
    };
    let all = Some(vec![
        REWIND_FILES.to_owned(),
        REWIND_CONVERSATION.to_owned(),
        REWIND_BOTH.to_owned(),
    ]);
    // The rewound message and everything its turn showed are gone.
    let removed = replay
        .events
        .iter()
        .find_map(|e| match e {
            Event::ItemsRemoved { item_ids } => Some(item_ids.clone()),
            _ => None,
        })
        .expect("the cut items are removed");
    assert_eq!(removed[0], second);
    assert!(removed.len() > 1, "its turn's items go too: {removed:?}");
    let items = &replay.snapshot().items;
    assert!(items.iter().all(|i| !removed.contains(&i.id)));
    assert!(items.iter().any(|i| i.id == first));
    assert!(
        items
            .iter()
            .filter(|i| i.turn_id.as_deref() == replay.item(first).turn_id.as_deref())
            .any(|i| matches!(i.body, ItemBody::AssistantMessage { .. })),
        "the first turn's reply is kept"
    );
    assert_eq!(rewind(first), all);
    let last = replay
        .snapshot()
        .items
        .iter()
        .rev()
        .find(|i| matches!(i.body, ItemBody::UserMessage { .. }))
        .unwrap()
        .id
        .clone();
    assert_ne!(last, second);
    assert_eq!(rewind(&last), all);
    assert!(matches!(
        replay.driver.action(
            ActionToken(99),
            &ConversationAction::Rewind {
                item_id: second.into(),
                option_id: REWIND_FILES.into(),
            },
        ),
        Err(DriverError::InvalidDecision(_))
    ));
}

#[test]
fn given_a_message_whose_turn_ended_should_offer_rewind_on_it() {
    // given: the settings-launched capture, one turn in
    let mut replay = Replay::new(REWIND_SETTINGS, options());
    for _ in 0..52 {
        replay.step();
    }

    // then
    let id = "ddb7fedd-0114-4606-b44f-eca9dd138e5b";
    let ItemBody::UserMessage { rewind, .. } = &replay.item(id).body else {
        panic!("a user message");
    };
    assert_eq!(rewind.as_ref().map(Vec::len), Some(3));

    // and: the rest of the capture restores its files (line 57)
    let replay = replay.finish();
    assert_eq!(replay.outcomes("rewind_files"), [ok()]);
}

#[test]
fn given_checkpoints_off_should_report_claudes_reason() {
    // given: `claude-rewind-off`, launched without file checkpoints
    let mut replay = Replay::play(REWIND_OFF);
    let id = "77dcbdce-8071-4341-a7dc-69399d384a61";

    // when
    replay.act(
        "rewind_files",
        ConversationAction::Rewind {
            item_id: id.into(),
            option_id: REWIND_FILES.into(),
        },
    );
    let ours = replay.written("rewind_files")[0]["request_id"].clone();
    let mut reply = lines(REWIND_OFF)[55]["frame"].clone();
    reply["response"]["request_id"] = ours;
    let effects = replay.driver.handle(&reply);
    replay.absorb(effects);

    // then
    assert_eq!(
        replay.outcomes("rewind_files"),
        [failed("File rewinding is not enabled.")]
    );
}

#[test]
fn given_both_should_restore_files_and_then_rewind_the_conversation() {
    // given
    let mut replay = Replay::new(REWIND, options());
    for _ in 0..156 {
        replay.step();
    }
    let first = "48b4c2d7-cb09-4700-85c5-e99404e47423";
    let lines = lines(REWIND);
    let reply = |n: usize, ours: &Value| {
        let mut frame = lines[n - 1]["frame"].clone();
        frame["response"]["request_id"] = ours.clone();
        frame
    };

    // when
    replay.act(
        "both",
        ConversationAction::Rewind {
            item_id: first.into(),
            option_id: REWIND_BOTH.into(),
        },
    );
    let files = replay.written("rewind_files")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(163, &files));
    replay.absorb(effects);
    assert_eq!(
        replay.outcomes("both"),
        [Outcome::Waiting],
        "the conversation is next"
    );
    let conversation = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(169, &conversation));
    replay.absorb(effects);

    // then
    assert_eq!(replay.outcomes("both"), [ok()]);
    assert!(
        replay
            .notices()
            .iter()
            .any(|(_, t)| t.contains("and restored the files Claude edited"))
    );
}

#[test]
fn given_a_turn_running_should_refuse_to_rewind() {
    let mut replay = Replay::new(REWIND, options());
    for _ in 0..60 {
        replay.step();
    }
    let result = replay.driver.action(
        ActionToken(9),
        &ConversationAction::Rewind {
            item_id: "48b4c2d7-cb09-4700-85c5-e99404e47423".into(),
            option_id: REWIND_FILES.into(),
        },
    );
    assert!(matches!(result, Err(DriverError::InvalidDecision(_))));
}

// ----- SES-B: fork

fn fork(replay: &mut Replay, at: Option<&str>) -> Result<SessionOrigin, String> {
    replay.act(
        "fork",
        ConversationAction::Fork {
            at_item_id: at.map(str::to_owned),
        },
    );
    match replay.outcomes("fork").pop().unwrap() {
        Outcome::Answered(Ok(ActionReply::Spawn(origin))) => Ok(origin),
        Outcome::Refused(error) => Err(error),
        other => panic!("{other:?}"),
    }
}

#[test]
fn given_a_fork_at_one_block_of_a_reply_should_cut_at_that_blocks_own_record() {
    // given: one API message Claude recorded as three records
    // (`claude-background` 72 thinking, 83 and 92 Bash calls)
    let mut replay = Replay::play(BACKGROUND);
    let session = replay.snapshot().thread.native_session_id.clone().unwrap();
    let reasoning = "s:msg_011ChmhhuQBeW4jBMxMfNkv2:0";
    assert!(
        replay
            .snapshot()
            .items
            .iter()
            .any(|item| item.id == reasoning),
        "the thinking block is shown"
    );
    let at = |uuid: &str| {
        Ok(SessionOrigin::Fork {
            session_id: session.clone(),
            native_at: Some(uuid.to_owned()),
        })
    };

    // then: the thinking's own record, not the message's last one
    assert_eq!(
        fork(&mut replay, Some(reasoning)),
        at("c060f0ac-4afe-4822-965f-a32f1d5ccd27")
    );
    // and a tool call at its own record, as before
    let first_call = lines(BACKGROUND)[82]["frame"]["uuid"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        fork(&mut replay, Some("s:toolu_018SMDAajCRUXWQnDYpysi4W")),
        at(&first_call)
    );
}

#[test]
fn given_a_fork_should_cut_where_the_person_asked() {
    // given: two turns of `claude-rewind` (to line 156)
    let mut replay = Replay::new(REWIND, options());
    for _ in 0..156 {
        replay.step();
    }
    let session = replay.snapshot().thread.native_session_id.clone().unwrap();
    let lines = lines(REWIND);
    let last_assistant = lines[..156]
        .iter()
        .rev()
        .find(|l| l["frame"]["type"] == "assistant")
        .unwrap()["frame"]["uuid"]
        .as_str()
        .unwrap()
        .to_owned();
    let before_second = lines[..51]
        .iter()
        .rev()
        .find(|l| l["frame"]["type"] == "assistant")
        .unwrap()["frame"]["uuid"]
        .as_str()
        .unwrap()
        .to_owned();

    // then: the whole conversation
    assert_eq!(
        fork(&mut replay, None),
        Ok(SessionOrigin::Fork {
            session_id: session.clone(),
            native_at: Some(last_assistant),
        })
    );
    // at the second message: what came before it
    assert_eq!(
        fork(&mut replay, Some("48b4c2d7-cb09-4700-85c5-e99404e47423")),
        Ok(SessionOrigin::Fork {
            session_id: session.clone(),
            native_at: Some(before_second.clone()),
        })
    );
    // at one of Claude's replies: up to it
    let reply = replay
        .snapshot()
        .items
        .iter()
        .find(|i| matches!(i.body, ItemBody::AssistantMessage { .. }))
        .unwrap()
        .id
        .clone();
    assert_eq!(
        fork(&mut replay, Some(&reply)),
        Ok(SessionOrigin::Fork {
            session_id: session,
            native_at: Some(before_second),
        })
    );
    // before the first message there is nothing to keep
    assert!(fork(&mut replay, Some("6fd43051-677b-4a1a-9378-edef526cd0ba")).is_err());
    assert!(fork(&mut replay, Some("s:nope")).is_err());
}

#[test]
fn given_no_session_yet_should_refuse_to_fork() {
    let mut replay = Replay::new(REWIND, options());
    assert!(fork(&mut replay, None).is_err());
}

// ----- CL-A, CL-B: background tasks and context

#[test]
fn given_a_background_shell_should_list_it_stop_it_and_drop_it() {
    // given: the background capture up to the task (line 31)
    let mut replay = Replay::new(BACKGROUND, options());
    for _ in 0..31 {
        replay.step();
    }

    // then
    let tasks = replay.snapshot().session.background_tasks.clone();
    assert_eq!(tasks.len(), 1);
    assert_eq!(tasks[0].id, "b2rg0umak");
    assert_eq!(tasks[0].kind, BackgroundTaskKind::Shell);
    assert_eq!(tasks[0].description, "Run sleep 120 in background");
    assert_eq!(tasks[0].command.as_deref(), Some("sleep 120 && echo done"));
    assert!(tasks[0].started_at_ms.is_some());

    // when: stopped (48), then one that is not running (54)
    let replay = replay.finish();

    // then
    assert_eq!(
        replay.outcomes("stop_task"),
        [
            ok(),
            Outcome::Refused("No background task with that ID is running.".into())
        ]
    );
    assert_eq!(replay.written("stop_task").len(), 1);
    assert!(replay.snapshot().session.background_tasks.is_empty());
}

#[test]
fn given_a_context_breakdown_request_should_answer_with_claudes_categories() {
    let mut replay = Replay::new(BACKGROUND, options());
    // Up to and including the breakdown's reply (line 57).
    for _ in 0..=57 {
        replay.step();
    }
    let compact_at_after_breakdown = replay.snapshot().session.usage.as_ref().unwrap().compact_at;
    let replay = replay.finish();
    let outcomes = replay.outcomes("get_context_usage");
    let [
        Outcome::Answered(Ok(ActionReply::Result(ActionResult::ContextBreakdown {
            categories,
            total,
            window,
        }))),
    ] = outcomes.as_slice()
    else {
        panic!("{outcomes:?}");
    };
    let reply = &lines(BACKGROUND)[57]["frame"]["response"]["response"];
    assert_eq!(
        categories.len(),
        reply["categories"].as_array().unwrap().len()
    );
    assert_eq!(
        categories[0].name,
        reply["categories"][0]["name"].as_str().unwrap()
    );
    assert_eq!(
        categories[0].color_hint.as_deref(),
        reply["categories"][0]["color"].as_str()
    );
    assert_eq!(Some(*total), reply["totalTokens"].as_u64());
    assert_eq!(*window, reply["maxTokens"].as_u64());
    assert_eq!(
        compact_at_after_breakdown,
        reply["autoCompactThreshold"].as_u64(),
        "the breakdown also says where Claude compacts"
    );
    assert_eq!(
        replay.snapshot().session.usage.as_ref().unwrap().compact_at,
        None,
        "the switch to another model withdraws the old point"
    );
}

// ----- CL-C: subagent progress (see `tests.rs`, `claude-tools`)

// ----- CL-D: hooks

#[test]
fn given_tool_hooks_should_show_what_they_said_and_not_silent_ones() {
    let replay = Replay::play(HOOKS);
    let hooks: Vec<(String, String, String, Option<HookOutcome>)> = replay
        .snapshot()
        .items
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::Hook {
                event,
                name,
                output,
                outcome,
                ..
            } => Some((event.clone(), name.clone(), output.clone(), *outcome)),
            _ => None,
        })
        .collect();
    assert_eq!(
        hooks,
        [
            (
                "PreToolUse".into(),
                "PreToolUse:Bash".into(),
                "pre-check: ok\nwarn: demo hook stderr".into(),
                Some(HookOutcome::Success)
            ),
            (
                "PostToolUse".into(),
                "PostToolUse:Bash".into(),
                "post-check: logged".into(),
                Some(HookOutcome::Success)
            ),
        ]
    );
}

#[test]
fn given_a_failing_hook_should_show_it_failed_even_when_silent() {
    let mut driver = ClaudeDriver::new(options());
    driver.handle(
        &json!({"type": "system", "subtype": "hook_started", "hook_id": "h1",
        "hook_name": "PreToolUse:Bash", "hook_event": "PreToolUse"}),
    );
    let effects = driver.handle(&json!({"type": "system", "subtype": "hook_response",
        "hook_id": "h1", "output": "", "stdout": "", "stderr": "", "exit_code": 2,
        "outcome": "error"}));
    let item = effects
        .iter()
        .find_map(|e| match e {
            Effect::Event(event) => match event.as_ref() {
                Event::Item { item } => Some(item.clone()),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    assert_eq!(item.status, ItemStatus::Failed);
    assert!(matches!(
        item.body,
        ItemBody::Hook {
            exit_code: Some(2),
            outcome: Some(HookOutcome::Error),
            ..
        }
    ));
}

// ----- CL-E: denials

#[test]
fn given_denied_tool_calls_should_show_each_once() {
    // when: one denied in a prompt (97), one by a rule (99)
    let replay = Replay::play(BACKGROUND);

    // then: the prompt's denial is already the request; the rule's is shown
    let denied: Vec<(String, Option<String>)> = replay
        .snapshot()
        .items
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::PermissionDenied { tool, reason, .. } => Some((tool.clone(), reason.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        denied,
        [(
            "Bash".into(),
            Some("Permission to use Bash with command touch other.txt has been denied.".into())
        )]
    );
}

#[test]
fn given_a_denial_only_the_result_lists_should_show_it_then() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    driver.handle(&json!({"type": "control_response", "response": {
        "subtype": "success", "request_id": "pu-init", "response": {}}}));
    driver.send(ids(), "go").unwrap();

    // when
    let effects = driver.handle(&json!({"type": "result", "subtype": "success",
        "is_error": false, "permission_denials": [{"tool_name": "Write",
        "tool_use_id": "toolu_1", "tool_input": {"file_path": "/work/a.txt"}}]}));

    // then
    let denied = effects.iter().find_map(|e| match e {
        Effect::Event(event) => match event.as_ref() {
            Event::Item { item } => match &item.body {
                ItemBody::PermissionDenied { input_summary, .. } => Some(input_summary.clone()),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    });
    assert_eq!(
        denied,
        Some(Some(tool_title(
            "Write",
            &json!({"file_path": "/work/a.txt"})
        )))
    );
}

fn ids() -> SendIds {
    SendIds {
        message_id: "m1".into(),
        turn_id: "t1".into(),
    }
}

// ----- CL-H, CL-I, CL-J: MCP

#[test]
fn given_an_mcp_form_question_should_ask_it_and_answer_as_recorded() {
    // given: the MCP capture up to the first question (line 43)
    let mut replay = Replay::new(MCP, options());
    for _ in 0..43 {
        replay.step();
    }
    let request = replay.snapshot().requests[0].clone();
    assert_eq!(request.kind, RequestKind::Question);
    assert_eq!(request.server.as_deref(), Some("demo"));
    assert_eq!(request.title, "What name should I greet?");
    let questions: Vec<(&str, bool)> = request
        .questions
        .iter()
        .map(|q| (q.id.as_str(), q.allow_custom))
        .collect();
    assert_eq!(questions, [("formal", false), ("name", true)]);

    // when: answered (44), then the next declined (68)
    let replay = replay.finish();

    // then: the very answers the probe sent (45, 69)
    let lines = lines(MCP);
    let answers: Vec<&Value> = replay
        .writes
        .iter()
        .filter(|w| w["type"] == "control_response")
        .collect();
    assert_eq!(answers, [&lines[44]["frame"], &lines[68]["frame"]]);
    assert!(
        replay
            .snapshot()
            .requests
            .iter()
            .all(|r| r.status != RequestStatus::Pending)
    ); // Each leaves how it ended in the transcript.
    let ended: Vec<(QuestionOutcome, Option<String>)> = replay
        .snapshot()
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Question {
                outcome, server, ..
            } => Some((*outcome, server.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        ended,
        [
            (QuestionOutcome::Answered, Some("demo".to_owned())),
            (QuestionOutcome::Declined, Some("demo".to_owned())),
        ]
    );
}

#[test]
fn given_claude_exiting_with_a_page_to_open_and_no_turn_should_end_the_question() {
    // given: an MCP page to open, asked outside any turn
    let mut driver = ClaudeDriver::new(options());
    driver.handle(&json!({"type": "control_request", "request_id": "e1",
        "request": {"subtype": "elicitation", "mcp_server_name": "secure",
        "message": "Sign in to continue", "mode": "url",
        "url": "https://auth.example/start", "elicitation_id": "x"}}));

    // when
    let events: Vec<Event> = driver
        .closed(Some(1))
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Event(event) => Some(*event),
            _ => None,
        })
        .collect();

    // then: the host's question ends, as when Claude cancels one
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Request { request }
            if request.id == "s:e1" && request.status == RequestStatus::Cancelled)),
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Item { item }
        if matches!(&item.body, ItemBody::Question { outcome: QuestionOutcome::Cancelled, .. })))
    );
}

#[test]
fn given_an_mcp_page_to_open_should_offer_done_decline_and_cancel() {
    // given
    let mut driver = ClaudeDriver::new(options());
    let effects = driver.handle(&json!({"type": "control_request", "request_id": "e1",
        "request": {"subtype": "elicitation", "mcp_server_name": "secure",
        "message": "Sign in to continue", "mode": "url",
        "url": "https://auth.example/start", "elicitation_id": "x"}}));
    let request = effects
        .iter()
        .find_map(|e| match e {
            Effect::Event(event) => match event.as_ref() {
                Event::Request { request } => Some(request.clone()),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    assert_eq!(request.url.as_deref(), Some("https://auth.example/start"));
    let options: Vec<&str> = request.options.iter().map(|o| o.id.as_str()).collect();
    assert_eq!(options, ["accept", "decline", "cancel"]);

    // when
    let answered = driver
        .respond(
            &request.id,
            &Decision {
                option_id: Some("accept".into()),
                ..Default::default()
            },
        )
        .unwrap();

    // then
    assert_eq!(
        writes(&answered)[0],
        &json!({"type": "control_response", "response": {"subtype": "success",
            "request_id": "e1", "response": {"action": "accept"}}})
    );
}

#[test]
fn given_an_mcp_form_the_card_cannot_show_should_decline_it_and_say_so() {
    let mut driver = ClaudeDriver::new(options());
    let effects = driver.handle(&json!({"type": "control_request", "request_id": "e2",
        "request": {"subtype": "elicitation", "mcp_server_name": "demo",
        "message": "Pick a point", "mode": "form", "requested_schema": {"type": "object",
        "properties": {"at": {"type": "object"}}}}}));
    assert_eq!(
        writes(&effects)[0],
        &json!({"type": "control_response", "response": {"subtype": "success",
            "request_id": "e2", "response": {"action": "decline"}}})
    );
    assert!(effects.iter().any(|e| matches!(e, Effect::Event(event)
        if matches!(event.as_ref(), Event::Item { item }
            if matches!(&item.body, ItemBody::Notice { text, .. } if text.contains("Pick a point"))))));
}

#[test]
fn given_a_cancelled_mcp_question_should_forget_it() {
    let mut driver = ClaudeDriver::new(options());
    driver.handle(&json!({"type": "control_request", "request_id": "e3",
        "request": {"subtype": "elicitation", "mcp_server_name": "demo", "message": "Name?",
        "mode": "form", "requested_schema": {"type": "object",
        "properties": {"name": {"type": "string"}}}}}));
    let effects = driver.handle(&json!({"type": "control_cancel_request", "request_id": "e3"}));
    assert!(effects.iter().any(|effect| matches!(effect, Effect::Event(event)
        if matches!(&**event, Event::Item { item } if item.id == "question:s:e3"
            && matches!(item.body, ItemBody::Question { outcome: QuestionOutcome::Cancelled, .. })))));
    assert!(matches!(
        driver.respond("s:e3", &Decision::default()),
        Err(DriverError::UnknownRequest(_))
    ));
}

#[test]
fn given_mcp_actions_should_report_claudes_answers_and_refresh_the_servers() {
    // when
    let replay = Replay::play(MCP);

    // then
    let lines = lines(MCP);
    assert_eq!(
        replay.outcomes("mcp_reconnect"),
        [
            failed(lines[81]["frame"]["response"]["error"].as_str().unwrap()),
            ok(),
            failed("Server not found: nope"),
        ]
    );
    let [secure, demo] = replay.outcomes("mcp_authenticate").try_into().unwrap();
    let url = lines[99]["frame"]["response"]["response"]["authUrl"]
        .as_str()
        .unwrap();
    assert_eq!(
        secure,
        Outcome::Answered(Ok(ActionReply::Result(ActionResult::AuthUrl {
            url: url.into()
        })))
    );
    assert!(matches!(demo, Outcome::Answered(Err(e)) if e.contains("stdio")));
    // A reconnect and an authentication that went through each re-read the
    // servers.
    assert_eq!(replay.written("mcp_status").len(), 2);
    assert!(!replay.snapshot().session.mcp_servers.is_empty());
}

// ----- The frame catalogue

#[test]
fn given_every_captured_frame_should_handle_it_or_say_why_not() {
    for fixture in ALL {
        for line in lines(fixture) {
            if line["dir"] != "in" {
                continue;
            }
            let frame = &line["frame"];
            let kind = frame["type"].as_str().unwrap_or_default();
            assert!(
                HANDLED_TYPES.contains(&kind),
                "frame type {kind} is neither handled nor ignored"
            );
            match kind {
                "system" => {
                    let subtype = frame["subtype"].as_str().unwrap_or_default();
                    assert!(
                        HANDLED_SYSTEM.contains(&subtype)
                            || IGNORED_SYSTEM.iter().any(|(s, _)| *s == subtype),
                        "system/{subtype} is neither handled nor ignored"
                    );
                }
                "control_request" => {
                    let subtype = frame["request"]["subtype"].as_str().unwrap_or_default();
                    assert!(
                        HANDLED_REQUESTS.contains(&subtype),
                        "control_request/{subtype} is not answered"
                    );
                }
                _ => {}
            }
        }
    }
}

#[test]
fn given_the_catalogue_should_not_list_a_subtype_twice() {
    for (ignored, why) in IGNORED_SYSTEM {
        assert!(!HANDLED_SYSTEM.contains(ignored), "{ignored}");
        assert!(!why.is_empty());
    }
}

fn writes(effects: &[Effect]) -> Vec<&Value> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Write(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

#[test]
fn given_the_default_effort_should_send_null_and_keep_default_selected() {
    // given: the effort capture through the reset (lines 59–63), where
    // Claude applies the settings' medium
    let mut replay = Replay::new(EFFORT, options());
    for _ in 0..63 {
        replay.step();
    }

    // then
    let session = &replay.snapshot().session;
    assert_eq!(session.current_effort.as_deref(), Some(EFFORT_DEFAULT));
    assert_eq!(session.efforts[0].label, "Default");

    // when: a level is chosen again (64–68)
    for _ in 63..68 {
        replay.step();
    }
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("xhigh")
    );
}

// ----- Review fixes

/// The rewind capture up to the point where both rewinds can run.
fn rewind_ready() -> (Replay, impl Fn(usize, &Value) -> Value) {
    let mut replay = Replay::new(REWIND, options());
    for _ in 0..156 {
        replay.step();
    }
    let lines = lines(REWIND);
    let reply = move |n: usize, ours: &Value| {
        let mut frame = lines[n - 1]["frame"].clone();
        frame["response"]["request_id"] = ours.clone();
        frame
    };
    (replay, reply)
}

const FIRST_MESSAGE: &str = "48b4c2d7-cb09-4700-85c5-e99404e47423";

#[test]
fn given_a_second_rewind_while_one_runs_should_refuse_it_and_answer_the_first() {
    // given: a files-and-conversation rewind on its way.
    let (mut replay, reply) = rewind_ready();
    let both = ConversationAction::Rewind {
        item_id: FIRST_MESSAGE.into(),
        option_id: REWIND_BOTH.into(),
    };
    replay.act("first", both.clone());

    // when: a double click.
    replay.act("second", both);
    let files = replay.written("rewind_files")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(163, &files));
    replay.absorb(effects);
    let conversation = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(169, &conversation));
    replay.absorb(effects);

    // then: each token answered exactly once.
    assert_eq!(replay.outcomes("first"), [ok()]);
    assert!(matches!(
        replay.outcomes("second").as_slice(),
        [Outcome::Refused(_)]
    ));
    assert_eq!(replay.written("rewind_files").len(), 1);
}

#[test]
fn given_claude_confirms_a_rewind_should_fork_from_the_record_it_names() {
    // given: the conversation rewound to the second message
    // (`claude-rewind:169`), with Claude's reply naming the record before it,
    // naming none, or leaving the field out
    for (preceding, expected) in [
        (
            Some(json!("confirmed-by-claude")),
            Some("confirmed-by-claude"),
        ),
        (Some(Value::Null), None),
        (None, Some("9d67a3f2-a586-4a90-9cc6-a40fc948d686")),
    ] {
        let (mut replay, reply) = rewind_ready();
        replay.act(
            "rewind",
            ConversationAction::Rewind {
                item_id: FIRST_MESSAGE.into(),
                option_id: REWIND_CONVERSATION.into(),
            },
        );
        let id = replay.written("rewind_conversation")[0]["request_id"].clone();
        let mut frame = reply(169, &id);
        let answer = frame["response"]["response"].as_object_mut().unwrap();
        match &preceding {
            Some(value) => answer.insert("precedingAssistantUuid".into(), value.clone()),
            None => answer.remove("precedingAssistantUuid"),
        };
        let effects = replay.driver.handle(&frame);
        replay.absorb(effects);
        assert_eq!(replay.outcomes("rewind"), [ok()], "{preceding:?}");

        // when: the whole conversation is forked
        let session = replay.snapshot().thread.native_session_id.clone().unwrap();

        // then: it resumes where Claude said the conversation now ends
        assert_eq!(
            fork(&mut replay, None),
            Ok(SessionOrigin::Fork {
                session_id: session,
                native_at: expected.map(str::to_owned),
            }),
            "{preceding:?}"
        );
    }
}

#[test]
fn given_a_rewind_removed_a_reply_should_refuse_to_fork_at_it_and_keep_earlier_replies() {
    // given: two turns of `claude-rewind`, with a reply in each
    let (mut replay, reply) = rewind_ready();
    let replies = |replay: &Replay| -> Vec<String> {
        replay
            .snapshot()
            .items
            .iter()
            .filter(|i| matches!(i.body, ItemBody::AssistantMessage { .. }))
            .map(|i| i.id.clone())
            .collect()
    };
    let before = replies(&replay);

    // when: the conversation is rewound to the second message (169)
    replay.act(
        "rewind",
        ConversationAction::Rewind {
            item_id: FIRST_MESSAGE.into(),
            option_id: REWIND_CONVERSATION.into(),
        },
    );
    let id = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(169, &id));
    replay.absorb(effects);
    assert_eq!(replay.outcomes("rewind"), [ok()]);
    let kept = replies(&replay);
    let removed: Vec<&String> = before.iter().filter(|id| !kept.contains(id)).collect();
    assert!(
        !removed.is_empty() && !kept.is_empty(),
        "{before:?} -> {kept:?}"
    );

    // then: a reply Claude no longer has cannot be forked at, nor its
    // message by the message-ID fallback
    for gone in &removed {
        assert!(fork(&mut replay, Some(gone)).is_err(), "{gone}");
        let message = gone.rsplit_once(':').map_or(gone.as_str(), |(m, _)| m);
        assert!(fork(&mut replay, Some(message)).is_err(), "{message}");
    }
    // and: nor a record holding only tool calls (99 and 116 share one API
    // message), by its message ID or block key
    for key in [
        "s:msg_011ChmgrMRxPtEMLzpfP3xQo",
        "s:msg_011ChmgrMRxPtEMLzpfP3xQo:1",
    ] {
        assert!(fork(&mut replay, Some(key)).is_err(), "{key}");
    }
    // and: a reply before the cutoff still can
    assert!(fork(&mut replay, Some(&kept[0])).is_ok(), "{}", kept[0]);
}

#[test]
fn given_a_message_sent_while_a_rewind_runs_should_keep_it() {
    // given: a conversation rewind asked for, then a new message at once.
    let (mut replay, reply) = rewind_ready();
    replay.act(
        "rewind",
        ConversationAction::Rewind {
            item_id: FIRST_MESSAGE.into(),
            option_id: REWIND_CONVERSATION.into(),
        },
    );
    let effects = replay
        .driver
        .send(
            SendIds {
                message_id: "edited".into(),
                turn_id: "turn-edited".into(),
            },
            "edited text",
        )
        .unwrap();
    replay.absorb(effects);

    // when: Claude's answer to the rewind arrives.
    let conversation = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(169, &conversation));
    replay.absorb(effects);

    // then
    let removed: Vec<_> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ItemsRemoved { item_ids } => Some(item_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(removed.contains(&FIRST_MESSAGE.to_owned()));
    assert!(!removed.contains(&"edited".to_owned()), "{removed:?}");
    // and: a fork before it cuts where Claude says the conversation now
    // ends, not at a reply the rewind discarded
    let boundary = fork(&mut replay, None).unwrap();
    assert_eq!(fork(&mut replay, Some("edited")), Ok(boundary));
}

#[test]
fn given_an_answered_question_should_go_when_its_turn_is_rewound() {
    // given: a later turn in which the person answered Claude's question
    let (mut replay, reply) = rewind_ready();
    let effects = replay
        .driver
        .send(
            SendIds {
                message_id: "later".into(),
                turn_id: "turn-later".into(),
            },
            "ask me something",
        )
        .unwrap();
    replay.absorb(effects);
    let effects = replay.driver.handle(&json!({
        "type": "control_request", "request_id": "ask-1",
        "request": {"subtype": "can_use_tool", "tool_name": "AskUserQuestion", "input": {
            "questions": [{"question": "Which one?", "header": "Pick", "multiSelect": false,
                "options": [{"label": "red", "description": ""}, {"label": "blue", "description": ""}]}]
        }}
    }));
    replay.absorb(effects);
    let request = replay
        .events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::Request { request } if request.kind == RequestKind::Question => {
                Some(request.clone())
            }
            _ => None,
        })
        .unwrap();
    let decision = Decision {
        answers: [(request.questions[0].id.clone(), vec!["red".to_owned()])].into(),
        ..Default::default()
    };
    let shown = replay.events.len();
    let effects = replay.driver.respond(&request.id, &decision).unwrap();
    replay.absorb(effects);
    let answered: Vec<String> = replay.events[shown..]
        .iter()
        .filter_map(|e| match e {
            Event::Item { item } => Some(item.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(answered.len(), 1, "the answer shows as an item");
    let effects = replay.driver.handle(&json!({
        "type": "result", "subtype": "success", "stop_reason": "end_turn"
    }));
    replay.absorb(effects);

    // when: the conversation is rewound to an earlier message
    replay.act(
        "rewind",
        ConversationAction::Rewind {
            item_id: FIRST_MESSAGE.into(),
            option_id: REWIND_CONVERSATION.into(),
        },
    );
    let conversation = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(169, &conversation));
    replay.absorb(effects);

    // then: the answer goes with its turn
    let removed: Vec<_> = replay
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ItemsRemoved { item_ids } => Some(item_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(removed.contains(&"later".to_owned()), "{removed:?}");
    assert!(removed.contains(&answered[0]), "{removed:?}");
}

#[test]
fn given_claude_exiting_with_an_action_pending_should_answer_it() {
    // given
    let (mut replay, _) = rewind_ready();
    replay.act("breakdown", ConversationAction::ContextBreakdown);
    assert_eq!(replay.outcomes("breakdown"), [Outcome::Waiting]);

    // when
    let effects = replay.driver.closed(Some(1));
    replay.absorb(effects);

    // then: the host gets an answer, not a 30 s timeout.
    assert!(matches!(
        replay.outcomes("breakdown").as_slice(),
        [Outcome::Answered(Err(_))]
    ));
}

#[test]
fn given_a_denial_only_the_result_lists_should_put_it_in_the_turn() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    driver.handle(&json!({"type": "control_response", "response": {
        "subtype": "success", "request_id": "pu-init", "response": {}}}));
    driver.send(ids(), "go").unwrap();

    // when
    let effects = driver.handle(&json!({"type": "result", "subtype": "success",
        "is_error": false, "permission_denials": [{"tool_name": "Write",
        "tool_use_id": "toolu_1", "tool_input": {"file_path": "/work/a.txt"}}]}));

    // then
    let turn = effects.iter().find_map(|e| match e {
        Effect::Event(event) => match event.as_ref() {
            Event::Item { item } if matches!(item.body, ItemBody::PermissionDenied { .. }) => {
                Some(item.turn_id.clone())
            }
            _ => None,
        },
        _ => None,
    });
    assert_eq!(turn, Some(Some("t1".to_owned())));
}

#[test]
fn given_a_retry_delay_too_large_to_add_should_leave_the_retry_time_out() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();

    // when: a delay that overflows the clock.
    let effects = driver.handle(&json!({"type": "system", "subtype": "api_retry",
        "attempt": 1, "max_retries": 2, "retry_delay_ms": i64::MAX, "error_status": 529,
        "error": "overloaded", "written_at": "2026-12-07T04:02:01.470Z"}));

    // then: no panic, and no retry time.
    let activity = effects.iter().find_map(|e| match e {
        Effect::Event(event) => match event.as_ref() {
            Event::Activity { activity } => activity.clone(),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(activity.unwrap().next_retry_at_ms, None);
}

fn hook_items(effects: &[Effect]) -> Vec<Item> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Event(event) => match event.as_ref() {
                Event::Item { item } if matches!(item.body, ItemBody::Hook { .. }) => {
                    Some(item.clone())
                }
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn given_a_shown_hook_whose_response_is_empty_should_complete_it() {
    // given: a hook shown running with its progress output
    let mut driver = ClaudeDriver::new(options());
    driver.handle(
        &json!({"type": "system", "subtype": "hook_started", "hook_id": "h1",
        "hook_name": "PreToolUse:Bash", "hook_event": "PreToolUse"}),
    );
    let running = driver.handle(
        &json!({"type": "system", "subtype": "hook_progress", "hook_id": "h1",
        "hook_name": "PreToolUse:Bash", "hook_event": "PreToolUse", "output": "checking"}),
    );
    assert_eq!(hook_items(&running)[0].status, ItemStatus::Running);

    // when: it ends successfully with nothing more to say
    let done = driver.handle(
        &json!({"type": "system", "subtype": "hook_response", "hook_id": "h1",
        "hook_name": "PreToolUse:Bash", "hook_event": "PreToolUse", "outcome": "success",
        "exit_code": 0, "output": ""}),
    );

    // then
    let items = hook_items(&done);
    assert_eq!(items.len(), 1, "{done:?}");
    assert_eq!(items[0].status, ItemStatus::Completed);
    assert_eq!(items[0].id, hook_items(&running)[0].id);
    assert!(
        matches!(&items[0].body, ItemBody::Hook { output, .. } if output == "checking"),
        "it keeps what it said: {:?}",
        items[0].body
    );
}

#[test]
fn given_a_long_session_should_keep_its_rewind_bookkeeping_bounded() {
    // given
    let mut driver = ClaudeDriver::new(options());
    let cap = crate::conversation::MAX_TRANSCRIPT_ITEMS;

    // when: more items and turns than the transcript keeps
    for n in 0..cap + 500 {
        let turn = format!("t{}", n / 10);
        let mut effects = vec![Effect::event(Event::TurnStarted {
            turn_id: turn.clone(),
            started_at_ms: None,
        })];
        let item = Item::new(
            format!("i{n}"),
            Some(turn),
            ItemStatus::Completed,
            ItemBody::UserMessage {
                text: "x".into(),
                attachments: None,
                mentions: None,
                rewind: None,
                review: None,
            },
        );
        driver.note_sent(&item);
        effects.push(Effect::event(Event::Item { item }));
        driver.note_shown(&effects);
    }

    // then
    let (sent, shown, turns) = driver.bookkeeping();
    assert!(shown <= cap, "{shown}");
    assert!(sent <= cap, "{sent}");
    assert!(turns <= cap, "{turns}");
}

/// Show `items` (ID, turn, sent by the person) as the driver would: a turn
/// starts with its first item, and the person's messages can be rewound to.
fn seed(driver: &mut ClaudeDriver, items: &[(&str, &str, bool)]) {
    for (id, turn, sent) in items {
        let body = if *sent {
            ItemBody::UserMessage {
                text: format!("message {id}"),
                attachments: None,
                mentions: None,
                rewind: None,
                review: None,
            }
        } else {
            ItemBody::AssistantMessage {
                text: format!("reply {id}"),
            }
        };
        let item = Item::new(*id, Some((*turn).to_owned()), ItemStatus::Completed, body);
        if *sent {
            driver.note_sent(&item);
        }
        driver.note_shown(&[
            Effect::event(Event::TurnStarted {
                turn_id: (*turn).to_owned(),
                started_at_ms: None,
            }),
            Effect::event(Event::Item { item }),
        ]);
    }
}

/// Ask Claude to rewind the conversation to `item_id`; `meanwhile` runs
/// before Claude says it did. The IDs the driver removed.
fn rewind_to(
    driver: &mut ClaudeDriver,
    item_id: &str,
    meanwhile: impl FnOnce(&mut ClaudeDriver),
) -> Vec<String> {
    let asked = driver
        .action(
            ActionToken(1),
            &ConversationAction::Rewind {
                item_id: item_id.into(),
                option_id: REWIND_CONVERSATION.into(),
            },
        )
        .unwrap();
    let request_id = asked
        .iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) => Some(frame["request_id"].clone()),
            _ => None,
        })
        .unwrap();
    meanwhile(driver);
    driver
        .handle(&json!({"type": "control_response", "response": {
            "subtype": "success", "request_id": request_id,
            "response": {"rewound": true, "targetMessageUuid": item_id}}}))
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Event(event) => match *event {
                Event::ItemsRemoved { item_ids } => Some(item_ids),
                _ => None,
            },
            _ => None,
        })
        .flatten()
        .collect()
}

#[test]
fn given_a_rewind_to_a_follow_up_should_keep_what_came_before_it_in_its_turn() {
    // given: a follow-up that joined turn t1 after its prompt and reply
    let mut driver = ClaudeDriver::new(options());
    seed(
        &mut driver,
        &[
            ("prompt", "t1", true),
            ("first-reply", "t1", false),
            ("follow-up", "t1", true),
            ("second-reply", "t1", false),
            ("next", "t2", true),
            ("next-reply", "t2", false),
        ],
    );

    // when
    let removed = rewind_to(&mut driver, "follow-up", |_| {});

    // then
    assert_eq!(removed, ["follow-up", "second-reply", "next", "next-reply"]);
}

#[test]
fn given_a_target_whose_turn_aged_out_should_rewind_every_later_turn() {
    // given: a message whose turn left the turn list (more turns started
    // since than the transcript keeps, none of them showing an item), then
    // a later prompt
    let cap = crate::conversation::MAX_TRANSCRIPT_ITEMS;
    let mut driver = ClaudeDriver::new(options());
    seed(&mut driver, &[("target", "t-target", true)]);
    let empty: Vec<Effect> = (0..cap)
        .map(|n| {
            Effect::event(Event::TurnStarted {
                turn_id: format!("quiet-{n}"),
                started_at_ms: None,
            })
        })
        .collect();
    driver.note_shown(&empty);
    seed(
        &mut driver,
        &[
            ("later", "t-later", true),
            ("later-reply", "t-later", false),
        ],
    );

    // when
    let removed = rewind_to(&mut driver, "target", |_| {});

    // then: Claude no longer has anything after the target
    assert_eq!(removed, ["target", "later", "later-reply"]);
}

#[test]
fn given_a_target_whose_turn_and_a_later_turn_aged_out_should_rewind_both_and_what_followed() {
    // given: the target's turn, a later prompt's turn and quiet turns after
    // them, enough that both left the turn list while their items are
    // still shown; then one more prompt
    let cap = crate::conversation::MAX_TRANSCRIPT_ITEMS;
    let mut driver = ClaudeDriver::new(options());
    seed(
        &mut driver,
        &[
            ("before", "t-before", true),
            ("target", "t-target", true),
            ("target-reply", "t-target", false),
            ("later", "t-later", true),
            ("later-reply", "t-later", false),
        ],
    );
    let quiet: Vec<Effect> = (0..cap)
        .map(|n| {
            Effect::event(Event::TurnStarted {
                turn_id: format!("quiet-{n}"),
                started_at_ms: None,
            })
        })
        .collect();
    driver.note_shown(&quiet);
    seed(&mut driver, &[("last", "t-last", true)]);

    // when
    let removed = rewind_to(&mut driver, "target", |_| {});

    // then: the target and everything after it go; what came before stays
    assert_eq!(
        removed,
        ["target", "target-reply", "later", "later-reply", "last"]
    );
    // and: nothing removed is still a rewind target
    for gone in ["later", "last"] {
        assert!(
            driver
                .action(
                    ActionToken(2),
                    &ConversationAction::Rewind {
                        item_id: gone.into(),
                        option_id: REWIND_CONVERSATION.into(),
                    },
                )
                .is_err(),
            "{gone}"
        );
    }
    assert!(
        driver
            .action(
                ActionToken(3),
                &ConversationAction::Rewind {
                    item_id: "before".into(),
                    option_id: REWIND_CONVERSATION.into(),
                },
            )
            .is_ok()
    );
}

#[test]
fn given_a_target_with_no_turn_should_rewind_only_it() {
    // given: a message that never belonged to a turn, after an earlier one
    let mut driver = ClaudeDriver::new(options());
    seed(&mut driver, &[("earlier", "t-earlier", true)]);
    let item = Item::new(
        "loose",
        None,
        ItemStatus::Completed,
        ItemBody::UserMessage {
            text: "loose".into(),
            attachments: None,
            mentions: None,
            rewind: None,
            review: None,
        },
    );
    driver.note_sent(&item);
    driver.note_shown(&[Effect::event(Event::Item { item })]);

    // when
    let removed = rewind_to(&mut driver, "loose", |_| {});

    // then: no turn says what came after it, so earlier turns stay
    assert_eq!(removed, ["loose"]);
}

#[test]
fn given_a_full_transcript_should_rewind_to_its_oldest_message_after_a_send_evicts_it() {
    // given: a transcript at its cap whose oldest item is the target
    let cap = crate::conversation::MAX_TRANSCRIPT_ITEMS;
    let mut driver = ClaudeDriver::new(options());
    let ids: Vec<String> = (0..cap).map(|n| format!("i{n}")).collect();
    let items: Vec<(&str, &str, bool)> = ids
        .iter()
        .enumerate()
        .map(|(n, id)| {
            let turn = if n < 3 { "t0" } else { "t1" };
            (id.as_str(), turn, n == 0 || n == 3)
        })
        .collect();
    seed(&mut driver, &items);

    // when: a message sent while Claude rewinds pushes the target out
    let removed = rewind_to(&mut driver, "i0", |driver| {
        seed(driver, &[("new", "t-new", true)]);
    });

    // then: what survives of the target's turn and after goes; the new
    // message stays
    assert_eq!(removed.len(), cap - 1, "every surviving old item");
    assert_eq!(removed.first().map(String::as_str), Some("i1"));
    assert!(!removed.contains(&"new".to_owned()));
}

#[test]
fn given_a_compaction_while_idle_should_count_its_turn_for_rewind() {
    // given
    let mut driver = ClaudeDriver::new(options());
    driver.start();
    driver.handle(&lines(fixture!("claude-controls"))[9]["frame"]);
    let (_, _, before) = driver.bookkeeping();

    // when
    driver.compact().unwrap();

    // then
    let (_, _, after) = driver.bookkeeping();
    assert_eq!(after, before + 1);
}

#[test]
fn given_both_whose_conversation_step_fails_should_still_say_the_files_were_restored() {
    // given: files restored
    let (mut replay, reply) = rewind_ready();
    replay.act(
        "both",
        ConversationAction::Rewind {
            item_id: FIRST_MESSAGE.into(),
            option_id: REWIND_BOTH.into(),
        },
    );
    let files = replay.written("rewind_files")[0]["request_id"].clone();
    let effects = replay.driver.handle(&reply(163, &files));
    replay.absorb(effects);

    // when: the conversation step fails
    let conversation = replay.written("rewind_conversation")[0]["request_id"].clone();
    let effects = replay
        .driver
        .handle(&json!({"type": "control_response", "response": {
        "subtype": "error", "request_id": conversation, "error": "boom"}}));
    replay.absorb(effects);

    // then
    let outcomes = replay.outcomes("both");
    let [Outcome::Answered(Err(error))] = outcomes.as_slice() else {
        panic!("{outcomes:?}");
    };
    assert!(error.contains("files"), "{error}");
    assert!(
        replay
            .notices()
            .iter()
            .any(|(_, t)| t.starts_with("Restored the files Claude edited")),
        "{:?}",
        replay.notices()
    );
}

fn host_mcp_servers() -> McpServers {
    McpServers::new(vec![HostMcpServer {
        name: "purepoint".into(),
        command: "/bin/pu".into(),
        env: vec![("PU_AGENT_CREDENTIAL".into(), "s3cret".into())],
        ..Default::default()
    }])
    .unwrap()
}

#[test]
fn given_host_mcp_servers_should_name_only_their_file_in_every_launch() {
    for (resume, fork) in [
        (None, None),
        (Some("source"), None),
        (
            Some("source"),
            Some(SessionOrigin::Fork {
                session_id: "source".into(),
                native_at: None,
            }),
        ),
    ] {
        // given
        let mut driver = ClaudeDriver::new(OpenOptions {
            resume: resume.map(str::to_owned),
            fork,
            mcp_servers: host_mcp_servers().written_to("/run/servers.json"),
            ..options()
        });

        // when
        let args = driver.launch_args();

        // then
        let at = args.iter().position(|a| a == "--mcp-config").unwrap();
        assert_eq!(args[at + 1], "/run/servers.json");
        assert!(args[at + 2].starts_with("--"), "ends the flag's values");
        assert!(!args.iter().any(|a| a.contains("s3cret")));
        // The person's own servers stay.
        assert!(!args.iter().any(|a| a == "--strict-mcp-config"));
        driver.start();
        assert!(!driver.broken());
    }
}

#[test]
fn given_host_mcp_servers_without_their_file_should_not_open() {
    // given
    let mut driver = ClaudeDriver::new(OpenOptions {
        mcp_servers: host_mcp_servers(),
        ..options()
    });

    // when
    let started = driver.start();
    let sent = driver
        .send(
            SendIds {
                message_id: "m1".into(),
                turn_id: "t1".into(),
            },
            "hello",
        )
        .unwrap();

    // then
    assert!(driver.broken() && !driver.starting() && !driver.busy());
    assert!(started.iter().any(|effect| matches!(
        effect,
        Effect::Event(event) if matches!(&**event, Event::Item { item } if matches!(
            item.body,
            ItemBody::Notice { level: NoticeLevel::Error, .. }
        ))
    )));
    assert!(sent.iter().any(|effect| matches!(
        effect,
        Effect::Event(event) if matches!(
            &**event,
            Event::TurnEnded { turn_id, status: TurnStatus::Failed, error: Some(_), .. }
                if turn_id == "t1"
        )
    )));
    assert!(
        !started
            .iter()
            .chain(&sent)
            .any(|effect| matches!(effect, Effect::Write(_)))
    );
}

#[test]
fn given_no_host_mcp_server_should_not_pass_a_config() {
    let args = ClaudeDriver::new(options()).launch_args();
    assert!(!args.iter().any(|a| a == "--mcp-config"));
}
