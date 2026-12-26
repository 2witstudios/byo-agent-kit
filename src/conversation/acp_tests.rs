//! The ACP driver against OpenCode's live captures (CHAT-1.1), frame for
//! frame in both directions, and against the subsets Gemini and Cursor
//! send (synthetic frames for what was not captured).

use std::collections::{HashSet, VecDeque};

use base64::Engine as _;
use serde_json::{Value, json};

use super::AcpDriver;
use crate::conversation::{
    ActionReply, ActionToken, Attachment, Capabilities, CommandKind, Conversation,
    ConversationAction, Cost, Decision, Driver, DriverError, DriverKind, Effect, Event,
    FailureKind, FileChangeKind, ItemBody, ItemStatus, Mention, NoticeLevel, OpenOptions,
    OptionKind, PreparedAttachment, SendIds, SessionOrigin, Snapshot, Thread, TokenCounts,
    TurnStatus, UserMessage,
};
use crate::conversation::{
    Diagnostic, DiagnosticSeverity, FileChange, NativeSession, QuestionOutcome,
};

/// What single agents add to ACP.
#[path = "acp_agent_tests.rs"]
mod agents;

const STARTUP: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-startup.ndjson");
const INPUTS: &str = include_str!("../../tests/fixtures/conversation/live/opencode-inputs.ndjson");
const CONTROLS: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-controls.ndjson");
const MODEL: &str = include_str!("../../tests/fixtures/conversation/live/opencode-model.ndjson");
const IMAGE: &str = include_str!("../../tests/fixtures/conversation/live/opencode-image.ndjson");

const SESSION: &str = "ses-1";

fn options() -> OpenOptions {
    OpenOptions {
        cwd: "/work".into(),
        ..OpenOptions::default()
    }
}

#[test]
fn given_a_claude_goal_extension_should_use_negotiated_actions_and_provider_updates() {
    let mut h = Harness::open(
        OpenOptions {
            require_exact_resume: true,
            ..options()
        },
        json!({
            "protocolVersion": 1,
            "agentInfo": {"name": "Claude Agent"},
            "agentCapabilities": {"loadSession": true},
            "_meta": {"goal": {"version": 1, "controlMethod": "_session/goal", "actions": ["set", "clear"]}},
        }),
        json!({}),
    );
    for (text, action, objective, state) in [
        (
            "/goal Finish the fixture",
            "set",
            Some("Finish the fixture"),
            json!({"objective":"Finish the fixture","status":"active"}),
        ),
        ("/goal clear", "clear", None, Value::Null),
    ] {
        h.send(UserMessage {
            text: text.into(),
            ..Default::default()
        });
        let call = h.last_write().clone();
        assert_eq!(call["method"], "_session/goal");
        assert_eq!(call["params"]["action"], action);
        assert_eq!(call["params"]["objective"].as_str(), objective);
        let session = h.snapshot().thread.native_session_id.clone().unwrap();
        h.feed(json!({"jsonrpc":"2.0","method":"session/update","params":{
            "sessionId":session,"update":{"sessionUpdate":"session_info_update","_meta":{"goal":state}},
        }}));
        h.feed(json!({"jsonrpc":"2.0","id":call["id"],"result":{}}));
        assert_eq!(
            h.snapshot()
                .session
                .goal
                .as_ref()
                .unwrap()
                .current
                .as_ref()
                .map(|goal| goal.objective.as_str()),
            objective
        );
        assert_eq!(
            h.snapshot().turn.as_ref().unwrap().status,
            TurnStatus::Completed
        );
        let text = if objective.is_some() {
            "Goal active: Finish the fixture"
        } else {
            "Goal cleared."
        };
        assert!(h.snapshot().items.iter().any(|item| matches!(&item.body,
            ItemBody::Notice { text: notice, .. } if notice == text)));
    }
    let before = h.writes.len();
    h.send(UserMessage {
        text: "/goal pause".into(),
        ..Default::default()
    });
    assert_eq!(h.writes.len(), before);
    assert_eq!(
        h.snapshot().turn.as_ref().unwrap().status,
        TurnStatus::Failed
    );
    assert!(
        h.writes
            .iter()
            .all(|frame| frame["method"] != "session/prompt")
    );
}

#[test]
fn given_explicit_acp_resume_should_wait_for_the_scoped_native_index_before_load() {
    let mut h = Harness::new(OpenOptions {
        resume: Some("target".into()),
        import_history: true,
        ..options()
    });
    let initialize = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc":"2.0","id":initialize,"result":{
        "protocolVersion":1,"agentCapabilities":{"loadSession":true,"sessionCapabilities":{"list":{}}}
    }}));
    let list = h.last_write().clone();
    assert_eq!(list["method"], "session/list");
    assert_eq!(list["params"], json!({"cwd":"/work"}));
    h.feed(
        json!({"jsonrpc":"2.0","id":list["id"],"result":{"sessions":[
            {"sessionId":"other","cwd":"/work","title":"Current worktree"}
        ]}}),
    );
    assert!(h.driver.broken());
    assert!(
        h.writes
            .iter()
            .all(|frame| frame["method"] != "session/load")
    );
}

#[test]
fn given_opencode_native_replay_should_retain_image_only_input_and_split_text_around_tools() {
    let mut h = Harness::new(OpenOptions {
        resume: Some("target".into()),
        import_history: true,
        ..options()
    });
    let initialize = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc":"2.0","id":initialize,"result":{
        "protocolVersion":1,"agentInfo":{"name":"OpenCode","version":"2.3.0"},
        "agentCapabilities":{"loadSession":true,"sessionCapabilities":{"list":{}}}
    }}));
    let list = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc":"2.0","id":list,"result":{
        "sessions":[{"sessionId":"target","cwd":"/work"}]
    }}));
    let load = h.last_write().clone();
    assert_eq!(load["method"], "session/load");
    for update in [
        json!({"sessionUpdate":"user_message_chunk","messageId":"u","content":{"type":"text","text":""}}),
        json!({"sessionUpdate":"user_message_chunk","messageId":"u","content":{"type":"image","mimeType":"image/png","data":"fixture"}}),
        json!({"sessionUpdate":"agent_message_chunk","messageId":"a","content":{"type":"text","text":"Check"}}),
        json!({"sessionUpdate":"agent_message_chunk","messageId":"a","content":{"type":"text","text":"ing"}}),
        json!({"sessionUpdate":"tool_call","toolCallId":"tool","title":"Fixture tool","status":"completed"}),
        json!({"sessionUpdate":"agent_message_chunk","messageId":"a","content":{"type":"text","text":"Done"}}),
    ] {
        h.feed(json!({"method":"session/update","params":{"sessionId":"target","update":update}}));
    }
    let effects = h
        .driver
        .handle(&json!({"jsonrpc":"2.0","id":load["id"],"result":{}}));
    let items = effects
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeHistory { items, .. } => Some(items),
            _ => None,
        })
        .expect("native session/load replay");
    let bodies: Vec<_> = items.iter().map(|item| &item.body).collect();
    assert!(
        matches!(bodies.as_slice(), [
        ItemBody::UserMessage { text: user, .. },
        ItemBody::AssistantMessage { text: before },
        ItemBody::Tool { name, .. },
        ItemBody::AssistantMessage { text: after }
    ] if user == "[Image attachment]" && before == "Checking" && name == "Fixture tool" && after == "Done"),
        "{bodies:?}"
    );
    assert_ne!(items[1].id, items[3].id);
}

#[test]
fn given_an_acp_steering_handshake_should_enable_only_known_managed_adapters() {
    // given
    for (name, extension, point_guard, expected) in [
        ("OpenCode", true, false, true),
        ("openma-pi-acp", true, false, true),
        ("pi-acp", true, false, true),
        ("@rivet-dev/pi-acp", false, false, false),
        ("OpenCode", false, false, false),
        ("custom-acp", true, false, false),
        ("openma-pi-acp", true, true, false),
    ] {
        let mut h = Harness::new(OpenOptions {
            require_exact_resume: point_guard,
            ..options()
        });
        let init = h.last_write()["id"].clone();

        // when
        h.feed(json!({"jsonrpc": "2.0", "id": init, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": name},
            "agentCapabilities": {"loadSession": true},
            "_meta": {"steering": {"supported": extension}}
        }}));

        // then
        assert_eq!(
            h.snapshot().capabilities.native_follow_up,
            expected,
            "{name}"
        );
        assert!(!h.snapshot().capabilities.steer);
    }
}

#[test]
fn given_an_acp_handshake_should_send_workspace_context_once_only_to_supported_opencode() {
    let note = "You are Guard (ag-example).";
    for (name, version, embedded, supported) in [
        ("OpenCode", "2.1.3", true, true),
        ("OpenCode", "1.19.6", true, false),
        ("OpenCode", "2.1.3", false, false),
        ("Other", "9.9.9", true, false),
    ] {
        let mut h = Harness::new(OpenOptions {
            workspace_instructions: Some(note.into()),
            resume: Some(SESSION.into()),
            ..options()
        });
        let init = h.last_write()["id"].clone();
        h.feed(json!({"jsonrpc": "2.0", "id": init, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": name, "version": version},
            "agentCapabilities": {
                "loadSession": true,
                "promptCapabilities": {"embeddedContext": embedded}
            }
        }}));
        let load = h.last_write().clone();
        assert_eq!(load["method"], "session/load");
        assert_eq!(load["params"]["mcpServers"], json!([]));
        h.feed(json!({"jsonrpc": "2.0", "id": load["id"], "result": {}}));
        assert!(h.writes.iter().all(|f| f["method"] != "session/prompt"));

        for (index, text) in ["First real message", "Second real message"]
            .into_iter()
            .enumerate()
        {
            h.send(UserMessage {
                text: text.into(),
                ..Default::default()
            });
            let prompt = h.last_write().clone();
            assert_eq!(prompt["method"], "session/prompt");
            let mut expected = vec![json!({"type": "text", "text": text})];
            if supported && index == 0 {
                expected.push(json!({
                    "type": "text", "text": note, "annotations": {"audience": ["assistant"]}
                }));
            }
            assert_eq!(
                prompt["params"]["prompt"],
                json!(expected),
                "{name} {version}"
            );
            h.feed(
                json!({"jsonrpc": "2.0", "id": prompt["id"], "result": {"stopReason": "end_turn"}}),
            );
        }
        let shown = serde_json::to_string(&h.snapshot().items).unwrap();
        assert!(shown.contains("First real message"));
        assert!(shown.contains("Second real message"));
        assert!(!shown.contains(note));
    }
}

#[test]
fn given_slash_prompts_should_preserve_parts_and_keep_workspace_context_for_ordinary_text() {
    let note = "You are Guard (ag-example).";
    let mut agent = opencode_agent();
    agent["agentInfo"] = json!({"name": "OpenCode", "version": "2.1.3"});
    agent["agentCapabilities"]["promptCapabilities"]["embeddedContext"] = json!(true);
    let mut h = Harness::open(
        OpenOptions {
            workspace_instructions: Some(note.into()),
            ..options()
        },
        agent,
        json!({}),
    );

    for (index, text) in [
        "/review before discovery",
        "/review with arguments",
        "  /review with leading spaces",
        "/another-command",
        "First ordinary message",
        "Second ordinary message",
    ]
    .into_iter()
    .enumerate()
    {
        if index == 1 {
            h.update(json!({
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "review", "description": "Review a branch"}],
            }));
        }
        h.send(UserMessage {
            text: text.into(),
            ..Default::default()
        });

        let mut parts = vec![json!({"type": "text", "text": text})];
        if text == "First ordinary message" {
            parts.push(json!({
                "type": "text", "text": note, "annotations": {"audience": ["assistant"]},
            }));
        }
        let prompt = h.last_write();
        assert_eq!(prompt["method"], "session/prompt");
        assert_eq!(prompt["params"]["prompt"], json!(parts), "{text:?}");
        h.answer(json!({"stopReason": "end_turn"}));
    }
}

/// A driver, the conversation it folds into, and every frame it wrote.
struct Harness {
    driver: AcpDriver,
    conversation: Conversation,
    writes: Vec<Value>,
    unmatched: VecDeque<Value>,
    /// OpenCode title lookups, kept apart: the recordings made none.
    lookups: Vec<Value>,
    events: Vec<Event>,
    sends: usize,
    files: tempfile::TempDir,
}

impl Harness {
    fn new(options: OpenOptions) -> Self {
        let mut driver = AcpDriver::with_client_info(options, "purepoint", "PurePoint", "0.0.0");
        let thread = Thread {
            agent_version: None,
            driver: DriverKind::Acp,
            native_session_id: None,
            model: None,
        };
        let conversation = Conversation::new("ag-acp", thread, driver.capabilities());
        let started = driver.start();
        let mut harness = Self {
            driver,
            conversation,
            writes: Vec::new(),
            unmatched: VecDeque::new(),
            lookups: Vec::new(),
            events: Vec::new(),
            sends: 0,
            files: tempfile::tempdir().unwrap(),
        };
        harness.absorb(started);
        harness
    }

    fn absorb(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Steer { .. }
                | Effect::NativeInboxAccepted { .. }
                | Effect::ControlComplete { .. }
                | Effect::NativeSessions { .. }
                | Effect::NativeGoalRead { .. }
                | Effect::NativeHistory { .. }
                | Effect::ActionResult { .. } => {}
                Effect::Write(mut frame) => {
                    if let Some(version) = frame.pointer_mut("/params/clientInfo/version") {
                        *version = json!("0.0.0");
                    }
                    if frame["id"]
                        .as_str()
                        .is_some_and(|id| id.starts_with("title-"))
                    {
                        self.lookups.push(frame);
                        continue;
                    }
                    self.writes.push(frame.clone());
                    self.unmatched.push_back(frame);
                }
                Effect::Event(event) => {
                    self.conversation.apply(&event, 1_000);
                    self.events.push(*event);
                }
            }
        }
    }

    fn feed(&mut self, frame: Value) {
        let effects = self.driver.handle(&frame);
        self.absorb(effects);
    }

    fn send(&mut self, message: UserMessage) {
        self.sends += 1;
        let ids = SendIds {
            message_id: format!("user-{}", self.sends),
            turn_id: format!("turn-{}", self.sends),
        };
        let prepared: Vec<_> = message
            .attachments
            .iter()
            .map(|attachment| {
                PreparedAttachment::Bytes(
                    std::fs::read(&attachment.path).unwrap_or_default().into(),
                )
            })
            .collect();
        let effects =
            Driver::send_prepared(&mut self.driver, ids, &message, &prepared).expect("accepted");
        self.absorb(effects);
    }

    fn snapshot(&self) -> &Snapshot {
        self.conversation.snapshot()
    }

    fn last_write(&self) -> &Value {
        self.writes.last().expect("a frame was written")
    }

    /// Write the image a recorded prompt carried, so it can be attached.
    fn attachment(&self, part: &Value) -> Attachment {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(part["data"].as_str().unwrap())
            .unwrap();
        let path = self.files.path().join("red.png");
        std::fs::write(&path, bytes).unwrap();
        Attachment {
            path: path.to_string_lossy().into_owned(),
            mime: part["mimeType"].as_str().unwrap().to_owned(),
        }
    }

    /// The message a recorded `send` call made, with the images and
    /// mentions its prompt carried, as a person would attach them.
    fn message(&self, text: &str, prompt: Option<&Value>) -> UserMessage {
        let mut message = UserMessage {
            text: text.to_owned(),
            ..Default::default()
        };
        for part in prompt.and_then(Value::as_array).into_iter().flatten() {
            match part["type"].as_str() {
                Some("image") => message.attachments.push(self.attachment(part)),
                Some("resource_link") => message.mentions.push(Mention {
                    path: part["uri"]
                        .as_str()
                        .unwrap()
                        .trim_start_matches("file:///work/")
                        .to_owned(),
                }),
                _ => {}
            }
        }
        message
    }

    /// Replay a live capture. Every frame the recorded client sent must
    /// come from the driver, exactly and at the same point, except:
    /// - `set_mode` calls: the client used `session/set_mode`; the driver
    ///   uses `session/set_config_option {configId: mode}` (plan amendment A5),
    ///   under the same request ID;
    /// - `initialize`: the client capabilities declared since the capture
    ///   (`added_client_capabilities`) are added to the recorded ones;
    /// - lines in `skip` (a second prompt while one runs, which the driver
    ///   queues rather than sends: asserted on its own below).
    fn replay(&mut self, fixture: &str, skip: &[usize]) {
        let lines: Vec<Value> = fixture
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut translate: Option<Value> = None;
        // Request IDs the recorded client used on skipped frames, which the
        // driver never took: later IDs are that many lower.
        let mut skipped: Vec<u64> = Vec::new();
        let shifted = |frame: &Value, skipped: &[u64]| {
            let mut frame = frame.clone();
            if let Some(id) = frame["id"].as_u64() {
                frame["id"] = json!(id - skipped.iter().filter(|s| **s < id).count() as u64);
            }
            frame
        };
        for (index, line) in lines.iter().enumerate() {
            let number = index + 1;
            if skip.contains(&number) {
                if line["dir"] == "out" && line["frame"]["method"].is_string() {
                    skipped.extend(line["frame"]["id"].as_u64());
                }
                continue;
            }
            match line["call"].as_str() {
                Some("send") => {
                    let prompt = lines[index + 1..]
                        .iter()
                        .find(|l| l["dir"] == "out")
                        .map(|l| &l["frame"]["params"]["prompt"]);
                    let message = self.message(line["text"].as_str().unwrap(), prompt);
                    self.send(message);
                }
                Some("respond") => {
                    let kind = match line["decision"].as_str().unwrap() {
                        "allow" => OptionKind::AllowOnce,
                        _ => OptionKind::Deny,
                    };
                    let id = format!("rpc-{}", line["request"].as_str().unwrap());
                    let request = self
                        .snapshot()
                        .requests
                        .iter()
                        .find(|r| r.id == id)
                        .unwrap_or_else(|| panic!("line {number}: no request {id}"))
                        .clone();
                    let option = request.options.iter().find(|o| o.kind == kind).unwrap();
                    let decision = Decision {
                        option_id: Some(option.id.clone()),
                        ..Default::default()
                    };
                    let effects = self.driver.respond(&id, &decision).unwrap();
                    self.absorb(effects);
                }
                Some("set_config_option") => {
                    let value = line["value"].as_str().unwrap();
                    let effects = match line["config"].as_str().unwrap() {
                        "model" => Driver::set_model(&mut self.driver, value).unwrap(),
                        "mode" => Driver::set_mode(&mut self.driver, value).unwrap(),
                        other => panic!("line {number}: no control for {other}"),
                    };
                    self.absorb(effects);
                }
                Some("set_mode") => {
                    let mode = line["mode"].as_str().unwrap();
                    let effects = Driver::set_mode(&mut self.driver, mode).unwrap();
                    self.absorb(effects);
                    translate = Some(json!({"configId": "mode", "value": mode}));
                }
                Some(other) => panic!("line {number}: unknown call {other}"),
                None if line["dir"] == "out" => {
                    let mut expected = shifted(&line["frame"], &skipped);
                    if let Some(params) = translate.take() {
                        assert_eq!(expected["method"], "session/set_mode");
                        expected["method"] = json!("session/set_config_option");
                        let session = expected["params"]["sessionId"].clone();
                        expected["params"] = params;
                        expected["params"]["sessionId"] = session;
                    }
                    if expected["method"] == "initialize" {
                        added_client_capabilities(&mut expected["params"]["clientCapabilities"]);
                    }
                    let written = self.unmatched.pop_front().unwrap_or_else(|| {
                        panic!("line {number}: the recorded client sent {expected} and the driver nothing")
                    });
                    assert_eq!(written, expected, "line {number}: a different frame");
                }
                None if line["frame"]["method"].is_string() => self.feed(line["frame"].clone()),
                None => self.feed(shifted(&line["frame"], &skipped)),
            }
        }
        assert!(
            self.unmatched.is_empty(),
            "the driver sent frames the recorded client did not: {:?}",
            self.unmatched
        );
    }

    /// Handshake with a synthetic agent: `initialize` answered with
    /// `agent`, `session/new` with `session`.
    fn open(options: OpenOptions, agent: Value, session: Value) -> Self {
        let mut harness = Self::new(options);
        harness.feed(json!({"jsonrpc": "2.0", "id": 1, "result": agent}));
        let mut result = session;
        result["sessionId"] = json!(SESSION);
        harness.feed(json!({"jsonrpc": "2.0", "id": 2, "result": result}));
        harness
    }

    fn update(&mut self, update: Value) {
        self.feed(json!({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": SESSION, "update": update},
        }));
    }

    /// Answer the last request the driver wrote.
    fn answer(&mut self, result: Value) {
        let id = self.last_write()["id"].clone();
        self.feed(json!({"jsonrpc": "2.0", "id": id, "result": result}));
    }

    fn reply(&mut self, text: &str) {
        self.update(json!({
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": text},
        }));
    }

    fn notices(&self) -> Vec<String> {
        self.snapshot()
            .items
            .iter()
            .filter_map(|i| match &i.body {
                ItemBody::Notice { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Client capabilities the driver declares that the older captures
/// (2026-12-01) did not: form questions, OpenCode's child-session updates and compaction progress.
fn added_client_capabilities(recorded: &mut Value) {
    recorded["elicitation"] = json!({"form": {}});
    recorded["_meta"] = json!({"opencode/child-session-updates": true});
    recorded["session"] = json!({"compaction": {}, "configOptions": {"boolean": {}}});
}

fn opencode_agent() -> Value {
    json!({
        "protocolVersion": 1,
        "agentCapabilities": {"loadSession": true, "promptCapabilities": {"image": true, "embeddedContext": true}},
    })
}

fn gemini_agent() -> Value {
    json!({"protocolVersion": 1, "agentCapabilities": {"loadSession": false}})
}

fn config_session(model: &str, mode: &str, effort: &str) -> Value {
    json!({"configOptions": [
        {"id": "model", "name": "Model", "category": "model", "type": "select",
         "currentValue": model,
         "options": [{"value": "a/one", "name": "One"}, {"value": "b/two", "name": "Two"}]},
        {"id": "effort", "category": "thought_level", "type": "select", "currentValue": effort,
         "options": [{"value": "low", "name": "Low"}, {"value": "default", "name": "Default"},
                     {"value": "high", "name": "High"}]},
        {"id": "mode", "name": "Session Mode", "category": "mode", "type": "select",
         "currentValue": mode,
         "options": [{"value": "build", "name": "Build", "description": "Default"},
                     {"value": "plan", "name": "Plan"}]},
    ]})
}

/// A session whose model has no variants: OpenCode sends no effort option.
fn config_session_without_effort(model: &str, mode: &str) -> Value {
    json!({"configOptions": [
        {"id": "model", "name": "Model", "category": "model", "type": "select",
         "currentValue": model,
         "options": [{"value": "a/one", "name": "One"}, {"value": "b/two", "name": "Two"}]},
        {"id": "mode", "name": "Session Mode", "category": "mode", "type": "select",
         "currentValue": mode,
         "options": [{"value": "build", "name": "Build", "description": "Default"},
                     {"value": "plan", "name": "Plan"}]},
    ]})
}

// ---- Live captures ----

#[test]
fn given_opencode_startup_should_report_commands_models_modes_usage_cost_and_turn_usage() {
    // given
    let mut h = Harness::new(options());

    // when
    h.replay(STARTUP, &[]);

    // then
    let s = h.snapshot();
    let session = &s.session;
    let commands: Vec<(&str, CommandKind)> = session
        .commands
        .iter()
        .map(|c| (c.name.as_str(), c.kind))
        .collect();
    assert_eq!(
        commands,
        [
            ("init", CommandKind::Command),
            ("review", CommandKind::Command),
            ("compact", CommandKind::Command),
            ("new", CommandKind::Command),
            ("resume", CommandKind::Command)
        ]
    );
    assert_eq!(session.commands[2].description, "Compact the session");
    assert_eq!(session.models.len(), 3);
    assert_eq!(
        session.models[0].id,
        "kimi-code-plan-cn/kimi-for-coding-highspeed"
    );
    assert_eq!(
        session.models[0].label,
        "kimi-code-plan-cn/Kimi For Coding HighSpeed"
    );
    assert_eq!(
        session.current_model.as_deref(),
        Some("opencode-go/beam-contributor")
    );
    let modes: Vec<&str> = session.modes.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(modes, ["build", "plan"], "the effort option is not a mode");
    assert_eq!(session.current_mode.as_deref(), Some("build"));
    let efforts: Vec<&str> = session.efforts.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        efforts,
        ["low", "medium", "high", "xhigh", "max", "default"],
        "the agent's effort options are the session's efforts"
    );
    assert_eq!(session.current_effort.as_deref(), Some("default"));
    assert_eq!(
        session.modes[1].description.as_deref(),
        Some("Read-only agent for exploring the codebase and planning work before implementation.")
    );
    let usage = session.usage.as_ref().unwrap();
    assert_eq!(usage.context_used, 17245);
    assert_eq!(usage.context_window, Some(1_048_576));
    assert_eq!(
        usage.cost,
        Some(Cost {
            amount: 4.83e-05,
            currency: "USD".into()
        })
    );
    let turn = s.turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Completed);
    assert_eq!(
        turn.usage.as_ref().unwrap().last,
        Some(TokenCounts {
            input_tokens: 15685,
            output_tokens: 3,
            cache_read_tokens: 1536,
            cache_write_tokens: 0,
            reasoning_tokens: 21,
        })
    );
    assert_eq!(usage.last, turn.usage.as_ref().unwrap().last);
    assert_eq!(usage.total, usage.last, "one turn so far");
    assert!(session.rate_limit.is_none() && session.mcp_servers.is_empty());
    assert!(session.account.is_none() && session.title.is_none());
    assert_eq!(
        s.capabilities,
        Capabilities {
            streaming: true,
            interrupt: true,
            approvals: true,
            questions: true,
            resume: true,
            set_model: true,
            set_mode: true,
            set_effort: true,
            attachments: true,
            steer: false,
            native_follow_up: false,
            compact: true,
            cost: true,
            list_sessions: true,
            fork: true,
            ..Default::default()
        }
    );
    assert_eq!(
        s.thread.model.as_deref(),
        Some("opencode-go/beam-contributor")
    );
}

#[test]
fn given_opencode_inputs_should_send_a_mention_as_a_resource_link_and_an_image_as_an_image_part() {
    // given
    let mut h = Harness::new(options());

    // when: the outbound prompts are asserted frame for frame
    h.replay(INPUTS, &[]);

    // then
    let prompts: Vec<&Value> = h
        .writes
        .iter()
        .filter(|w| w["method"] == "session/prompt")
        .map(|w| &w["params"]["prompt"])
        .collect();
    assert_eq!(
        prompts[0][1],
        json!({"type": "resource_link", "uri": "file:///work/README.md", "name": "README.md"})
    );
    assert_eq!(prompts[1][1]["type"], "image");
    assert_eq!(prompts[1][1]["mimeType"], "image/png");
    assert_eq!(
        prompts[2],
        &json!([{"type": "text", "text": "/shout make it loud"}])
    );
    let replies: Vec<&str> = h
        .snapshot()
        .items
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::AssistantMessage { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(replies[0], "# Lighthouse demo");
    assert_eq!(replies[2], "MAKE IT LOUD");
}

#[test]
fn given_opencode_image_should_send_the_uploaded_file_as_base64_and_get_the_reply() {
    // given
    let mut h = Harness::new(options());

    // when
    h.replay(IMAGE, &[]);

    // then
    assert!(h.snapshot().capabilities.attachments);
    assert_eq!(
        h.snapshot().session.current_model.as_deref(),
        Some("opencode-go/claude-haiku-5-5")
    );
    assert!(
        h.snapshot()
            .items
            .iter()
            .any(|i| matches!(&i.body, ItemBody::AssistantMessage { text } if text == "Red"))
    );
}

#[test]
fn given_opencode_model_should_change_model_and_mode_through_config_options() {
    // given
    let mut h = Harness::new(options());

    // when
    h.replay(MODEL, &[]);

    // then
    let s = h.snapshot();
    assert_eq!(
        s.session.current_model.as_deref(),
        Some("opencode-go/glm-5.3-flash")
    );
    assert_eq!(s.thread.model.as_deref(), Some("opencode-go/glm-5.3-flash"));
    // The capture used the legacy RPC here. Its empty response does not
    // confirm any value for the config-option RPC used in the replay.
    assert_eq!(s.session.current_mode.as_deref(), Some("build"));
    let usage = s.session.usage.as_ref().unwrap();
    assert_eq!(usage.context_window, Some(1_000_000));
    assert_eq!(usage.cost.as_ref().unwrap().amount, 0.00339064);
    assert_eq!(
        h.writes
            .iter()
            .filter(|w| w["method"] == "session/set_mode")
            .count(),
        0,
        "modes go through session/set_config_option"
    );
}

#[test]
fn given_opencode_controls_should_approve_deny_switch_fail_on_auth_and_compact() {
    // given
    let mut h = Harness::new(options());

    // when: lines 52–54 are a second prompt sent while one runs, which
    // OpenCode refused; the driver queues it instead (tested below).
    h.replay(CONTROLS, &[52, 53, 54]);

    // then: the new file has a plain diff, as sent by the agent
    let s = h.snapshot();
    let change = s
        .items
        .iter()
        .find_map(|i| match &i.body {
            ItemBody::FileChange { changes } => Some(&changes[0]),
            _ => None,
        })
        .unwrap();
    assert_eq!(change.path, "/work/acp.txt");
    assert_eq!(change.kind, FileChangeKind::Add);
    assert_eq!(change.diff, "+hello\n");
    assert!(change.hunks.is_empty());
    // the provider that is not signed in failed its turn as auth
    let ended: Vec<(TurnStatus, Option<FailureKind>)> = h
        .events
        .iter()
        .filter_map(|e| match e {
            Event::TurnEnded {
                status, failure, ..
            } => Some((*status, *failure)),
            _ => None,
        })
        .collect();
    assert_eq!(
        ended,
        [
            (TurnStatus::Completed, None),
            (TurnStatus::Interrupted, None),
            (TurnStatus::Failed, Some(FailureKind::Auth)),
            (TurnStatus::Completed, None),
            (TurnStatus::Completed, None),
            (TurnStatus::Completed, None),
        ]
    );
    // the model went to highspeed and back; the mode stayed build
    let models: Vec<&str> = h
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Thread { thread } => thread.model.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(
        models,
        [
            "opencode-go/beam-contributor",
            "kimi-code-plan-cn/kimi-for-coding-highspeed",
            "opencode-go/beam-contributor"
        ]
    );
    assert_eq!(
        s.session.current_model.as_deref(),
        Some("opencode-go/beam-contributor")
    );
    assert_eq!(s.session.current_mode.as_deref(), Some("build"));
    // `/compact` gave one compaction divider, started then completed
    let compactions: Vec<_> = s
        .items
        .iter()
        .filter(|i| matches!(i.body, ItemBody::Compaction { .. }))
        .collect();
    assert_eq!(compactions.len(), 1);
    assert_eq!(
        compactions[0].id,
        "compaction:msg_2339c73f5001cxbECxnmf3QQ3W"
    );
    assert_eq!(compactions[0].status, ItemStatus::Completed);
    assert_eq!(compactions[0].turn_id.as_deref(), Some("turn-5"));
}

#[test]
fn given_a_message_while_opencode_runs_a_turn_should_queue_it_and_send_it_when_the_turn_ends() {
    // given: lines 1–51 of the capture, a turn still streaming
    let mut h = Harness::new(options());
    let head: String = CONTROLS.lines().take(51).collect::<Vec<_>>().join("\n");
    h.replay(&head, &[]);
    let prompts = |h: &Harness| {
        h.writes
            .iter()
            .filter(|w| w["method"] == "session/prompt")
            .count()
    };
    let before = prompts(&h);

    // when
    h.send(UserMessage {
        text: "Also write the word BANANA.".into(),
        ..Default::default()
    });

    // then: nothing is sent while the turn runs (no steer)
    assert_eq!(prompts(&h), before);
    assert!(!h.driver.capabilities().steer);
    h.feed(json!({"jsonrpc": "2.0", "id": 10, "result": {"stopReason": "end_turn"}}));
    assert_eq!(prompts(&h), before + 1);
    assert_eq!(
        h.last_write()["params"]["prompt"],
        json!([{"type": "text", "text": "Also write the word BANANA."}])
    );
}

// ---- Synthetic: what OpenCode did not send, and Gemini / Cursor subsets ----

#[test]
fn given_a_gemini_session_with_legacy_modes_should_list_them_and_change_mode_with_set_mode() {
    // given
    let session = json!({"modes": {
        "currentModeId": "default",
        "availableModes": [
            {"id": "default", "name": "Default", "description": "Ask before edits"},
            {"id": "yolo", "name": "YOLO"},
        ],
    }});
    let mut h = Harness::open(options(), gemini_agent(), session);
    assert_eq!(
        h.snapshot().session.current_mode.as_deref(),
        Some("default")
    );
    assert!(h.snapshot().capabilities.set_mode);
    assert!(!h.snapshot().capabilities.set_model);

    // when
    let effects = h.driver.set_mode("yolo");
    h.absorb(effects);

    // then
    assert_eq!(
        h.last_write(),
        &json!({"jsonrpc": "2.0", "id": 3, "method": "session/set_mode",
                "params": {"sessionId": SESSION, "modeId": "yolo"}})
    );
    assert_eq!(
        h.snapshot().session.current_mode.as_deref(),
        Some("default")
    );
    h.answer(json!({}));
    assert_eq!(h.snapshot().session.current_mode.as_deref(), Some("yolo"));
    h.update(json!({"sessionUpdate": "current_mode_update", "currentModeId": "default"}));
    assert_eq!(
        h.snapshot().session.current_mode.as_deref(),
        Some("default")
    );
    assert!(h.driver.set_model("anything").is_empty());
}

#[test]
fn given_legacy_models_should_list_them_and_change_model_with_set_model() {
    // given
    let session = json!({"models": {
        "currentModelId": "gemini-pro",
        "availableModels": [
            {"modelId": "gemini-pro", "name": "Pro"},
            {"modelId": "gemini-flash", "name": "Flash"},
        ],
    }});
    let mut h = Harness::open(options(), gemini_agent(), session);

    // when
    let effects = h.driver.set_model("gemini-flash");
    h.absorb(effects);
    h.answer(json!({}));

    // then
    assert_eq!(h.writes[2]["method"], "session/set_model");
    assert_eq!(h.writes[2]["params"]["modelId"], "gemini-flash");
    let s = h.snapshot();
    assert_eq!(s.session.models[1].label, "Flash");
    assert_eq!(s.session.current_model.as_deref(), Some("gemini-flash"));
    assert_eq!(s.thread.model.as_deref(), Some("gemini-flash"));
}

#[test]
fn given_an_agent_that_says_nothing_extra_should_report_no_extra_capabilities_or_session_info() {
    // given: a Cursor-like agent with no options, commands, images or cost
    let mut h = Harness::open(options(), gemini_agent(), json!({}));

    // when
    h.send(UserMessage {
        text: "hi".into(),
        ..Default::default()
    });
    h.reply("hello");
    h.update(json!({"sessionUpdate": "usage_update", "used": 100, "size": 2000}));
    h.answer(json!({"stopReason": "end_turn"}));

    // then
    let s = h.snapshot();
    let c = s.capabilities;
    assert!(!(c.set_model || c.set_mode || c.attachments || c.steer || c.compact || c.cost));
    assert!(s.session.commands.is_empty() && s.session.models.is_empty());
    let usage = s.session.usage.as_ref().unwrap();
    assert_eq!(
        (usage.context_used, usage.context_window),
        (100, Some(2000))
    );
    assert_eq!(usage.cost, None);
    assert_eq!(s.turn.as_ref().unwrap().usage, None);
    assert!(h.driver.compact().is_empty());
    assert!(h.driver.set_model("x").is_empty() && h.driver.set_mode("x").is_empty());
}

#[test]
fn given_a_session_title_should_show_it() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));

    // when
    h.update(json!({"sessionUpdate": "session_info_update", "title": "Fix the login bug"}));

    // then
    assert_eq!(
        h.snapshot().session.title.as_deref(),
        Some("Fix the login bug")
    );
    assert!(h.snapshot().items.is_empty());
}

#[test]
fn given_a_refused_model_change_should_warn_and_keep_the_current_model() {
    // given
    let mut h = Harness::open(
        options(),
        opencode_agent(),
        config_session("a/one", "build", "default"),
    );
    let effects = h.driver.set_model("b/two");
    h.absorb(effects);

    // when
    let id = h.last_write()["id"].clone();
    h.feed(
        json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32602, "message": "no such model"}}),
    );

    // then
    assert_eq!(h.snapshot().session.current_model.as_deref(), Some("a/one"));
    assert_eq!(h.notices(), ["The model was not changed: no such model"]);
}

#[test]
fn given_an_effort_change_should_send_the_config_option_and_show_the_confirmed_value() {
    // given
    let mut h = Harness::open(
        options(),
        opencode_agent(),
        config_session("a/one", "build", "default"),
    );
    assert_eq!(
        h.snapshot().session.current_effort.as_deref(),
        Some("default")
    );

    // when
    let effects = h.driver.set_effort("high");
    h.absorb(effects);

    // then: the agent's own control, and no confirmation until it answers
    assert_eq!(h.last_write()["method"], "session/set_config_option");
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "effort", "value": "high"})
    );
    assert_eq!(
        h.snapshot().session.current_effort.as_deref(),
        Some("default")
    );

    h.answer(config_session("a/one", "build", "high"));
    assert_eq!(h.snapshot().session.current_effort.as_deref(), Some("high"));
    assert!(h.snapshot().capabilities.set_effort);
}

#[test]
fn given_a_model_without_variants_should_drop_the_effort_list() {
    // given
    let mut h = Harness::open(
        options(),
        opencode_agent(),
        config_session("a/one", "build", "high"),
    );
    assert!(!h.snapshot().session.efforts.is_empty());

    // when: the agent switches to a model without variants, which reports
    // no effort option at all
    h.update(json!({
        "sessionUpdate": "config_option_update",
        "configOptions": config_session_without_effort("b/two", "build")["configOptions"],
    }));

    // then
    let session = &h.snapshot().session;
    assert!(session.efforts.is_empty(), "the effort list is gone");
    assert!(!h.snapshot().capabilities.set_effort);
}

#[test]
fn given_an_effort_change_before_the_session_opens_should_send_it_once_it_is_open() {
    // given
    let mut h = Harness::new(options());
    let effects = h.driver.set_effort("high");
    assert!(effects.is_empty());

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session("a/one", "build", "default");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));

    // then
    assert_eq!(h.last_write()["method"], "session/set_config_option");
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "effort", "value": "high"})
    );
}

#[test]
fn given_a_configured_model_should_set_it_after_session_new_and_before_the_first_prompt() {
    // given
    let mut h = Harness::new(OpenOptions {
        model: Some("b/two".into()),
        ..options()
    });
    h.send(UserMessage {
        text: "hi".into(),
        ..Default::default()
    });

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session("a/one", "build", "default");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));

    // then
    assert_eq!(h.writes.len(), 3, "wait for confirmation before prompting");
    assert_eq!(h.last_write()["method"], "session/set_config_option");
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "model", "value": "b/two"})
    );
    assert_eq!(h.snapshot().session.current_model.as_deref(), Some("a/one"));

    h.answer(config_session_without_effort("b/two", "build"));
    assert_eq!(h.snapshot().session.current_model.as_deref(), Some("b/two"));
    assert_eq!(h.last_write()["method"], "session/prompt");
}

#[test]
fn given_a_mode_change_before_the_session_opens_should_send_it_once_it_is_open() {
    // given
    let mut h = Harness::new(options());
    let effects = h.driver.set_mode("plan");
    assert!(effects.is_empty());

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session("a/one", "build", "default");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));

    // then
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "mode", "value": "plan"})
    );
}

#[test]
fn given_grouped_model_options_should_list_every_choice() {
    // given
    let session = json!({"configOptions": [{
        "id": "model", "category": "model", "type": "select", "currentValue": "x/1",
        "options": [
            {"group": "x", "name": "X", "options": [{"value": "x/1", "name": "One"}]},
            {"group": "y", "name": "Y", "options": [{"value": "y/2", "name": "Two"}]},
        ],
    }]});

    // when
    let h = Harness::open(options(), opencode_agent(), session);

    // then
    let ids: Vec<&str> = h
        .snapshot()
        .session
        .models
        .iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(ids, ["x/1", "y/2"]);
}

#[test]
fn given_an_image_for_an_agent_that_takes_none_should_warn_and_send_only_the_text() {
    // given
    let mut h = Harness::open(options(), gemini_agent(), json!({}));
    let path = h.files.path().join("shot.png");
    std::fs::write(&path, b"png").unwrap();

    // when
    h.send(UserMessage {
        text: "look".into(),
        attachments: vec![Attachment {
            path: path.to_string_lossy().into_owned(),
            mime: "image/png".into(),
        }],
        ..Default::default()
    });

    // then
    assert_eq!(
        h.last_write()["params"]["prompt"],
        json!([{"type": "text", "text": "look"}])
    );
    assert_eq!(
        h.notices(),
        ["shot.png was not sent: this agent does not take images."]
    );
    let notice = h
        .snapshot()
        .items
        .iter()
        .find(|i| matches!(i.body, ItemBody::Notice { .. }))
        .unwrap();
    assert!(matches!(
        notice.body,
        ItemBody::Notice {
            level: NoticeLevel::Warning,
            ..
        }
    ));
}

#[test]
fn given_a_file_and_a_mention_should_embed_the_file_and_link_the_mention() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));

    // when
    let file = h.files.path().join("notes.txt");
    std::fs::write(&file, b"notes").unwrap();
    h.send(UserMessage {
        sender: None,
        text: "read these".into(),
        attachments: vec![Attachment {
            path: file.to_string_lossy().into_owned(),
            mime: "text/plain".into(),
        }],
        mentions: vec![Mention {
            path: "docs/my notes.md".into(),
        }],
    });

    // then
    assert_eq!(
        h.last_write()["params"]["prompt"],
        json!([
            {"type": "text", "text": "read these"},
            {"type": "resource", "resource": {"uri": super::file_uri(&file.to_string_lossy()), "mimeType": "text/plain", "blob": "bm90ZXM="}},
            {"type": "resource_link", "uri": "file:///work/docs/my%20notes.md", "name": "my notes.md"},
        ])
    );
}

#[test]
fn given_send_message_should_number_the_message_and_its_turn_itself() {
    // given
    let mut h = Harness::open(
        OpenOptions {
            id_scope: "p1".into(),
            ..options()
        },
        opencode_agent(),
        json!({}),
    );

    // when
    let effects = h
        .driver
        .send_message(
            &UserMessage {
                text: "hi".into(),
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    h.absorb(effects);

    // then
    let user = &h.snapshot().items[0];
    assert_eq!(user.id, "p1:user-1");
    assert_eq!(user.turn_id.as_deref(), Some("p1:turn-1"));
    assert_eq!(h.last_write()["method"], "session/prompt");
}

#[test]
fn given_native_stop_reasons_should_keep_limit_and_refusal_outcomes_incomplete() {
    for (reason, status) in [
        ("end_turn", TurnStatus::Completed),
        ("cancelled", TurnStatus::Interrupted),
        ("refusal", TurnStatus::Failed),
        ("max_tokens", TurnStatus::Failed),
        ("max_turn_requests", TurnStatus::Failed),
        ("future_reason", TurnStatus::Failed),
    ] {
        let mut h = Harness::open(options(), opencode_agent(), json!({}));
        h.send(UserMessage {
            text: "test outcome".into(),
            ..Default::default()
        });
        h.answer(json!({"stopReason": reason}));
        let turn = h.snapshot().turn.as_ref().unwrap();
        assert_eq!(turn.status, status, "{reason}");
        assert_eq!(turn.stop_reason.as_deref(), Some(reason));
        assert_eq!(turn.error.is_some(), status == TurnStatus::Failed);
    }
}

#[test]
fn given_attributed_prompts_should_pass_model_context_without_changing_native_slash_arguments() {
    for text in ["please look", "/review branch"] {
        let mut h = Harness::open(options(), opencode_agent(), json!({}));
        let sender = crate::conversation::Sender {
            source: crate::conversation::SenderSource::ManagedAgent,
            id: Some("ag-42".into()),
            name: Some("Builder".into()),
            worktree_id: Some("wt-42".into()),
            machine: None,
        };
        h.send(UserMessage {
            text: text.into(),
            sender: Some(sender),
            ..Default::default()
        });
        let parts = h.last_write()["params"]["prompt"].as_array().unwrap();
        assert_eq!(parts[0], json!({"type":"text", "text":text}));
        if text.starts_with('/') {
            assert_eq!(parts.len(), 1);
        } else {
            let context = parts[1]["text"].as_str().unwrap();
            assert!(
                context.contains("Builder")
                    && context.contains("ag-42")
                    && context.contains("wt-42")
            );
        }
        assert!(
            matches!(&h.snapshot().items[0].body, ItemBody::UserMessage{ text: recorded, .. } if recorded == text)
        );
    }
}

#[test]
fn given_compact_when_the_agent_lists_it_should_send_the_compact_command() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));
    assert!(h.driver.compact().is_empty());
    h.update(
        json!({"sessionUpdate": "available_commands_update", "availableCommands": [
            {"name": "compact", "description": "Compact the session"},
            {"name": "review", "description": "Review", "input": {"hint": "[commit|branch]"}},
        ]}),
    );
    assert!(h.snapshot().capabilities.compact);

    // when
    let effects = Driver::compact(&mut h.driver).unwrap();
    h.absorb(effects);

    // then
    assert_eq!(
        h.last_write()["params"]["prompt"],
        json!([{"type": "text", "text": "/compact"}])
    );
    assert_eq!(
        h.snapshot().session.commands[1].argument_hint.as_deref(),
        Some("[commit|branch]")
    );
}

#[test]
fn given_an_authentication_error_with_another_code_should_fail_the_turn_as_auth() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));
    h.send(UserMessage {
        text: "hi".into(),
        ..Default::default()
    });

    // when
    let id = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc": "2.0", "id": id,
        "error": {"code": -32603, "message": "Authentication required: provider authentication required"}}));

    // then
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Failed);
    assert_eq!(turn.failure, Some(FailureKind::Auth));
}

#[test]
fn given_a_web_search_tool_should_show_a_web_search_item() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));
    h.send(UserMessage {
        text: "search".into(),
        ..Default::default()
    });

    // when
    h.update(
        json!({"sessionUpdate": "tool_call", "toolCallId": "t1", "name": "websearch",
        "title": "websearch", "kind": "fetch", "status": "completed",
        "rawInput": {"query": "rust 2024 edition"}}),
    );

    // then
    let item = &h.snapshot().items[1];
    assert_eq!(
        item.body,
        ItemBody::WebSearch {
            query: "rust 2024 edition".into(),
            results: vec![]
        }
    );
    assert_eq!(item.status, ItemStatus::Completed);
}

#[test]
fn given_point_guard_load_should_only_open_on_the_matching_success_response() {
    for result in [Some(json!({})), None] {
        let mut h = Harness::new(OpenOptions {
            resume: Some(SESSION.into()),
            require_exact_resume: true,
            ..options()
        });
        h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
        assert_eq!(h.last_write()["method"], "session/load");
        h.update(json!({"sessionUpdate": "current_mode_update", "currentModeId": "plan"}));
        h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": {}}));
        assert!(!h.driver.session_opened());

        let success = result.is_some();
        let mut response = json!({"jsonrpc": "2.0", "id": 2});
        if let Some(result) = result {
            response["result"] = result;
        }
        h.feed(response);
        assert_eq!(h.driver.session_opened(), success);
        assert_eq!(h.driver.broken(), !success);
        assert_eq!(h.writes.len(), 2, "a load test must send no prompt");
    }
}

#[test]
fn given_session_facts_while_loading_should_keep_them_and_drop_the_replayed_history() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some(SESSION.into()),
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    assert_eq!(h.last_write()["method"], "session/load");

    // when
    h.update(json!({"sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": "old reply"}}));
    h.update(json!({"sessionUpdate": "available_commands_update",
        "availableCommands": [{"name": "compact", "description": "Compact"}]}));
    h.feed(
        json!({"jsonrpc": "2.0", "id": 2, "result": config_session("a/one", "plan", "default")}),
    );

    // then
    let s = h.snapshot();
    assert!(s.items.is_empty());
    assert_eq!(s.session.commands.len(), 1);
    assert_eq!(s.session.current_mode.as_deref(), Some("plan"));
    assert!(s.capabilities.compact && s.capabilities.resume);
}

#[test]
fn given_session_updates_should_not_count_as_the_agent_taking_the_prompt() {
    // given
    let mut h = Harness::open(options(), opencode_agent(), json!({}));
    h.send(UserMessage {
        text: "hi".into(),
        ..Default::default()
    });

    // when
    h.update(json!({"sessionUpdate": "available_commands_update", "availableCommands": []}));
    h.update(json!({"sessionUpdate": "usage_update", "used": 1, "size": 2}));

    // then
    assert!(!h.snapshot().turn.as_ref().unwrap().acknowledged);
    h.reply("hello");
    assert!(h.snapshot().turn.as_ref().unwrap().acknowledged);
}

#[test]
fn given_an_image_sent_before_the_handshake_should_send_it_once_the_agent_says_it_takes_images() {
    // given
    let mut h = Harness::new(options());
    let path = h.files.path().join("shot.png");
    std::fs::write(&path, b"png").unwrap();
    h.send(UserMessage {
        attachments: vec![Attachment {
            path: path.to_string_lossy().into_owned(),
            mime: "image/png".into(),
        }],
        ..Default::default()
    });

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": SESSION}}));

    // then
    assert_eq!(
        h.last_write()["params"]["prompt"],
        json!([
            {"type": "image", "mimeType": "image/png", "data": "cG5n"},
        ])
    );
    assert_eq!(h.snapshot().turn.as_ref().unwrap().id, "turn-1");
    assert!(h.snapshot().items.iter().any(|item| {
        item.id == "user-1"
            && matches!(&item.body, ItemBody::UserMessage { attachments: Some(attachments), .. }
                if attachments.len() == 1 && attachments[0].mime == "image/png")
    }));
    assert!(h.notices().is_empty());
}

#[test]
fn given_point_guard_with_a_session_form_should_return_exact_validated_values() {
    let mut harness = Harness::new(OpenOptions {
        require_exact_resume: true,
        ..options()
    });
    assert_eq!(
        harness.writes[0]["params"]["clientCapabilities"]["elicitation"]["form"],
        json!({})
    );
    harness.send(UserMessage {
        text: "Ask a question".into(),
        ..Default::default()
    });
    harness.feed(json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}));
    harness.feed(json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": SESSION}}));
    harness.feed(json!({
        "jsonrpc": "2.0", "id": "draft-form", "method": "elicitation/create",
        "params": {"mode": "form", "sessionId": SESSION, "message": "Pick a deployment target",
            "requestedSchema": {"type": "object", "required": ["target"], "properties": {
                "target": {"type": "string", "oneOf": [{"const": "qa-exact", "title": "QA"}, {"const": "prod-exact", "title": "Production"}]},
                "note": {"type": "string", "title": "Optional note"}
            }}}
    }));
    let request = harness.conversation.snapshot().requests[0].clone();
    assert_eq!(request.kind, crate::conversation::RequestKind::Question);
    let invalid = Decision {
        answers: [
            ("target".into(), vec!["wrong".into()]),
            ("note".into(), vec!["test note".into()]),
        ]
        .into(),
        ..Default::default()
    };
    assert!(matches!(
        harness.driver.respond(&request.id, &invalid),
        Err(crate::conversation::DriverError::InvalidDecision(_))
    ));
    let valid = Decision {
        answers: [
            ("target".into(), vec!["QA".into()]),
            ("note".into(), vec!["test note".into()]),
        ]
        .into(),
        ..Default::default()
    };
    let effects = harness.driver.respond(&request.id, &valid).unwrap();
    harness.absorb(effects);
    assert_eq!(
        harness.writes.last().unwrap(),
        &json!({
            "jsonrpc": "2.0", "id": "draft-form",
            "result": {"action": "accept", "content": {"target": "qa-exact", "note": "test note"}},
        })
    );
    assert!(harness.conversation.snapshot().requests.is_empty());
}

#[test]
fn given_point_guard_with_an_external_form_should_never_open_it() {
    let mut harness = Harness::new(OpenOptions {
        require_exact_resume: true,
        ..options()
    });
    harness.send(UserMessage {
        text: "Ask a question".into(),
        ..Default::default()
    });
    harness.feed(json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}));
    harness.feed(json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": SESSION}}));
    harness.feed(json!({
        "jsonrpc": "2.0", "id": "external", "method": "elicitation/create",
        "params": {"mode": "url", "sessionId": SESSION, "message": "Open a page", "url": "https://example.net"}
    }));
    assert!(harness.conversation.snapshot().requests.is_empty());
    assert_eq!(harness.writes.last().unwrap()["error"]["code"], -32602);
}

#[test]
fn given_reused_point_guard_rpc_ids_should_reject_stale_approvals_in_the_same_process() {
    let mut harness = Harness::new(OpenOptions {
        require_exact_resume: true,
        ..options()
    });
    let user_message = UserMessage {
        text: "Show the working folder".into(),
        ..Default::default()
    };
    let permission = json!({
        "jsonrpc": "2.0", "id": "approval", "method": "session/request_permission",
        "params": {"sessionId": SESSION, "toolCall": {"toolCallId": "read-folder", "kind": "execute"},
            "options": [{"optionId":"pu:decline","name":"Allow once","kind":"allow_once"}]},
    });
    let decision = Decision {
        option_id: Some("pu:decline".into()),
        ..Default::default()
    };

    harness.send(user_message.clone());
    harness.feed(json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}));
    harness.feed(json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": SESSION}}));
    harness.feed(permission.clone());
    let first = harness.conversation.snapshot().requests[0].id.clone();
    let effects = harness.driver.respond(&first, &decision).unwrap();
    harness.absorb(effects);
    assert_eq!(
        harness.writes.last().unwrap()["result"]["outcome"],
        json!({
            "outcome":"selected","optionId":"pu:decline"
        })
    );
    harness.feed(json!({"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}));

    harness.send(user_message);
    harness.feed(permission);
    let live = &harness.conversation.snapshot().requests[0].id;
    assert_ne!(&first, live);
    assert!(matches!(
        harness.driver.respond(&first, &decision),
        Err(crate::conversation::DriverError::UnknownRequest(_))
    ));
}

const QUESTION: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-question.ndjson");

/// The recorded frame on this 1-based line of a live capture.
fn frame_at(fixture: &str, line: usize) -> Value {
    let value: Value = serde_json::from_str(fixture.lines().nth(line - 1).unwrap()).unwrap();
    value["frame"].clone()
}

#[test]
fn given_a_cold_opencode_service_should_retry_opening_the_session_until_it_is_ready() {
    // given: opencode-question 1–6, where the first session/new meets plugins
    // still activating (the adapter waits 5 s, then fails) and the second works.
    let mut h = Harness::new(options());
    h.feed(frame_at(QUESTION, 2));
    assert_eq!(h.last_write(), &frame_at(QUESTION, 3));

    // when
    h.feed(frame_at(QUESTION, 4));

    // then: the same request is sent again, at once, and the session opens.
    assert_eq!(h.last_write(), &frame_at(QUESTION, 5));
    h.feed(frame_at(QUESTION, 6));
    assert_eq!(
        h.snapshot().thread.native_session_id.as_deref(),
        Some("ses_db161530cffehxSvums3E2ZYYE")
    );
    assert!(!h.driver.broken());
    assert!(h.notices().is_empty(), "{:?}", h.notices());
}

#[test]
fn given_a_service_that_never_becomes_ready_should_give_up_after_a_bounded_number_of_tries() {
    // given
    let mut h = Harness::new(options());
    h.feed(frame_at(QUESTION, 2));

    // when
    let mut opens = 1;
    while h.last_write()["method"] == "session/new" && opens < 20 {
        let id = h.last_write()["id"].clone();
        let writes = h.writes.len();
        h.feed(json!({"jsonrpc":"2.0","id":id,"error":{"code":-32603,
            "message":"Internal error: OpenCode server is unavailable",
            "data":{"errorName":"ServerUnavailable"}}}));
        if h.writes.len() == writes {
            break;
        }
        opens += 1;
    }

    // then
    assert_eq!(opens, 7, "one try and six retries");
    assert!(h.driver.broken());
}

#[test]
fn given_any_other_error_opening_the_session_should_fail_without_retrying() {
    // given
    let mut h = Harness::new(options());
    h.feed(frame_at(QUESTION, 2));
    let writes = h.writes.len();

    // when
    h.feed(json!({"jsonrpc":"2.0","id":2,"error":{"code":-32602,
        "message":"Invalid params: directory mismatch","data":{"errorName":"ACPInvalidRequestError"}}}));

    // then
    assert_eq!(h.writes.len(), writes);
    assert!(h.driver.broken());
}

#[test]
fn given_a_cwd_through_a_symlink_should_open_the_session_in_its_canonical_directory() {
    // given: OpenCode keys snapshots and revert on the directory it is given,
    // and records none for a symlinked path such as macOS's /tmp.
    let dir = tempfile::tempdir().unwrap();
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    let link = dir.path().join("link");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&real, &link).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&real, &link).unwrap();
    let canonical = std::fs::canonicalize(&real).unwrap();
    let canonical = canonical.to_string_lossy();
    let canonical = canonical.trim_start_matches(r"\\?\");

    // when
    let mut h = Harness::new(OpenOptions {
        cwd: link.to_string_lossy().into_owned(),
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));

    // then
    assert_eq!(h.last_write()["method"], "session/new");
    assert_eq!(h.last_write()["params"]["cwd"], canonical);
}

/// opencode-question up to the `elicitation/create` on line 15: opened
/// after the cold-service retry, model set, the message sent.
fn question_asked() -> Harness {
    let mut h = Harness::new(options());
    for line in [2, 4, 6, 7] {
        h.feed(frame_at(QUESTION, line));
    }
    let effects = Driver::set_model(&mut h.driver, "opencode-go/claude-haiku-5-5").unwrap();
    h.absorb(effects);
    assert_eq!(h.last_write(), &frame_at(QUESTION, 9));
    h.feed(frame_at(QUESTION, 10));
    h.send(UserMessage {
        text: "In ONE call to your question tool, ask me two questions: which colour I prefer (options red, blue) and which sizes I want (options small, large; allow picking several). Then reply with one line: my colour and sizes.".into(),
        ..Default::default()
    });
    assert_eq!(h.last_write(), &frame_at(QUESTION, 12));
    for line in [13, 14, 15] {
        h.feed(frame_at(QUESTION, line));
    }
    h
}

#[test]
fn given_any_acp_chat_should_declare_form_questions_so_opencode_asks_them() {
    // given
    let h = Harness::new(options());

    // then
    let init = &h.writes[0];
    assert_eq!(init["method"], "initialize");
    assert_eq!(
        init["params"]["clientCapabilities"]["elicitation"],
        json!({"form": {}})
    );
    assert!(h.driver.capabilities().questions);
}

#[test]
fn given_an_opencode_question_should_ask_each_question_once_with_its_choices_and_an_answer_of_its_own()
 {
    // given: the question tool's call (13, 14) and its elicitation (15).
    let h = question_asked();

    // then: one request, asked once, for both.
    let asked: HashSet<&str> = h
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Request { request } => Some(request.id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(asked.len(), 1, "{asked:?}");
    let [request] = h.snapshot().requests.as_slice() else {
        panic!("{:?}", h.snapshot().requests);
    };
    assert_eq!(request.kind, crate::conversation::RequestKind::Question);
    assert_eq!(request.title, "Questions");
    let questions: Vec<_> = request
        .questions
        .iter()
        .map(|q| {
            (
                q.id.as_str(),
                q.header.as_str(),
                q.question.as_str(),
                q.options
                    .iter()
                    .map(|o| o.label.as_str())
                    .collect::<Vec<_>>(),
                q.multi_select,
                q.allow_custom,
            )
        })
        .collect();
    assert_eq!(
        questions,
        vec![
            (
                "q0",
                "Colour",
                "Which colour do you prefer?",
                vec!["Red", "Blue", "Skip this field"],
                false,
                true
            ),
            (
                "q1",
                "Sizes",
                "Which sizes do you want?",
                vec!["Small", "Large", "Skip this field"],
                true,
                true
            ),
        ]
    );
}

#[test]
fn given_answers_to_an_opencode_question_should_send_them_and_show_the_reply_that_uses_them() {
    // given
    let mut h = question_asked();
    let id = h.snapshot().requests.last().unwrap().id.clone();

    // when
    let decision = Decision {
        answers: [
            ("q0".to_owned(), vec!["Blue".to_owned()]),
            ("q1".to_owned(), vec!["Large".to_owned()]),
        ]
        .into(),
        ..Default::default()
    };
    let effects = h.driver.respond(&id, &decision).unwrap();
    h.absorb(effects);

    // then: exactly the recorded answer, under JSON-RPC id 0.
    assert_eq!(h.last_write(), &frame_at(QUESTION, 17));
    for line in [18, 19, 20, 21] {
        h.feed(frame_at(QUESTION, line));
    }
    assert!(h.snapshot().items.iter().any(|item| matches!(&item.body,
        ItemBody::AssistantMessage { text } if text == "Colour: Blue. Sizes: Large.")));
    assert!(
        h.snapshot()
            .requests
            .iter()
            .all(|r| r.status != crate::conversation::RequestStatus::Pending)
    );
    // The answer stays in the transcript, where the question was.
    let question = h
        .snapshot()
        .items
        .iter()
        .find(|item| item.id == format!("question:{id}"))
        .cloned()
        .expect("the answered question");
    assert!(matches!(question.body,
        ItemBody::Question { outcome: QuestionOutcome::Answered, ref summary, server: None, page: false, .. }
            if summary == "Blue, Large"));
}

#[test]
fn given_a_stopped_turn_with_an_open_question_should_leave_it_cancelled_in_the_transcript() {
    // given
    let mut h = question_asked();
    let id = h.snapshot().requests.last().unwrap().id.clone();

    // when
    let effects = h.driver.interrupt();
    h.absorb(effects);

    // then
    let snapshot = h.snapshot();
    assert!(snapshot.requests.is_empty());
    assert!(
        snapshot
            .items
            .iter()
            .any(|item| item.id == format!("question:{id}")
                && matches!(
                    item.body,
                    ItemBody::Question {
                        outcome: QuestionOutcome::Cancelled,
                        ..
                    }
                ))
    );
}

#[test]
fn given_typed_answers_to_an_opencode_question_should_send_them_as_its_own_answer() {
    // given
    let mut h = question_asked();
    let id = h.snapshot().requests.last().unwrap().id.clone();

    // when
    let decision = Decision {
        answers: [
            ("q0".to_owned(), vec!["green".to_owned()]),
            (
                "q1".to_owned(),
                vec!["Small".to_owned(), "medium".to_owned()],
            ),
        ]
        .into(),
        ..Default::default()
    };
    let effects = h.driver.respond(&id, &decision).unwrap();
    h.absorb(effects);

    // then: OpenCode takes a non-empty `q{i}_custom` over the choice.
    assert_eq!(
        h.last_write()["result"],
        json!({"action": "accept", "content": {
            "q0_custom": "green", "q1": ["Small"], "q1_custom": "medium",
        }})
    );
}

#[test]
fn given_a_skipped_opencode_question_should_leave_it_out_of_the_answer() {
    // given
    let mut h = question_asked();
    let id = h.snapshot().requests.last().unwrap().id.clone();

    // when
    let decision = Decision {
        answers: [
            ("q0".to_owned(), vec!["Red".to_owned()]),
            ("q1".to_owned(), vec!["Skip this field".to_owned()]),
        ]
        .into(),
        ..Default::default()
    };
    let effects = h.driver.respond(&id, &decision).unwrap();
    h.absorb(effects);

    // then
    assert_eq!(
        h.last_write()["result"],
        json!({"action": "accept", "content": {"q0": "Red"}})
    );
}

#[test]
fn given_an_agent_that_lists_sessions_should_offer_the_list_sessions_action() {
    // given
    let mut h = Harness::new(options());
    assert!(!h.driver.capabilities().list_sessions);
    let initialize = h.last_write()["id"].clone();

    // when
    h.feed(json!({"jsonrpc":"2.0","id":initialize,"result":{
        "protocolVersion":1,"agentCapabilities":{"loadSession":true,"sessionCapabilities":{"list":{}}}
    }}));

    // then
    assert!(h.driver.capabilities().list_sessions);
}

#[test]
fn given_a_session_list_should_report_each_sessions_title_and_last_update() {
    // given: an agent that lists sessions
    let mut h = Harness::new(options());
    let initialize = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc":"2.0","id":initialize,"result":{
        "protocolVersion":1,"agentCapabilities":{"loadSession":true,"sessionCapabilities":{"list":{}}}
    }}));
    let effects = h.driver.list_sessions("list-1".into()).unwrap();
    let request = effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == "session/list" => Some(frame.clone()),
            _ => None,
        })
        .unwrap();

    // when: one session carries `updatedAt`, one does not
    let effects = h.driver.handle(&json!({"jsonrpc":"2.0","id":request["id"],"result":{"sessions":[
        {"sessionId":"ses_1","cwd":"/work","title":"Fix the bug","updatedAt":"2026-12-07T04:46:21.159Z"},
        {"sessionId":"ses_2","cwd":"/work","title":"Older"}
    ]}}));

    // then
    let sessions = effects
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeSessions { result, .. } => Some(result.unwrap()),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        sessions,
        [
            NativeSession {
                id: "ses_1".into(),
                cwd: "/work".into(),
                label: "Fix the bug".into(),
                updated_at_ms: Some(1_796_618_781_159),
                created_at_ms: None,
            },
            NativeSession {
                id: "ses_2".into(),
                cwd: "/work".into(),
                label: "Older".into(),
                updated_at_ms: None,
                created_at_ms: None,
            },
        ]
    );
}

#[test]
fn given_an_agent_without_session_listing_should_not_offer_the_list_sessions_action() {
    let mut h = Harness::new(options());
    let initialize = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc":"2.0","id":initialize,"result":{
        "protocolVersion":1,"agentCapabilities":{"loadSession":true}
    }}));
    assert!(!h.driver.capabilities().list_sessions);
}

const SUBAGENT: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-subagent.ndjson");
const SUBAGENT_NO_OPT_IN: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-subagent-no-opt-in.ndjson");

/// Fold a parity capture (2026-12-07) through a fresh driver: every frame
/// the agent sent, and the person's `send` and `set_model` / `set_effort`
/// calls. What the driver writes is not compared: those captures were made
/// by a client that sends requests in its own order.
fn fold(fixture: &str) -> Harness {
    fold_to(fixture, usize::MAX)
}

/// [`fold`] up to and including this 1-based line.
fn fold_to(fixture: &str, last: usize) -> Harness {
    let mut h = Harness::new(options());
    for line in fixture.lines().take(last) {
        let line: Value = serde_json::from_str(line).unwrap();
        match line["call"].as_str() {
            Some("send") => h.send(UserMessage {
                text: line["text"].as_str().unwrap().to_owned(),
                ..Default::default()
            }),
            Some("set_model") => {
                let effects =
                    Driver::set_model(&mut h.driver, line["model"].as_str().unwrap()).unwrap();
                h.absorb(effects);
            }
            Some("set_effort") => {
                let effects =
                    Driver::set_effort(&mut h.driver, line["effort"].as_str().unwrap()).unwrap();
                h.absorb(effects);
            }
            Some("interrupt") => {
                let effects = Driver::interrupt(&mut h.driver);
                h.absorb(effects);
            }
            Some(_) => {}
            None if line["dir"] == "in" => h.feed(line["frame"].clone()),
            None => {}
        }
    }
    h
}

fn item<'a>(h: &'a Harness, id: &str) -> &'a crate::conversation::Item {
    h.snapshot()
        .items
        .iter()
        .find(|item| item.id == id)
        .unwrap_or_else(|| panic!("no item {id}"))
}

fn top_level_replies(h: &Harness) -> Vec<String> {
    h.snapshot()
        .items
        .iter()
        .filter(|item| item.parent_item_id.is_none())
        .filter_map(|item| match &item.body {
            ItemBody::AssistantMessage { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn given_any_acp_chat_should_ask_for_opencode_child_session_updates() {
    let h = Harness::new(options());
    assert_eq!(
        h.writes[0]["params"]["clientCapabilities"]["_meta"]["opencode/child-session-updates"],
        true
    );
}

#[test]
fn given_an_opencode_subagent_with_child_updates_should_show_it_as_a_subagent_with_its_own_items() {
    // given / when
    let h = fold(SUBAGENT);

    // then
    let parent = "toolu_01TU1xCpUqsYAk6j5T3msa2K";
    assert_subagent(
        &h,
        parent,
        "ses_db15f6cb9ffeDfASjKDwI7IFxo:toolu_013HWUKHSM5f1HLEXm8L5VWy",
    );
}

#[test]
fn given_an_opencode_subagent_without_child_updates_should_still_keep_its_output_out_of_the_reply()
{
    // given / when: child frames arrive as the parent's own session/update.
    let h = fold(SUBAGENT_NO_OPT_IN);

    // then
    assert_subagent(
        &h,
        "toolu_01EaB38DeRocG1N5cYsvXqNP",
        "ses_db1238a61ffe2HNOuG1XbjfGvk:toolu_01Xo8rHTDoKERUduc6aVNwgU",
    );
}

fn assert_subagent(h: &Harness, parent: &str, child_tool: &str) {
    let card = item(h, parent);
    assert_eq!(card.status, ItemStatus::Completed);
    match &card.body {
        ItemBody::Subagent {
            title,
            agent,
            progress,
            ..
        } => {
            assert_eq!(title, "Read README first line");
            assert_eq!(agent.as_deref(), Some("general"));
            let progress = progress.as_ref().expect("live progress");
            assert_eq!(progress.tool_uses, Some(1));
            assert_eq!(progress.last_tool.as_deref(), Some("read"));
        }
        other => panic!("not a subagent: {other:?}"),
    }
    let tool = item(h, child_tool);
    assert_eq!(tool.parent_item_id.as_deref(), Some(parent));
    assert_eq!(tool.status, ItemStatus::Completed);
    let child_replies: Vec<_> = h
        .snapshot()
        .items
        .iter()
        .filter(|item| item.parent_item_id.as_deref() == Some(parent))
        .filter_map(|item| match &item.body {
            ItemBody::AssistantMessage { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(child_replies, vec!["# Demo"]);
    assert_eq!(top_level_replies(h), vec!["# Demo".to_owned()]);
    assert_eq!(
        h.snapshot().turn.as_ref().unwrap().status,
        TurnStatus::Completed
    );
}

#[test]
fn given_a_subagent_inside_a_subagent_should_nest_it_under_the_inner_tool_call() {
    // given: a running turn with a subagent tool (synthetic, after the
    // opencode-subagent shapes; opencode-subagent-nested has the live run).
    let mut h = Harness::open(options(), opencode_2_1_3(), json!({}));
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    let subagent = |id: &str, description: &str| {
        json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "name": "subagent",
            "kind": "think", "status": "in_progress",
            "rawInput": {"agent": "general", "description": description, "prompt": "p"}})
    };
    h.update(subagent("outer", "Outer"));
    let child = |id: &str, parent: &str, depth: u8, title: &str, update: Value| {
        json!({"jsonrpc": "2.0", "method": "opencode/session/child_update", "params": {
            "rootSessionId": SESSION, "childSessionId": id, "parentSessionId": parent,
            "depth": depth, "title": title, "type": "update", "update": update}})
    };

    // when
    h.feed(child("c1", SESSION, 1, "Outer", {
        let mut inner = subagent("c1:inner", "Inner");
        inner["_meta"] = json!({"opencode/child-session": {"id": "c1"}});
        inner
    }));
    h.feed(child(
        "c2",
        "c1",
        2,
        "Inner",
        json!({
        "sessionUpdate": "agent_message_chunk", "messageId": "m2",
        "content": {"type": "text", "text": "deep"}}),
    ));

    // then
    assert_eq!(
        item(&h, "c1:inner").parent_item_id.as_deref(),
        Some("outer")
    );
    assert_eq!(
        item(&h, "msg:m2").parent_item_id.as_deref(),
        Some("c1:inner")
    );
    assert!(top_level_replies(&h).is_empty());
}

const NESTED: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-subagent-nested.ndjson");

#[test]
fn given_opencode_running_a_subagent_inside_a_subagent_should_nest_each_under_its_own_call() {
    // given: opencode-subagent-nested, OpenCode 2.1.3 with
    // `experimental.subagent_depth: 2` (MOCK PROVIDER): the turn's subagent
    // runs a subagent of its own, whose updates come at depth 2 with the
    // first child as their parent session.
    let frames: Vec<Value> = NESTED
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["frame"].clone())
        .collect();
    let first = |f: &dyn Fn(&Value) -> bool| frames.iter().find(|v| f(v)).unwrap().clone();
    let outer = first(&|v| v["params"]["update"]["sessionUpdate"] == "tool_call")["params"]
        ["update"]["toolCallId"]
        .as_str()
        .unwrap()
        .to_owned();
    let inner = first(&|v| {
        v["params"]["update"]["sessionUpdate"] == "tool_call" && v["params"]["depth"] == 1
    })["params"]["update"]["toolCallId"]
        .as_str()
        .unwrap()
        .to_owned();
    let deepest = first(&|v| {
        v["params"]["depth"] == 2 && v["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    })["params"]["update"]["messageId"]
        .as_str()
        .unwrap()
        .to_owned();
    let middle = first(&|v| {
        v["params"]["depth"] == 1 && v["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    })["params"]["update"]["messageId"]
        .as_str()
        .unwrap()
        .to_owned();

    // when
    let h = fold(NESTED);

    // then: the inner call sits in the outer card, the deepest reply in the
    // inner card, and only the turn's own reply is top level.
    assert_eq!(
        item(&h, &inner).parent_item_id.as_deref(),
        Some(outer.as_str())
    );
    let deepest = item(&h, &format!("msg:{deepest}"));
    assert_eq!(deepest.parent_item_id.as_deref(), Some(inner.as_str()));
    assert!(matches!(&deepest.body, ItemBody::AssistantMessage { text } if text == "leaf"));
    assert_eq!(
        item(&h, &format!("msg:{middle}")).parent_item_id.as_deref(),
        Some(outer.as_str())
    );
    assert_eq!(
        top_level_replies(&h),
        vec!["outer said: inner said leaf".to_owned()]
    );
}

const RETRY: &str = include_str!("../../tests/fixtures/conversation/live/opencode-retry.ndjson");
const ERRORS: &str = include_str!("../../tests/fixtures/conversation/live/opencode-errors.ndjson");

#[test]
fn given_opencode_retrying_an_overloaded_provider_should_show_it_until_the_next_try() {
    // given / when: opencode-retry 13, `_meta["opencode/retry"]` after a 503.
    let h = fold_to(RETRY, 13);

    // then
    let activity = h.snapshot().session.activity.clone().expect("retrying");
    assert_eq!(activity.kind, crate::conversation::ActivityKind::Overloaded);
    assert_eq!(
        activity.message,
        "The server is overloaded. Please try again later."
    );
    assert_eq!(activity.attempt, Some(2));
    assert_eq!(
        activity.next_retry_at_ms,
        Some(
            chrono::DateTime::parse_from_rfc3339("2026-12-07T04:41:44.546Z")
                .unwrap()
                .timestamp_millis()
        )
    );
    assert!(activity.since_ms > 0);
    assert!(h.snapshot().turn.as_ref().unwrap().acknowledged);

    // when: line 14 clears it when the next step starts.
    let h = fold_to(RETRY, 14);

    // then
    assert_eq!(h.snapshot().session.activity, None);
}

const RETRY_CANCEL: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-retry-cancel.ndjson");

#[test]
fn given_a_turn_stopped_while_opencode_waits_to_retry_should_clear_the_retry() {
    // given: opencode-retry-cancel, the stop (14) during a retry wait.
    let h = fold_to(RETRY_CANCEL, 13);
    assert!(h.snapshot().session.activity.is_some(), "retrying");

    // when: OpenCode's cancelled reply still carries the retry (16).
    assert!(!frame_at(RETRY_CANCEL, 16)["result"]["_meta"]["opencode/retry"].is_null());
    let h = fold_to(RETRY_CANCEL, 16);

    // then
    assert_eq!(h.snapshot().session.activity, None);
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Interrupted);

    // and the next turn retries and replies on its own (17–25).
    let h = fold(RETRY_CANCEL);
    assert_eq!(h.snapshot().session.activity, None);
    assert_eq!(
        h.snapshot().turn.as_ref().unwrap().status,
        TurnStatus::Completed
    );
}

#[test]
fn given_opencode_retries_then_a_reply_should_end_the_turn_with_no_activity_left() {
    let h = fold_to(RETRY, 19);
    assert_eq!(h.snapshot().session.activity, None);
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Completed);
    assert_eq!(top_level_replies(&h), vec!["ok".to_owned()]);
}

#[test]
fn given_a_provider_that_refuses_the_key_should_fail_the_turn_as_not_signed_in() {
    // given / when: opencode-retry 22, a 401 from the provider.
    let h = fold(RETRY);

    // then
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Failed);
    assert_eq!(turn.failure, Some(FailureKind::Auth));
}

#[test]
fn given_a_provider_error_should_fail_the_turn_with_the_providers_own_message() {
    // given / when: opencode-errors 14, errorName provider.invalid-request.
    let h = fold_to(ERRORS, 14);

    // then
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Failed);
    assert_eq!(turn.failure, Some(FailureKind::Other));
    assert_eq!(
        turn.error.as_deref(),
        Some("This model's maximum context length is 100 tokens.")
    );
}

const QUOTA: &str = include_str!("../../tests/fixtures/conversation/live/opencode-quota.ndjson");

#[test]
fn given_a_provider_quota_error_should_fail_the_turn_as_a_usage_limit() {
    // given / when: opencode-quota 16, after a turn that replied, a provider's `insufficient_quota`
    // (MOCK PROVIDER) as OpenCode 2.1.3 reports it, `provider.quota`.
    let h = fold_to(QUOTA, 16);

    // then
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.status, TurnStatus::Failed);
    assert_eq!(turn.failure, Some(FailureKind::UsageLimit));
    assert_eq!(
        turn.error.as_deref(),
        Some("You exceeded your current quota, please check your plan and billing details.")
    );
}

#[test]
fn given_free_usage_used_up_should_fail_the_turn_as_a_usage_limit_with_opencodes_advice() {
    // given / when: opencode-quota 19, a `FreeUsageLimitError` body
    // (MOCK PROVIDER), which OpenCode 2.1.3 reports as `provider.free-limit`
    // with its own message.
    let h = fold(QUOTA);

    // then
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.failure, Some(FailureKind::UsageLimit));
    assert_eq!(
        turn.error.as_deref(),
        Some(
            "Free usage limit reached. Connect a provider or subscribe to OpenCode Go to keep \
             going, or switch models."
        )
    );
}

const SESSIONS: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-sessions.ndjson");

fn compaction_item<'a>(
    h: &'a Harness,
    id: &str,
) -> (&'a crate::conversation::Item, Option<&'a str>) {
    let item = item(h, id);
    match &item.body {
        ItemBody::Compaction { summary, .. } => (item, summary.as_deref()),
        other => panic!("not a compaction: {other:?}"),
    }
}

#[test]
fn given_any_acp_chat_should_ask_for_compaction_progress_and_summaries() {
    let h = Harness::new(options());
    assert_eq!(
        h.writes[0]["params"]["clientCapabilities"]["session"],
        json!({"compaction": {}, "configOptions": {"boolean": {}}})
    );
}

#[test]
fn given_opencode_compacting_should_show_it_running_then_its_summary() {
    // given / when: opencode-sessions 22, `compaction_update in_progress`.
    let h = fold_to(SESSIONS, 22);

    // then
    let id = "compaction:msg_24ed2ed98001PNpY61S46BPJVC";
    let (item, summary) = compaction_item(&h, id);
    assert_eq!(item.status, ItemStatus::Running);
    assert_eq!(summary, None);
    let activity = h.snapshot().session.activity.clone().expect("compacting");
    assert_eq!(activity.kind, crate::conversation::ActivityKind::Compacting);

    // when: the summary streams (23–29) and the compaction ends (30–31).
    let h = fold_to(SESSIONS, 31);

    // then
    let (item, summary) = compaction_item(&h, id);
    assert_eq!(item.status, ItemStatus::Completed);
    let summary = summary.expect("a summary");
    assert!(summary.starts_with("## Objective"), "{summary}");
    let streamed: String = SESSIONS
        .lines()
        .skip(22)
        .take(7)
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            v["frame"]["params"]["update"]["content"]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(summary, streamed);
    assert_eq!(h.snapshot().session.activity, None);
    assert_eq!(
        h.snapshot().turn.as_ref().unwrap().status,
        TurnStatus::Completed
    );
}

#[test]
fn given_a_compaction_that_fails_should_say_why() {
    // given / when: opencode-errors 10–13, automatic compaction after a
    // context overflow whose summary OpenCode rejects.
    let h = fold_to(ERRORS, 13);

    // then
    let (item, _) = compaction_item(&h, "compaction:msg_24ed5951f001J9Hl0xXz4I9wDr");
    assert_eq!(item.status, ItemStatus::Failed);
    assert_eq!(h.snapshot().session.activity, None);
    assert!(
        h.notices()
            .iter()
            .any(|n| n.contains("Compaction summary did not match the required template")),
        "{:?}",
        h.notices()
    );
}

#[test]
fn given_several_opencode_turns_should_add_their_tokens_up_to_the_session_total() {
    // given: opencode-sessions 19, a turn on glm-5.3-flash at effort high.
    let mut h = fold_to(SESSIONS, 19);
    let first = TokenCounts {
        input_tokens: 18681,
        output_tokens: 3,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 12,
    };
    let usage = h.snapshot().session.usage.clone().unwrap();
    assert_eq!(usage.last, Some(first));
    assert_eq!(usage.total, Some(first));

    // when: a second turn (the shape of opencode-question 21).
    h.send(UserMessage {
        text: "again".into(),
        ..Default::default()
    });
    h.reply("two");
    h.answer(
        json!({"stopReason": "end_turn", "usage": {"inputTokens": 6, "outputTokens": 214,
        "totalTokens": 58192, "cachedReadTokens": 57575, "cachedWriteTokens": 397}, "_meta": {}}),
    );

    // then
    let usage = h.snapshot().session.usage.clone().unwrap();
    assert_eq!(usage.last.unwrap().output_tokens, 214);
    assert_eq!(
        usage.total,
        Some(TokenCounts {
            input_tokens: 18687,
            output_tokens: 217,
            cache_read_tokens: 57575,
            cache_write_tokens: 397,
            reasoning_tokens: 12,
        })
    );
    let turn = h.snapshot().turn.as_ref().unwrap();
    assert_eq!(turn.usage.as_ref().unwrap().total, usage.total);
}

#[test]
fn given_opencode_model_switches_should_keep_the_effort_list_and_choice_to_the_new_model() {
    let efforts = |h: &Harness| {
        let s = &h.snapshot().session;
        (
            s.efforts.iter().map(|e| e.id.clone()).collect::<Vec<_>>(),
            s.current_effort.clone(),
            h.driver.capabilities().set_effort,
        )
    };
    let all = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();

    // glm-5.3-flash at high (opencode-sessions 13).
    assert_eq!(
        efforts(&fold_to(SESSIONS, 13)),
        (
            all(&["low", "high", "max", "default"]),
            Some("high".into()),
            true
        )
    );
    // To haiku: its own list, back to `default` (34).
    assert_eq!(
        efforts(&fold_to(SESSIONS, 34)),
        (
            all(&["none", "low", "medium", "high", "xhigh", "max", "default"]),
            Some("default".into()),
            true
        )
    );
    // To MiniMax-M4, which has no variants: no effort at all (37).
    assert_eq!(efforts(&fold_to(SESSIONS, 37)), (Vec::new(), None, false));
    // Back to glm and up to max, then to haiku: max is valid there too, but
    // OpenCode resets it, and the chat shows what OpenCode chose (43, 46).
    assert_eq!(efforts(&fold_to(SESSIONS, 43)).1, Some("max".into()));
    assert_eq!(efforts(&fold_to(SESSIONS, 46)).1, Some("default".into()));
}

#[test]
fn given_an_effort_the_model_does_not_offer_should_warn_and_keep_the_current_one() {
    // given / when: opencode-sessions 47–49, `effort not found: bogus`.
    let h = fold_to(SESSIONS, 49);

    // then
    assert_eq!(
        h.snapshot().session.current_effort.as_deref(),
        Some("default")
    );
    assert!(
        h.notices()
            .iter()
            .any(|n| n.contains("effort not found: bogus")),
        "{:?}",
        h.notices()
    );
}

/// OpenCode 2.1.3 as it introduces itself (opencode-question line 2).
fn opencode_2_1_3() -> Value {
    frame_at(QUESTION, 2)["result"].clone()
}

#[test]
fn given_opencode_should_step_through_its_agents_with_shift_tab_in_the_listed_order() {
    // given / when: opencode-question 6, modes build and plan.
    let h = fold_to(QUESTION, 6);

    // then
    assert_eq!(
        h.snapshot().session.mode_cycle,
        vec!["build".to_owned(), "plan".to_owned()]
    );
}

#[test]
fn given_another_acp_agent_should_leave_shift_tab_and_opencodes_own_meta_alone() {
    // given: an agent that is not OpenCode, with modes.
    let mut h = Harness::open(
        options(),
        opencode_agent(),
        config_session("a/one", "build", "default"),
    );
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });

    // when: frames carrying OpenCode's keys.
    h.update(
        json!({"sessionUpdate": "agent_message_chunk", "messageId": "m1",
        "content": {"type": "text", "text": "hi"},
        "_meta": {"opencode/child-session": {"id": "c", "parentID": SESSION}}}),
    );
    h.update(json!({"sessionUpdate": "session_info_update",
        "_meta": {"opencode/retry": {"attempt": 2, "error": {"message": "busy"}}}}));
    h.feed(
        json!({"jsonrpc": "2.0", "method": "opencode/session/child_update", "params": {
        "rootSessionId": SESSION, "childSessionId": "c", "parentSessionId": SESSION,
        "type": "update", "update": {"sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": "child"}}}}),
    );

    // then
    assert!(h.snapshot().session.mode_cycle.is_empty());
    assert_eq!(h.snapshot().session.activity, None);
    assert_eq!(top_level_replies(&h), vec!["hi".to_owned()]);
}

const TITLE: &str = include_str!("../../tests/fixtures/conversation/live/opencode-title.ndjson");

/// The OpenCode session listed in opencode-title at this 1-based line,
/// renamed to the harness session.
fn listed_session(line: usize) -> Value {
    let mut listed = frame_at(TITLE, line)["result"]["sessions"][0].clone();
    listed["sessionId"] = json!(SESSION);
    listed
}

/// An OpenCode 2.1.3 chat that has finished one turn. The lookup sent with
/// its message answered OpenCode's placeholder before the turn ended, so the
/// one after the turn (`title-2`) is its own and still unanswered.
fn opencode_after_a_turn() -> Harness {
    let mut h = Harness::open(options(), opencode_2_1_3(), json!({}));
    h.send(UserMessage {
        text: "Reply with the single word: pong".into(),
        ..Default::default()
    });
    h.reply("pong");
    answer_title_lookup(&mut h, vec![listed_session(19)]);
    assert_eq!(h.lookups.len(), 1, "no lookup is owed before the turn ends");
    h.feed(json!({"jsonrpc": "2.0", "id": h.writes.iter().rev()
        .find(|w| w["method"] == "session/prompt").unwrap()["id"], "result": {"stopReason": "end_turn"}}));
    h
}

fn answer_title_lookup(h: &mut Harness, sessions: Vec<Value>) {
    let id = h.lookups.last().expect("a title lookup")["id"].clone();
    h.feed(json!({"jsonrpc": "2.0", "id": id, "result": {"sessions": sessions}}));
}

#[test]
fn given_an_opencode_turn_that_ends_should_look_up_the_session_title() {
    // given / when
    let h = opencode_after_a_turn();

    // then: OpenCode names a session only in `session/list` (opencode-title
    // 18). The end of the turn starts a lookup of its own after the one sent
    // with the message.
    assert_eq!(
        h.lookups,
        vec![
            json!({"jsonrpc": "2.0", "id": "title-1", "method": "session/list",
                    "params": {"cwd": "/work"}}),
            json!({"jsonrpc": "2.0", "id": "title-2", "method": "session/list",
                    "params": {"cwd": "/work"}}),
        ]
    );
}

#[test]
fn given_the_placeholder_title_should_show_no_title_and_look_again_with_the_next_message() {
    // given: opencode-title 19, still "New session - <time>" as the turn ends.
    let mut h = opencode_after_a_turn();

    // when
    answer_title_lookup(&mut h, vec![listed_session(19)]);

    // then
    assert_eq!(h.snapshot().session.title, None);
    assert_eq!(h.lookups.len(), 2);

    // when: the next message.
    h.send(UserMessage {
        text: "again".into(),
        ..Default::default()
    });

    // then
    assert_eq!(h.lookups.len(), 3);
    assert_eq!(h.lookups[2]["id"], "title-3");
}

#[test]
fn given_a_generated_title_should_show_it_and_stop_looking() {
    // given: opencode-title 22, the title OpenCode generated after the turn.
    let mut h = opencode_after_a_turn();

    // when
    answer_title_lookup(
        &mut h,
        vec![
            json!({"sessionId": "other", "cwd": "/work", "title": "Someone else"}),
            listed_session(22),
        ],
    );
    h.send(UserMessage {
        text: "again".into(),
        ..Default::default()
    });

    // then
    assert_eq!(
        h.snapshot().session.title.as_deref(),
        Some("Pong response request")
    );
    assert_eq!(h.lookups.len(), 2);
}

#[test]
fn given_a_lookup_in_flight_should_not_ask_twice() {
    // given: the lookup after the turn is unanswered.
    let mut h = opencode_after_a_turn();

    // when
    h.send(UserMessage {
        text: "again".into(),
        ..Default::default()
    });

    // then
    assert_eq!(h.lookups.len(), 2);
}

#[test]
fn given_a_failed_title_lookup_should_look_again_later_without_a_notice() {
    // given
    let mut h = opencode_after_a_turn();
    let id = h.lookups[1]["id"].clone();

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32603, "message": "boom"}}));
    h.send(UserMessage {
        text: "again".into(),
        ..Default::default()
    });

    // then
    assert!(h.notices().is_empty());
    assert_eq!(h.lookups.len(), 3);
}

#[test]
fn given_another_acp_agent_should_never_look_up_a_title() {
    // given: an agent that lists sessions and is not OpenCode.
    let mut h = Harness::open(
        options(),
        json!({"protocolVersion": 1, "agentCapabilities": {"sessionCapabilities": {"list": {}}}}),
        json!({}),
    );

    // when
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    h.answer(json!({"stopReason": "end_turn"}));

    // then
    assert!(h.lookups.is_empty());
}

#[test]
fn given_a_reopened_opencode_session_should_show_the_title_it_already_has() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some(SESSION.into()),
        require_exact_resume: true,
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_2_1_3()}));
    assert_eq!(h.last_write()["method"], "session/load");

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": {}}));
    answer_title_lookup(&mut h, vec![listed_session(22)]);

    // then
    assert_eq!(
        h.snapshot().session.title.as_deref(),
        Some("Pong response request")
    );
}

const FORK: &str = include_str!("../../tests/fixtures/conversation/live/opencode-fork.ndjson");

#[test]
fn given_an_agent_that_forks_and_loads_sessions_should_offer_fork() {
    // given / when: opencode-fork 2, `sessionCapabilities.fork`.
    let h = Harness::open(options(), frame_at(FORK, 2)["result"].clone(), json!({}));

    // then
    assert!(h.driver.capabilities().fork);
    let other = Harness::open(options(), opencode_agent(), json!({}));
    assert!(!other.driver.capabilities().fork);
}

#[test]
fn given_a_fork_action_should_ask_the_host_for_a_chat_on_a_copy_of_this_session() {
    // given
    let mut h = Harness::open(options(), frame_at(FORK, 2)["result"].clone(), json!({}));
    let written = h.writes.len();

    // when
    let effects = Driver::action(
        &mut h.driver,
        ActionToken(7),
        &ConversationAction::Fork { at_item_id: None },
    )
    .unwrap();

    // then: the copy is made by the new chat's driver, not this one.
    assert_eq!(
        effects,
        vec![Effect::ActionResult {
            token: ActionToken(7),
            result: Ok(ActionReply::Spawn(SessionOrigin::Fork {
                session_id: SESSION.into(),
                native_at: None,
            })),
        }]
    );
    assert_eq!(h.writes.len(), written);
}

#[test]
fn given_a_fork_from_a_message_should_refuse_it_because_acp_forks_whole_sessions() {
    // given
    let mut h = Harness::open(options(), frame_at(FORK, 2)["result"].clone(), json!({}));

    // when
    let refused = Driver::action(
        &mut h.driver,
        ActionToken(1),
        &ConversationAction::Fork {
            at_item_id: Some("user-1".into()),
        },
    );

    // then
    assert!(matches!(refused, Err(DriverError::Unsupported(_))));
}

/// A chat opened as a fork of the opencode-fork session, through its
/// `session/fork` answer (opencode-fork 15).
fn forked() -> (Harness, Vec<Effect>) {
    let origin = frame_at(FORK, 14)["params"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut h = Harness::new(OpenOptions {
        resume: Some(origin.clone()),
        fork: Some(SessionOrigin::Fork {
            session_id: origin,
            native_at: None,
        }),
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": frame_at(FORK, 2)["result"]}));
    let mut fork = frame_at(FORK, 15);
    fork["id"] = h.last_write()["id"].clone();
    h.feed(fork);
    let load = h.last_write()["id"].clone();
    for line in 17..=19 {
        h.feed(frame_at(FORK, line));
    }
    let mut loaded = frame_at(FORK, 20);
    loaded["id"] = load;
    let effects = h.driver.handle(&loaded);
    h.absorb(effects.clone());
    (h, effects)
}

#[test]
fn given_a_fork_to_open_should_copy_the_session_and_load_the_copy_with_its_history() {
    // given / when
    let (h, effects) = forked();

    // then: opencode-fork 14 and 16.
    for (written, line) in [(&h.writes[1], 14), (&h.writes[2], 16)] {
        let recorded = frame_at(FORK, line);
        assert_eq!(written["method"], recorded["method"]);
        assert_eq!(written["params"], recorded["params"]);
    }
    let history = effects
        .iter()
        .find_map(|e| match e {
            Effect::NativeHistory { items, .. } => Some(items.clone()),
            _ => None,
        })
        .expect("the copy's history");
    let bodies: Vec<_> = history
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::UserMessage { text, .. } | ItemBody::AssistantMessage { text } => {
                Some(text.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        bodies,
        vec![
            "Remember the word: walnut. Reply with OK.".to_owned(),
            "OK".to_owned()
        ]
    );
    assert_eq!(
        h.snapshot().thread.native_session_id.as_deref(),
        Some("ses_db10dce20ffeFb8E9Ae91F7v2o")
    );
    assert!(h.driver.session_opened());
}

#[test]
fn given_a_failed_fork_should_fail_to_open_with_the_agents_reason() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("ses-old".into()),
        fork: Some(SessionOrigin::Fork {
            session_id: "ses-old".into(),
            native_at: None,
        }),
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": frame_at(FORK, 2)["result"]}));

    // when
    let id = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32603, "message": "Session not found"}}));

    // then
    assert!(h.driver.broken());
    assert!(
        h.notices()
            .iter()
            .any(|n| n.contains("could not copy") && n.contains("Session not found")),
        "{:?}",
        h.notices()
    );
}

const TOOLS: &str = include_str!("../../tests/fixtures/conversation/acp-opencode-tools.ndjson");

/// The file OpenCode 1.19.6 wrote in acp-opencode-tools (17-19), its
/// `rawOutput.metadata.diagnostics` replaced by `diagnostics`.
fn written_with(diagnostics: Value) -> Vec<FileChange> {
    let mut h = Harness::open(options(), opencode_agent(), json!({}));
    h.send(UserMessage {
        text: "write".into(),
        ..Default::default()
    });
    for line in [17, 18, 19] {
        let mut update = frame_at(TOOLS, line)["params"]["update"].clone();
        if line == 19 {
            update["rawOutput"]["metadata"]["diagnostics"] = diagnostics.clone();
        }
        h.update(update);
    }
    h.snapshot()
        .items
        .iter()
        .find_map(|i| match &i.body {
            ItemBody::FileChange { changes } => Some(changes.clone()),
            _ => None,
        })
        .expect("a file change")
}

#[test]
fn given_lsp_diagnostics_after_an_opencode_edit_should_show_the_ones_for_that_file() {
    // given: OpenCode 1.19.6's shape as recorded in
    // opencode-1196-lsp-diagnostics (LSP diagnostics by absolute path, 0-based
    // positions), with every severity 1-4; 2.1.3 sends none.
    let diagnostics = json!({
        "/work/note.txt": [
            {"range": {"start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 5}},
             "severity": 1, "message": "Expected ';'", "source": "typescript"},
            {"range": {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 3}},
             "severity": 2, "message": "'x' is declared but never used."},
            {"range": {"start": {"line": 3, "character": 0}, "end": {"line": 3, "character": 1}},
             "severity": 3, "message": "info"},
            {"range": {"start": {"line": 4, "character": 0}, "end": {"line": 4, "character": 1}},
             "severity": 4, "message": "hint"},
        ],
        "/work/other.ts": [
            {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
             "severity": 1, "message": "elsewhere"},
        ],
    });

    // when
    let changes = written_with(diagnostics);

    // then
    assert_eq!(changes.len(), 1);
    assert_eq!(
        changes[0].diagnostics,
        vec![
            Diagnostic {
                severity: DiagnosticSeverity::Error,
                message: "Expected ';'".into(),
                line: Some(1),
                column: Some(5),
                source: Some("typescript".into()),
            },
            Diagnostic {
                severity: DiagnosticSeverity::Warning,
                message: "'x' is declared but never used.".into(),
                line: Some(3),
                column: Some(1),
                source: None,
            },
            Diagnostic {
                severity: DiagnosticSeverity::Info,
                message: "info".into(),
                line: Some(4),
                column: Some(1),
                source: None,
            },
            Diagnostic {
                severity: DiagnosticSeverity::Hint,
                message: "hint".into(),
                line: Some(5),
                column: Some(1),
                source: None,
            },
        ]
    );
}

#[test]
fn given_no_lsp_diagnostics_after_an_opencode_edit_should_show_none() {
    // given / when: acp-opencode-tools 19 as recorded, `"diagnostics": {}`.
    let changes = written_with(json!({}));

    // then
    assert!(changes[0].diagnostics.is_empty());
}

const LSP_DIAGNOSTICS: &str =
    include_str!("../../tests/fixtures/conversation/live/opencode-1196-lsp-diagnostics.ndjson");

/// Each file change the fixture leaves, by path.
fn file_changes(h: &Harness) -> Vec<FileChange> {
    h.snapshot()
        .items
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::FileChange { changes } => Some(changes.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

#[test]
fn given_opencode_1_19_6_with_lsp_on_should_show_the_type_error_its_edit_made() {
    // given: opencode-1196-lsp-diagnostics, a TypeScript project with
    // `"lsp": true`. The first edit makes a type error in src/math.ts (15);
    // the second edits src/other.ts, and its diagnostics still carry
    // math.ts's error next to other.ts's empty list (19).
    let recorded =
        &frame_at(LSP_DIAGNOSTICS, 19)["params"]["update"]["rawOutput"]["metadata"]["diagnostics"];
    assert_eq!(recorded["/work/src/other.ts"], json!([]));
    assert_eq!(recorded["/work/src/math.ts"].as_array().unwrap().len(), 1);

    // when
    let h = fold(LSP_DIAGNOSTICS);

    // then: each change shows only its own file's diagnostics.
    let changes = file_changes(&h);
    let math = changes
        .iter()
        .find(|c| c.path.ends_with("src/math.ts"))
        .unwrap();
    assert_eq!(
        math.diagnostics,
        vec![Diagnostic {
            severity: DiagnosticSeverity::Error,
            message: "Argument of type 'string' is not assignable to parameter of type 'number'."
                .into(),
            line: Some(5),
            column: Some(37),
            source: Some("typescript".into()),
        }]
    );
    let other = changes
        .iter()
        .find(|c| c.path.ends_with("src/other.ts"))
        .unwrap();
    assert!(other.diagnostics.is_empty(), "{:?}", other.diagnostics);
}

#[test]
fn given_opencode_2_1_3_edits_should_carry_no_diagnostics() {
    // given: 2.1.3 has no LSP client, even with a server configured; its
    // edit and write results have no `diagnostics` key.
    for fixture in [
        include_str!("../../tests/fixtures/conversation/live/opencode-edit-no-lsp.ndjson"),
        include_str!("../../tests/fixtures/conversation/live/opencode-lsp-configured-edit.ndjson"),
        include_str!("../../tests/fixtures/conversation/live/opencode-lsp-configured-write.ndjson"),
    ] {
        assert!(!fixture.contains("\"diagnostics\""));

        // when
        let h = fold(fixture);

        // then
        let changes = file_changes(&h);
        assert!(!changes.is_empty());
        assert!(changes.iter().all(|c| c.diagnostics.is_empty()));
    }
}

const SKILLS: &str = include_str!("../../tests/fixtures/conversation/live/opencode-skills.ndjson");

#[test]
fn given_opencode_2_1_3_with_a_project_skill_should_list_only_its_commands() {
    // given / when: opencode-skills, a repo with `.opencode/skills/greet-friend`
    // and `.opencode/command/tz.md`. 2.1.3 lists commands only; its skills
    // never reach ACP (1.19.6 listed them as plain commands, unmarked).
    let h = fold(SKILLS);

    // then
    let commands = &h.snapshot().session.commands;
    assert!(commands.iter().any(|c| c.name == "tz"));
    assert!(!commands.iter().any(|c| c.name == "greet-friend"));
    assert!(commands.iter().all(|c| c.kind == CommandKind::Command));
}

#[test]
fn given_a_live_opencode_turn_should_anchor_the_user_item_and_the_reply_on_the_replys_message_id() {
    // given: opencode-fork 9–13, one turn. ACP sends no user message id on a
    // live turn, only the assistant's (11).
    let h = fold_to(FORK, 13);
    let native = frame_at(FORK, 11)["params"]["update"]["messageId"]
        .as_str()
        .unwrap()
        .to_owned();
    let reply = h
        .snapshot()
        .items
        .iter()
        .find(|i| matches!(i.body, ItemBody::AssistantMessage { .. }))
        .unwrap()
        .id
        .clone();

    // when / then
    assert_eq!(h.driver.native_id("user-1"), Some(native.clone()));
    assert_eq!(h.driver.native_id(&reply), Some(native));
    assert_eq!(h.driver.native_id("nothing"), None);
}

#[test]
fn given_a_replayed_opencode_session_should_anchor_each_user_item_on_its_own_message_id() {
    // given: the copy's history replayed with message ids (opencode-fork 18–19).
    let (h, effects) = forked();
    let history = effects
        .iter()
        .find_map(|e| match e {
            Effect::NativeHistory { items, .. } => Some(items.clone()),
            _ => None,
        })
        .unwrap();
    let user = history
        .iter()
        .find(|i| matches!(i.body, ItemBody::UserMessage { .. }))
        .unwrap();

    // then
    assert_eq!(
        h.driver.native_id(&user.id).as_deref(),
        frame_at(FORK, 18)["params"]["update"]["messageId"].as_str()
    );
}

fn message_id_at(fixture: &str, line: usize) -> String {
    frame_at(fixture, line)["params"]["update"]["messageId"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn given_a_subagent_speaking_first_should_anchor_the_user_item_on_the_chats_own_reply() {
    // given: in both captures the subagent's reply (child session) is the
    // turn's first text; the chat's own reply comes after it.
    for (fixture, own_reply) in [(SUBAGENT, 24), (SUBAGENT_NO_OPT_IN, 19)] {
        // when
        let h = fold(fixture);

        // then: the anchor is a message of the chat's own session
        assert_eq!(
            h.driver.native_id("user-1"),
            Some(message_id_at(fixture, own_reply))
        );
    }
}

#[test]
fn given_a_subagent_without_status_updates_when_its_tool_completes_should_close_its_reply() {
    // given: opencode-subagent-no-opt-in, the child's reply at 17 and its
    // subagent tool completing at 18; no child status ever arrives.
    let h = fold_to(SUBAGENT_NO_OPT_IN, 18);

    // then
    let child_reply = h
        .snapshot()
        .items
        .iter()
        .find(|item| {
            item.parent_item_id.as_deref() == Some("toolu_01EaB38DeRocG1N5cYsvXqNP")
                && matches!(item.body, ItemBody::AssistantMessage { .. })
        })
        .expect("the subagent's reply");
    assert_eq!(child_reply.status, ItemStatus::Completed);
}

#[test]
fn given_a_child_session_heard_again_in_a_later_turn_should_go_under_that_turns_subagent() {
    // given: a finished turn whose subagent ran child session `child`
    let h = fold(SUBAGENT);
    assert_child_rebinds_in_the_next_turn(h);
}

#[test]
fn given_a_turn_cancelled_while_its_subagent_ran_should_rebind_the_child_in_the_next_turn() {
    // given: the turn ends before the subagent tool reports it is done
    let mut h = fold_to(SUBAGENT, 22);
    h.feed(json!({"jsonrpc":"2.0","id":5,"result":{"stopReason":"cancelled"}}));
    assert!(
        h.snapshot()
            .items
            .iter()
            .all(|item| item.status != ItemStatus::Running)
    );
    assert_child_rebinds_in_the_next_turn(h);
}

fn assert_child_rebinds_in_the_next_turn(mut h: Harness) {
    let child = "ses_db15f6cb9ffeDfASjKDwI7IFxo";
    let root = "ses_db15f9a70ffe11Rm1x6D6gDA2G";

    // when: the next turn hands the same child session more work
    h.send(UserMessage {
        text: "Ask it again.".into(),
        ..Default::default()
    });
    h.feed(json!({"jsonrpc":"2.0","method":"session/update","params":{
        "sessionId":root,"update":{"sessionUpdate":"tool_call","toolCallId":"toolu_again",
        "name":"subagent","title":"subagent","kind":"think","status":"pending",
        "rawInput":{"agent":"general","description":"Read README first line","prompt":"Again."}}}}));
    h.feed(
        json!({"jsonrpc":"2.0","method":"opencode/session/child_update","params":{
        "rootSessionId":root,"childSessionId":child,"parentSessionId":root,"depth":1,
        "title":"Read README first line","type":"update","update":{
            "sessionUpdate":"agent_message_chunk","messageId":"msg_again",
            "content":{"type":"text","text":"# Demo"}}}}),
    );

    // then
    let reply = h
        .snapshot()
        .items
        .iter()
        .find(|item| item.id.ends_with("msg_again"))
        .expect("the second reply");
    assert_eq!(reply.parent_item_id.as_deref(), Some("toolu_again"));
    assert_eq!(reply.turn_id.as_deref(), Some("turn-2"));
}

/// A folder reached through a symlink: (the link as given, the canonical
/// folder). Kept alive by the returned guard.
fn linked_folder() -> (tempfile::TempDir, String, String) {
    let dir = tempfile::tempdir().unwrap();
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    let link = dir.path().join("link");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&real, &link).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&real, &link).unwrap();
    let canonical = std::fs::canonicalize(&real).unwrap();
    // Windows canonical paths carry the verbatim `\\?\` prefix, which the
    // driver strips before naming the folder to OpenCode.
    let canonical = canonical.to_string_lossy();
    let canonical = canonical.strip_prefix(r"\\?\").unwrap_or(&canonical);
    (
        dir,
        link.to_string_lossy().into_owned(),
        canonical.to_owned(),
    )
}

fn answer(h: &mut Harness, request: &Value, result: Value) -> Vec<Effect> {
    let effects = h
        .driver
        .handle(&json!({"jsonrpc": "2.0", "id": request["id"], "result": result}));
    h.absorb(effects.clone());
    effects
}

#[test]
fn given_a_session_made_through_a_symlink_should_find_it_under_the_given_folder_and_reopen_it() {
    // given: OpenCode 2.1.3 lists a session only under the folder it was
    // made in; made in /tmp/x, it is not listed under /private/tmp/x
    // (checked live, 2026-12-07).
    let (_dir, link, canonical) = linked_folder();
    let mut h = Harness::new(OpenOptions {
        cwd: link.clone(),
        resume: Some("target".into()),
        import_history: true,
        ..OpenOptions::default()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_2_1_3()}));
    let first = h.last_write().clone();
    assert_eq!(first["method"], "session/list");
    assert_eq!(first["params"]["cwd"], json!(canonical));

    // when: not under the canonical folder
    answer(&mut h, &first, json!({"sessions": []}));

    // then: looked up under the folder as given, and reopened from there
    let second = h.last_write().clone();
    assert_eq!(second["method"], "session/list");
    assert_eq!(second["params"]["cwd"], json!(link));
    answer(
        &mut h,
        &second,
        json!({"sessions": [{"sessionId": "target", "cwd": link}]}),
    );
    let load = h.last_write().clone();
    assert_eq!(load["method"], "session/load");
    assert_eq!(load["params"]["sessionId"], "target");
    assert!(!h.driver.broken());

    // and its title is looked up where OpenCode lists it
    answer(&mut h, &load, json!({}));
    assert_eq!(h.lookups.last().unwrap()["params"]["cwd"], json!(link));
}

#[test]
fn given_a_session_listed_under_neither_folder_should_refuse_to_reopen_it() {
    let (_dir, link, _canonical) = linked_folder();
    let mut h = Harness::new(OpenOptions {
        cwd: link,
        resume: Some("target".into()),
        import_history: true,
        ..OpenOptions::default()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_2_1_3()}));
    for _ in 0..2 {
        let list = h.last_write().clone();
        answer(&mut h, &list, json!({"sessions": []}));
    }
    assert!(h.driver.broken());
    assert_eq!(
        h.writes
            .iter()
            .filter(|w| w["method"] == "session/list")
            .count(),
        2
    );
}

#[test]
fn given_a_folder_reached_through_a_symlink_should_list_sessions_made_under_either_path() {
    // given
    let (_dir, link, canonical) = linked_folder();
    let mut h = Harness::open(
        OpenOptions {
            cwd: link.clone(),
            ..OpenOptions::default()
        },
        opencode_2_1_3(),
        json!({}),
    );

    // when
    let effects = Driver::list_sessions(&mut h.driver, "r1".into()).unwrap();
    h.absorb(effects);
    let first = h.last_write().clone();
    let none = answer(
        &mut h,
        &first,
        json!({"sessions": [{"sessionId": "a", "cwd": canonical}]}),
    );
    let second = h.last_write().clone();
    let listed = answer(
        &mut h,
        &second,
        json!({"sessions": [
            {"sessionId": "b", "cwd": link},
            {"sessionId": "a", "cwd": canonical},
        ]}),
    );

    // then
    assert_eq!(first["params"]["cwd"], json!(canonical));
    assert_eq!(second["params"]["cwd"], json!(link));
    assert!(
        none.iter()
            .all(|e| !matches!(e, Effect::NativeSessions { .. }))
    );
    let ids: Vec<String> = listed
        .iter()
        .find_map(|e| match e {
            Effect::NativeSessions { request_id, result } if request_id == "r1" => Some(
                result
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|s| s.id.clone())
                    .collect(),
            ),
            _ => None,
        })
        .expect("one answer");
    assert_eq!(ids, ["a", "b"]);
}

#[test]
fn given_a_cold_opencode_service_should_retry_copying_a_session_until_it_is_ready() {
    // given: a fork's first call meets the service still starting, as
    // session/new does in opencode-subagent 3–4
    let origin = frame_at(FORK, 14)["params"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut h = Harness::new(OpenOptions {
        resume: Some(origin.clone()),
        fork: Some(SessionOrigin::Fork {
            session_id: origin.clone(),
            native_at: None,
        }),
        ..options()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": frame_at(FORK, 2)["result"]}));
    let first = h.last_write().clone();
    assert_eq!(first["method"], "session/fork");

    // when
    let mut cold = frame_at(SUBAGENT, 4);
    cold["id"] = first["id"].clone();
    h.feed(cold);

    // then
    let again = h.last_write().clone();
    assert_eq!(again["method"], "session/fork");
    assert_eq!(again["params"]["sessionId"], json!(origin));
    assert_ne!(again["id"], first["id"]);
    assert!(!h.driver.broken());
}

#[test]
fn given_opencode_never_titles_the_session_should_stop_looking_after_a_few_lookups() {
    // given: every lookup answers OpenCode's placeholder title
    let mut h = opencode_after_a_turn();
    for _ in 0..10 {
        if !h.lookups.is_empty() {
            answer_title_lookup(&mut h, vec![listed_session(19)]);
        }
        h.send(UserMessage {
            text: "again".into(),
            ..Default::default()
        });
        answer_title_lookup(&mut h, vec![listed_session(19)]);
        let prompt = h
            .writes
            .iter()
            .rev()
            .find(|w| w["method"] == "session/prompt")
            .unwrap()["id"]
            .clone();
        h.feed(json!({"jsonrpc": "2.0", "id": prompt, "result": {"stopReason": "end_turn"}}));
    }

    // then
    assert_eq!(h.lookups.len(), 6);
}

#[test]
fn given_a_compaction_status_this_version_does_not_know_should_still_show_the_compaction() {
    // given
    let mut h = Harness::open(options(), opencode_2_1_3(), json!({}));
    h.send(UserMessage {
        text: "/compact".into(),
        ..Default::default()
    });

    // when
    h.update(
        json!({"sessionUpdate": "compaction_update", "compactionId": "c1",
        "status": "queued"}),
    );

    // then
    let (item, summary) = compaction_item(&h, "compaction:c1");
    assert_eq!(item.status, ItemStatus::Running);
    assert_eq!(summary, None);
}

#[test]
fn given_a_child_sessions_facts_on_the_root_session_should_leave_the_chats_own_alone() {
    // given: OpenCode without the child-update opt-in marks a subagent's
    // frames with `opencode/child-session` on the root session's updates.
    let mut h = Harness::open(options(), opencode_2_1_3(), json!({}));
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    let child = json!({"opencode/child-session": {
        "id": "ses_child", "parentID": SESSION, "depth": 1, "title": "Subagent"}});

    // when: the child's usage, title and commands
    h.update(
        json!({"sessionUpdate": "usage_update", "used": 900, "size": 2000,
        "cost": {"amount": 1.5, "currency": "USD"}, "_meta": child}),
    );
    h.update(
        json!({"sessionUpdate": "session_info_update", "title": "Subagent title",
        "_meta": child}),
    );
    h.update(json!({"sessionUpdate": "available_commands_update",
        "availableCommands": [{"name": "child-only", "description": "x"}], "_meta": child}));

    // then: they are the child's session's, not the chat's
    let session = &h.snapshot().session;
    assert_eq!(session.usage, None);
    assert_eq!(session.title, None);
    assert!(!session.commands.iter().any(|c| c.name == "child-only"));
}

#[test]
fn given_a_turn_that_ends_while_the_send_time_lookup_is_out_should_look_again_once_it_answers() {
    // given: the lookup sent with the message is still unanswered when the
    // turn ends, so the lookup after the turn could not go out then.
    let mut h = Harness::open(options(), opencode_2_1_3(), json!({}));
    h.send(UserMessage {
        text: "Reply with the single word: pong".into(),
        ..Default::default()
    });
    h.reply("pong");
    h.answer(json!({"stopReason": "end_turn"}));
    assert_eq!(h.lookups.len(), 1);

    // when: it answers with OpenCode's placeholder
    answer_title_lookup(&mut h, vec![listed_session(19)]);

    // then: the lookup owed to the end of the turn goes out now
    assert_eq!(h.lookups.len(), 2);
    assert_eq!(h.lookups[1]["id"], "title-2");
}

#[test]
fn given_an_effort_held_with_a_model_change_should_set_it_once_the_new_model_offers_it() {
    // given: the effort and model are asked for before the session opens,
    // and the session's first model has no effort control.
    let mut h = Harness::new(options());
    assert!(h.driver.set_model("a/one").is_empty());
    assert!(h.driver.set_effort("high").is_empty());
    h.send(UserMessage {
        text: "hi".into(),
        ..Default::default()
    });
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session_without_effort("b/two", "build");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "model", "value": "a/one"})
    );

    // when: the agent confirms the model, which offers effort
    h.answer(config_session("a/one", "build", "default"));

    // then: the held effort goes out before the first prompt
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "effort", "value": "high"})
    );
    h.answer(config_session("a/one", "build", "high"));
    assert_eq!(h.snapshot().session.current_effort.as_deref(), Some("high"));
    assert_eq!(h.last_write()["method"], "session/prompt");
}

#[test]
fn given_an_effort_held_for_a_model_that_has_none_should_say_it_was_not_changed() {
    // given
    let mut h = Harness::new(options());
    assert!(h.driver.set_model("b/three").is_empty());
    assert!(h.driver.set_effort("high").is_empty());
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session_without_effort("b/two", "build");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));

    // when: the confirmed model has no effort either
    h.answer(config_session_without_effort("b/three", "build"));

    // then
    assert_eq!(
        h.notices(),
        ["The effort was not changed: the model does not offer effort levels."]
    );
    assert_ne!(h.last_write()["params"]["configId"], "effort");
}

#[test]
fn given_the_second_session_listing_fails_should_keep_the_sessions_the_first_found() {
    // given: a folder given through a symlink is listed under both paths
    let (_dir, link, canonical) = linked_folder();
    let mut h = Harness::open(
        OpenOptions {
            cwd: link.clone(),
            ..OpenOptions::default()
        },
        opencode_2_1_3(),
        json!({}),
    );
    let effects = Driver::list_sessions(&mut h.driver, "r1".into()).unwrap();
    h.absorb(effects);
    let first = h.last_write().clone();
    answer(
        &mut h,
        &first,
        json!({"sessions": [{"sessionId": "a", "cwd": canonical}]}),
    );
    let second = h.last_write().clone();

    // when
    let effects = h
        .driver
        .handle(&json!({"jsonrpc": "2.0", "id": second["id"],
        "error": {"code": -32603, "message": "boom"}}));
    h.absorb(effects.clone());

    // then: the sessions found, and the failure said apart from them
    let listed = effects
        .iter()
        .find_map(|e| match e {
            Effect::NativeSessions { request_id, result } if request_id == "r1" => {
                Some(result.clone())
            }
            _ => None,
        })
        .expect("the listing");
    let ids: Vec<String> = listed.unwrap().into_iter().map(|s| s.id).collect();
    assert_eq!(ids, ["a"]);
    assert_eq!(h.notices().len(), 1);
    assert!(h.notices()[0].contains("boom"), "{:?}", h.notices());
}

#[test]
fn given_a_fork_to_open_should_be_starting_until_the_copy_is_loaded() {
    // given
    let origin = frame_at(FORK, 14)["params"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut h = Harness::new(OpenOptions {
        resume: Some(origin.clone()),
        fork: Some(SessionOrigin::Fork {
            session_id: origin,
            native_at: None,
        }),
        ..options()
    });

    // when: initialized, with session/fork out
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": frame_at(FORK, 2)["result"]}));
    assert_eq!(h.last_write()["method"], "session/fork");

    // then
    assert!(Driver::starting(&h.driver));
    let mut fork = frame_at(FORK, 15);
    fork["id"] = h.last_write()["id"].clone();
    h.feed(fork);
    assert_eq!(h.last_write()["method"], "session/load");
    assert!(Driver::starting(&h.driver));
}

#[test]
fn given_a_newer_effort_while_one_is_held_for_the_model_should_not_send_the_held_one() {
    // given: `high` is held for the startup model change, and the new
    // model's effort control arrives before the model change answers.
    let mut h = Harness::new(options());
    assert!(h.driver.set_model("a/one").is_empty());
    assert!(h.driver.set_effort("high").is_empty());
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session_without_effort("b/two", "build");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));
    let model_change = h.last_write().clone();
    h.update(json!({
        "sessionUpdate": "config_option_update",
        "configOptions": config_session("a/one", "build", "default")["configOptions"],
    }));

    // when: the person picks `low`, then the model change is confirmed
    let effects = h.driver.set_effort("low");
    h.absorb(effects);
    assert_eq!(h.last_write()["params"]["value"], "low");
    let low = h.writes.len();
    answer(
        &mut h,
        &model_change,
        config_session("a/one", "build", "default"),
    );

    // then: the newer choice stands; `high` is never sent
    assert!(
        h.writes[low..]
            .iter()
            .all(|w| w["params"]["configId"] != "effort"),
        "{:?}",
        &h.writes[low..]
    );
    assert!(h.notices().is_empty());
}

#[test]
fn given_a_newer_effort_before_the_model_offers_effort_should_hold_it_in_place_of_the_older() {
    // given: `high` is held for the startup model change, and the first
    // model has no effort control.
    let mut h = Harness::new(options());
    assert!(h.driver.set_model("a/one").is_empty());
    assert!(h.driver.set_effort("high").is_empty());
    h.feed(json!({"jsonrpc": "2.0", "id": 1, "result": opencode_agent()}));
    let mut session = config_session_without_effort("b/two", "build");
    session["sessionId"] = json!(SESSION);
    h.feed(json!({"jsonrpc": "2.0", "id": 2, "result": session}));
    let model_change = h.last_write().clone();

    // when: the person picks `low` before the model change is confirmed
    assert!(h.driver.set_effort("low").is_empty());
    answer(
        &mut h,
        &model_change,
        config_session("a/one", "build", "default"),
    );

    // then: `low` goes out once the model offers effort, `high` never does
    let efforts: Vec<_> = h
        .writes
        .iter()
        .filter(|w| w["params"]["configId"] == "effort")
        .map(|w| w["params"]["value"].clone())
        .collect();
    assert_eq!(efforts, [json!("low")]);
}

#[test]
fn given_an_effort_while_a_model_change_is_out_should_hold_it_for_the_new_model() {
    // given: an open session whose model has no effort control
    let mut h = Harness::open(
        options(),
        opencode_agent(),
        config_session_without_effort("b/two", "build"),
    );
    let effects = h.driver.set_model("a/one");
    h.absorb(effects);
    let model_change = h.last_write().clone();

    // when
    assert!(h.driver.set_effort("high").is_empty());
    answer(
        &mut h,
        &model_change,
        config_session("a/one", "build", "default"),
    );

    // then
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "effort", "value": "high"})
    );
}

#[test]
fn given_a_host_mcp_server_should_send_it_with_every_session_call() {
    use crate::conversation::{HostMcpServer, McpServers};
    let fork = SessionOrigin::Fork {
        session_id: SESSION.into(),
        native_at: None,
    };
    for (resume, fork, load, method) in [
        (None, None, true, "session/new"),
        (Some(SESSION), None, true, "session/load"),
        (Some(SESSION), None, false, "session/resume"),
        (Some(SESSION), Some(fork), true, "session/fork"),
    ] {
        // given
        let mut h = Harness::new(OpenOptions {
            resume: resume.map(str::to_owned),
            fork,
            mcp_servers: McpServers::new(vec![HostMcpServer {
                name: "purepoint".into(),
                command: "/bin/pu".into(),
                args: vec!["mcp".into()],
                env: vec![("PU_AGENT_CREDENTIAL".into(), "s3cret".into())],
                ..Default::default()
            }])
            .unwrap(),
            ..options()
        });
        let init = h.last_write()["id"].clone();

        // when
        h.feed(json!({"jsonrpc": "2.0", "id": init, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {
                "loadSession": load,
                "sessionCapabilities": {"fork": {}, "resume": {}}
            }
        }}));

        // then
        let open = h.last_write();
        assert_eq!(open["method"], method);
        assert_eq!(
            open["params"]["mcpServers"],
            json!([{
                "name": "purepoint", "command": "/bin/pu", "args": ["mcp"],
                "env": [{"name": "PU_AGENT_CREDENTIAL", "value": "s3cret"}],
            }])
        );
    }
}
