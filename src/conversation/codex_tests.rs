use super::*;
use crate::conversation::{Attachment, Conversation, Mention, QuestionOutcome, Snapshot};

const STARTUP: &str = include_str!("../../tests/fixtures/conversation/live/codex-startup.ndjson");
const CONTROLS: &str = include_str!("../../tests/fixtures/conversation/live/codex-controls.ndjson");
const INPUTS: &str = include_str!("../../tests/fixtures/conversation/live/codex-inputs.ndjson");
const TOOLS: &str = include_str!("../../tests/fixtures/conversation/live/codex-tools.ndjson");
const PATCH: &str = include_str!("../../tests/fixtures/conversation/live/codex-patch.ndjson");
const STATUS: &str = include_str!("../../tests/fixtures/conversation/live/codex-status.ndjson");
const USAGE_LIMIT: &str =
    include_str!("../../tests/fixtures/conversation/live/codex-usage-limit.ndjson");
const WEB: &str = include_str!("../../tests/fixtures/conversation/live/codex-web.ndjson");
const ELICIT: &str = include_str!("../../tests/fixtures/conversation/live/codex-elicit.ndjson");
const SESSIONS: &str = include_str!("../../tests/fixtures/conversation/live/codex-sessions.ndjson");
const IMAGE: &str = include_str!("../../tests/fixtures/conversation/live/codex-image.ndjson");
const SETTINGS: &str = include_str!("../../tests/fixtures/conversation/live/codex-settings.ndjson");
const SUMMARY: &str = include_str!("../../tests/fixtures/conversation/live/codex-summary.ndjson");
const PLAN_CAPTURE: &str = include_str!("../../tests/fixtures/conversation/live/codex-plan.ndjson");
/// `config/read` with `plan_mode_reasoning_effort = "high"`, then unset
/// (mock-provider homes, Codex 0.173, no model turn; `m14_config_plan_effort.py`).
const CONFIG_CAPTURE: &str =
    include_str!("../../tests/fixtures/conversation/live/codex-config.ndjson");

/// The recorded `config/read` result for the run labelled `label`.
fn recorded_config(label: &str) -> Value {
    let lines: Vec<Value> = frames(CONFIG_CAPTURE).collect();
    let at = lines
        .iter()
        .position(|line| {
            line["note"]
                .as_str()
                .is_some_and(|note| note.ends_with(label))
        })
        .expect("a recorded config/read");
    let id = lines[at + 1]["frame"]["id"].clone();
    lines[at + 1..]
        .iter()
        .find(|line| line["dir"] == "in" && line["frame"]["id"] == id)
        .expect("its result")["frame"]["result"]
        .clone()
}
const REVIEW: &str = include_str!("../../tests/fixtures/conversation/live/codex-review.ndjson");
const REVIEW_TARGETS: &str =
    include_str!("../../tests/fixtures/conversation/live/codex-review-targets.ndjson");
const SLASH: &str = include_str!("../../tests/fixtures/conversation/live/codex-slash.ndjson");
const NOTIFICATIONS: &str =
    include_str!("../../tests/fixtures/conversation/codex-0.173-notifications.txt");

/// The frames Codex sent in a capture, for one method.
fn incoming<'a>(recording: &'a str, method: &'a str) -> impl Iterator<Item = Value> + 'a {
    frames(recording)
        .filter(move |line| line["dir"] == "in" && line["frame"]["method"] == method)
        .map(|line| line["frame"].clone())
}

fn frames(recording: &str) -> impl Iterator<Item = Value> + '_ {
    recording
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
}

#[test]
fn given_workspace_guidance_should_send_developer_instructions_when_starting_or_resuming() {
    let note = "You are Guard (ag-example).";
    for (resume, method) in [(None, "thread/start"), (Some("thread-id"), "thread/resume")] {
        let mut driver = CodexDriver::new(OpenOptions {
            cwd: "/work".into(),
            workspace_instructions: Some(note.into()),
            resume: resume.map(str::to_owned),
            ..Default::default()
        });
        let init = driver
            .start()
            .into_iter()
            .find_map(|effect| match effect {
                Effect::Write(frame) if frame["method"] == "initialize" => Some(frame),
                _ => None,
            })
            .unwrap();
        let writes = driver.handle(&json!({"id": init["id"], "result": {}}));
        let open = writes
            .iter()
            .find_map(|effect| match effect {
                Effect::Write(frame) if frame["method"] == method => Some(frame),
                _ => None,
            })
            .expect("native thread open");
        assert_eq!(open["params"]["developerInstructions"], note);
        assert_eq!(open["params"]["threadId"].as_str(), resume);
        assert!(writes.iter().all(|effect| !matches!(
            effect, Effect::Write(frame) if frame["method"] == "turn/start"
        )));
    }
}

#[test]
fn given_an_ephemeral_session_should_start_an_ephemeral_thread() {
    // given
    let mut driver = CodexDriver::new(OpenOptions {
        cwd: "/work".into(),
        ephemeral: true,
        ..Default::default()
    });
    let writes = |effects: Vec<Effect>| -> Vec<Value> {
        effects
            .into_iter()
            .filter_map(|effect| match effect {
                Effect::Write(frame) => Some(frame),
                _ => None,
            })
            .collect()
    };
    let init = writes(driver.start()).remove(0);

    // when
    let opened = writes(driver.handle(&json!({"id": init["id"], "result": {}})));

    // then
    let open = opened
        .iter()
        .find(|frame| frame["method"] == "thread/start")
        .expect("native thread open");
    assert_eq!(open["params"]["ephemeral"], true);
}

struct Replay {
    driver: CodexDriver,
    conversation: Conversation,
    writes: VecDeque<Value>,
    // The captures used integer IDs for metadata reads. Maintain the correlation
    // of each recorded request and result while comparing the full frame.
    ids: HashMap<String, Value>,
    /// What `config/read` answers. The other captures predate the read, so
    /// the harness answers it with a recorded config instead of queueing it.
    config: Value,
    /// The `config/read` params the driver sent.
    config_reads: Vec<Value>,
}

impl Replay {
    fn new(permission: PermissionMode, resume: Option<String>) -> Self {
        let mut driver = CodexDriver::with_client_info(
            OpenOptions {
                cwd: "/work".into(),
                permission,
                resume,
                ..Default::default()
            },
            "purepoint",
            "PurePoint",
            "0.0.0",
        );
        let conversation =
            Conversation::new("ag-test", driver.thread.clone(), driver.capabilities());
        let effects = driver.start();
        let mut replay = Self {
            driver,
            conversation,
            writes: VecDeque::new(),
            ids: HashMap::new(),
            config: recorded_config("plan_mode_reasoning_effort unset"),
            config_reads: Vec::new(),
        };
        replay.apply(effects);
        replay
    }

    fn apply(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Steer { .. }
                | Effect::NativeInboxAccepted { .. }
                | Effect::ControlComplete { .. }
                | Effect::NativeSessions { .. }
                | Effect::NativeGoalRead { .. }
                | Effect::NativeHistory { .. }
                | Effect::ActionResult { .. } => {}
                Effect::Write(frame) if frame["method"] == "config/read" => {
                    self.config_reads.push(frame["params"].clone());
                    let result = self.config.clone();
                    self.feed(json!({"id": frame["id"], "result": result}));
                }
                Effect::Write(frame) => {
                    self.writes.push_back(frame);
                }
                Effect::Event(event) => {
                    self.conversation.apply(&event, 0);
                }
            }
        }
    }

    fn snapshot(&self) -> Snapshot {
        self.conversation.snapshot().clone()
    }

    fn send(&mut self, msg: UserMessage) {
        let effects = self.driver.send_message(&msg).unwrap();
        self.apply(effects);
    }

    fn text(&mut self, text: &str) {
        self.send(UserMessage {
            text: text.into(),
            ..Default::default()
        });
    }

    fn incoming(&mut self, mut frame: Value) {
        if frame["method"].is_null()
            && let Some(actual) = id_key(&frame["id"]).and_then(|id| self.ids.get(&id))
        {
            frame["id"] = actual.clone();
        }
        self.feed(frame);
    }

    /// Answer the driver's pending `model/list` with the recorded catalog
    /// (codex-startup). Replays of later captures leave that read open,
    /// and a Plan turn waits for it.
    fn answer_models(&mut self) {
        let id = self
            .driver
            .calls
            .iter()
            .find_map(|(id, call)| matches!(call, Call::Read(Read::Models)).then(|| id.clone()))
            .expect("model/list is pending");
        self.feed(json!({"id": id, "result": recorded_models()}));
    }

    fn feed(&mut self, frame: Value) {
        let effects = self.driver.handle(&frame);
        self.apply(effects);
    }

    fn assert_write(&mut self, mut recorded: Value) {
        // Captures from before 0.173 did not ask for the experimental API,
        // which the driver now always does (Plan's `collaborationMode`).
        if recorded["method"] == "initialize" {
            recorded["params"]["capabilities"] = json!({"experimentalApi": true});
        }
        let actual = self
            .writes
            .pop_front()
            .unwrap_or_else(|| panic!("missing {recorded}"));
        if actual.get("method").is_some()
            && let Some(id) = id_key(&recorded["id"])
        {
            assert!(
                id_key(&actual["id"]).is_some(),
                "missing request ID: {actual}"
            );
            assert!(
                !self.ids.values().any(|id| id == &actual["id"]),
                "reused ID: {actual}"
            );
            self.ids.insert(id, actual["id"].clone());
            recorded["id"] = actual["id"].clone();
        }
        assert_eq!(actual, recorded);
    }

    fn extra_reads(&mut self, recording: &str) {
        // The scripted client only queried metadata in startup and queried
        // models in controls. Use the captured metadata exchange for the
        // reads the driver adds to these other sessions.
        for line in frames(STARTUP) {
            let mut frame = line["frame"].clone();
            if line["dir"] != "out"
                || !frame["method"]
                    .as_str()
                    .is_some_and(|m| SESSION_READS.contains(&m))
                || (recording == CONTROLS && frame["method"] == "model/list")
            {
                continue;
            }
            let id = frame["id"].as_u64().unwrap();
            frame["id"] = json!(format!("extra-{id}"));
            self.assert_write(frame);
            if recording == INPUTS && (id == 3 || id == 4) {
                let mut response = frames(STARTUP)
                    .find(|line| line["dir"] == "in" && line["frame"]["id"] == id)
                    .unwrap()["frame"]
                    .clone();
                response["id"] = json!(format!("extra-{id}"));
                self.incoming(response);
            }
        }
    }

    fn play(&mut self, recording: &str) {
        self.play_lines(recording, usize::MAX);
        assert!(
            self.writes.is_empty(),
            "unmatched writes: {:?}",
            self.writes
        );
        // The tools capture ends with the child complete and its parent still running.
        assert_eq!(self.driver.busy(), recording == TOOLS);
    }

    /// Play the first `count` lines of a capture, with no checks at the end.
    fn play_lines(&mut self, recording: &str, count: usize) {
        self.play_lines_from(recording, 0, count);
    }

    /// Play lines `from + 1` to `to` (1-based) of a capture.
    fn play_lines_from(&mut self, recording: &str, from: usize, to: usize) {
        for (index, line) in frames(recording).enumerate().take(to).skip(from) {
            let number = index + 1;
            let mut frame = line["frame"].clone();
            match line["call"].as_str() {
                Some("send") => {
                    let mut msg = UserMessage {
                        text: line["text"].as_str().unwrap().into(),
                        ..Default::default()
                    };
                    if recording == INPUTS {
                        match number {
                            7 => msg.text = "/shout make it loud".into(),
                            37 => msg.mentions.push(Mention {
                                path: "README.md".into(),
                            }),
                            57 => msg.attachments.push(Attachment {
                                path: "red.png".into(),
                                mime: "image/png".into(),
                            }),
                            _ => panic!("unexpected recorded input"),
                        }
                    }
                    if recording == CONTROLS {
                        match number {
                            35 => {
                                let effects = self.driver.set_model("gpt-5.6-luna").unwrap();
                                self.apply(effects);
                                assert_eq!(
                                    self.snapshot().session.current_model.as_deref(),
                                    Some("gpt-5.6-luna")
                                );
                            }
                            49 => {
                                let effects = self.driver.set_mode("auto").unwrap();
                                self.apply(effects);
                                assert_eq!(
                                    self.snapshot().session.current_mode.as_deref(),
                                    Some("auto")
                                );
                            }
                            _ => {}
                        }
                    }
                    self.send(msg);
                }
                Some("steer") => {
                    let effects = self
                        .driver
                        .steer_prepared(
                            SendIds {
                                message_id: "explicit-steer".into(),
                                turn_id: "reserved".into(),
                            },
                            &UserMessage {
                                text: line["text"].as_str().unwrap().into(),
                                ..Default::default()
                            },
                            &[],
                        )
                        .unwrap()
                        .expect("the recorded turn is steerable");
                    self.apply(effects);
                }
                Some("compact") => {
                    let effects = self.driver.compact();
                    self.apply(effects);
                }
                Some("respond") => {
                    let key = format!("rpc-{}", line["request"].as_str().unwrap());
                    let request = self
                        .snapshot()
                        .requests
                        .into_iter()
                        .find(|request| request.id == key)
                        .expect("recorded request is pending");
                    let decision = Decision {
                        option_id: Some(line["decision"].as_str().unwrap().into()),
                        ..Default::default()
                    };
                    let effects = self.driver.respond(&request.id, &decision).unwrap();
                    self.apply(effects);
                }
                None if line["dir"] == "out" => {
                    // These replays leave the sandbox to Codex, including when changing approvals.
                    if recording == CONTROLS && number == 50 {
                        frame["params"]
                            .as_object_mut()
                            .unwrap()
                            .remove("sandboxPolicy");
                    }
                    if (recording == PATCH || recording == TOOLS)
                        && frame["method"] == "thread/start"
                    {
                        frame["params"].as_object_mut().unwrap().remove("sandbox");
                    }
                    self.assert_write(frame);
                    if recording == CONTROLS && number == 7 {
                        self.extra_reads(recording);
                    }
                }
                None => {
                    let opened = frame["id"] == 2 && frame["result"]["thread"].is_object();
                    self.incoming(frame);
                    if opened && recording != STARTUP && recording != CONTROLS {
                        self.extra_reads(recording);
                    }
                }
                Some(call) => panic!("unexpected call {call} at line {number}"),
            }
        }
    }
}

#[test]
fn given_a_model_list_default_without_a_current_model_should_keep_the_current_model_unknown() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.driver.options.restore_only = true;
    replay.writes.clear();
    replay.feed(json!({"id": 1, "result": {}}));
    replay.assert_write(json!({"method": "initialized"}));
    let list = replay.writes.pop_front().unwrap();
    assert_eq!(list["method"], "model/list");
    replay.feed(json!({"id": list["id"], "result": {
        "data": [{"id": "default-model", "displayName": "Default", "isDefault": true}],
    }}));

    let snapshot = replay.snapshot();
    assert_eq!(snapshot.session.models[0].id, "default-model");
    assert_eq!(snapshot.session.current_model, None);
    assert!(replay.writes.is_empty());
}

#[test]
fn given_recorded_startup_should_read_metadata_and_fold_usage_without_cost_or_email() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let snapshot = replay.snapshot();
    let session = &snapshot.session;
    assert_eq!(session.current_model.as_deref(), Some("gpt-6.1-sol"));
    assert_eq!(session.current_mode.as_deref(), Some("accept_edits"));
    assert_eq!(
        session
            .modes
            .iter()
            .map(|mode| mode.id.as_str())
            .collect::<Vec<_>>(),
        // Plan is a collaboration mode any chat can switch to.
        ["ask", "accept_edits", "auto", "plan"]
    );
    let models = &session.models;
    for entry in frames(STARTUP).nth(14).unwrap()["frame"]["result"]["data"]
        .as_array()
        .unwrap()
    {
        assert_eq!(
            models.iter().any(|model| model.id == entry["id"]),
            entry["hidden"] != true
        );
    }
    let commands = &session.commands;
    assert!(
        commands
            .iter()
            .any(|c| c.name == "shout" && c.kind == CommandKind::Skill)
    );
    for name in ["review", "compact"] {
        assert!(
            commands
                .iter()
                .any(|c| c.name == name && c.kind == CommandKind::Command)
        );
    }
    let account = session.account.as_ref().unwrap();
    assert_eq!(
        (&*account.label, account.plan.as_deref()),
        ("ChatGPT", Some("prolite"))
    );
    assert!(
        !serde_json::to_string(session)
            .unwrap()
            .contains("user@example.com")
    );
    let usage = session.usage.as_ref().unwrap();
    assert_eq!(
        (usage.context_used, usage.context_window),
        (32636, Some(475000))
    );
    let total = usage.total.as_ref().unwrap();
    assert_eq!(
        (
            total.input_tokens,
            total.cache_read_tokens,
            total.output_tokens
        ),
        (18935, 13696, 5)
    );
    assert_eq!(usage.last, usage.total);
    assert!(usage.cost.is_none());
    let limit = session.rate_limit.as_ref().unwrap();
    assert_eq!(
        (limit.status, limit.utilization, limit.resets_at_ms),
        (RateLimitStatus::Ok, Some(0.04), Some(1796483935000))
    );
    assert!(
        session
            .mcp_servers
            .iter()
            .any(|s| s.name == "codex_apps" && s.status == McpServerStatus::Connected)
    );
    assert!(session.title.is_none());
    let caps = snapshot.capabilities;
    assert!(caps.set_model && caps.set_mode && caps.attachments && caps.steer && caps.compact);
    assert!(!caps.cost);
}

#[test]
fn given_recorded_controls_should_send_settings_steer_and_compact_and_keep_one_steered_item() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(CONTROLS);
    let snapshot = replay.snapshot();
    assert_eq!(
        snapshot.session.current_model.as_deref(),
        Some("gpt-5.6-luna")
    );
    assert_eq!(snapshot.session.current_mode.as_deref(), Some("auto"));
    let find_user = |prefix: &'static str| {
        snapshot.items.iter().filter(move |item|
        matches!(&item.body, ItemBody::UserMessage { text, .. } if text.starts_with(prefix)))
    };
    let steering: Vec<_> = find_user("Also, after").collect();
    assert_eq!(steering.len(), 1);
    assert_eq!(
        steering[0].turn_id,
        find_user("Write the numbers").next().unwrap().turn_id
    );
    let dividers: Vec<_> = snapshot
        .items
        .iter()
        .filter(|item| matches!(item.body, ItemBody::Compaction { .. }))
        .collect();
    assert_eq!(dividers.len(), 1);
    assert_eq!(dividers[0].status, ItemStatus::Completed);
    assert_eq!(dividers[0].ended_at_ms, Some(1796162132426));
}

#[test]
fn given_recorded_inputs_should_send_canonical_skill_mention_and_image_parts() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(INPUTS);
    let snapshot = replay.snapshot();
    for reply in ["MAKE IT LOUD!!!", "Lighthouse demo", "Red"] {
        assert!(
            snapshot.items.iter().any(
                |i| matches!(&i.body, ItemBody::AssistantMessage { text } if text.contains(reply))
            ),
            "missing {reply}"
        );
    }
}

#[test]
fn given_recorded_subagent_and_approvals_should_nest_child_items_and_keep_native_times() {
    let mut replay = Replay::new(PermissionMode::Ask, None);
    replay.play(TOOLS);
    let snapshot = replay.snapshot();
    assert!(snapshot.requests.is_empty());
    let child = snapshot
        .items
        .iter()
        .find(|i| matches!(&i.body, ItemBody::Subagent { title, .. } if title == "count_functions"))
        .unwrap();
    assert_eq!(child.status, ItemStatus::Completed);
    assert_eq!(child.started_at_ms, Some(1796162106163));
    assert!(
        snapshot
            .items
            .iter()
            .any(|i| i.parent_item_id.as_ref() == Some(&child.id)
                && matches!(&i.body, ItemBody::AssistantMessage { text } if !text.is_empty()))
    );
    for number in [45, 49] {
        let frame = &frames(TOOLS).nth(number - 1).unwrap()["frame"]["params"]["item"];
        let item = snapshot
            .items
            .iter()
            .find(|item| item.id == frame["id"])
            .unwrap();
        assert_eq!(item.started_at_ms, frame["startedAtMs"].as_i64());
        assert_eq!(item.ended_at_ms, frame["completedAtMs"].as_i64());
    }
}

#[test]
fn given_recorded_file_changes_should_keep_created_and_modified_hunks() {
    let mut replay = Replay::new(PermissionMode::Ask, None);
    replay.play(PATCH);
    let snapshot = replay.snapshot();
    let changes: Vec<_> = snapshot
        .items
        .iter()
        .filter_map(|i| match &i.body {
            ItemBody::FileChange { changes } => changes.first(),
            _ => None,
        })
        .collect();
    assert_eq!(changes.len(), 2);
    assert_eq!(changes[0].hunks[0].lines, ["+hello"]);
    let hunk = &changes[1].hunks[0];
    assert_eq!(
        (
            hunk.old_start,
            hunk.old_lines,
            hunk.new_start,
            hunk.new_lines
        ),
        (1, 1, 1, 1)
    );
    assert_eq!(hunk.lines, ["-hello", "+goodbye"]);
}

#[test]
fn given_a_resumed_thread_should_read_metadata_and_start_an_inline_review() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.writes.pop_front().unwrap();
    replay.incoming(json!({"id": 1, "result": {}}));
    replay.assert_write(json!({"method": "initialized"}));
    replay.assert_write(json!({"id": 2, "method": "thread/resume",
        "params": {"cwd": "/work", "threadId": "saved", "excludeTurns": true}}));
    replay.incoming(json!({"id": 2, "result": {"thread": {"id": "saved"}}}));
    replay.extra_reads("");
    replay.text("/review Check the tests");
    replay.assert_write(json!({"id": 3, "method": "review/start", "params": {
        "threadId": "saved", "target": {"type": "custom", "instructions": "Check the tests"},
        "delivery": "inline",
    }}));
    assert_eq!(
        replay.snapshot().thread.native_session_id.as_deref(),
        Some("saved")
    );
    assert!(replay.writes.is_empty());
}

#[test]
fn given_a_resumed_thread_with_long_history_should_show_the_newest_turns_in_order() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.driver.options.import_history = true;
    let init = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": init["id"], "result": {}}));
    assert_eq!(replay.writes.pop_front().unwrap()["method"], "initialized");
    let read = replay.writes.pop_front().unwrap();
    assert_eq!(read["method"], "thread/read");
    replay.feed(json!({"id": read["id"], "result": {
        "thread": {"id": "saved", "cwd": "/work"}
    }}));
    let resume = replay.writes.pop_front().unwrap();
    assert_eq!(resume["method"], "thread/resume");
    replay.feed(json!({"id": resume["id"], "result": {
        "thread": {"id": "saved", "cwd": "/work", "historyMode": "paginated"}
    }}));
    let mut page = replay
        .writes
        .drain(..)
        .find(|frame| frame["method"] == "thread/turns/list")
        .unwrap();
    let mut history = None;
    for index in 0..10 {
        assert!(!replay.driver.session_opened());
        assert_eq!(page["params"]["sortDirection"], "desc");
        assert_eq!(page["params"]["limit"], 100);
        if index != 0 {
            assert_eq!(page["params"]["cursor"], index.to_string());
        }
        let end = 1100 - 100 * index;
        let turns = (end - 99..=end)
            .rev()
            .map(|n| json!({
                "id": format!("turn-{n}"),
                "items": [{"id": format!("answer-{n}"), "type": "agentMessage", "text": n.to_string()}]
            }))
            .collect::<Vec<_>>();
        let effects = replay.driver.handle(&json!({"id": page["id"], "result": {
            "data": turns, "nextCursor": (index + 1).to_string()
        }}));
        match effects.as_slice() {
            [Effect::Write(next)] => page = next.clone(),
            [Effect::NativeHistory { items, limited }] => {
                assert!(*limited);
                history = Some(items.clone());
            }
            _ => panic!("expected the next page or the final history"),
        }
    }
    assert!(replay.driver.session_opened());
    let history = history.expect("history after the tenth page");
    assert_eq!(history.len(), 1000);
    for (item, n) in history.iter().zip(101..=1100) {
        assert!(item.id.ends_with(&format!("answer-{n}")));
    }
}

#[test]
fn given_native_user_items_should_exclude_only_a_separate_sender_context_part() {
    let sender_context = format!(r#"{SENDER_CONTEXT_PREFIX}{{"source":"ui"}}"#);
    let similar = format!("{SENDER_CONTEXT_PREFIX}literal content");
    let turns = [json!({"id": "turn", "items": [
        {"id": "managed", "type": "userMessage", "content": [
            {"type": "text", "text": "visible text"},
            {"type": "text", "text": sender_context}
        ]},
        {"id": "single", "type": "userMessage", "content": [
            {"type": "text", "text": sender_context}
        ]},
        {"id": "literal", "type": "userMessage", "content": [
            {"type": "text", "text": "visible text"},
            {"type": "text", "text": similar}
        ]}
    ]})];
    let items = history_items("scope", &turns);
    let expected = [
        "visible text".to_owned(),
        sender_context,
        format!("visible text\n{similar}"),
    ];
    assert_eq!(items.len(), expected.len());
    for (item, expected) in items.iter().zip(expected) {
        assert!(matches!(&item.body, ItemBody::UserMessage { text, .. } if text == &expected));
    }
}

#[test]
fn given_late_and_rejected_steering_should_send_the_message_next_without_a_duplicate() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("first");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "active"}}}));
    replay.feed(json!({"method": "turn/started", "params": {
        "threadId": thread, "turn": {"id": "active"}
    }}));
    replay.text("steer me");
    let queued = replay.driver.waiting.back().unwrap().ids.message_id.clone();
    replay.text("discard me");
    let discarded = replay.driver.waiting.back().unwrap().ids.message_id.clone();
    let effects = replay.driver.cancel_queued(&discarded).unwrap();
    replay.apply(effects);
    assert!(replay.driver.cancel_queued(&discarded).is_err());
    replay.text("third");
    let effects = replay.driver.send_now(&queued).unwrap();
    replay.apply(effects);
    let steer = replay.writes.pop_front().unwrap();
    assert_eq!(steer["method"], "turn/steer");
    assert_eq!(steer["params"]["expectedTurnId"], "active");
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "active", "status": "completed"}
    }}));
    assert!(replay.writes.is_empty());
    replay.feed(json!({"id": steer["id"], "error": {"message": "stale turn id"}}));
    let next = replay.writes.pop_front().unwrap();
    assert_eq!(next["method"], "turn/start");
    assert_eq!(next["params"]["input"][0]["text"], "steer me");
    assert_eq!(
        replay.driver.cancel_queued(&queued),
        Err(DriverError::QueuedInFlight(queued.clone()))
    );
    let snapshot = replay.snapshot();
    let steered: Vec<_> = snapshot.items.iter().filter(|i| i.id == queued).collect();
    assert_eq!(steered.len(), 1);
    assert_eq!(
        steered[0].turn_id.as_deref(),
        snapshot.turn.as_ref().map(|t| t.id.as_str())
    );
    replay.feed(json!({"id": next["id"], "result": {"turn": {"id": "next"}}}));
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "next", "status": "completed"}
    }}));
    assert_eq!(
        replay.writes.pop_front().unwrap()["params"]["input"][0]["text"],
        "third"
    );
    assert!(replay.writes.is_empty());
}

#[test]
fn given_a_steer_reply_for_a_different_turn_should_record_uncertainty_without_resending() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("first");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "active"}}}));
    replay.feed(json!({"method": "turn/started", "params": {
        "threadId": thread, "turn": {"id": "active"}
    }}));
    let effects = replay
        .driver
        .steer_prepared(
            SendIds {
                message_id: "steered".into(),
                turn_id: "reserved".into(),
            },
            &UserMessage {
                text: "explicit steer".into(),
                ..Default::default()
            },
            &[],
        )
        .unwrap()
        .unwrap();
    replay.apply(effects);
    let steer = replay.writes.pop_front().unwrap();
    let effects = replay.driver.handle(&json!({
        "id": steer["id"], "result": {"turnId": "different-native-turn"},
    }));
    assert_eq!(
        effects,
        [Effect::Steer {
            message_id: "steered".into(),
            outcome: super::super::SteerOutcome::Uncertain,
            fallback: false,
        }]
    );
    replay.apply(effects);
    assert!(replay.writes.is_empty());
    assert!(
        replay
            .snapshot()
            .items
            .iter()
            .all(|item| item.id != "steered")
    );
}

#[test]
fn given_an_in_flight_steer_should_refuse_removal_until_codex_answers() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("first");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "active"}}}));
    replay.feed(json!({"method": "turn/started", "params": {
        "threadId": thread, "turn": {"id": "active"}
    }}));
    replay.text("steer me");
    let id = replay.driver.waiting.back().unwrap().ids.message_id.clone();
    let effects = replay.driver.send_now(&id).unwrap();
    replay.apply(effects);
    let steer = replay.writes.pop_front().unwrap();

    let removal = replay.driver.cancel_queued(&id);
    replay.feed(json!({"id": steer["id"], "result": {"turnId": "active"}}));

    assert!(replay.snapshot().items.iter().any(|item| item.id == id));
    assert_eq!(removal, Err(DriverError::QueuedInFlight(id.clone())));
    assert!(matches!(
        replay.driver.cancel_queued(&id),
        Err(DriverError::UnknownQueued(_))
    ));
}

#[test]
fn given_a_rejected_steer_should_leave_the_message_cancellable_before_the_fallback() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("first");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "active"}}}));
    replay.feed(json!({"method": "turn/started", "params": {
        "threadId": thread, "turn": {"id": "active"}
    }}));
    replay.text("discard me");
    let id = replay.driver.waiting.back().unwrap().ids.message_id.clone();
    replay.apply(vec![Effect::event(Event::Queued {
        message: crate::conversation::QueuedMessage {
            sender: None,
            id: id.clone(),
            text: "discard me".into(),
            state: crate::conversation::QueueState::HandedOver,
        },
    })]);

    let effects = replay.driver.send_now(&id).unwrap();
    replay.apply(effects);
    let steer = replay.writes.pop_front().unwrap();
    assert_eq!(
        replay.driver.cancel_queued(&id),
        Err(DriverError::QueuedInFlight(id.clone()))
    );
    replay.feed(json!({"id": steer["id"], "error": {"message": "stale turn id"}}));
    assert_eq!(replay.snapshot().queued[0].id, id);
    let effects = replay.driver.cancel_queued(&id).unwrap();
    replay.apply(effects);
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "active", "status": "completed"}
    }}));
    assert!(replay.snapshot().queued.is_empty());
    assert!(replay.writes.is_empty());
    assert!(!replay.snapshot().items.iter().any(|item| item.id == id));
}

#[test]
fn given_codex_updates_should_report_names_notices_search_plans_and_model_capabilities() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    assert!(replay.driver.set_model("not listed").is_err());
    assert!(replay.driver.set_mode("not supported").is_err());
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let effects = replay.driver.read(Read::Models, "model/list", json!({}));
    let Effect::Write(request) = effects else {
        panic!("model list request")
    };
    replay.feed(json!({"id": request["id"], "result": {"data": [
        {"id": "gpt-6.1-sol", "inputModalities": ["text", "image"]},
        {"id": "text-only", "inputModalities": ["text"]},
        {"id": "hidden", "hidden": true},
    ]}}));
    assert!(replay.driver.set_model("hidden").is_err());
    replay.text("Find a source and plan");
    assert_eq!(replay.writes.pop_front().unwrap()["method"], "turn/start");
    let updates = [
        ("thread/name/updated", json!({"threadName": "Research"})),
        (
            "account/updated",
            json!({"authMode": "chatgpt", "planType": "team", "email": "omit@example.com"}),
        ),
        (
            "account/rateLimits/updated",
            json!({"rateLimits": {
                "primary": {"usedPercent": 94, "resetsAt": 4200}, "secondary": {"usedPercent": 100, "resetsAt": 5000},
                "rateLimitReachedType": "rateLimitReached",
            }}),
        ),
        (
            "mcpServer/startupStatus/updated",
            json!({"name": "example", "status": "failed", "failureReason": "auth"}),
        ),
        ("model/rerouted", json!({"toModel": "text-only"})),
        ("warning", json!({"message": "Using fallback model"})),
        (
            "error",
            json!({"willRetry": true, "error": {"message": "Retrying in 1 second"}}),
        ),
        (
            "error",
            json!({"willRetry": false, "error": {"message": "Usage limit exceeded"}}),
        ),
        (
            "item/completed",
            json!({"item": {"id": "search", "type": "webSearch", "query": "protocol",
            "action": {"type": "openPage", "url": "https://example.com/"}}}),
        ),
        (
            "item/completed",
            json!({"item": {"id": "plan", "type": "plan", "text": "Read the source."}}),
        ),
    ];
    for (method, mut params) in updates {
        params["threadId"] = json!(thread);
        replay.feed(json!({"method": method, "params": params}));
    }
    replay.feed(json!({"method": "turn/completed", "params": {"threadId": thread, "turn": {
        "id": "active", "status": "failed", "error": {"message": "Usage limit", "codexErrorInfo": "usageLimitExceeded"}
    }}}));
    let snapshot = replay.snapshot();
    assert_eq!(snapshot.session.title.as_deref(), Some("Research"));
    assert_eq!(
        snapshot.session.account.unwrap().plan.as_deref(),
        Some("team")
    );
    assert_eq!(snapshot.session.current_model.as_deref(), Some("text-only"));
    assert!(!snapshot.capabilities.attachments);
    // The fullest window (the secondary, at 100%) decides.
    let limit = snapshot.session.rate_limit.unwrap();
    assert_eq!(
        (limit.status, limit.utilization, limit.resets_at_ms),
        (RateLimitStatus::Limited, Some(1.0), Some(5000000))
    );
    assert_eq!(
        snapshot.turn.unwrap().failure,
        Some(FailureKind::UsageLimit)
    );
    assert!(
        snapshot
            .session
            .mcp_servers
            .iter()
            .any(|s| s.name == "example" && s.status == McpServerStatus::NeedsAuth)
    );
    assert!(snapshot.items.iter().any(|i| matches!(&i.body,
        ItemBody::WebSearch { query, results } if query == "protocol" && results[0].url == "https://example.com/")));
    // A `plan` item is a `<proposed_plan>` block: a plan proposal.
    assert!(snapshot.items.iter().any(|i| matches!(&i.body,
        ItemBody::PlanProposal { text } if text == "Read the source.")));
    for (expected, severity) in [
        ("Using fallback model", NoticeLevel::Warning),
        ("Retrying in 1 second", NoticeLevel::Warning),
        ("Usage limit exceeded", NoticeLevel::Error),
    ] {
        assert!(snapshot.items.iter().any(|i| matches!(&i.body,
            ItemBody::Notice { text, level } if text == expected && *level == severity)));
    }
    let image = UserMessage {
        attachments: vec![Attachment {
            path: "red.png".into(),
            mime: "image/png".into(),
        }],
        ..Default::default()
    };
    assert!(replay.driver.send_message(&image).is_err());
    assert!(replay.writes.is_empty());
}

#[test]
fn given_a_goal_should_use_native_thread_state_without_starting_a_model_turn() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let prior_turn = replay.snapshot().turn;
    let thread_id = replay.snapshot().thread.native_session_id.unwrap();
    for (text, method, params, result) in [
        (
            "/goal Verify the fixture",
            "thread/goal/set",
            json!({"threadId": thread_id, "objective":"Verify the fixture", "status":"active", "origin":"user"}),
            json!({"goal":{"threadId":thread_id,"objective":"Verify the fixture","status":"active"}}),
        ),
        (
            "/goal pause",
            "thread/goal/set",
            json!({"threadId": thread_id, "status":"paused", "origin":"user"}),
            json!({"goal":{"threadId":thread_id,"objective":"Verify the fixture","status":"paused"}}),
        ),
        (
            "/goal",
            "thread/goal/get",
            json!({"threadId": thread_id}),
            json!({"goal":{"threadId":thread_id,"objective":"Verify the fixture","status":"paused"}}),
        ),
        (
            "/goal clear",
            "thread/goal/clear",
            json!({"threadId": thread_id, "origin":"user"}),
            json!({"cleared":true}),
        ),
    ] {
        replay.text(text);
        let call = replay.writes.pop_front().unwrap();
        assert_eq!(call["method"], method);
        assert_eq!(call["params"], params);
        replay.feed(json!({"id":call["id"], "result":result}));
        assert!(replay.writes.is_empty());
    }
    let snapshot = replay.snapshot();
    assert_eq!(snapshot.session.goal, Some(GoalState::default()));
    assert_eq!(snapshot.turn, prior_turn);
    assert!(
        snapshot
            .session
            .commands
            .iter()
            .any(|command| command.name == "goal")
    );
}

#[test]
fn given_an_active_turn_should_refuse_to_steer_a_native_goal_as_text() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("first");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "active"}}}));
    replay.feed(json!({"method": "turn/started", "params": {
        "threadId": thread, "turn": {"id": "active"}
    }}));
    assert!(replay.driver.can_steer(&UserMessage {
        text: "ordinary steer".into(),
        ..Default::default()
    }));
    let goal = UserMessage {
        text: " /goal Verify the fixture".into(),
        ..Default::default()
    };
    assert!(
        replay
            .driver
            .steer_prepared(
                SendIds {
                    message_id: "goal-input".into(),
                    turn_id: "reserved".into(),
                },
                &goal,
                &[],
            )
            .unwrap()
            .is_none()
    );
    replay.send(goal);
    assert!(replay.writes.is_empty());
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "active", "status": "completed"}
    }}));
    let call = replay.writes.pop_front().unwrap();
    assert_eq!(call["method"], "thread/goal/set");
    assert_eq!(call["params"]["objective"], "Verify the fixture");
    assert!(replay.writes.is_empty());
}

#[test]
fn given_combined_instruction_advisory_should_keep_only_actionable_warnings_in_chat() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread_id = replay.snapshot().thread.native_session_id.unwrap();
    let advisory = "Combined user instructions use 40123 bytes, above the 32768-byte `project_doc_max_bytes` setting. The total includes global and thread instructions. The limit applies only to project files.";
    let truncation =
        "Project instructions in AGENTS.md were truncated at the project_doc_max_bytes limit.";
    let other_warning =
        "Combined user instructions use 40123 bytes, and context compaction is required.";
    for message in [advisory, truncation, other_warning] {
        replay.feed(json!({"method": "warning", "params": {
            "threadId": thread_id, "message": message,
        }}));
    }
    let snapshot = replay.snapshot();
    let warnings: Vec<_> = snapshot
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Notice {
                level: NoticeLevel::Warning,
                text,
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(warnings, [truncation, other_warning]);
}

#[test]
fn given_log_write_advisories_should_keep_actionable_warnings_and_errors_in_chat() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let with_feedback = "Codex couldn't save diagnostic logs to its local database. Use /feedback with logs included before closing Codex, or run `codex doctor` for diagnostics.";
    let without_feedback = "Codex couldn't save diagnostic logs to its local database. Run `codex doctor` for diagnostics.";
    let actionable = format!("{without_feedback} Free up disk space before retrying.");

    for message in [with_feedback, without_feedback, actionable.as_str()] {
        replay.feed(json!({"method": "warning", "params": {"message": message}}));
    }
    replay.feed(json!({"method": "error", "params": {
        "willRetry": false, "error": {"message": without_feedback},
    }}));

    let snapshot = replay.snapshot();
    let notices: Vec<_> = snapshot
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Notice { level, text } => Some((level, text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        notices,
        [
            (&NoticeLevel::Warning, actionable.as_str()),
            (&NoticeLevel::Error, without_feedback),
        ]
    );
}

#[test]
fn given_a_new_choice_during_turn_start_should_apply_it_to_the_following_turn() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();

    let effects = replay.driver.set_model("gpt-5.6-luna").unwrap();
    replay.apply(effects);
    let effects = replay.driver.set_mode("auto").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_model.as_deref(),
        Some("gpt-5.6-luna")
    );
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("auto")
    );
    assert!(replay.writes.is_empty());
    replay.text("use the new settings");
    let first = replay.writes.pop_front().unwrap();
    assert_eq!(first["params"]["model"], "gpt-5.6-luna");
    assert_eq!(first["params"]["approvalPolicy"], "never");

    let effects = replay.driver.set_model("gpt-6.1-sol").unwrap();
    replay.apply(effects);
    let effects = replay.driver.set_mode("accept_edits").unwrap();
    replay.apply(effects);
    replay.text("restore the old settings");
    replay.feed(json!({"id": first["id"], "result": {"turn": {"id": "first"}}}));
    assert_eq!(
        replay.snapshot().session.current_model.as_deref(),
        Some("gpt-6.1-sol")
    );
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("accept_edits")
    );
    assert!(replay.writes.is_empty());
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "first", "status": "completed"}
    }}));
    let second = replay.writes.pop_front().unwrap();
    assert_eq!(second["params"]["model"], "gpt-6.1-sol");
    assert_eq!(second["params"]["approvalPolicy"], "on-request");
    replay.feed(json!({"id": second["id"], "error": {"message": "model unavailable"}}));
    let snapshot = replay.snapshot();
    assert_eq!(
        snapshot.session.current_model.as_deref(),
        Some("gpt-5.6-luna")
    );
    assert_eq!(snapshot.session.current_mode.as_deref(), Some("auto"));
    assert!(snapshot.items.iter().any(|i| matches!(&i.body,
        ItemBody::Notice { level: NoticeLevel::Error, text } if text == "model unavailable")));
    assert!(!replay.driver.busy());
}

#[test]
fn given_codex_effort_changes_should_stage_them_and_send_the_next_turn() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    // Codex's own model list: which models take which efforts.
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let effects = replay.driver.read(Read::Models, "model/list", json!({}));
    let Effect::Write(request) = effects else {
        panic!("model list request")
    };
    replay.feed(json!({"id": request["id"], "result": {"data": [
        {"id": "reasoning", "supportedReasoningEfforts": [
            {"reasoningEffort": "low"}, {"reasoningEffort": "high"}
        ], "defaultReasoningEffort": "medium"},
        {"id": "plain", "inputModalities": ["text"]},
    ]}}));
    // The current model has no effort list until one that does is chosen.
    assert!(!replay.snapshot().capabilities.set_effort);

    let effects = replay.driver.set_model("reasoning").unwrap();
    replay.apply(effects);
    assert!(replay.snapshot().capabilities.set_effort);
    let efforts: Vec<String> = {
        let snapshot = replay.snapshot();
        snapshot
            .session
            .efforts
            .iter()
            .map(|e| e.id.clone())
            .collect()
    };
    assert_eq!(efforts, ["low", "high"]);

    // An effort the model did not list is refused without staging.
    assert!(replay.driver.set_effort("max").is_err());
    let effects = replay.driver.set_effort("high").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("high"),
        "the staged selection shows at once"
    );
    assert!(replay.writes.is_empty());

    replay.text("think hard");
    let first = replay.writes.pop_front().unwrap();
    assert_eq!(first["method"], "turn/start");
    assert_eq!(first["params"]["effort"], "high");

    // Applied once the turn starts; a switch to a model without efforts
    // clears the list and resets the effort to what it runs with.
    replay.feed(json!({"id": first["id"], "result": {"turn": {"id": "first"}}}));
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "first", "status": "completed"}
    }}));
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("high")
    );

    let effects = replay.driver.set_model("plain").unwrap();
    replay.apply(effects);
    let session = &replay.snapshot().session;
    assert!(session.efforts.is_empty(), "no effort list for this model");
    assert!(!replay.snapshot().capabilities.set_effort);
    replay.text("no effort now");
    let second = replay.writes.pop_front().unwrap();
    assert_eq!(second["params"]["model"], "plain");
    assert!(second["params"].get("effort").is_none());
}

#[test]
fn given_configured_sandboxes_should_keep_the_outbound_policy_after_mode_changes() {
    use crate::conversation::driver::CodexSandbox;

    for (sandbox, thread_sandbox, turn_sandbox, permission, approval) in [
        (
            CodexSandbox::ReadOnly,
            "read-only",
            "readOnly",
            PermissionMode::Ask,
            "untrusted",
        ),
        (
            CodexSandbox::WorkspaceWrite,
            "workspace-write",
            "workspaceWrite",
            PermissionMode::AcceptEdits,
            "on-request",
        ),
        (
            CodexSandbox::DangerFullAccess,
            "danger-full-access",
            "dangerFullAccess",
            PermissionMode::Auto,
            "never",
        ),
    ] {
        for resume in [None, Some("saved".to_owned())] {
            let mut replay = Replay::new(permission, resume.clone());
            replay.driver.options.codex_sandbox = Some(sandbox);
            replay.writes.clear();
            replay.incoming(json!({"id": 1, "result": {}}));
            replay.assert_write(json!({"method": "initialized"}));
            let open = replay.writes.pop_front().unwrap();
            assert_eq!(
                open["method"],
                if resume.is_some() {
                    "thread/resume"
                } else {
                    "thread/start"
                }
            );
            assert_eq!(open["params"]["sandbox"], thread_sandbox);
            assert_eq!(open["params"]["approvalPolicy"], approval);

            replay.feed(json!({"id": open["id"], "result": {
                "thread": {"id": "saved"}, "approvalPolicy": approval, "sandbox": {"type": turn_sandbox},
            }}));
            replay.answer_models();
            replay.writes.clear();

            for (mode, expected_approval, expected_sandbox) in [
                (None, approval, turn_sandbox),
                (Some("plan"), "never", "readOnly"),
                (Some("accept_edits"), "on-request", turn_sandbox),
                (None, "on-request", turn_sandbox),
            ] {
                if let Some(mode) = mode {
                    replay.driver.set_mode(mode).unwrap();
                }
                replay.text("Check the policy");
                let turn = replay.writes.pop_front().unwrap();
                assert_eq!(turn["method"], "turn/start");
                assert_eq!(
                    turn["params"]["sandboxPolicy"],
                    json!({"type": expected_sandbox})
                );
                assert_eq!(turn["params"]["approvalPolicy"], expected_approval);
                replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "turn"}}}));
                replay.feed(json!({"method": "turn/completed", "params": {
                    "threadId": "saved", "turn": {"id": "turn", "status": "completed"},
                }}));
            }
        }
    }
}

#[test]
fn given_an_initial_plan_should_restore_codexs_native_sandbox_when_leaving_plan() {
    for (resume, native_policy) in [
        (
            None,
            json!({"type": "workspaceWrite", "excludeSlashTmp": true}),
        ),
        (
            Some("saved".to_owned()),
            json!({"type": "readOnly", "networkAccess": false}),
        ),
    ] {
        let mut replay = Replay::new(PermissionMode::Plan, resume.clone());
        replay.writes.clear();
        replay.incoming(json!({"id": 1, "result": {}}));
        replay.assert_write(json!({"method": "initialized"}));
        let probe = replay.writes.pop_front().unwrap();
        assert_eq!(probe["method"], "thread/start");
        assert_eq!(probe["params"], json!({"cwd": "/work", "ephemeral": true}));
        replay.feed(json!({"id": probe["id"], "result": {
            "thread": {"id": "probe"}, "sandbox": native_policy,
        }}));

        replay.assert_write(json!({
            "id": 3, "method": "thread/unsubscribe", "params": {"threadId": "probe"},
        }));
        let open = replay.writes.pop_front().unwrap();
        assert_eq!(
            open["method"],
            if resume.is_some() {
                "thread/resume"
            } else {
                "thread/start"
            }
        );
        assert_eq!(open["params"]["sandbox"], "read-only");
        assert_eq!(open["params"]["approvalPolicy"], "never");
        replay.feed(json!({"id": open["id"], "result": {
            "thread": {"id": "saved"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly"},
        }}));
        replay.writes.clear();

        replay.driver.set_mode("accept_edits").unwrap();
        replay.text("Edit if the native sandbox allows it");
        let turn = replay.writes.pop_front().unwrap();
        assert_eq!(turn["method"], "turn/start");
        assert_eq!(turn["params"]["sandboxPolicy"], native_policy);
        assert_eq!(turn["params"]["approvalPolicy"], "on-request");
    }
}

#[test]
fn given_an_automatically_restored_plan_chat_should_recover_its_sandbox_before_leaving_plan() {
    let mut replay = Replay::new(PermissionMode::Plan, Some("saved".into()));
    replay.driver.options.restore_only = true;
    replay.writes.clear();
    replay.feed(json!({"id": 1, "result": {}}));
    replay.assert_write(json!({"method": "initialized"}));
    let resume = replay.writes.pop_front().unwrap();
    assert_eq!(resume["method"], "thread/resume");
    assert_eq!(resume["params"]["sandbox"], "read-only");
    assert!(replay.writes.is_empty());
    replay.feed(json!({"id": resume["id"], "result": {
        "thread": {"id": "saved"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly"},
    }}));
    assert!(
        replay
            .writes
            .iter()
            .all(|frame| frame["method"] != "thread/start")
    );
    replay.writes.clear();

    let activation = replay.driver.activate();
    replay.apply(activation);
    let probe = replay.writes.pop_front().unwrap();
    assert_eq!(probe["method"], "thread/start");
    assert_eq!(probe["params"]["ephemeral"], true);

    replay.driver.set_mode("accept_edits").unwrap();
    replay.text("Edit in the original sandbox");
    assert!(
        replay.writes.is_empty(),
        "wait for the original policy before sending"
    );

    let sandbox = json!({"type": "workspaceWrite", "excludeSlashTmp": true});
    replay.feed(json!({"id": probe["id"], "result": {
        "thread": {"id": "probe"}, "sandbox": sandbox,
    }}));
    let unsubscribe = replay.writes.pop_front().unwrap();
    assert_eq!(unsubscribe["method"], "thread/unsubscribe");
    assert_eq!(unsubscribe["params"]["threadId"], "probe");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    assert_eq!(turn["params"]["threadId"], "saved");
    assert_eq!(turn["params"]["sandboxPolicy"], sandbox);
    assert_eq!(turn["params"]["approvalPolicy"], "on-request");
}

#[test]
fn given_a_listed_slash_skill_should_keep_literal_history_and_send_native_skill_with_context() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay
        .driver
        .skills
        .push(("example".into(), "/skills/example/SKILL.md".into()));
    replay.send(UserMessage {
        text: "/example hello".into(),
        sender: Some(crate::conversation::Sender {
            source: crate::conversation::SenderSource::ManagedAgent,
            id: Some("ag-sender".into()),
            name: Some("Builder".into()),
            worktree_id: None,
            machine: None,
        }),
        ..Default::default()
    });
    let rpc = replay.writes.back().unwrap();
    assert_eq!(rpc["method"], "turn/start");
    let input = rpc["params"]["input"].as_array().unwrap();
    assert_eq!(input[0]["text"], "$example hello");
    assert_eq!(
        input[1],
        json!({"type":"skill","name":"example","path":"/skills/example/SKILL.md"})
    );
    assert!(input[2]["text"].as_str().unwrap().contains("ag-sender"));
    assert!(replay.snapshot().items.iter().any(|item| {
        matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "/example hello")
            && item
                .sender
                .as_ref()
                .and_then(|sender| sender.name.as_deref())
                == Some("Builder")
    }));
}

#[test]
fn given_slash_input_before_skills_load_should_wait_and_send_only_a_discovered_native_skill() {
    for discovered in [true, false] {
        let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
        let init = replay.writes.pop_front().unwrap();
        replay.feed(json!({"id": init["id"], "result": {}}));
        assert_eq!(replay.writes.pop_front().unwrap()["method"], "initialized");
        let resume = replay.writes.pop_front().unwrap();
        assert_eq!(resume["method"], "thread/resume");
        replay.feed(json!({"id": resume["id"], "result": {"thread": {"id": "saved"}}}));
        let skills = replay
            .writes
            .drain(..)
            .find(|frame| frame["method"] == "skills/list")
            .unwrap();
        replay.text("/example hello");
        assert!(replay.writes.is_empty());
        if discovered {
            replay.feed(json!({"id": skills["id"], "result": {
                "data": [{"cwd": "/work", "skills": [{
                    "name":"example", "path":"/skills/example/SKILL.md", "enabled":true
                }]}]
            }}));
            let turn = replay.writes.pop_front().unwrap();
            assert_eq!(turn["method"], "turn/start");
            assert_eq!(turn["params"]["threadId"], "saved");
            assert_eq!(turn["params"]["input"][0]["text"], "$example hello");
            assert_eq!(
                turn["params"]["input"][1],
                json!({
                    "type": "skill", "name": "example", "path": "/skills/example/SKILL.md"
                })
            );
        } else {
            replay.feed(json!({"id": skills["id"], "error": {"message": "skills unavailable"}}));
            let turn = replay.snapshot().turn.unwrap();
            assert_eq!(turn.status, TurnStatus::Failed);
            assert_eq!(
                turn.error.as_deref(),
                Some("/example is not available in Codex managed chat.")
            );
        }
        assert!(replay.writes.is_empty());
    }
}

#[test]
fn given_a_compact_slash_submission_should_keep_its_assigned_turn_for_the_native_result() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let ids = SendIds {
        message_id: "compact-message".into(),
        turn_id: "compact-turn".into(),
    };
    let effects = replay
        .driver
        .send_with_ids(
            ids,
            &UserMessage {
                text: "/compact".into(),
                ..Default::default()
            },
        )
        .unwrap();
    replay.apply(effects);
    let rpc = replay.writes.back().unwrap();
    assert_eq!(rpc["method"], "thread/compact/start");
    let id = rpc["id"].clone();
    replay.feed(json!({"id":id,"error":{"message":"compaction failed"}}));
    let snapshot = replay.snapshot();
    let turn = snapshot.turn.unwrap();
    assert_eq!(turn.id, "compact-turn");
    assert_eq!(turn.status, TurnStatus::Failed);
    assert!(
        snapshot
            .items
            .iter()
            .any(|item| item.id == "compact-message")
    );
}

fn reasoning(replay: &Replay) -> (String, bool, ItemStatus) {
    replay
        .snapshot()
        .items
        .iter()
        .find_map(|item| match &item.body {
            ItemBody::Reasoning { text, summary } => Some((text.clone(), *summary, item.status)),
            _ => None,
        })
        .expect("a reasoning item")
}

#[test]
fn given_a_streamed_reasoning_summary_should_mark_it_as_a_summary() {
    // given: a turn running, then codex-summary 18-23, a summary streamed
    // and completed
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("explain");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "t"}}}));
    let feed = |replay: &mut Replay, line: usize| {
        let mut frame = frames(SUMMARY).nth(line - 1).unwrap()["frame"].clone();
        frame["params"]["threadId"] = json!(thread);
        replay.feed(frame);
    };
    feed(&mut replay, 18);

    // then: streaming
    let (_, summary, _) = reasoning(&replay);
    assert!(summary);

    // when
    for line in 19..=23 {
        feed(&mut replay, line);
    }

    // then
    let (text, summary, status) = reasoning(&replay);
    assert_eq!(
        text,
        "**Checking the file**\n\nI read app.py.\n\nThen I answer."
    );
    assert!(summary);
    assert_eq!(status, ItemStatus::Completed);
}

#[test]
fn given_raw_reasoning_should_not_call_it_a_summary() {
    let item = item(
        "",
        &json!({"type": "reasoning", "id": "rs", "summary": [], "content": ["thinking"]}),
        true,
        None,
    )
    .unwrap();
    assert!(matches!(
        item.body,
        ItemBody::Reasoning { summary: false, .. }
    ));
}

#[test]
fn given_a_model_chosen_while_a_turn_starts_should_offer_that_models_efforts() {
    // given: "reasoning" rides a turn/start still unanswered
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let effects = replay.driver.read(Read::Models, "model/list", json!({}));
    let Effect::Write(request) = effects else {
        panic!("model list request")
    };
    replay.feed(json!({"id": request["id"], "result": {"data": [
        {"id": "reasoning", "supportedReasoningEfforts": [
            {"reasoningEffort": "low"}, {"reasoningEffort": "high"}
        ]},
        {"id": "deep", "supportedReasoningEfforts": [{"reasoningEffort": "xhigh"}]},
    ]}}));
    let effects = replay.driver.set_model("reasoning").unwrap();
    replay.apply(effects);
    replay.text("first");
    assert_eq!(replay.writes.pop_front().unwrap()["method"], "turn/start");

    // when: the next turn's model is chosen before Codex answers
    let effects = replay.driver.set_model("deep").unwrap();
    replay.apply(effects);

    // then
    let efforts: Vec<String> = replay
        .snapshot()
        .session
        .efforts
        .iter()
        .map(|e| e.id.clone())
        .collect();
    assert_eq!(efforts, ["xhigh"]);
    assert!(replay.driver.set_effort("xhigh").is_ok());
    assert!(replay.driver.set_effort("low").is_err());
}

#[test]
fn given_every_session_should_ask_codex_for_the_experimental_api() {
    for permission in [PermissionMode::AgentDefault, PermissionMode::Plan] {
        let mut driver = CodexDriver::new(OpenOptions {
            cwd: "/work".into(),
            permission,
            ..Default::default()
        });
        let init = driver
            .start()
            .into_iter()
            .find_map(|effect| match effect {
                Effect::Write(frame) if frame["method"] == "initialize" => Some(frame),
                _ => None,
            })
            .unwrap();
        assert_eq!(init["params"]["capabilities"]["experimentalApi"], true);
    }
}

#[test]
fn given_the_real_usage_limit_read_should_show_the_account_limited_until_its_reset() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let Effect::Write(request) =
        replay
            .driver
            .read(Read::RateLimits, "account/rateLimits/read", Value::Null)
    else {
        panic!("rate limit read")
    };
    let recorded = frames(USAGE_LIMIT)
        .find(|line| line["dir"] == "in" && line["frame"]["result"]["rateLimits"].is_object())
        .unwrap()["frame"]
        .clone();
    replay.feed(json!({"id": request["id"], "result": recorded["result"]}));
    let limit = replay.snapshot().session.rate_limit.unwrap();
    assert_eq!(
        (limit.status, limit.utilization, limit.resets_at_ms),
        (RateLimitStatus::Limited, Some(1.0), Some(1_796_888_303_000))
    );

    // A rolling update for another bucket, with no windows, is not this
    // account's limit and changes nothing.
    for frame in incoming(USAGE_LIMIT, "account/rateLimits/updated") {
        replay.feed(frame);
    }
    assert_eq!(replay.snapshot().session.rate_limit.unwrap(), limit);
}

#[test]
fn given_sparse_rate_limit_updates_should_keep_both_windows_and_warn_before_the_limit() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let updates: Vec<Value> = incoming(STATUS, "account/rateLimits/updated").collect();
    // The first carries both windows: 93% of five hours, 41% of a week.
    replay.feed(updates[0].clone());
    let warned = replay.snapshot().session.rate_limit.unwrap();
    assert_eq!(warned.status, RateLimitStatus::Warning);
    assert_eq!(warned.utilization, Some(0.93));
    assert_eq!(
        warned.resets_at_ms,
        Some(
            updates[0]["params"]["rateLimits"]["primary"]["resetsAt"]
                .as_i64()
                .unwrap()
                * 1000
        )
    );
    // Codex then reports null windows after responses that carried no
    // headers: the last reading stands.
    let nulls = updates
        .iter()
        .filter(|u| u["params"]["rateLimits"]["primary"].is_null())
        .count();
    assert!(nulls >= 3);
    for update in &updates[1..] {
        if update["params"]["rateLimits"]["primary"].is_null() {
            replay.feed(update.clone());
            assert_eq!(replay.snapshot().session.rate_limit.unwrap(), warned);
        } else {
            replay.feed(update.clone());
            break;
        }
    }
    // A 429 fills the five-hour window and marks the limit reached.
    let limited = replay.snapshot().session.rate_limit.unwrap();
    assert_eq!(limited.status, RateLimitStatus::Limited);
    assert_eq!(limited.utilization, Some(1.0));
}

#[test]
fn given_web_search_results_should_list_each_hit_and_fall_back_to_the_opened_page() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    for mut frame in incoming(WEB, "item/completed") {
        frame["params"]["threadId"] = json!(thread);
        replay.feed(frame);
    }
    let searches: Vec<(String, Vec<WebResult>)> = replay
        .snapshot()
        .items
        .into_iter()
        .filter_map(|item| match item.body {
            ItemBody::WebSearch { query, results } => Some((query, results)),
            _ => None,
        })
        .collect();
    assert_eq!(searches.len(), 4);
    assert_eq!(searches[0].0, "codex app-server docs");
    assert_eq!(
        searches[0].1,
        [
            WebResult {
                title: "Codex app-server docs".into(),
                url: "https://example.com/docs".into(),
                snippet: None,
            },
            WebResult {
                title: "Guide".into(),
                url: "https://example.org/guide".into(),
                snippet: None,
            },
        ]
    );
    // Opening a page: the page is the result.
    assert_eq!(searches[1].1[0].url, "https://example.com/docs");
    assert_eq!(searches[2].0, "'JSON-RPC' in https://example.com/docs");
    // A hosted search returns no hits.
    assert!(searches[3].1.is_empty());
}

#[test]
fn given_recorded_mcp_elicitations_should_offer_approvals_and_forms_and_deliver_the_answers() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let lines: Vec<Value> = frames(ELICIT).collect();
    // Each elicitation and the answer the scripted client sent it.
    let exchanges: Vec<(Value, Value)> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| {
            line["dir"] == "in" && line["frame"]["method"] == "mcpServer/elicitation/request"
        })
        .map(|(at, line)| {
            let id = &line["frame"]["id"];
            let answer = lines[at..]
                .iter()
                .find(|l| {
                    l["dir"] == "out" && &l["frame"]["id"] == id && l["frame"]["result"].is_object()
                })
                .unwrap()["frame"]["result"]
                .clone();
            (line["frame"].clone(), answer)
        })
        .collect();
    assert_eq!(exchanges.len(), 5);
    let mut expected = Vec::new();
    for (request, recorded) in exchanges {
        replay.feed(request.clone());
        let pending = replay
            .snapshot()
            .requests
            .into_iter()
            .find(|r| r.status == RequestStatus::Pending)
            .expect("an open request");
        let approval = request["params"]["_meta"]["codex_approval_kind"] == "mcp_tool_call";
        let decision = if approval {
            let ids: Vec<&str> = pending.options.iter().map(|o| o.id.as_str()).collect();
            assert_eq!(
                ids,
                [
                    "accept",
                    "accept-session",
                    "accept-always",
                    "decline",
                    "cancel"
                ]
            );
            assert_eq!(pending.title, "Run the elicit tool ask");
            assert_eq!(pending.server.as_deref(), Some("elicit"));
            assert_eq!(pending.url, None);
            let persisted = recorded["_meta"]["persist"] == "session";
            Decision {
                option_id: Some(
                    if persisted {
                        "accept-session"
                    } else {
                        "accept"
                    }
                    .into(),
                ),
                ..Default::default()
            }
        } else {
            assert_eq!(pending.kind, RequestKind::Question);
            assert_eq!(pending.title, "Where should I deploy?");
            let mut ids: Vec<&str> = pending.questions.iter().map(|q| q.id.as_str()).collect();
            ids.sort_unstable();
            assert_eq!(ids, ["confirm", "notes", "target"]);
            expected.push(match recorded["action"].as_str().unwrap() {
                "accept" => (
                    QuestionOutcome::Answered,
                    "Yes, after lunch, staging".to_owned(),
                ),
                "decline" => (QuestionOutcome::Declined, String::new()),
                _ => (QuestionOutcome::Cancelled, String::new()),
            });
            match recorded["action"].as_str().unwrap() {
                "accept" => Decision {
                    answers: [
                        ("target".to_owned(), vec!["staging".to_owned()]),
                        ("notes".to_owned(), vec!["after lunch".to_owned()]),
                        ("confirm".to_owned(), vec!["Yes".to_owned()]),
                    ]
                    .into(),
                    ..Default::default()
                },
                action => Decision {
                    option_id: Some(action.into()),
                    ..Default::default()
                },
            }
        };
        let effects = replay.driver.respond(&pending.id, &decision).unwrap();
        replay.apply(effects);
        let sent = replay.writes.pop_front().unwrap();
        assert_eq!(sent["id"], request["id"]);
        assert_eq!(sent["result"], recorded, "answer to {request}");
    }
    assert!(replay.writes.is_empty());
    // Each form leaves how it ended in the transcript; approvals do not.
    let ended: Vec<(QuestionOutcome, String)> = replay
        .snapshot()
        .items
        .into_iter()
        .filter_map(|item| match item.body {
            ItemBody::Question {
                outcome,
                summary,
                server,
                ..
            } => {
                assert_eq!(server.as_deref(), Some("elicit"));
                assert!(item.id.starts_with("question:"));
                Some((outcome, summary))
            }
            _ => None,
        })
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(ended, expected);
}

#[test]
fn given_a_question_codex_resolves_itself_should_leave_it_cancelled_in_the_transcript() {
    // given: a form Codex asks
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let form = frames(ELICIT)
        .find(|line| {
            line["dir"] == "in"
                && line["frame"]["method"] == "mcpServer/elicitation/request"
                && line["frame"]["params"]["_meta"]["codex_approval_kind"] != "mcp_tool_call"
        })
        .unwrap()["frame"]
        .clone();
    replay.feed(form.clone());
    assert_eq!(replay.snapshot().requests.len(), 1);

    // when: Codex resolves it without this client's answer (the turn stopped)
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.feed(json!({"method": "serverRequest/resolved",
        "params": {"threadId": thread, "requestId": form["id"]}}));

    // then
    let snapshot = replay.snapshot();
    assert!(snapshot.requests.is_empty());
    assert!(snapshot.items.iter().any(|item| matches!(&item.body,
        ItemBody::Question { outcome: QuestionOutcome::Cancelled, title, .. }
            if title == "Where should I deploy?")));
}

#[test]
fn given_a_url_elicitation_should_show_the_link_and_accept_once_it_is_opened() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay.feed(
        json!({"id": 9, "method": "mcpServer/elicitation/request", "params": {
            "threadId": "t", "serverName": "docs", "mode": "url", "elicitationId": "e1",
            "message": "Sign in to continue", "url": "https://example.com/login",
        }}),
    );
    let pending = replay.snapshot().requests.pop().unwrap();
    assert_eq!(pending.url.as_deref(), Some("https://example.com/login"));
    assert_eq!(pending.server.as_deref(), Some("docs"));
    assert_eq!(pending.detail, "Sign in to continue");
    let effects = replay
        .driver
        .respond(
            &pending.id,
            &Decision {
                option_id: Some("accept".into()),
                ..Default::default()
            },
        )
        .unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.writes.pop_front().unwrap()["result"],
        json!({"action": "accept", "content": null})
    );
}

#[test]
fn given_review_arguments_should_start_the_recorded_review_targets() {
    // The targets the capture sent, from the TUI's review presets.
    let recorded: Vec<Value> = frames(REVIEW)
        .filter(|line| line["dir"] == "out" && line["frame"]["method"] == "review/start")
        .map(|line| line["frame"]["params"]["target"].clone())
        .collect();
    let sha = recorded[1]["sha"].as_str().unwrap().to_owned();
    let (uncommitted, custom) = recorded_review_targets();
    let custom_with = |instructions: &str| {
        let mut target = custom.clone();
        target["instructions"] = json!(instructions);
        target
    };
    for (arguments, expected) in [
        ("/review", uncommitted.clone()),
        ("/review base main", recorded[0].clone()),
        ("/review --base main", recorded[0].clone()),
        (
            &*format!("/review commit {sha} Change add"),
            recorded[1].clone(),
        ),
        (
            &*format!("/review commit {sha}"),
            json!({"type": "commit", "sha": sha}),
        ),
        ("/review Check the error handling", custom.clone()),
        (
            "/review base the error handling",
            custom_with("base the error handling"),
        ),
        (
            "/review commit message wording",
            custom_with("commit message wording"),
        ),
    ] {
        let mut replay = Replay::new(PermissionMode::AgentDefault, None);
        replay.play(STARTUP);
        replay.text(arguments);
        let start = replay.writes.pop_front().unwrap();
        assert_eq!(start["method"], "review/start", "{arguments}");
        assert_eq!(start["params"]["target"], expected, "{arguments}");
        assert_eq!(start["params"]["delivery"], "inline");
        // The typed command is kept as the message, marked as a review.
        let reviews: Vec<ReviewTarget> = replay
            .snapshot()
            .items
            .into_iter()
            .filter_map(|item| match item.body {
                ItemBody::UserMessage { text, review, .. } if text == arguments => review,
                _ => None,
            })
            .collect();
        assert_eq!(
            serde_json::to_value(&reviews).unwrap(),
            json!([review_contract(&expected)]),
            "{arguments}"
        );
    }
}

/// The `uncommittedChanges` and `custom` targets codex-review-targets sent.
fn recorded_review_targets() -> (Value, Value) {
    let targets: Vec<Value> = frames(REVIEW_TARGETS)
        .filter(|line| line["dir"] == "out" && line["frame"]["method"] == "review/start")
        .map(|line| line["frame"]["params"]["target"].clone())
        .collect();
    assert_eq!(targets[0]["type"], "uncommittedChanges");
    assert_eq!(targets[1]["type"], "custom");
    (targets[0].clone(), targets[1].clone())
}

/// A `review/start` target in the contract's own shape.
fn review_contract(native: &Value) -> Value {
    match native["type"].as_str().unwrap() {
        "uncommittedChanges" => json!({"type": "uncommitted"}),
        "baseBranch" => json!({"type": "base_branch", "branch": native["branch"]}),
        "commit" => {
            let mut target = json!({"type": "commit", "sha": native["sha"]});
            if let Some(title) = native.get("title") {
                target["title"] = title.clone();
            }
            target
        }
        _ => json!({"type": "custom", "instructions": native["instructions"]}),
    }
}

#[test]
fn given_a_reverted_thread_listed_twice_should_list_it_once_with_its_latest_state() {
    // After thread/revert, Codex 0.173 lists the new rollout and the stale
    // one under the same thread id.
    let listed = frames(SESSIONS)
        .filter(|line| line["dir"] == "in" && line["frame"]["result"]["data"].is_array())
        .last()
        .unwrap()["frame"]["result"]
        .clone();
    assert_eq!(listed["data"].as_array().unwrap().len(), 4);
    let mut driver = CodexDriver::new(OpenOptions {
        cwd: "/work".into(),
        ..Default::default()
    });
    driver.start();
    let request = driver
        .list_sessions("list-1".into())
        .unwrap()
        .into_iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == "thread/list" => Some(frame),
            _ => None,
        })
        .unwrap();
    let sessions = driver
        .handle(&json!({"id": request["id"], "result": listed}))
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeSessions { request_id, result } => {
                assert_eq!(request_id, "list-1");
                Some(result.unwrap())
            }
            _ => None,
        })
        .unwrap();
    let ids: Vec<&str> = sessions
        .iter()
        .map(|session| &session.id[session.id.len() - 6..])
        .collect();
    assert_eq!(ids, ["9ee52b", "85e22e", "b41f4b"]);
    // Codex reports seconds; the session carries milliseconds.
    let first = listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|thread| thread["id"] == sessions[0].id.as_str())
        .unwrap();
    assert_eq!(
        sessions[0].updated_at_ms,
        Some(first["updatedAt"].as_i64().unwrap() * 1000)
    );
    assert_eq!(
        sessions[0].created_at_ms,
        Some(first["createdAt"].as_i64().unwrap() * 1000)
    );

    // and whichever row comes first, the newer rollout is the one kept: the
    // capture lists it first, so the stale one goes first here as well.
    let rows = listed["data"].as_array().unwrap();
    let twice = rows
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .find(|id| rows.iter().filter(|row| row["id"] == *id).count() == 2)
        .unwrap();
    let newest = rows
        .iter()
        .filter(|row| row["id"] == twice)
        .map(|row| row["updatedAt"].as_i64().unwrap())
        .max()
        .unwrap();
    let mut stale_first = rows.clone();
    stale_first.sort_by_key(|row| (row["id"] != twice, row["updatedAt"].as_i64()));
    assert_ne!(stale_first[0]["updatedAt"].as_i64(), Some(newest));
    let request = driver
        .list_sessions("list-2".into())
        .unwrap()
        .into_iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == "thread/list" => Some(frame),
            _ => None,
        })
        .unwrap();
    let sessions = driver
        .handle(&json!({"id": request["id"], "result": {"data": stale_first}}))
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeSessions { result, .. } => Some(result.unwrap()),
            _ => None,
        })
        .unwrap();
    let kept: Vec<_> = sessions.iter().filter(|s| s.id == twice).collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].updated_at_ms, Some(newest * 1000));
}

#[test]
fn given_codex_should_offer_the_list_sessions_action_its_thread_list_serves() {
    let driver = CodexDriver::new(OpenOptions::default());
    assert!(driver.capabilities().list_sessions);
}

#[test]
fn given_a_model_change_should_drop_a_staged_effort_the_new_model_does_not_take() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let Effect::Write(request) = replay.driver.read(Read::Models, "model/list", json!({})) else {
        panic!("model list request")
    };
    let efforts = |list: &[&str]| -> Vec<Value> {
        list.iter().map(|e| json!({"reasoningEffort": e})).collect()
    };
    replay.feed(json!({"id": request["id"], "result": {"data": [
        {"id": "gpt-6.2-sol", "supportedReasoningEfforts": efforts(&["low", "medium", "high", "xhigh", "max", "ultra"]), "defaultReasoningEffort": "low"},
        {"id": "gpt-6-luna", "supportedReasoningEfforts": efforts(&["low", "medium", "high", "xhigh", "max"]), "defaultReasoningEffort": "medium"},
    ]}}));
    let effects = replay.driver.set_model("gpt-6.2-sol").unwrap();
    replay.apply(effects);
    let effects = replay.driver.set_effort("ultra").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("ultra")
    );

    let effects = replay.driver.set_model("gpt-6-luna").unwrap();
    replay.apply(effects);
    let session = replay.snapshot().session;
    assert!(session.efforts.iter().all(|e| e.id != "ultra"));
    assert_ne!(session.current_effort.as_deref(), Some("ultra"));
    replay.text("think");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["model"], "gpt-6-luna");
    let sent = turn["params"]["effort"].as_str().unwrap();
    assert_eq!(session.current_effort.as_deref(), Some(sent));
    assert_ne!(sent, "ultra");
}

/// Every `imageGeneration` item in a capture, wherever it is nested.
fn image_items(recording: &str) -> Vec<Value> {
    fn walk(value: &Value, out: &mut Vec<Value>) {
        match value {
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some("imageGeneration") {
                    out.push(value.clone());
                }
                map.values().for_each(|v| walk(v, out));
            }
            Value::Array(list) => list.iter().for_each(|v| walk(v, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    frames(recording).for_each(|line| walk(&line, &mut out));
    out
}

#[test]
fn given_a_saved_generated_image_should_show_the_file_and_the_revised_prompt() {
    let recorded = image_items(IMAGE);
    assert_eq!(recorded.len(), 2);
    let item = item("s", &recorded[0], true, Some("t".into())).unwrap();
    assert_eq!(item.status, ItemStatus::Completed);
    assert_eq!(
        item.body,
        ItemBody::GeneratedImage {
            path: Some(recorded[0]["savedPath"].as_str().unwrap().to_owned()),
            prompt: None,
            revised_prompt: Some(recorded[0]["revisedPrompt"].as_str().unwrap().to_owned()),
            // The file holds the image; the inline copy is not repeated.
            data_base64: None,
        }
    );
}

#[test]
fn given_a_generated_image_codex_could_not_save_should_carry_the_inline_image() {
    // Codex 0.173 completes the item with savedPath null when writing the
    // file fails (ext/image-generation/src/tool.rs, save_image_generation_result).
    let mut native = image_items(IMAGE).remove(0);
    native["savedPath"] = Value::Null;
    let result = native["result"].as_str().unwrap().to_owned();
    let ItemBody::GeneratedImage {
        path, data_base64, ..
    } = item("s", &native, true, None).unwrap().body
    else {
        panic!("a generated image")
    };
    assert_eq!((path, data_base64), (None, Some(result)));

    // An attachment-store image has neither: the item still shows.
    native.as_object_mut().unwrap().remove("result");
    native["fileId"] = json!("file-1");
    let ItemBody::GeneratedImage {
        path, data_base64, ..
    } = item("s", &native, true, None).unwrap().body
    else {
        panic!("a generated image")
    };
    assert_eq!((path, data_base64), (None, None));
}

/// The sessions capture up to its rename: three sent turns.
fn three_turns() -> String {
    SESSIONS
        .lines()
        .take_while(|line| !line.contains(r#""call":"thread/name/set""#))
        .map(|line| format!("{line}\n"))
        .collect()
}

fn action_results(effects: &[Effect]) -> Vec<Result<ActionReply, String>> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::ActionResult { result, .. } => Some(result.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn given_a_sent_message_should_offer_a_conversation_rewind_that_keeps_files() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    assert!(replay.driver.capabilities().rewind);
    assert!(!replay.driver.capabilities().redo);
    replay.play(&three_turns());
    let session = replay.snapshot().session;
    let [option] = session.rewind_options.as_slice() else {
        panic!("one rewind option: {:?}", session.rewind_options)
    };
    assert_eq!(option.id, "conversation");
    assert!(option.rewinds_conversation);
    assert!(
        !option.restores_files,
        "thread/revert leaves files as they are"
    );
    assert!(option.description.contains("not restored"));
    let offered: Vec<(String, Option<Vec<String>>)> = replay
        .snapshot()
        .items
        .into_iter()
        .filter_map(|item| match item.body {
            ItemBody::UserMessage { text, rewind, .. } => Some((text, rewind)),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 3);
    for (text, rewind) in offered {
        assert_eq!(rewind, Some(vec!["conversation".to_owned()]), "{text}");
    }
}

#[test]
fn given_a_rewind_should_revert_codexs_thread_before_that_turn_and_remove_what_followed() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let items = replay.snapshot().items;
    let second = items
        .iter()
        .position(|item| {
            matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "create note.txt")
        })
        .unwrap();
    let kept: Vec<String> = items[..second].iter().map(|item| item.id.clone()).collect();
    let effects = replay
        .driver
        .action(
            ActionToken(7),
            &ConversationAction::Rewind {
                item_id: items[second].id.clone(),
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    assert!(
        action_results(&effects).is_empty(),
        "answered when Codex replies"
    );
    replay.apply(effects);
    let recorded: Vec<Value> = frames(SESSIONS).collect();
    let at = recorded
        .iter()
        .position(|line| line["frame"]["method"] == "thread/revert")
        .unwrap();
    replay.assert_write(recorded[at]["frame"].clone());

    let mut answered = Vec::new();
    for line in &recorded[at + 1..] {
        if line["call"].is_string() {
            break;
        }
        // The recorded reply, under the ID the driver gave its request.
        let mut frame = line["frame"].clone();
        if frame["method"].is_null()
            && let Some(actual) = id_key(&frame["id"]).and_then(|id| replay.ids.get(&id))
        {
            frame["id"] = actual.clone();
        }
        let effects = replay.driver.handle(&frame);
        answered.extend(action_results(&effects));
        replay.apply(effects);
    }
    assert_eq!(answered, [Ok(ActionReply::Result(ActionResult::Ok))]);
    let left: Vec<String> = replay
        .snapshot()
        .items
        .into_iter()
        .map(|item| item.id)
        .collect();
    assert_eq!(left, kept);
    assert!(!replay.driver.busy());
}

#[test]
fn given_a_rewind_codex_refuses_or_cannot_place_should_say_why_and_keep_the_transcript() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let before = replay.snapshot().items;
    let message = before
        .iter()
        .find(|item| matches!(item.body, ItemBody::UserMessage { .. }))
        .unwrap()
        .id
        .clone();
    let rewind = |item_id: &str, option_id: &str| ConversationAction::Rewind {
        item_id: item_id.into(),
        option_id: option_id.into(),
    };
    assert!(
        replay
            .driver
            .action(ActionToken(1), &rewind("no-such-item", "conversation"))
            .is_err()
    );
    assert!(
        replay
            .driver
            .action(ActionToken(2), &rewind(&message, "files"))
            .is_err()
    );
    assert!(
        replay
            .driver
            .action(ActionToken(3), &ConversationAction::Redo)
            .is_err()
    );

    let effects = replay
        .driver
        .action(ActionToken(4), &rewind(&message, "conversation"))
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    let effects = replay.driver.handle(
        &json!({"id": revert["id"], "error": {"code": -32600, "message": "thread is busy"}}),
    );
    let answers = action_results(&effects);
    replay.apply(effects);
    assert_eq!(answers.len(), 1);
    assert!(answers[0].as_ref().unwrap_err().contains("thread is busy"));
    assert_eq!(replay.snapshot().items, before);
}

#[test]
fn given_a_resumed_thread_should_offer_rewind_on_its_history_and_revert_to_a_listed_turn() {
    // The three recorded turns, with their real Codex IDs.
    let turns: Vec<Value> = frames(SESSIONS)
        .find_map(|line| {
            let turns = line["frame"]["result"]["thread"]["turns"].as_array()?;
            (turns.len() == 3).then(|| turns.clone())
        })
        .unwrap();
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.driver.options.import_history = true;
    let init = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": init["id"], "result": {}}));
    replay.writes.pop_front().unwrap();
    let read = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": read["id"], "result": {"thread": {"id": "saved", "cwd": "/work"}}}));
    let resume = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": resume["id"], "result": {
        "thread": {"id": "saved", "cwd": "/work", "historyMode": "paginated"}
    }}));
    let page = replay
        .writes
        .drain(..)
        .find(|frame| frame["method"] == "thread/turns/list")
        .unwrap();
    // Pages come newest first.
    let newest_first: Vec<Value> = turns.iter().rev().cloned().collect();
    let effects = replay
        .driver
        .handle(&json!({"id": page["id"], "result": {"data": newest_first, "nextCursor": null}}));
    let history = effects
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeHistory { items, .. } => Some(items),
            _ => None,
        })
        .unwrap();
    let openers: Vec<(&Item, &Option<Vec<String>>)> = history
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::UserMessage { rewind, .. } => Some((item, rewind)),
            _ => None,
        })
        .collect();
    assert_eq!(openers.len(), 3);
    for (item, rewind) in &openers {
        assert_eq!(
            rewind.as_deref(),
            Some(&["conversation".to_owned()][..]),
            "{}",
            item.id
        );
    }

    let second = openers[1].0;
    let at = history
        .iter()
        .position(|item| item.id == second.id)
        .unwrap();
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Rewind {
                item_id: second.id.clone(),
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    let [Effect::Write(revert)] = effects.as_slice() else {
        panic!("one thread/revert: {effects:?}")
    };
    assert_eq!(revert["method"], "thread/revert");
    assert_eq!(
        revert["params"],
        json!({"threadId": "saved", "beforeTurnId": turns[1]["id"]})
    );
    let effects = replay
        .driver
        .handle(&json!({"id": revert["id"], "result": {"thread": {"id": "saved"}}}));
    let removed = effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Event(event) => match event.as_ref() {
                Event::ItemsRemoved { item_ids } => Some(item_ids.clone()),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    let expected: Vec<String> = history[at..].iter().map(|item| item.id.clone()).collect();
    assert_eq!(removed, expected);
}

fn setting(replay: &Replay, id: &str) -> SessionSetting {
    replay
        .snapshot()
        .session
        .settings
        .into_iter()
        .find(|setting| setting.id == id)
        .unwrap_or_else(|| panic!("no {id} setting"))
}

fn choice_ids(setting: &SessionSetting) -> Vec<&str> {
    setting.choices.iter().map(|c| c.id.as_str()).collect()
}

/// The `threadSettings` Codex sent after the recorded turn that `note` names.
fn recorded_settings(recording: &str, note: &str) -> Value {
    let lines: Vec<Value> = frames(recording).collect();
    let at = lines.iter().position(|l| l["note"] == note).unwrap();
    lines[at..]
        .iter()
        .find(|l| l["frame"]["method"] == "thread/settings/updated")
        .unwrap()["frame"]
        .clone()
}

/// The params of the recorded `turn/start` after the call `note` names.
fn recorded_turn(recording: &str, note: &str) -> Value {
    let lines: Vec<Value> = frames(recording).collect();
    let at = lines.iter().position(|l| l["note"] == note).unwrap();
    lines[at..]
        .iter()
        .find(|l| l["frame"]["method"] == "turn/start")
        .unwrap()["frame"]["params"]
        .clone()
}

#[test]
fn given_an_open_thread_should_offer_sandbox_service_tier_and_reasoning_summary() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);

    let sandbox = setting(&replay, "sandbox");
    assert_eq!(sandbox.kind, SettingKind::Choice);
    assert_eq!(
        choice_ids(&sandbox),
        ["read-only", "workspace-write", "danger-full-access"]
    );
    // The thread opened with Codex's readOnly policy (codex-startup:6).
    assert_eq!(sandbox.current.as_deref(), Some("read-only"));
    assert_eq!(sandbox.applies, SettingApplies::NextTurn);

    // The model's catalog tiers (model/list serviceTiers), after standard.
    let tier = setting(&replay, "service_tier");
    // Only what the catalog lists (round-2 decision 1): no unlisted flex.
    assert_eq!(choice_ids(&tier), ["default", "priority"]);
    assert_eq!(tier.choices[1].label, "Fast");
    assert_eq!(tier.current.as_deref(), Some("default"));

    let summary = setting(&replay, "reasoning_summary");
    assert_eq!(
        choice_ids(&summary),
        ["auto", "concise", "detailed", "none"]
    );
}

#[test]
fn given_staged_settings_should_ride_the_next_turn_as_codex_recorded_them() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    for (id, value) in [
        ("service_tier", "priority"),
        ("reasoning_summary", "detailed"),
        ("sandbox", "workspace-write"),
    ] {
        let effects = replay.driver.set_setting(id, value).unwrap();
        replay.apply(effects);
        // The staged choice shows at once.
        assert_eq!(setting(&replay, id).current.as_deref(), Some(value));
    }
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    let params = &turn["params"];
    assert_eq!(
        params["serviceTier"],
        recorded_turn(SETTINGS, "serviceTier priority")["serviceTier"]
    );
    assert_eq!(
        params["summary"],
        recorded_turn(SUMMARY, "send with summary=detailed")["summary"]
    );
    assert_eq!(
        params["sandboxPolicy"],
        recorded_turn(
            SETTINGS,
            "send with sandboxPolicy workspaceWrite: touch a file"
        )["sandboxPolicy"]["type"]
            .as_str()
            .map(|kind| json!({"type": kind}))
            .unwrap()
    );

    // Each is sent once: the next turn carries no override.
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": replay.snapshot().thread.native_session_id, "turn": {"id": "native-1", "status": "completed"}
    }}));
    replay.text("again");
    let next = replay.writes.pop_front().unwrap();
    assert!(next["params"].get("serviceTier").is_none(), "{next}");
    assert!(next["params"].get("summary").is_none(), "{next}");
}

#[test]
fn given_codexs_thread_settings_updates_should_show_what_it_runs_with() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    for (note, tier, sandbox) in [
        ("serviceTier priority", "priority", "workspace-write"),
        // A tier the catalog does not list shows as standard.
        ("serviceTier flex", "bogus", "workspace-write"),
        ("serviceTier default", "default", "workspace-write"),
        (
            "send with sandboxPolicy readOnly: touch a file",
            "bogus",
            "read-only",
        ),
        (
            "send with sandboxPolicy dangerFullAccess: touch a file",
            "bogus",
            "danger-full-access",
        ),
    ] {
        let mut frame = recorded_settings(SETTINGS, note);
        frame["params"]["threadId"] = json!(thread);
        replay.feed(frame);
        assert_eq!(
            setting(&replay, "sandbox").current.as_deref(),
            Some(sandbox),
            "{note}"
        );
        // Codex echoes a tier it does not know and drops it from model
        // requests, and Speed offers only catalog tiers: shown as standard.
        let shown = if tier == "bogus" { "default" } else { tier };
        assert_eq!(
            setting(&replay, "service_tier").current.as_deref(),
            Some(shown),
            "{note}"
        );
    }
    let mut frame = recorded_settings(SUMMARY, "send with summary=concise");
    frame["params"]["threadId"] = json!(thread);
    replay.feed(frame);
    assert_eq!(
        setting(&replay, "reasoning_summary").current.as_deref(),
        Some("concise")
    );
}

#[test]
fn given_an_unknown_setting_or_value_should_refuse_it() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    assert!(replay.driver.set_setting("sandbox", "bogus").is_err());
    assert!(
        replay
            .driver
            .set_setting("service_tier", "ultrafast")
            .is_err()
    );
    assert!(
        replay
            .driver
            .set_setting("reasoning_summary", "long")
            .is_err()
    );
    assert!(
        replay
            .driver
            .set_setting("output_style", "default")
            .is_err()
    );
}

/// The recorded `plan` item (a `<proposed_plan>` block) of the second session.
fn recorded_plan_item() -> Value {
    incoming(PLAN_CAPTURE, "item/completed")
        .filter(|frame| frame["params"]["item"]["type"] == "plan")
        .last()
        .unwrap()
}

fn finish_turn(replay: &mut Replay, native: &str) {
    let thread = replay.snapshot().thread.native_session_id;
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": native, "status": "completed"}
    }}));
}

#[test]
fn given_any_chat_should_offer_plan_and_cycle_between_its_mode_and_plan() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let session = replay.snapshot().session;
    let modes: Vec<&str> = session.modes.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(modes, ["ask", "accept_edits", "auto", "plan"]);
    let current = session.current_mode.clone().unwrap();
    // Shift+Tab in Codex toggles Default and Plan.
    assert_eq!(session.mode_cycle, [current.clone(), "plan".to_owned()]);

    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("plan")
    );
    assert_eq!(
        replay.snapshot().session.mode_cycle,
        [current, "plan".to_owned()]
    );
    replay.text("Plan a test for add()");
    let turn = replay.writes.pop_front().unwrap();
    let recorded = recorded_turn(PLAN_CAPTURE, "set mode plan; send: plan a test for add()");
    assert_eq!(
        turn["params"]["collaborationMode"]["mode"],
        recorded["collaborationMode"]["mode"]
    );
}

/// What Codex's TUI prints on Shift+Tab into Plan (PurePoint's
/// `codex-tui-shift-tab.txt`, Codex 0.173): Plan runs at Codex's plan-mode
/// effort (`plan_mode_reasoning_effort`, default medium), not the chat's.
const TUI_PLAN_EFFORT: &str = "Model changed to gpt-6.2-sol medium for Plan mode";

#[test]
fn given_plan_mode_should_run_at_codexs_plan_effort_and_restore_the_chats_on_leaving() {
    let plan_effort = TUI_PLAN_EFFORT
        .split_whitespace()
        .nth(4)
        .expect("the TUI names the effort");
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let work = replay.snapshot().session.current_mode.clone().unwrap();
    let effects = replay.driver.set_effort("high").unwrap();
    replay.apply(effects);

    // Entering Plan shows Plan's effort; the Plan turn runs at it.
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some(plan_effort)
    );
    replay.text("Plan a test for add()");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["collaborationMode"]["mode"], "plan");
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        plan_effort
    );
    assert_eq!(turn["params"]["effort"], plan_effort);
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some(plan_effort)
    );
    finish_turn(&mut replay, "native-1");

    // An effort chosen in Plan is Plan's own.
    let effects = replay.driver.set_effort("low").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("low")
    );
    replay.text("Revise it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        "low"
    );
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-2"}}}));
    finish_turn(&mut replay, "native-2");

    // Leaving Plan brings back the chat's effort, on the chip and the turn.
    let effects = replay.driver.set_mode(&work).unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("high")
    );
    replay.text("Implement it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["collaborationMode"]["mode"], "default");
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        "high"
    );
    assert_eq!(turn["params"]["effort"], "high");
}

#[test]
fn given_a_configured_plan_mode_effort_should_run_plan_at_it_as_codexs_tui_does() {
    // Codex reads `plan_mode_reasoning_effort` from the user's config; the
    // driver asks `config/read` for it once the thread is open.
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.config = recorded_config("plan_mode_reasoning_effort = high");
    let configured = replay.config["config"]["plan_mode_reasoning_effort"]
        .as_str()
        .unwrap()
        .to_owned();
    replay.play(STARTUP);

    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some(configured.as_str())
    );
    replay.text("Plan a test for add()");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        configured
    );
}

#[test]
fn given_an_open_thread_should_read_codexs_config_for_plans_effort() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    // Once, with the chat's cwd so project layers count, as recorded.
    let recorded = frames(CONFIG_CAPTURE)
        .find(|line| line["dir"] == "out" && line["frame"]["method"] == "config/read")
        .unwrap()["frame"]["params"]
        .clone();
    assert_eq!(recorded["cwd"], "/work");
    assert_eq!(replay.config_reads, [recorded]);
}

#[test]
fn given_a_running_turn_should_refuse_to_enter_or_leave_plan() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    assert!(replay.driver.set_mode("plan").is_err());
    // Other mode changes still wait for the next turn.
    assert!(replay.driver.set_mode("ask").is_ok());
    finish_turn(&mut replay, "native-1");
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("plan")
    );

    // and a Plan turn cannot leave Plan either, for any mode
    replay.text("Plan it");
    let turn = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-2"}}}));
    let others: Vec<String> = replay
        .snapshot()
        .session
        .modes
        .iter()
        .map(|mode| mode.id.clone())
        .filter(|id| id != "plan")
        .collect();
    assert!(!others.is_empty());
    for mode in &others {
        assert!(replay.driver.set_mode(mode).is_err(), "{mode}");
    }
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("plan")
    );
    finish_turn(&mut replay, "native-2");
    assert!(replay.driver.set_mode(&others[0]).is_ok());
}

/// The recorded Codex question (codex-plan line 17) on a running turn,
/// with `edit` applied to its params; returns the request frame.
fn ask_recorded_question(replay: &mut Replay, edit: impl FnOnce(&mut Value)) -> Value {
    let thread = running_turn(replay);
    let mut request = frames(PLAN_CAPTURE)
        .find(|l| l["dir"] == "in" && l["frame"]["method"] == "item/tool/requestUserInput")
        .unwrap()["frame"]
        .clone();
    request["params"]["threadId"] = json!(thread);
    request["params"]["turnId"] = json!("native-1");
    edit(&mut request["params"]);
    replay.feed(request.clone());
    request
}

#[test]
fn given_a_secret_codex_question_should_send_the_answer_but_never_keep_it_in_the_transcript() {
    // given: the recorded question, marked `isSecret` as Codex's schema allows
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let request = ask_recorded_question(&mut replay, |params| {
        params["questions"][0]["isSecret"] = json!(true);
    });
    let pending = replay.snapshot().requests.pop().unwrap();
    // ...which a UI can see, to mask the input
    assert!(pending.questions[0].secret);

    // when: the person types a secret, as a chosen answer and as free text
    let decision = Decision {
        answers: [("lang".to_owned(), vec!["hunter2".to_owned()])].into(),
        text: Some("hunter2".into()),
        ..Default::default()
    };
    let effects = replay.driver.respond(&pending.id, &decision).unwrap();
    replay.apply(effects);

    // then: Codex gets the answer...
    let sent = replay.writes.pop_front().unwrap();
    assert_eq!(sent["id"], request["id"]);
    assert_eq!(
        sent["result"]["answers"]["lang"]["answers"],
        json!(["hunter2"])
    );
    // ...and the transcript keeps that it was answered, not what was typed
    let snapshot = replay.snapshot();
    let kept = serde_json::to_string(&snapshot).unwrap();
    assert!(!kept.contains("hunter2"), "{kept}");
    let answered = snapshot
        .items
        .iter()
        .find_map(|item| match &item.body {
            ItemBody::Question { outcome, .. } => Some(*outcome),
            _ => None,
        })
        .expect("a question item");
    assert_eq!(answered, QuestionOutcome::Answered);
}

#[test]
fn given_a_codex_question_not_marked_secret_should_not_ask_to_mask_it() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    ask_recorded_question(&mut replay, |_| {});
    let pending = replay.snapshot().requests.pop().unwrap();
    assert!(!pending.questions[0].secret);
}

#[test]
fn given_an_answered_codex_question_should_go_with_its_turn_on_rewind() {
    // given: a turn whose question the person answered
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    ask_recorded_question(&mut replay, |_| {});
    let pending = replay.snapshot().requests.pop().unwrap();
    let decision = Decision {
        answers: [("lang".to_owned(), vec!["unittest".to_owned()])].into(),
        ..Default::default()
    };
    let effects = replay.driver.respond(&pending.id, &decision).unwrap();
    replay.apply(effects);
    replay.writes.clear();
    finish_turn(&mut replay, "native-1");
    let question = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(item.body, ItemBody::Question { .. }))
        .unwrap()
        .id
        .clone();
    let opener = replay
        .snapshot()
        .items
        .iter()
        .find(|item| {
            matches!(
                &item.body,
                ItemBody::UserMessage {
                    rewind: Some(_),
                    ..
                }
            )
        })
        .expect("the turn's message offers a rewind")
        .id
        .clone();

    // when: the person rewinds to before that turn and Codex reverts it
    let effects = replay
        .driver
        .action(
            ActionToken(7),
            &ConversationAction::Rewind {
                item_id: opener,
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    assert_eq!(revert["method"], "thread/revert");
    replay.feed(json!({"id": revert["id"], "result": {"thread": {"turns": []}}}));

    // then: the answered question went with its turn
    assert!(
        replay
            .snapshot()
            .items
            .iter()
            .all(|item| item.id != question),
        "the question stayed after its turn was rewound"
    );
}

#[test]
fn given_a_recorded_codex_question_should_ask_it_once_and_send_the_answer_codex_expects() {
    // given: the request_user_input Codex sent in codex-plan (line 17),
    // and the answer the scripted client gave it (line 18)
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    let lines: Vec<Value> = frames(PLAN_CAPTURE).collect();
    let at = lines
        .iter()
        .position(|l| l["dir"] == "in" && l["frame"]["method"] == "item/tool/requestUserInput")
        .unwrap();
    let mut request = lines[at]["frame"].clone();
    let recorded = lines[at + 1]["frame"]["result"].clone();
    assert_eq!(lines[at + 1]["frame"]["id"], request["id"]);
    request["params"]["threadId"] = json!(thread);
    request["params"]["turnId"] = json!("native-1");

    // when
    replay.feed(request.clone());

    // then: one question card, as Codex asked it
    let open: Vec<_> = replay
        .snapshot()
        .requests
        .into_iter()
        .filter(|r| r.status == RequestStatus::Pending)
        .collect();
    assert_eq!(open.len(), 1);
    let pending = &open[0];
    assert_eq!(pending.kind, RequestKind::Question);
    assert_eq!(pending.questions.len(), 1);
    let question = &pending.questions[0];
    assert_eq!(question.id, "lang");
    assert_eq!(question.header, "Language");
    assert_eq!(question.question, "Which language should the tests use?");
    let labels: Vec<&str> = question.options.iter().map(|o| o.label.as_str()).collect();
    assert_eq!(labels, ["pytest (Recommended)", "unittest"]);
    assert_eq!(question.options[1].description, "Use the stdlib");
    assert!(question.allow_custom, "isOther: true");
    assert!(!question.multi_select);

    // when: the user picks the option the scripted client picked
    let decision = Decision {
        answers: [("lang".to_owned(), vec!["pytest (Recommended)".to_owned()])].into(),
        ..Default::default()
    };
    let effects = replay.driver.respond(&pending.id, &decision).unwrap();
    replay.apply(effects);

    // then: Codex gets exactly the recorded answer, once
    let sent = replay.writes.pop_front().unwrap();
    assert_eq!(sent["id"], request["id"]);
    assert_eq!(sent["result"], recorded);
    assert!(replay.writes.is_empty());
    // and Codex's own resolution (line 19) neither reopens nor repeats it
    let mut resolved = lines[at + 2]["frame"].clone();
    assert_eq!(resolved["method"], "serverRequest/resolved");
    resolved["params"]["threadId"] = json!(thread);
    replay.feed(resolved);
    let snapshot = replay.snapshot();
    assert!(
        snapshot
            .requests
            .iter()
            .all(|r| r.status != RequestStatus::Pending)
    );
    assert!(replay.writes.is_empty());
    let asked: Vec<_> = snapshot
        .items
        .iter()
        .filter(|item| matches!(item.body, ItemBody::Question { .. }))
        .collect();
    assert_eq!(asked.len(), 1, "{asked:?}");

    // and a typed answer (isOther) reaches Codex as the question's answer
    let mut again = lines[at]["frame"].clone();
    again["id"] = json!(7);
    again["params"]["threadId"] = json!(thread);
    again["params"]["turnId"] = json!("native-1");
    again["params"]["itemId"] = json!("q2");
    replay.feed(again);
    let pending = replay
        .snapshot()
        .requests
        .into_iter()
        .find(|r| r.status == RequestStatus::Pending)
        .unwrap();
    let typed = Decision {
        text: Some("doctest".into()),
        ..Default::default()
    };
    let effects = replay.driver.respond(&pending.id, &typed).unwrap();
    replay.apply(effects);
    let sent = replay.writes.pop_front().unwrap();
    assert_eq!(
        sent,
        json!({"id": 7, "result": {"answers": {"lang": {"answers": ["doctest"]}}}})
    );
}

#[test]
fn given_a_proposed_plan_should_show_a_plan_proposal_and_implement_it_on_approval() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    assert!(replay.driver.capabilities().implement_plan);
    let work_mode = replay.snapshot().session.current_mode.clone().unwrap();
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    replay.text("Plan a test for add()");
    let turn = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let mut plan = recorded_plan_item();
    plan["params"]["threadId"] = json!(thread);
    plan["params"]["turnId"] = json!("native-1");
    replay.feed(plan.clone());
    let proposal = replay
        .snapshot()
        .items
        .into_iter()
        .find(|item| matches!(item.body, ItemBody::PlanProposal { .. }))
        .expect("a plan proposal");
    assert_eq!(
        proposal.body,
        ItemBody::PlanProposal {
            text: plan["params"]["item"]["text"].as_str().unwrap().to_owned()
        }
    );
    let implement = ConversationAction::ImplementPlan {
        item_id: proposal.id.clone(),
    };
    // Not while the plan turn still runs.
    assert!(replay.driver.action(ActionToken(1), &implement).is_err());
    finish_turn(&mut replay, "native-1");
    assert!(
        replay
            .driver
            .action(
                ActionToken(2),
                &ConversationAction::ImplementPlan {
                    item_id: "not-a-plan".into()
                }
            )
            .is_err()
    );

    let effects = replay.driver.action(ActionToken(3), &implement).unwrap();
    assert_eq!(
        action_results(&effects),
        [Ok(ActionReply::Result(ActionResult::Ok))]
    );
    replay.apply(effects);
    let start = replay.writes.pop_front().unwrap();
    let recorded = recorded_turn(
        PLAN_CAPTURE,
        "implement plan: collaborationMode default + 'Implement the plan.' (what the TUI's 'Yes, implement this plan' sends)",
    );
    assert_eq!(start["method"], "turn/start");
    assert_eq!(start["params"]["input"], recorded["input"]);
    assert_eq!(
        start["params"]["collaborationMode"]["mode"],
        recorded["collaborationMode"]["mode"]
    );
    // Back in the mode the chat worked in before planning.
    assert_eq!(replay.snapshot().session.current_mode, Some(work_mode));
    let shown = replay.snapshot().items;
    assert!(shown.iter().any(|item| matches!(
        &item.body, ItemBody::UserMessage { text, .. } if text == "Implement the plan."
    )));
}

#[test]
fn given_turn_diff_updates_should_keep_one_turn_diff_item_with_each_file() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay.text("Implement the plan.");
    let turn = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let updates: Vec<Value> = incoming(PLAN_CAPTURE, "turn/diff/updated").collect();
    assert_eq!(updates.len(), 2);
    for mut update in updates {
        update["params"]["threadId"] = json!(thread);
        update["params"]["turnId"] = json!("native-1");
        replay.feed(update);
    }
    let diffs: Vec<Item> = replay
        .snapshot()
        .items
        .into_iter()
        .filter(|item| matches!(item.body, ItemBody::TurnDiff { .. }))
        .collect();
    assert_eq!(diffs.len(), 1, "each update replaces the turn's diff");
    let our_turn = diffs[0].turn_id.clone().unwrap();
    assert_eq!(diffs[0].id, format!("turn-diff:{our_turn}"));
    let ItemBody::TurnDiff { changes } = &diffs[0].body else {
        unreachable!()
    };
    let files: Vec<(&str, FileChangeKind)> =
        changes.iter().map(|c| (c.path.as_str(), c.kind)).collect();
    assert_eq!(
        files,
        [
            ("src/app.py", FileChangeKind::Modify),
            ("tests/test_app.py", FileChangeKind::Add)
        ]
    );
    let modified = &changes[0];
    assert_eq!(
        (
            modified.hunks[0].old_start,
            modified.hunks[0].old_lines,
            modified.hunks[0].new_start,
            modified.hunks[0].new_lines
        ),
        (1, 4, 1, 5)
    );
    assert!(
        modified
            .diff
            .contains("+    \"\"\"Return the sum of a and b.\"\"\"")
    );
    // The next file's headers stay out of this file's hunk.
    assert!(
        modified.hunks[0]
            .lines
            .iter()
            .all(|l| !l.starts_with("---") && !l.starts_with("+++"))
    );
    assert_eq!(changes[1].hunks[0].lines[0], "+from src.app import add");
}

#[test]
fn given_the_recorded_patch_turn_should_show_its_diff_once_and_keep_a_late_update_on_that_turn() {
    let mut replay = Replay::new(PermissionMode::Ask, None);
    replay.play(PATCH);
    let diffs = |replay: &Replay| -> Vec<Item> {
        replay
            .snapshot()
            .items
            .into_iter()
            .filter(|item| matches!(item.body, ItemBody::TurnDiff { .. }))
            .collect()
    };
    let shown = diffs(&replay);
    assert_eq!(shown.len(), 1);
    let ItemBody::TurnDiff { changes } = &shown[0].body else {
        unreachable!()
    };
    assert_eq!(changes[0].path, "note.txt");
    assert_eq!(changes[0].kind, FileChangeKind::Add);
    assert_eq!(changes[0].diff, "+hello\n");

    // The same update again after that turn ended still lands on it.
    let late = incoming(PATCH, "turn/diff/updated").last().unwrap();
    replay.feed(late);
    let again = diffs(&replay);
    assert_eq!(again.len(), 1);
    assert_eq!(again[0].turn_id, shown[0].turn_id);
}

fn line_of(recording: &str, matches: impl Fn(&Value) -> bool) -> usize {
    frames(recording).position(|line| matches(&line)).unwrap() + 1
}

#[test]
fn given_both_codex_windows_should_show_each_and_warn_from_eighty_percent() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    let first = line_of(STATUS, |l| {
        l["frame"]["method"] == "account/rateLimits/updated"
    });
    replay.play_lines(STATUS, first);
    let session = replay.snapshot().session;
    let recorded = &incoming(STATUS, "account/rateLimits/updated")
        .next()
        .unwrap()["params"]["rateLimits"];
    let window = |id: &str, label: &str, status, used: f64, minutes: u64, key: &str| {
        let mut window = RateLimitWindow::new(id, label, Some(status), Some(used));
        window.window_minutes = Some(minutes);
        window.resets_at_ms = recorded[key]["resetsAt"].as_i64().map(|s| s * 1000);
        window
    };
    assert_eq!(
        session.rate_limits,
        [
            window(
                "primary",
                "5-hour limit",
                RateLimitStatus::Warning,
                0.93,
                300,
                "primary"
            ),
            window(
                "secondary",
                "Weekly limit",
                RateLimitStatus::Ok,
                0.41,
                10080,
                "secondary"
            ),
        ]
    );
    // The single rate limit older clients read mirrors the fullest window.
    assert_eq!(session.rate_limit.unwrap().status, RateLimitStatus::Warning);

    // 80% is the line: a window at 85% warns, as Claude's do.
    let mut eighty_five = incoming(STATUS, "account/rateLimits/updated")
        .next()
        .unwrap();
    eighty_five["params"]["rateLimits"]["secondary"]["usedPercent"] = json!(85);
    replay.feed(eighty_five);
    assert_eq!(
        replay.snapshot().session.rate_limits[1].status,
        RateLimitStatus::Warning
    );

    // The 429 fills the five-hour window and marks it limited.
    let limited = line_of(STATUS, |l| {
        l["frame"]["params"]["rateLimits"]["rateLimitReachedType"] == "rate_limit_reached"
    });
    let mut rest = Replay::new(PermissionMode::AgentDefault, None);
    rest.play_lines(STATUS, limited);
    let windows = rest.snapshot().session.rate_limits;
    assert_eq!(windows[0].status, RateLimitStatus::Limited);
    assert_eq!(windows[0].utilization, Some(1.0));
    assert_eq!(windows[1].status, RateLimitStatus::Ok);
    assert_eq!(
        rest.snapshot().session.rate_limit.unwrap().status,
        RateLimitStatus::Limited
    );
}

#[test]
fn given_a_reconnect_should_show_a_retrying_activity_until_output_resumes() {
    let retry = line_of(STATUS, |l| l["frame"]["params"]["willRetry"] == true);
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play_lines(STATUS, retry);
    let activity = replay.snapshot().session.activity.expect("retrying");
    assert_eq!(activity.kind, ActivityKind::Retrying);
    assert_eq!(
        (activity.attempt, activity.max_attempts),
        (Some(1), Some(2))
    );
    assert!(
        activity.message.contains("Reconnecting"),
        "{}",
        activity.message
    );
    let emitted = frames(STATUS).nth(retry - 1).unwrap()["frame"]["emittedAtMs"]
        .as_i64()
        .unwrap();
    assert_eq!(activity.since_ms, emitted);

    // The next item from Codex means the retry worked.
    let resumed = retry
        + frames(STATUS)
            .skip(retry)
            .position(|l| l["frame"]["method"] == "item/started")
            .unwrap()
        + 1;
    replay.play_lines_from(STATUS, retry, resumed);
    assert_eq!(replay.snapshot().session.activity, None);
}

#[test]
fn given_a_compaction_should_show_a_compacting_activity_while_it_runs() {
    let started = line_of(STATUS, |l| {
        l["frame"]["method"] == "item/started"
            && l["frame"]["params"]["item"]["type"] == "contextCompaction"
    });
    let completed = line_of(STATUS, |l| {
        l["frame"]["method"] == "item/completed"
            && l["frame"]["params"]["item"]["type"] == "contextCompaction"
    });
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play_lines(STATUS, started);
    let activity = replay.snapshot().session.activity.expect("compacting");
    assert_eq!(activity.kind, ActivityKind::Compacting);
    replay.play_lines_from(STATUS, started, completed);
    assert_eq!(replay.snapshot().session.activity, None);
}

#[test]
fn given_review_actions_should_start_codexs_recorded_review_targets() {
    let recorded: Vec<Value> = frames(REVIEW)
        .filter(|line| line["dir"] == "out" && line["frame"]["method"] == "review/start")
        .map(|line| line["frame"]["params"]["target"].clone())
        .collect();
    let sha = recorded[1]["sha"].as_str().unwrap().to_owned();
    let title = recorded[1]["title"].as_str().map(str::to_owned);
    let (uncommitted, custom) = recorded_review_targets();
    let mut preset_like = custom.clone();
    preset_like["instructions"] = json!("base the error handling");
    for (target, expected) in [
        (ReviewTarget::Uncommitted, uncommitted),
        (
            ReviewTarget::Custom {
                instructions: "Check the error handling".into(),
            },
            custom,
        ),
        (
            ReviewTarget::BaseBranch {
                branch: "main".into(),
            },
            recorded[0].clone(),
        ),
        (
            ReviewTarget::Commit {
                sha: sha.clone(),
                title,
            },
            recorded[1].clone(),
        ),
        (
            // Instructions that read like a preset stay instructions.
            ReviewTarget::Custom {
                instructions: "base the error handling".into(),
            },
            preset_like,
        ),
    ] {
        let mut replay = Replay::new(PermissionMode::AgentDefault, None);
        replay.play(STARTUP);
        assert!(replay.driver.capabilities().review_targets);
        let effects = replay
            .driver
            .action(
                ActionToken(1),
                &ConversationAction::Review {
                    target: target.clone(),
                },
            )
            .unwrap();
        assert_eq!(
            action_results(&effects),
            [Ok(ActionReply::Result(ActionResult::Ok))]
        );
        replay.apply(effects);
        let start = replay.writes.pop_front().unwrap();
        assert_eq!(start["method"], "review/start");
        assert_eq!(start["params"]["target"], expected);
        assert_eq!(start["params"]["delivery"], "inline");
        // The request shows as the person's message, marked with its target
        // so a client can say what is being reviewed, also after a reload.
        assert!(replay.snapshot().items.iter().any(|item| matches!(
            &item.body, ItemBody::UserMessage { text, review: Some(review), .. }
                if text.starts_with("Review") && *review == target
        )));
    }
}

#[test]
fn given_a_rename_should_set_codexs_thread_name_and_show_it_as_the_title() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    assert!(replay.driver.capabilities().rename);
    let effects = replay
        .driver
        .action(
            ActionToken(4),
            &ConversationAction::Rename {
                title: "Scratch session".into(),
            },
        )
        .unwrap();
    assert!(
        action_results(&effects).is_empty(),
        "answered when Codex replies"
    );
    replay.apply(effects);
    let recorded: Vec<Value> = frames(SESSIONS).collect();
    let at = recorded
        .iter()
        .position(|line| line["frame"]["method"] == "thread/name/set")
        .unwrap();
    replay.assert_write(recorded[at]["frame"].clone());
    let mut answered = Vec::new();
    for line in &recorded[at + 1..] {
        if line["call"].is_string() {
            break;
        }
        let mut frame = line["frame"].clone();
        if frame["method"].is_null()
            && let Some(actual) = id_key(&frame["id"]).and_then(|id| replay.ids.get(&id))
        {
            frame["id"] = actual.clone();
        }
        let effects = replay.driver.handle(&frame);
        answered.extend(action_results(&effects));
        replay.apply(effects);
    }
    assert_eq!(answered, [Ok(ActionReply::Result(ActionResult::Ok))]);
    assert_eq!(
        replay.snapshot().session.title.as_deref(),
        Some("Scratch session")
    );
    assert!(
        replay
            .driver
            .action(
                ActionToken(5),
                &ConversationAction::Rename { title: "  ".into() }
            )
            .is_err()
    );
}

#[test]
fn given_a_fork_from_a_users_message_should_keep_only_what_came_before_it() {
    // given: three turns, each a person's message and a reply
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let items = replay.snapshot().items;
    let of = |kind: fn(&ItemBody) -> bool| -> Vec<String> {
        items
            .iter()
            .filter(|item| kind(&item.body))
            .map(|item| item.id.clone())
            .collect()
    };
    let asked = of(|body| matches!(body, ItemBody::UserMessage { .. }));
    let replies = of(|body| matches!(body, ItemBody::AssistantMessage { .. }));
    assert_eq!((asked.len(), replies.len()), (3, 3));
    let mut fork = |at: &str| {
        let effects = replay
            .driver
            .action(
                ActionToken(1),
                &ConversationAction::Fork {
                    at_item_id: Some(at.to_owned()),
                },
            )
            .unwrap();
        action_results(&effects).pop().unwrap()
    };

    // then: from a reply, the copy keeps that reply's turn
    let through = |reply: &str, fork: &mut dyn FnMut(&str) -> Result<ActionReply, String>| {
        match fork(reply) {
            Ok(ActionReply::Spawn(SessionOrigin::Fork { native_at, .. })) => native_at.unwrap(),
            other => panic!("a spawn: {other:?}"),
        }
    };
    let turn_1 = through(&replies[0], &mut fork);
    let turn_2 = through(&replies[1], &mut fork);
    assert_ne!(turn_1, turn_2);
    // and from a person's message, it ends at the turn before: the message
    // itself is left for the new chat's composer
    for (message, before) in [(&asked[1], &turn_1), (&asked[2], &turn_2)] {
        assert_eq!(
            fork(message),
            Ok(ActionReply::Spawn(SessionOrigin::Fork {
                session_id: thread.clone(),
                native_at: Some(before.clone()),
            })),
            "{message}"
        );
    }
    // and nothing comes before the first message
    let first = replay.driver.action(
        ActionToken(2),
        &ConversationAction::Fork {
            at_item_id: Some(asked[0].clone()),
        },
    );
    assert!(
        matches!(first, Err(DriverError::Unsupported(_))),
        "{first:?}"
    );
}

#[test]
fn given_a_fork_should_spawn_a_chat_that_opens_codexs_copy_cut_after_that_turn() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    assert!(replay.driver.capabilities().fork);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let whole = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Fork { at_item_id: None },
        )
        .unwrap();
    assert_eq!(
        action_results(&whole),
        [Ok(ActionReply::Spawn(SessionOrigin::Fork {
            session_id: thread.clone(),
            native_at: None
        }))]
    );
    // From the first reply: the copy keeps turn 1.
    let reply = replay
        .snapshot()
        .items
        .into_iter()
        .find(|item| matches!(item.body, ItemBody::AssistantMessage { .. }))
        .unwrap();
    let recorded: Vec<Value> = frames(SESSIONS).collect();
    let fork_at = recorded
        .iter()
        .position(|line| line["frame"]["params"]["lastTurnId"].is_string())
        .unwrap();
    let request = recorded[fork_at]["frame"].clone();
    let effects = replay
        .driver
        .action(
            ActionToken(2),
            &ConversationAction::Fork {
                at_item_id: Some(reply.id),
            },
        )
        .unwrap();
    let origin = match action_results(&effects).pop() {
        Some(Ok(ActionReply::Spawn(origin))) => origin,
        other => panic!("a spawn: {other:?}"),
    };
    assert_eq!(
        origin,
        SessionOrigin::Fork {
            session_id: thread.clone(),
            native_at: request["params"]["lastTurnId"].as_str().map(str::to_owned),
        }
    );

    // The new chat's driver opens Codex's copy as the capture did.
    let mut copy = CodexDriver::new(OpenOptions {
        cwd: "/work".into(),
        resume: Some(thread.clone()),
        fork: Some(origin),
        ..Default::default()
    });
    let init = copy
        .start()
        .into_iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == "initialize" => Some(frame),
            _ => None,
        })
        .unwrap();
    let writes: Vec<Value> = copy
        .handle(&json!({"id": init["id"], "result": {}}))
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Write(frame) => Some(frame),
            _ => None,
        })
        .collect();
    let fork = writes
        .iter()
        .find(|frame| frame["method"] == "thread/fork")
        .expect("thread/fork");
    assert_eq!(fork["params"], request["params"]);
    let mut result = recorded[fork_at + 1]["frame"].clone();
    result["id"] = fork["id"].clone();
    let effects = copy.handle(&result);
    let copied = result["result"]["thread"]["id"].as_str().unwrap();
    assert!(effects.iter().any(|effect| matches!(effect,
        Effect::Event(event) if matches!(event.as_ref(),
            Event::Thread { thread } if thread.native_session_id.as_deref() == Some(copied)))));
    // Its history is read like a resumed chat's.
    assert!(effects.iter().any(|effect| matches!(effect,
        Effect::Write(frame) if frame["method"] == "thread/turns/list"
            && frame["params"]["threadId"] == copied)));
}

// ---- CX-I: slash commands and notification coverage --------------------

fn notices(replay: &Replay) -> Vec<(String, NoticeLevel)> {
    replay
        .snapshot()
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Notice { text, level } => Some((text.clone(), *level)),
            _ => None,
        })
        .collect()
}

fn command_names(replay: &Replay) -> Vec<String> {
    replay
        .snapshot()
        .session
        .commands
        .iter()
        .map(|command| command.name.clone())
        .collect()
}

#[test]
fn given_codex_0173_notifications_should_handle_each_or_name_it_ignored() {
    let schema: Vec<&str> = NOTIFICATIONS
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .collect();
    assert_eq!(schema.len(), 87);
    let mut listed: Vec<&str> = HANDLED_NOTIFICATIONS
        .iter()
        .chain(IGNORED_NOTIFICATIONS.iter().map(|(method, _)| method))
        .copied()
        .collect();
    listed.sort_unstable();
    // Every 0.173 notification is listed exactly once, and nothing else.
    assert_eq!(listed, schema);
    for (method, why) in IGNORED_NOTIFICATIONS {
        assert!(!why.is_empty(), "{method} needs a reason");
    }
}

#[test]
fn given_an_ignored_notification_should_change_nothing() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    for (method, _) in IGNORED_NOTIFICATIONS {
        let effects = replay
            .driver
            .handle(&json!({"method": method, "params": {"threadId": thread}}));
        assert!(effects.is_empty(), "{method} produced {effects:?}");
    }
}

#[test]
fn given_config_and_deprecation_warnings_should_show_them_as_warnings() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let recorded: Vec<Value> = frames(SLASH)
        .filter(|line| {
            matches!(
                line["frame"]["method"].as_str(),
                Some("configWarning" | "deprecationNotice")
            )
        })
        .map(|line| line["frame"].clone())
        .collect();
    assert_eq!(recorded.len(), 2);
    for frame in &recorded {
        replay.feed(frame.clone());
    }
    let shown = notices(&replay);
    for frame in &recorded {
        let summary = str_at(&frame["params"], "summary").trim();
        assert!(
            shown
                .iter()
                .any(|(text, level)| text.starts_with(summary) && *level == NoticeLevel::Warning),
            "{summary} not shown in {shown:?}"
        );
    }
    let details = str_at(&recorded[1]["params"], "details");
    assert!(shown.iter().any(|(text, _)| text.ends_with(details)));
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.feed(json!({"method": "guardianWarning", "params": {
        "threadId": thread, "message": "Guardian blocked a risky command"
    }}));
    assert!(
        notices(&replay)
            .iter()
            .any(|(text, _)| text == "Guardian blocked a risky command")
    );
}

#[test]
fn given_the_native_slash_commands_should_offer_their_supported_equivalents() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let names = command_names(&replay);
    for name in ["compact", "review", "plan", "rename", "model", "fast"] {
        assert!(
            names.iter().any(|n| n == name),
            "/{name} missing: {names:?}"
        );
    }
    // The catalog lists no flex tier, so there is no /flex.
    assert!(!names.iter().any(|n| n == "flex"));
    // Codex's app-server passes slash text through to the model unchanged
    // (codex-slash: the mock provider saw "/fast" as the user's words), so
    // the driver must never send these as text.
    let literal = frames(SLASH)
        .find(|line| line["frame"]["method"] == "turn/start")
        .unwrap();
    assert_eq!(literal["frame"]["params"]["input"][0]["text"], "/fast");

    replay.text("/fast");
    assert!(replay.writes.is_empty(), "{:?}", replay.writes);
    assert_eq!(
        setting(&replay, "service_tier").current.as_deref(),
        Some("priority")
    );
    replay.text("/fast");
    assert_eq!(
        setting(&replay, "service_tier").current.as_deref(),
        Some("default")
    );
    replay.text("/fast");
    assert_eq!(
        setting(&replay, "service_tier").current.as_deref(),
        Some("priority")
    );
    assert!(
        notices(&replay)
            .iter()
            .any(|(text, level)| text.contains("Fast is on") && *level == NoticeLevel::Info)
    );

    // /plan alone switches mode; with text it also sends that as a Plan turn.
    replay.text("/plan");
    assert!(replay.writes.is_empty());
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("plan")
    );
    replay.text("/plan sketch it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    assert_eq!(turn["params"]["input"][0]["text"], "sketch it");
    assert_eq!(turn["params"]["serviceTier"], "priority");
    assert_eq!(
        turn["params"]["collaborationMode"]["mode"],
        recorded_turn(PLAN_CAPTURE, "set mode plan; send: plan a test for add()")["collaborationMode"]
            ["mode"]
    );
}

#[test]
fn given_rename_and_model_slash_commands_should_use_the_native_controls() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("/rename Scratch session");
    let call = replay.writes.pop_front().unwrap();
    assert_eq!(call["method"], "thread/name/set");
    assert_eq!(
        call["params"],
        json!({"threadId": thread, "name": "Scratch session"})
    );
    replay.feed(json!({"id": call["id"], "result": {}}));
    assert!(
        notices(&replay)
            .iter()
            .any(|(text, _)| text == "Renamed to Scratch session")
    );
    assert!(
        replay
            .driver
            .send_message(&UserMessage {
                text: "/rename".into(),
                ..Default::default()
            })
            .is_err()
    );

    let model = replay.snapshot().session.models.last().unwrap().id.clone();
    replay.text(&format!("/model {model}"));
    assert!(replay.writes.is_empty());
    assert_eq!(
        replay.snapshot().session.current_model.as_deref(),
        Some(model.as_str())
    );
    assert!(
        replay
            .driver
            .send_message(&UserMessage {
                text: "/model no-such-model".into(),
                ..Default::default()
            })
            .is_err()
    );
}

#[test]
fn given_a_native_command_without_a_driver_path_should_name_the_equivalent() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let names: Vec<&str> = NATIVE_EQUIVALENTS.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        [
            "fork",
            "side",
            "btw",
            "clear",
            "permissions",
            "diff",
            "status",
            "usage",
            "init",
            "cd",
            "archive",
            "delete",
            "export",
            "copy",
            "mention",
            "quit",
            "exit",
            "approve",
            "worktree",
            "mcp",
            "skills",
            "agents",
            "subagents",
            "warnings",
            "recap",
        ]
    );
    for (name, equivalent) in NATIVE_EQUIVALENTS {
        // Typed with an argument too: the refusal must not depend on it.
        for text in [format!("/{name}"), format!("/{name} now")] {
            let before = replay.snapshot().items.len();
            let error = replay
                .driver
                .send_message(&UserMessage {
                    text: text.clone(),
                    ..Default::default()
                })
                .unwrap_err();
            assert!(
                matches!(error, DriverError::InvalidDecision(_)),
                "{text}: {error:?}"
            );
            assert_eq!(
                error.to_string().matches(equivalent).count(),
                1,
                "{text}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains(&format!("/{name} is a Codex terminal command.")),
                "{text}: {error}"
            );
            // Nothing reached Codex or the transcript.
            assert!(replay.writes.is_empty(), "{text}");
            assert_eq!(replay.snapshot().items.len(), before, "{text}");
        }
    }
}

/// Every command of Codex 0.173's TUI, aliases included
/// (`codex-slash-commands.md`, rows 1-66, plus the `/fast` catalog tier).
const CODEX_TUI_COMMANDS: &[&str] = &[
    "model",
    "fast",
    "presets",
    "daybreak",
    "ide",
    "permissions",
    "keymap",
    "vim",
    "setup-default-sandbox",
    "experimental",
    "approve",
    "memories",
    "skills",
    "import",
    "hooks",
    "review",
    "rename",
    "new",
    "archive",
    "delete",
    "resume",
    "fork",
    "worktree",
    "app",
    "init",
    "compact",
    "config",
    "recap",
    "plan",
    "voice",
    "goal",
    "agents",
    "side",
    "btw",
    "copy",
    "export",
    "raw",
    "tui",
    "diff",
    "mention",
    "status",
    "daemon",
    "rc",
    "remote",
    "warnings",
    "cd",
    "pwd",
    "cwd",
    "usage",
    "debug-config",
    "title",
    "statusline",
    "theme",
    "pets",
    "pet",
    "mcp",
    "apps",
    "plugins",
    "logout",
    "quit",
    "exit",
    "feedback",
    "rollout",
    "ps",
    "stop",
    "clean",
    "clear",
    "test-approval",
    "subagents",
    "debug-m-drop",
    "debug-m-update",
];

#[test]
fn given_any_codex_tui_command_should_run_it_or_refuse_it_never_send_it_as_text() {
    // Run by the driver, as their own tests show; `/new` and `/resume` are
    // the host's and never reach a driver.
    let run = [
        "model", "fast", "review", "rename", "compact", "plan", "goal",
    ];
    let host = ["new", "resume"];
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let mut refused = 0;
    for name in CODEX_TUI_COMMANDS {
        if run.contains(name) || host.contains(name) {
            continue;
        }
        let text = format!("/{name}");
        let before = replay.snapshot().items.len();
        let error = replay
            .driver
            .send_message(&UserMessage {
                text: text.clone(),
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        let equivalent = NATIVE_EQUIVALENTS.iter().find(|(n, _)| n == name);
        let missing = NOT_IN_PUREPOINT.iter().find(|(n, _)| n == name);
        match (equivalent, missing) {
            (Some((_, equivalent)), None) => assert!(
                error.ends_with(&format!(
                    "/{name} is a Codex terminal command. {equivalent}"
                )),
                "{error}"
            ),
            (None, Some((_, reason))) => assert!(
                error.ends_with(&format!(
                    "/{name} is a Codex terminal command, not available in PurePoint: {reason}"
                )),
                "{error}"
            ),
            _ => panic!("/{name} must be in exactly one list"),
        }
        assert!(replay.writes.is_empty(), "{text} reached Codex");
        assert_eq!(replay.snapshot().items.len(), before, "{text}");
        refused += 1;
    }
    assert_eq!(refused, CODEX_TUI_COMMANDS.len() - run.len() - host.len());
    // Both lists hold inventory commands only.
    for (name, _) in NATIVE_EQUIVALENTS.iter().chain(NOT_IN_PUREPOINT) {
        assert!(CODEX_TUI_COMMANDS.contains(name), "/{name}");
    }
}

#[test]
fn given_recorded_reasoning_summaries_should_show_each_part_as_reasoning() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("Say hi");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-1"}}}));
    // The `summary=detailed` turn of codex-summary (lines 18-23).
    for line in frames(SUMMARY).skip(17).take(6) {
        let mut frame = line["frame"].clone();
        frame["params"]["threadId"] = json!(thread);
        frame["params"]["turnId"] = json!("native-1");
        replay.feed(frame);
    }
    let shown: Vec<String> = replay
        .snapshot()
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Reasoning { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(shown.len(), 1);
    assert!(shown[0].contains("**Checking the file**\n\nI read app.py."));
    assert!(shown[0].ends_with("Then I answer."));
}

// ---- cross-review (cli-claude) ------------------------------------------

fn running_turn(replay: &mut Replay) -> String {
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.text("Say hi");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-1"}}}));
    thread
}

#[test]
fn given_streamed_summary_parts_should_separate_them_as_the_finished_item_does() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    // codex-summary 18-22: two parts streamed, before item/completed.
    for line in frames(SUMMARY).skip(17).take(5) {
        let mut frame = line["frame"].clone();
        frame["params"]["threadId"] = json!(thread);
        frame["params"]["turnId"] = json!("native-1");
        replay.feed(frame);
    }
    let text = replay
        .snapshot()
        .items
        .iter()
        .find_map(|item| match &item.body {
            ItemBody::Reasoning { text, .. } => Some(text.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        text,
        "**Checking the file**\n\nI read app.py.\n\nThen I answer."
    );
}

#[test]
fn given_skills_changed_should_read_the_skills_again() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay.feed(json!({"method": "skills/changed", "params": {}}));
    let read = replay.writes.pop_front().expect("a skills/list read");
    assert_eq!(read["method"], "skills/list");
    assert_eq!(read["params"], json!({"cwds": ["/work"]}));
    replay.feed(json!({"id": read["id"], "result": {"data": [{"cwd": "/work", "skills": [
        {"name": "fresh-skill", "description": "Added mid-chat", "path": "/work/.codex/skills/fresh/SKILL.md", "enabled": true}
    ], "errors": []}]}}));
    assert!(command_names(&replay).iter().any(|n| n == "fresh-skill"));
}

#[test]
fn given_codex_hook_runs_should_show_each_as_a_hook_item() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    let run = |status: &str, entries: Value| {
        json!({"id": "pre-tool-1", "eventName": "preToolUse", "handlerType": "command",
            "executionMode": "sync", "scope": "turn", "source": "project",
            "sourcePath": "/work/.codex/hooks.json", "displayOrder": 0, "startedAt": 1,
            "status": status, "statusMessage": "Checking the command", "entries": entries})
    };
    replay.feed(json!({"method": "hook/started", "params": {
        "threadId": thread, "turnId": "native-1", "run": run("running", json!([]))
    }}));
    let hook = |replay: &Replay| {
        replay
            .snapshot()
            .items
            .into_iter()
            .find(|item| matches!(item.body, ItemBody::Hook { .. }))
            .unwrap()
    };
    let started = hook(&replay);
    assert_eq!(started.status, ItemStatus::Running);
    assert!(
        matches!(&started.body, ItemBody::Hook { event, name, outcome: None, .. }
        if event == "preToolUse" && name == "Checking the command")
    );
    replay.feed(json!({"method": "hook/completed", "params": {
        "threadId": thread, "turnId": "native-1",
        "run": run("blocked", json!([{"kind": "stop", "text": "rm is not allowed"}]))
    }}));
    let done = hook(&replay);
    assert_eq!(done.status, ItemStatus::Failed);
    assert!(
        matches!(&done.body, ItemBody::Hook { output, outcome: Some(HookOutcome::Error), .. }
        if output == "rm is not allowed")
    );
}

#[test]
fn given_a_rewind_should_forget_the_plan_proposals_it_removed() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    replay.feed(json!({"method": "item/completed", "params": {
        "threadId": thread, "turnId": "native-1",
        "item": {"type": "plan", "id": "plan-1", "text": "Do it."}
    }}));
    replay.feed(json!({"method": "turn/completed", "params": {
        "threadId": thread, "turn": {"id": "native-1", "status": "completed"}
    }}));
    let proposal = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(item.body, ItemBody::PlanProposal { .. }))
        .unwrap()
        .id
        .clone();
    let message = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(item.body, ItemBody::UserMessage { .. }))
        .unwrap()
        .id
        .clone();
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Rewind {
                item_id: message,
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    assert_eq!(revert["method"], "thread/revert");
    replay.feed(json!({"id": revert["id"], "result": {}}));
    assert!(
        !replay
            .snapshot()
            .items
            .iter()
            .any(|item| item.id == proposal)
    );
    let refused = replay.driver.action(
        ActionToken(2),
        &ConversationAction::ImplementPlan { item_id: proposal },
    );
    assert!(refused.is_err());
}

#[test]
fn given_mcp_tool_progress_should_show_as_interim_tool_output() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    let call = |status: &str, result: Value| {
        json!({"type": "mcpToolCall", "id": "mcp-1", "server": "docs", "tool": "fetch",
            "arguments": {"url": "https://example.com"}, "status": status, "result": result})
    };
    replay.feed(json!({"method": "item/started", "params": {
        "threadId": thread, "turnId": "native-1", "item": call("inProgress", Value::Null)
    }}));
    for message in ["Connecting", "Downloaded 40%"] {
        replay.feed(json!({"method": "item/mcpToolCall/progress", "params": {
            "threadId": thread, "turnId": "native-1", "itemId": "mcp-1", "message": message
        }}));
    }
    let output = |replay: &Replay| {
        replay
            .snapshot()
            .items
            .iter()
            .find_map(|item| match &item.body {
                ItemBody::Tool { output, .. } => Some(output.clone()),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(output(&replay), "Connecting\nDownloaded 40%\n");
    replay.feed(json!({"method": "item/completed", "params": {
        "threadId": thread, "turnId": "native-1",
        "item": call("completed", json!({"content": [{"type": "text", "text": "page"}]}))
    }}));
    // The result replaces the interim progress.
    assert_eq!(output(&replay), "page");
}

#[test]
fn given_git_quoted_paths_should_decode_them_in_the_turn_diff() {
    let diff = concat!(
        "diff --git \"a/caf\\303\\251.txt\" \"b/caf\\303\\251.txt\"\n",
        "--- \"a/caf\\303\\251.txt\"\n",
        "+++ \"b/caf\\303\\251.txt\"\n",
        "@@ -1 +1 @@\n-a\n+b\n",
        "diff --git a/with space.txt b/with space.txt\n",
        "--- a/with space.txt\t\n",
        "+++ b/with space.txt\t\n",
        "@@ -1 +1 @@\n-a\n+b\n",
        "diff --git \"a/tab\\there\" \"b/tab\\there\"\n",
        "old mode 100644\nnew mode 100755\n",
    );
    let paths: Vec<String> = turn_diff(diff).into_iter().map(|f| f.path).collect();
    assert_eq!(paths, ["café.txt", "with space.txt", "tab\there"]);
}

#[test]
fn given_an_offered_rewind_the_ledger_should_not_walk_turns_again() {
    let mut ledger = Ledger::default();
    let opener = |turn: &str| {
        Item::new(
            format!("user-{turn}"),
            Some(turn.to_owned()),
            ItemStatus::Completed,
            ItemBody::UserMessage {
                text: "hi".into(),
                attachments: None,
                mentions: None,
                rewind: None,
                review: None,
            },
        )
    };
    for turn in ["t1", "t2"] {
        ledger.note(&opener(turn));
        ledger.name_turn(turn, &format!("native-{turn}"));
    }
    assert_eq!(ledger.offerable().len(), 2);
    assert!(ledger.dirty.is_empty());
    // Items that are not openers, and turns already named, mark nothing.
    ledger.note(&Item::new(
        "reply",
        Some("t2".into()),
        ItemStatus::Completed,
        ItemBody::AssistantMessage { text: "ok".into() },
    ));
    ledger.name_turn("t2", "native-t2");
    assert!(ledger.dirty.is_empty());
    assert!(ledger.offerable().is_empty());
}

#[test]
fn given_a_retry_should_clear_only_when_its_own_turn_resumes() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = running_turn(&mut replay);
    replay.feed(json!({"method": "error", "params": {
        "threadId": thread, "turnId": "native-1", "willRetry": true,
        "error": {"message": "Reconnecting... 1/5"}
    }}));
    assert!(replay.snapshot().session.activity.is_some());
    // A late item from an earlier turn is not the retry succeeding.
    replay.feed(json!({"method": "item/agentMessage/delta", "params": {
        "threadId": thread, "turnId": "native-0", "itemId": "old", "delta": "late"
    }}));
    assert!(replay.snapshot().session.activity.is_some());
    replay.feed(json!({"method": "item/agentMessage/delta", "params": {
        "threadId": thread, "turnId": "native-1", "itemId": "msg", "delta": "back"
    }}));
    assert_eq!(replay.snapshot().session.activity, None);
}

#[test]
fn given_a_recorded_review_should_end_its_turn_and_leave_nothing_running() {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Review {
                target: ReviewTarget::BaseBranch {
                    branch: "main".into(),
                },
            },
        )
        .unwrap();
    replay.apply(effects);
    let start = replay.writes.pop_front().unwrap();
    // codex-review 10-24: the answer, the review's own inner turn (whose
    // rootTurnId is the review turn), then turn/completed for the review turn.
    let lines: Vec<Value> = frames(REVIEW).collect();
    let old_thread = lines[13]["frame"]["params"]["threadId"]
        .as_str()
        .unwrap()
        .to_owned();
    for line in &lines[9..24] {
        let text = line["frame"].to_string().replace(&old_thread, &thread);
        let mut frame: Value = serde_json::from_str(&text).unwrap();
        if frame["method"].is_null() {
            frame["id"] = start["id"].clone();
        }
        replay.feed(frame);
    }
    let snapshot = replay.snapshot();
    assert_eq!(
        snapshot.turn.as_ref().map(|turn| turn.status),
        Some(TurnStatus::Completed),
        "{:?}",
        snapshot.turn
    );
    let running: Vec<_> = snapshot
        .items
        .iter()
        .filter(|item| item.status == ItemStatus::Running)
        .map(|item| (&item.id, &item.body))
        .collect();
    assert!(running.is_empty(), "{running:?}");
    // As Codex's TUI: the two banners and the review as the reply. The raw
    // review JSON (the inner `rv` message, never completed) is not shown.
    let shown: Vec<String> = snapshot
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Notice { text, .. } => Some(format!("notice: {text}")),
            ItemBody::AssistantMessage { text } => Some(format!("reply: {text}")),
            _ => None,
        })
        .collect();
    // After the startup capture's own reply.
    let review = &shown[shown.len() - 3..];
    assert_eq!(shown.len(), 4, "{shown:?}");
    assert_eq!(
        review[0],
        "notice: Code review started: changes against 'main'"
    );
    assert_eq!(review[1], "notice: Code review finished");
    assert!(
        review[2].starts_with("reply: add() is broken."),
        "{shown:?}"
    );
}

#[test]
fn given_recorded_uncommitted_and_custom_reviews_should_run_to_the_end_with_codexs_labels() {
    let lines: Vec<Value> = frames(REVIEW_TARGETS).collect();
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l["dir"] == "out" && l["frame"]["method"] == "review/start")
        .map(|(at, _)| at)
        .collect();
    let (uncommitted, custom) = recorded_review_targets();
    let cases = [
        (
            ReviewTarget::Uncommitted,
            uncommitted,
            "Code review started: current changes",
        ),
        (
            ReviewTarget::Custom {
                instructions: "Check the error handling".into(),
            },
            custom,
            "Code review started: Check the error handling",
        ),
    ];
    assert_eq!(starts.len(), cases.len());
    for ((target, native, banner), at) in cases.into_iter().zip(starts) {
        // given
        let mut replay = Replay::new(PermissionMode::AgentDefault, None);
        replay.play(STARTUP);
        let thread = replay.snapshot().thread.native_session_id.unwrap();
        let recorded_id = lines[at]["frame"]["id"].clone();
        let old_thread = lines[at]["frame"]["params"]["threadId"]
            .as_str()
            .unwrap()
            .to_owned();

        // when: the action, then everything Codex sent up to turn/completed
        let effects = replay
            .driver
            .action(ActionToken(1), &ConversationAction::Review { target })
            .unwrap();
        replay.apply(effects);
        let start = replay.writes.pop_front().unwrap();
        assert_eq!(start["params"]["target"], native);
        for line in lines[at + 1..]
            .iter()
            .filter(|l| l["dir"] == "in" && l["frame"]["method"] != "thread/started")
        {
            let text = line["frame"].to_string().replace(&old_thread, &thread);
            let mut frame: Value = serde_json::from_str(&text).unwrap();
            if frame["method"].is_null() {
                assert_eq!(frame["id"], recorded_id);
                frame["id"] = start["id"].clone();
            }
            let done = frame["method"] == "turn/completed";
            replay.feed(frame);
            if done {
                break;
            }
        }

        // then
        let snapshot = replay.snapshot();
        assert_eq!(
            snapshot.turn.as_ref().map(|turn| turn.status),
            Some(TurnStatus::Completed),
            "{banner}"
        );
        assert!(
            snapshot
                .items
                .iter()
                .all(|item| item.status != ItemStatus::Running),
            "{banner}"
        );
        let shown: Vec<String> = snapshot
            .items
            .iter()
            .filter_map(|item| match &item.body {
                ItemBody::Notice { text, .. } => Some(format!("notice: {text}")),
                ItemBody::AssistantMessage { text } => Some(format!("reply: {text}")),
                _ => None,
            })
            .collect();
        let review = &shown[shown.len() - 3..];
        assert_eq!(review[0], format!("notice: {banner}"));
        assert_eq!(review[1], "notice: Code review finished");
        assert!(
            review[2].starts_with("reply: add() is broken."),
            "{shown:?}"
        );
    }
}

#[test]
fn given_a_review_turn_should_not_offer_a_rewind_codex_cannot_do() {
    // Codex keeps no start boundary for a review turn, so thread/revert
    // refuses it ("does not have a persisted start boundary").
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Review {
                target: ReviewTarget::Uncommitted,
            },
        )
        .unwrap();
    replay.apply(effects);
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "review-turn"}}}));
    let review = replay
        .snapshot()
        .items
        .into_iter()
        .find(|item| matches!(&item.body, ItemBody::UserMessage { text, .. } if text.starts_with("Review")))
        .unwrap();
    assert!(
        matches!(&review.body, ItemBody::UserMessage { rewind: None, .. }),
        "{review:?}"
    );
    assert!(
        replay
            .driver
            .action(
                ActionToken(2),
                &ConversationAction::Rewind {
                    item_id: review.id,
                    option_id: "conversation".into(),
                },
            )
            .is_err()
    );
}

#[test]
fn given_plans_read_only_echo_should_keep_the_working_sandbox_for_after_plan() {
    // given: a workspace-write chat
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let work = replay.snapshot().session.current_mode.clone().unwrap();
    let effects = replay
        .driver
        .set_setting("sandbox", "workspace-write")
        .unwrap();
    replay.apply(effects);
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["sandboxPolicy"]["type"], "workspaceWrite");
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-1"}}}));
    finish_turn(&mut replay, "native-1");

    // when: a Plan turn runs read-only and Codex echoes that override
    // before it answers turn/start (codex-settings lines 144 then 145)
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    replay.text("Plan it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["sandboxPolicy"]["type"], "readOnly");
    let mut echo = frames(SETTINGS)
        .filter(|l| l["dir"] == "in" && l["frame"]["method"] == "thread/settings/updated")
        .find(|l| l["frame"]["params"]["threadSettings"]["sandboxPolicy"]["type"] == "readOnly")
        .unwrap()["frame"]
        .clone();
    echo["params"]["threadId"] = json!(thread);
    replay.feed(echo);
    replay.feed(json!({"id": turn["id"], "result": {"turn": {"id": "native-2"}}}));
    finish_turn(&mut replay, "native-2");

    // then: leaving Plan runs the working sandbox again
    let effects = replay.driver.set_mode(&work).unwrap();
    replay.apply(effects);
    replay.text("Implement it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["params"]["sandboxPolicy"]["type"], "workspaceWrite");
}

#[test]
fn given_a_message_sent_while_a_rewind_is_pending_should_keep_it_after_codex_reverts() {
    // given: three finished turns, and a rewind to the second sent to Codex
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let items = replay.snapshot().items;
    let second = items
        .iter()
        .find(|item| {
            matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "create note.txt")
        })
        .unwrap()
        .id
        .clone();
    let effects = replay
        .driver
        .action(
            ActionToken(7),
            &ConversationAction::Rewind {
                item_id: second,
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    assert_eq!(revert["method"], "thread/revert");

    // when: the person sends before Codex answers the revert
    replay.text("after the rewind");
    // Nothing starts on a thread that is being reverted.
    assert!(
        replay.writes.iter().all(|w| w["method"] != "turn/start"),
        "{:?}",
        replay.writes
    );
    replay.feed(json!({"id": revert["id"], "result": {"thread": {"turns": []}}}));

    // then: the message survives the revert and starts on the reverted thread
    let kept = replay.snapshot().items.iter().any(|item| {
        matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "after the rewind")
    });
    let start = replay
        .writes
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the message starts once the revert is done");
    assert_eq!(start["params"]["input"][0]["text"], "after the rewind");
    assert!(kept, "the prompt disappeared from the transcript");
}

#[test]
fn given_plan_text_sent_while_a_rewind_is_pending_should_run_as_plan_after_a_mode_switch() {
    // given: three finished turns, and a rewind to the second sent to Codex
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let second = replay
        .snapshot()
        .items
        .iter()
        .find(|item| {
            matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "create note.txt")
        })
        .unwrap()
        .id
        .clone();
    let effects = replay
        .driver
        .action(
            ActionToken(7),
            &ConversationAction::Rewind {
                item_id: second,
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    assert_eq!(revert["method"], "thread/revert");

    // when: `/plan <text>` waits on the revert, and the person then picks
    // Accept Edits before Codex answers
    replay.answer_models();
    replay.text("/plan Draft a migration");
    let effects = replay.driver.set_mode("accept_edits").unwrap();
    replay.apply(effects);
    replay.writes.clear();
    replay.feed(json!({"id": revert["id"], "result": {"thread": {"turns": []}}}));

    // then: the accepted `/plan` still runs as a Plan turn...
    let start = replay
        .writes
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the Plan turn starts once the revert is done")
        .clone();
    assert_eq!(start["params"]["input"][0]["text"], "Draft a migration");
    assert_eq!(
        start["params"]["collaborationMode"]["mode"], "plan",
        "{start}"
    );
    assert_eq!(start["params"]["sandboxPolicy"]["type"], "readOnly");
    replay.writes.clear();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-plan"}}}));
    finish_turn(&mut replay, "native-plan");

    // ...and the later selection holds for the work after it
    replay.text("Implement it");
    let next = replay
        .writes
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the next turn starts")
        .clone();
    assert_eq!(
        next["params"]["collaborationMode"]["mode"], "default",
        "{next}"
    );
    assert_eq!(
        next["params"]["approvalPolicy"],
        json!("on-request"),
        "{next}"
    );
}

/// A resumed chat that imports history: Codex answers `thread/resume` with
/// `thread`; returns the history the driver shows, from either path.
fn resumed_history(thread: Value, pages: Option<Vec<Value>>) -> (Replay, Vec<Item>) {
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.driver.options.import_history = true;
    let init = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": init["id"], "result": {}}));
    replay.writes.pop_front().unwrap();
    let read = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": read["id"], "result": {"thread": {"id": "saved", "cwd": "/work"}}}));
    let resume = replay.writes.pop_front().unwrap();
    let mut effects = replay
        .driver
        .handle(&json!({"id": resume["id"], "result": {"thread": thread}}));
    if let Some(newest_first) = pages {
        let page = effects
            .iter()
            .find_map(|effect| match effect {
                Effect::Write(frame) if frame["method"] == "thread/turns/list" => {
                    Some(frame.clone())
                }
                _ => None,
            })
            .unwrap();
        effects = replay.driver.handle(
            &json!({"id": page["id"], "result": {"data": newest_first, "nextCursor": null}}),
        );
    }
    let history = effects
        .into_iter()
        .find_map(|effect| match effect {
            Effect::NativeHistory { items, .. } => Some(items),
            _ => None,
        })
        .expect("the resumed history");
    replay.writes.clear();
    (replay, history)
}

fn recorded_three_turns() -> Vec<Value> {
    frames(SESSIONS)
        .find_map(|line| {
            let turns = line["frame"]["result"]["thread"]["turns"].as_array()?;
            (turns.len() == 3).then(|| turns.clone())
        })
        .unwrap()
}

#[test]
fn given_a_message_sent_before_resumed_history_arrives_should_fork_and_rewind_after_that_history() {
    // given: a resume that imports history, and a message sent before
    // Codex answers it
    let turns = recorded_three_turns();
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.driver.options.import_history = true;
    let init = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": init["id"], "result": {}}));
    replay.writes.pop_front().unwrap();
    let read = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": read["id"], "result": {"thread": {"id": "saved", "cwd": "/work"}}}));
    let resume = replay.writes.pop_front().unwrap();
    replay.text("one more");
    let effects = replay
        .driver
        .handle(&json!({"id": resume["id"], "result": {"thread": {
            "id": "saved", "cwd": "/work", "turns": turns
        }}}));
    let history: Vec<Item> = effects
        .iter()
        .find_map(|effect| match effect {
            Effect::NativeHistory { items, .. } => Some(items.clone()),
            _ => None,
        })
        .expect("the resumed history");
    replay.apply(effects);
    let start = replay
        .writes
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the message starts on the resumed thread")
        .clone();
    replay.writes.clear();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-new"}}}));
    finish_turn(&mut replay, "native-new");
    let message = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "one more"))
        .unwrap()
        .id
        .clone();

    // when: forking from that message
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Fork {
                at_item_id: Some(message.clone()),
            },
        )
        .unwrap();

    // then: the fork keeps all of the history before it
    match action_results(&effects).pop().unwrap() {
        Ok(ActionReply::Spawn(SessionOrigin::Fork { native_at, .. })) => {
            assert_eq!(native_at.as_deref(), turns[2]["id"].as_str());
        }
        other => panic!("a spawn: {other:?}"),
    }

    // and when: rewinding it
    let effects = replay
        .driver
        .action(
            ActionToken(2),
            &ConversationAction::Rewind {
                item_id: message.clone(),
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    assert_eq!(revert["method"], "thread/revert");
    let removed: Vec<String> = replay
        .driver
        .handle(&json!({"id": revert["id"], "result": {"thread": {"turns": []}}}))
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Event(event) => match *event {
                Event::ItemsRemoved { item_ids } => Some(item_ids),
                _ => None,
            },
            _ => None,
        })
        .flatten()
        .collect();

    // then: only that turn goes; the history before it stays
    assert!(removed.contains(&message), "{removed:?}");
    assert!(
        history.iter().all(|item| !removed.contains(&item.id)),
        "history removed: {removed:?}"
    );
}

#[test]
fn given_paged_history_still_loading_should_refuse_a_rewind() {
    // given: a paged resume with an older page still to come, and a turn
    // run meanwhile
    let turns = recorded_three_turns();
    let mut replay = Replay::new(PermissionMode::AgentDefault, Some("saved".into()));
    replay.driver.options.import_history = true;
    let init = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": init["id"], "result": {}}));
    replay.writes.pop_front().unwrap();
    let read = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": read["id"], "result": {"thread": {"id": "saved", "cwd": "/work"}}}));
    let resume = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": resume["id"], "result": {"thread": {
        "id": "saved", "cwd": "/work", "historyMode": "paginated"
    }}}));
    let first = replay
        .writes
        .iter()
        .find(|w| w["method"] == "thread/turns/list")
        .expect("the first history page")
        .clone();
    replay.feed(json!({"id": first["id"], "result": {
        "data": [turns[2].clone()], "nextCursor": "older"
    }}));
    assert!(
        replay
            .writes
            .iter()
            .any(|w| w["method"] == "thread/turns/list" && w["params"]["cursor"] == "older"),
        "{:?}",
        replay.writes
    );
    replay.writes.clear();
    replay.text("one more");
    let start = replay
        .writes
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the message runs while history loads")
        .clone();
    replay.writes.clear();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-new"}}}));
    finish_turn(&mut replay, "native-new");
    let message = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "one more"))
        .unwrap()
        .id
        .clone();

    // when: rewinding to it before the older page arrives
    let result = replay.driver.action(
        ActionToken(1),
        &ConversationAction::Rewind {
            item_id: message,
            option_id: "conversation".into(),
        },
    );

    // then: refused, so the older page cannot shift what the rewind cuts
    assert!(result.is_err(), "{result:?}");
    assert!(
        replay.writes.iter().all(|w| w["method"] != "thread/revert"),
        "{:?}",
        replay.writes
    );
}

#[test]
fn given_history_codex_sends_inline_should_offer_rewind_and_fork_as_paged_history_does() {
    // given: the three recorded turns, inline in the resume answer
    let turns = recorded_three_turns();
    let (mut replay, history) =
        resumed_history(json!({"id": "saved", "cwd": "/work", "turns": turns}), None);

    // then: each opener offers a rewind
    let openers: Vec<&Option<Vec<String>>> = history
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::UserMessage { rewind, .. } => Some(rewind),
            _ => None,
        })
        .collect();
    assert_eq!(openers.len(), 3);
    assert!(openers.iter().all(|rewind| rewind.is_some()), "{openers:?}");
    // and a fork from the second reply keeps the turn it belongs to
    let reply = history
        .iter()
        .filter(|item| matches!(item.body, ItemBody::AssistantMessage { .. }))
        .nth(1)
        .unwrap();
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Fork {
                at_item_id: Some(reply.id.clone()),
            },
        )
        .unwrap();
    match action_results(&effects).pop().unwrap() {
        Ok(ActionReply::Spawn(SessionOrigin::Fork { native_at, .. })) => {
            assert_eq!(native_at.as_deref(), turns[1]["id"].as_str());
        }
        other => panic!("a spawn: {other:?}"),
    }
}

#[test]
fn given_a_plan_in_resumed_history_should_be_implementable() {
    // given: a paged history whose last turn ends with a proposed plan
    let mut turns = recorded_three_turns();
    turns[2]["items"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type": "plan", "id": "plan-1", "text": "# Test add()\n\n1. Add a test"}));
    let newest_first: Vec<Value> = turns.iter().rev().cloned().collect();
    let (mut replay, history) = resumed_history(
        json!({"id": "saved", "cwd": "/work", "historyMode": "paginated"}),
        Some(newest_first),
    );
    let proposal = history
        .iter()
        .find(|item| matches!(item.body, ItemBody::PlanProposal { .. }))
        .expect("the plan shows as a proposal")
        .id
        .clone();

    // when
    let implemented = replay.driver.action(
        ActionToken(1),
        &ConversationAction::ImplementPlan { item_id: proposal },
    );

    // then
    assert!(implemented.is_ok(), "{implemented:?}");
}

/// Three finished turns, then a diff for the first that Codex sends late,
/// after the third. Returns the replay and the three Codex turn IDs.
fn three_turns_with_a_late_diff_for_the_first() -> (Replay, Vec<String>) {
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(&three_turns());
    let natives: Vec<String> = recorded_three_turns()
        .iter()
        .map(|turn| turn["id"].as_str().unwrap().to_owned())
        .collect();
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    replay.feed(json!({"method": "turn/diff/updated", "params": {
        "threadId": thread, "turnId": natives[0],
        "diff": "diff --git a/late.txt b/late.txt\nnew file mode 100644\n--- /dev/null\n+++ b/late.txt\n@@ -0,0 +1 @@\n+late\n"
    }}));
    (replay, natives)
}

fn late_diff_id(replay: &Replay) -> String {
    replay
        .snapshot()
        .items
        .iter()
        .rev()
        .find(|item| matches!(item.body, ItemBody::TurnDiff { .. }))
        .unwrap()
        .id
        .clone()
}

#[test]
fn given_a_late_diff_for_an_earlier_turn_should_fork_a_message_at_the_turn_just_before_it() {
    // given: a fourth turn after the late diff of the first
    let (mut replay, natives) = three_turns_with_a_late_diff_for_the_first();
    replay.text("fourth");
    let start = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": start["id"], "result": {"turn": {"id": "native-4"}}}));
    finish_turn(&mut replay, "native-4");
    let fourth = replay
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(&item.body, ItemBody::UserMessage { text, .. } if text == "fourth"))
        .unwrap()
        .id
        .clone();

    // when
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Fork {
                at_item_id: Some(fourth),
            },
        )
        .unwrap();

    // then: the copy ends at the third turn, not the first
    match action_results(&effects).pop().unwrap() {
        Ok(ActionReply::Spawn(SessionOrigin::Fork { native_at, .. })) => {
            assert_eq!(native_at.as_deref(), Some(natives[2].as_str()));
        }
        other => panic!("a spawn: {other:?}"),
    }
}

#[test]
fn given_a_late_diff_for_an_earlier_turn_should_keep_it_when_rewinding_a_later_turn() {
    // given
    let (mut replay, _) = three_turns_with_a_late_diff_for_the_first();
    let late = late_diff_id(&replay);
    let third = replay
        .snapshot()
        .items
        .iter()
        .filter(|item| matches!(item.body, ItemBody::UserMessage { .. }))
        .nth(2)
        .unwrap()
        .id
        .clone();

    // when: the person rewinds to before the third turn
    let effects = replay
        .driver
        .action(
            ActionToken(1),
            &ConversationAction::Rewind {
                item_id: third.clone(),
                option_id: "conversation".into(),
            },
        )
        .unwrap();
    replay.apply(effects);
    let revert = replay.writes.pop_front().unwrap();
    replay.feed(json!({"id": revert["id"], "result": {"thread": {"turns": []}}}));

    // then: the third turn went, the first turn's diff stayed
    let items = replay.snapshot().items;
    assert!(items.iter().all(|item| item.id != third));
    assert!(
        items.iter().any(|item| item.id == late),
        "the first turn lost its diff"
    );
}

#[test]
fn given_a_skill_named_like_a_codex_command_should_run_or_refuse_the_command() {
    // given: skills that share names with Codex TUI commands
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    for name in ["diff", "plan"] {
        replay
            .driver
            .skills
            .push((name.to_owned(), format!("/skills/{name}/SKILL.md")));
    }

    // when / then: /diff is refused as the terminal command, nothing sent
    let error = replay
        .driver
        .send_message(&UserMessage {
            text: "/diff".into(),
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("/diff is a Codex terminal command."),
        "{error}"
    );
    assert!(replay.writes.is_empty(), "{:?}", replay.writes);
    // and /plan switches to Plan mode, as the command does
    replay.text("/plan");
    assert!(replay.writes.is_empty(), "{:?}", replay.writes);
    assert_eq!(
        replay.snapshot().session.current_mode.as_deref(),
        Some("plan")
    );
    // while `$diff` still sends the skill
    replay.text("$diff");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    assert_eq!(turn["params"]["input"][0]["text"], "$diff");
}

#[test]
fn given_a_skill_named_fast_on_a_model_without_fast_should_refuse_the_command() {
    // given: a skill named `fast`, on a model that offers no tiers
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    replay
        .driver
        .skills
        .push(("fast".to_owned(), "/skills/fast/SKILL.md".to_owned()));
    let plain = "gpt-6-luna";
    replay
        .driver
        .models
        .iter_mut()
        .find(|m| m.id == plain)
        .unwrap()
        .tiers
        .clear();
    let effects = replay.driver.set_model(plain).unwrap();
    replay.apply(effects);

    // when: the person types the Codex command
    let error = replay
        .driver
        .send_message(&UserMessage {
            text: "/fast".into(),
            ..Default::default()
        })
        .unwrap_err();

    // then: it is refused as unavailable, and no skill runs
    assert!(error.to_string().contains("Fast"), "{error}");
    assert!(replay.writes.is_empty(), "{:?}", replay.writes);
    // while `$fast` still sends the skill
    replay.text("$fast");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    assert_eq!(turn["params"]["input"][0]["text"], "$fast");
    assert!(
        turn["params"]["input"]
            .as_array()
            .unwrap()
            .contains(&json!({
                "type": "skill", "name": "fast", "path": "/skills/fast/SKILL.md"
            })),
        "{turn}"
    );
}

#[test]
fn given_a_model_command_with_an_effort_the_model_lacks_should_change_nothing() {
    // given: the startup model, and another the catalog offers
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let before = replay.snapshot().session.current_model.clone().unwrap();
    let other = replay
        .snapshot()
        .session
        .models
        .iter()
        .map(|m| m.id.clone())
        .find(|id| *id != before)
        .unwrap();

    // when: the effort is not one that model takes
    let error = replay
        .driver
        .send_message(&UserMessage {
            text: format!("/model {other} bogus"),
            ..Default::default()
        })
        .unwrap_err();

    // then: refused, and the next turn still runs the model it had
    assert!(error.to_string().contains("bogus"), "{error}");
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(turn["method"], "turn/start");
    assert!(turn["params"].get("model").is_none(), "{turn}");
}

#[test]
fn given_a_plan_effort_the_next_model_lacks_should_fall_back_to_plans_default() {
    // given: Plan at ultra on a model that offers it
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    let effects = replay.driver.set_effort("ultra").unwrap();
    replay.apply(effects);

    // when: the person picks a model without ultra (codex-startup's catalog)
    let effects = replay.driver.set_model("gpt-6-luna").unwrap();
    replay.apply(effects);

    // then: Plan runs at its default for that model, and says so
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("medium")
    );
    replay.text("Plan it");
    let turn = replay.writes.pop_front().unwrap();
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        "medium"
    );
    // and back on a model with ultra, Plan's own choice returns
    let effects = replay.driver.set_model("gpt-6.2-sol").unwrap();
    replay.apply(effects);
    assert_eq!(
        replay.snapshot().session.current_effort.as_deref(),
        Some("ultra")
    );
}

#[test]
fn given_a_model_without_service_tiers_should_drop_speed_fast_and_a_staged_tier() {
    // given: Fast staged on a model that offers it, and one model without
    // tiers (codex-startup lists priority for all, so one is emptied here)
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let plain = "gpt-6-luna";
    replay
        .driver
        .models
        .iter_mut()
        .find(|m| m.id == plain)
        .unwrap()
        .tiers
        .clear();
    let effects = replay
        .driver
        .set_setting("service_tier", "priority")
        .unwrap();
    replay.apply(effects);
    let names = |replay: &Replay| -> Vec<String> {
        replay
            .snapshot()
            .session
            .commands
            .iter()
            .map(|c| c.name.clone())
            .collect()
    };
    assert!(names(&replay).contains(&"fast".to_owned()));

    // when
    let effects = replay.driver.set_model(plain).unwrap();
    replay.apply(effects);

    // then: no Speed setting, no /fast, and the next turn sends no tier
    let session = replay.snapshot().session;
    assert!(
        session.settings.iter().all(|s| s.id != "service_tier"),
        "{:?}",
        session.settings
    );
    assert!(!names(&replay).contains(&"fast".to_owned()));
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    assert!(turn["params"].get("serviceTier").is_none(), "{turn}");
}

#[test]
fn given_codex_reroutes_to_a_model_without_the_staged_tier_should_send_no_tier() {
    // given: Fast staged, and a model without tiers to reroute to
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.play(STARTUP);
    let thread = replay.snapshot().thread.native_session_id.unwrap();
    let plain = "gpt-6-luna";
    replay
        .driver
        .models
        .iter_mut()
        .find(|m| m.id == plain)
        .unwrap()
        .tiers
        .clear();
    let effects = replay
        .driver
        .set_setting("service_tier", "priority")
        .unwrap();
    replay.apply(effects);

    // when: Codex reroutes the thread to it
    replay.feed(json!({"method": "model/rerouted", "params": {
        "threadId": thread, "toModel": plain
    }}));

    // then: Speed is gone and the next turn sends no tier
    let session = replay.snapshot().session;
    assert!(
        session.settings.iter().all(|s| s.id != "service_tier"),
        "{:?}",
        session.settings
    );
    replay.text("hi");
    let turn = replay.writes.pop_front().unwrap();
    assert!(turn["params"].get("serviceTier").is_none(), "{turn}");
}

/// A driver whose thread opened on `model`, with its session reads still
/// unanswered: each read's frame by method.
fn opened_with_reads_pending(model: &str) -> (CodexDriver, HashMap<String, Value>) {
    let mut driver = CodexDriver::new(OpenOptions {
        cwd: "/work".into(),
        ..Default::default()
    });
    let mut writes = writes_of(driver.start());
    let mut reads = HashMap::new();
    while let Some(frame) = writes.pop() {
        let answer = match frame["method"].as_str() {
            Some("initialize") => json!({}),
            Some("thread/start") => json!({
                "thread": {"id": "t1", "cwd": "/work"}, "model": model
            }),
            Some(method) => {
                reads.insert(method.to_owned(), frame);
                continue;
            }
            None => continue,
        };
        writes.extend(writes_of(
            driver.handle(&json!({"id": frame["id"], "result": answer})),
        ));
    }
    (driver, reads)
}

fn writes_of(effects: Vec<Effect>) -> Vec<Value> {
    effects
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Write(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

/// The recorded `model/list` result (codex-startup).
fn recorded_models() -> Value {
    frames(STARTUP)
        .filter(|l| l["dir"] == "in")
        .map(|l| l["frame"]["result"].clone())
        .find(|result| result["data"][0]["supportedReasoningEfforts"].is_array())
        .unwrap()
}

#[test]
fn given_plan_text_accepted_before_codexs_config_arrives_should_wait_for_it_after_a_mode_switch() {
    // given: an open thread whose config/read has not answered yet
    let (mut driver, reads) = opened_with_reads_pending("gpt-6.2-sol");

    // when: `/plan <text>` is accepted, the person picks Accept Edits, and
    // Codex answers its other reads first
    let mut sent = writes_of(
        driver
            .send_message(&UserMessage {
                text: "/plan Draft a migration".into(),
                ..Default::default()
            })
            .unwrap(),
    );
    sent.extend(writes_of(driver.set_mode("accept_edits").unwrap()));
    for (method, read) in &reads {
        if method != "config/read" {
            sent.extend(writes_of(
                driver.handle(&json!({"id": read["id"], "result": {"data": []}})),
            ));
        }
    }
    assert!(
        sent.iter().all(|w| w["method"] != "turn/start"),
        "a Plan turn went before Plan's effort was known: {sent:?}"
    );
    sent.extend(writes_of(driver.handle(
        &json!({"id": reads["config/read"]["id"], "result": {
            "config": {"plan_mode_reasoning_effort": "high"}
        }}),
    )));

    // then: the Plan turn runs at the configured Plan effort
    let turn = sent
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the Plan turn starts once the config is read");
    assert_eq!(turn["params"]["collaborationMode"]["mode"], "plan");
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        "high"
    );
}

#[test]
fn given_a_configured_plan_effort_read_before_the_model_list_should_check_it_against_the_model() {
    // given: Plan on gpt-6-luna, which does not offer ultra (codex-startup),
    // with a message waiting
    let (mut driver, reads) = opened_with_reads_pending("gpt-6-luna");
    let mut sent = writes_of(driver.set_mode("plan").unwrap());
    sent.extend(writes_of(
        driver
            .send_message(&UserMessage {
                text: "Plan it".into(),
                ..Default::default()
            })
            .unwrap(),
    ));

    // when: Codex answers config/read (ultra) before model/list
    sent.extend(writes_of(driver.handle(
        &json!({"id": reads["config/read"]["id"], "result": {
            "config": {"plan_mode_reasoning_effort": "ultra"}
        }}),
    )));
    sent.extend(writes_of(driver.handle(
        &json!({"id": reads["model/list"]["id"], "result": recorded_models()}),
    )));

    // then: the Plan turn runs at Plan's default, as with the reads in
    // the other order
    let turn = sent
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("the Plan turn starts once both reads are in");
    assert_eq!(turn["params"]["effort"], "medium", "{turn}");
}

#[test]
fn given_a_failed_model_list_should_not_hold_a_plan_turn() {
    // given: Plan with a message waiting and Codex's config read
    let (mut driver, reads) = opened_with_reads_pending("gpt-6-luna");
    let mut sent = writes_of(driver.set_mode("plan").unwrap());
    sent.extend(writes_of(
        driver
            .send_message(&UserMessage {
                text: "Plan it".into(),
                ..Default::default()
            })
            .unwrap(),
    ));
    sent.extend(writes_of(driver.handle(
        &json!({"id": reads["config/read"]["id"], "result": {
            "config": {"plan_mode_reasoning_effort": "high"}
        }}),
    )));

    // when: model/list fails
    sent.extend(writes_of(driver.handle(&json!({
        "id": reads["model/list"]["id"], "error": {"code": -32000, "message": "unavailable"}
    }))));

    // then: the turn goes, at the configured effort
    let turn = sent
        .iter()
        .find(|w| w["method"] == "turn/start")
        .expect("a failed read does not block the prompt");
    assert_eq!(turn["params"]["effort"], "high", "{turn}");
}

#[test]
fn given_a_plan_message_queued_before_the_thread_opens_should_wait_for_plans_configured_effort() {
    // given: Plan with a message waiting, and a configured Plan effort
    let mut replay = Replay::new(PermissionMode::AgentDefault, None);
    replay.config = recorded_config("plan_mode_reasoning_effort = high");
    let effects = replay.driver.set_mode("plan").unwrap();
    replay.apply(effects);
    replay.text("Plan it");

    // when: Codex starts the thread (config/read is answered by the harness)
    let mut turn = None;
    for _ in 0..20 {
        let Some(frame) = replay.writes.pop_front() else {
            break;
        };
        match frame["method"].as_str() {
            Some("initialize") => replay.feed(json!({"id": frame["id"], "result": {}})),
            Some("thread/start") => replay.feed(json!({"id": frame["id"], "result": {
                "thread": {"id": "t1", "cwd": "/work"}, "model": "gpt-6.2-sol"
            }})),
            Some("model/list") => {
                replay.feed(json!({"id": frame["id"], "result": recorded_models()}))
            }
            Some("turn/start") => {
                turn = Some(frame);
                break;
            }
            _ => {}
        }
    }

    // then: the first Plan turn carries the configured effort
    let turn = turn.expect("the Plan turn starts");
    assert_eq!(
        turn["params"]["collaborationMode"]["settings"]["reasoning_effort"],
        "high"
    );
}

/// Every Codex approval carries an optional `reason` (0.173 schema: command
/// execution, file change, permissions, and the legacy exec and patch
/// approvals). It travels as the request's `reason`; the title and detail say
/// what is asked, not why.
#[test]
fn given_an_approval_with_a_reason_should_carry_it_apart_from_the_title_and_detail() {
    let cases = [
        (
            "item/commandExecution/requestApproval",
            json!({"command": "curl example.com", "reason": "request for network access"}),
            "Run a command",
            "curl example.com",
        ),
        (
            "item/fileChange/requestApproval",
            json!({"reason": "request for extra write access"}),
            "Edit files",
            "",
        ),
        (
            "item/permissions/requestApproval",
            json!({"permissions": {"network": true}, "reason": "needs the network"}),
            "Grant extra permissions",
            "{\n  \"network\": true\n}",
        ),
        (
            "execCommandApproval",
            json!({"command": ["ls", "-la"], "reason": "outside the sandbox"}),
            "Run a command",
            "ls -la",
        ),
        (
            "applyPatchApproval",
            json!({"reason": "request for extra write access"}),
            "Edit files",
            "",
        ),
    ];
    for (n, (method, params, title, detail)) in cases.into_iter().enumerate() {
        let reason = params["reason"].as_str().unwrap().to_owned();
        for with_reason in [true, false] {
            let mut replay = Replay::new(PermissionMode::Ask, None);
            let mut params = params.clone();
            if !with_reason {
                params.as_object_mut().unwrap().remove("reason");
            }
            replay.feed(json!({"id": 900 + n, "method": method, "params": params}));
            let snapshot = replay.snapshot();
            let request = snapshot
                .requests
                .last()
                .unwrap_or_else(|| panic!("{method}: a request"));
            assert_eq!(request.title, title, "{method}");
            assert_eq!(request.detail, detail, "{method}");
            assert_eq!(
                request.reason,
                with_reason.then(|| reason.clone()),
                "{method}"
            );
        }
    }
}

#[test]
fn given_a_host_mcp_server_should_open_with_it_under_a_name_the_person_does_not_use() {
    use crate::conversation::{HostMcpServer, McpServers};
    let host = || {
        McpServers::new(vec![HostMcpServer {
            name: "purepoint".into(),
            command: "/bin/pu".into(),
            args: vec!["mcp".into()],
            env: vec![("PU_AGENT_CREDENTIAL".into(), "s3cret".into())],
            start_timeout: Some(std::time::Duration::from_secs(30)),
            call_timeout: Some(std::time::Duration::from_millis(90_500)),
        }])
        .unwrap()
    };
    let write = |effects: &[Effect], method: &str| {
        effects.iter().find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == method => Some(frame.clone()),
            _ => None,
        })
    };
    let fork = SessionOrigin::Fork {
        session_id: "thread-id".into(),
        native_at: None,
    };
    for (resume, fork, method) in [
        (None, None, "thread/start"),
        (Some("thread-id"), None, "thread/resume"),
        (Some("thread-id"), Some(fork), "thread/fork"),
    ] {
        for (settings, name) in [
            (json!({"result": {"config": {}}}), "purepoint"),
            (
                json!({"result": {"config": {"mcp_servers": {"mine": {}}}}}),
                "purepoint",
            ),
            (
                json!({"result": {"config": {"mcp_servers": {"purepoint": {"enabled": false}}}}}),
                "purepoint-2",
            ),
            (
                json!({"error": {"message": "broken settings"}}),
                "purepoint",
            ),
        ] {
            // given
            let mut driver = CodexDriver::new(OpenOptions {
                cwd: "/work".into(),
                resume: resume.map(str::to_owned),
                fork: fork.clone(),
                mcp_servers: host(),
                ..Default::default()
            });
            let init = write(&driver.start(), "initialize").unwrap();
            let asked = driver.handle(&json!({"id": init["id"], "result": {}}));
            assert!(write(&asked, method).is_none() && driver.starting());

            // when
            let read = write(&asked, "config/read").unwrap();
            assert_eq!(read["params"], json!({"cwd": "/work"}));
            let mut answer = settings.clone();
            answer["id"] = read["id"].clone();
            let opened = driver.handle(&answer);

            // then
            let open = write(&opened, method).expect(method);
            assert_eq!(
                open["params"]["config"],
                json!({format!("mcp_servers.{name}"): {
                    "command": "/bin/pu", "args": ["mcp"], "enabled": true,
                    "env": {"PU_AGENT_CREDENTIAL": "s3cret"},
                    "startup_timeout_sec": 30.0, "tool_timeout_sec": 90.5,
                }}),
                "{method}"
            );
            let told = opened.iter().any(|effect| {
                matches!(effect, Effect::Event(event) if matches!(&**event, Event::Item { item }
                    if matches!(&item.body, ItemBody::Notice { text, .. } if text.contains(name))))
            });
            assert_eq!(told, name != "purepoint");
        }
    }
}

#[test]
fn given_no_host_mcp_server_should_open_as_before() {
    let mut driver = CodexDriver::new(OpenOptions::default());
    let init = driver.start();
    let id = init
        .iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) => Some(frame["id"].clone()),
            _ => None,
        })
        .unwrap();
    let writes = driver.handle(&json!({"id": id, "result": {}}));
    let open = writes
        .iter()
        .find_map(|effect| match effect {
            Effect::Write(frame) if frame["method"] == "thread/start" => Some(frame),
            _ => None,
        })
        .unwrap();
    assert!(open["params"].get("config").is_none());
}
