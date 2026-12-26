//! The pi driver against sessions recorded from the real pi 1.1.0 with a
//! scripted model, frame for frame in both directions, and against synthetic
//! frames for what was not captured.

use std::collections::VecDeque;

use serde_json::{Value, json};

use super::*;
use crate::conversation::{
    Attachment, Conversation, HostMcpServer, McpServers, QuestionOutcome, Snapshot, SteerOutcome,
};

#[cfg(unix)]
const TOOLS: &str = include_str!("../../../tests/fixtures/conversation/live/pi-tools.ndjson");
const CONTROL: &str = include_str!("../../../tests/fixtures/conversation/live/pi-control.ndjson");
const RESUME: &str = include_str!("../../../tests/fixtures/conversation/live/pi-resume.ndjson");
const FORK: &str = include_str!("../../../tests/fixtures/conversation/live/pi-fork.ndjson");

const SESSION: &str = "01a29e6b-c82e-7596-9ec7-e2eea76b1452";

fn options() -> OpenOptions {
    OpenOptions {
        cwd: "/work".into(),
        permission: PermissionMode::Ask,
        approval_extension: Some("/ext.ts".into()),
        ..OpenOptions::default()
    }
}

struct Harness {
    driver: PiDriver,
    conversation: Conversation,
    writes: Vec<Value>,
    unmatched: VecDeque<Value>,
    events: Vec<Event>,
    history: Vec<Item>,
    results: Vec<Result<ActionReply, String>>,
    steers: Vec<(String, SteerOutcome, bool)>,
    accepted: Vec<String>,
    sends: usize,
}

impl Harness {
    fn new(options: OpenOptions) -> Self {
        let mut driver = PiDriver::new(options);
        let thread = Thread {
            driver: DriverKind::Pi,
            agent_version: None,
            native_session_id: None,
            model: None,
        };
        let conversation = Conversation::new("ag-pi", thread, driver.capabilities());
        let started = driver.start();
        let mut harness = Self {
            driver,
            conversation,
            writes: Vec::new(),
            unmatched: VecDeque::new(),
            events: Vec::new(),
            history: Vec::new(),
            results: Vec::new(),
            steers: Vec::new(),
            accepted: Vec::new(),
            sends: 0,
        };
        harness.absorb(started);
        harness
    }

    /// A session that is open and has nothing running.
    fn open(options: OpenOptions) -> Self {
        let mut h = Self::new(options);
        h.announce();
        h.answer(
            "get_state",
            json!({
                "sessionId": "s1", "messageCount": 0, "thinkingLevel": "low",
                "autoCompactionEnabled": true,
                "model": {"provider": "p", "id": "one", "contextWindow": 1000},
            }),
        );
        h.answer(
            "get_available_models",
            json!({"models": [
                {"provider": "p", "id": "one", "name": "One"},
                {"provider": "p", "id": "org/two"},
            ]}),
        );
        h.answer(
            "get_available_thinking_levels",
            json!({"levels": ["off", "low", "xhigh"]}),
        );
        h.answer("get_commands", json!({"commands": []}));
        h.answer("get_entries", json!({"entries": [], "leafId": null}));
        h.answer("get_session_stats", json!({}));
        h
    }

    /// One with a turn that pi has begun to run.
    fn running(options: OpenOptions) -> Self {
        let mut h = Self::open(options);
        h.send("go");
        h.answer("prompt", json!({"disposition": "started"}));
        h.feed(json!({"type": "agent_start"}));
        h
    }

    fn absorb(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Write(frame) => {
                    self.writes.push(frame.clone());
                    self.unmatched.push_back(frame);
                }
                Effect::Event(event) => {
                    self.conversation.apply(&event, 1_000);
                    self.events.push(*event);
                }
                Effect::NativeHistory { items, .. } => self.history = items,
                Effect::ActionResult { result, .. } => self.results.push(result),
                Effect::Steer {
                    message_id,
                    outcome,
                    fallback,
                } => self.steers.push((message_id, outcome, fallback)),
                Effect::NativeInboxAccepted { message_id } => self.accepted.push(message_id),
                _ => {}
            }
        }
    }

    fn feed(&mut self, frame: Value) {
        let effects = self.driver.handle(&frame);
        self.absorb(effects);
    }

    fn announce(&mut self) {
        self.feed(json!({
            "type": "extension_ui_request", "id": "x", "method": "setStatus",
            "statusKey": "byo-agent-kit/approvals", "statusText": "1",
        }));
    }

    /// The last command of a type the driver wrote.
    fn wrote(&self, kind: &str) -> &Value {
        self.writes
            .iter()
            .rev()
            .find(|frame| frame["type"] == kind)
            .unwrap_or_else(|| panic!("no {kind} was written"))
    }

    fn count(&self, kind: &str) -> usize {
        self.writes.iter().filter(|w| w["type"] == kind).count()
    }

    fn answer(&mut self, command: &str, data: Value) {
        let id = self.wrote(command)["id"].clone();
        self.feed(json!({
            "type": "response", "command": command, "id": id, "success": true, "data": data,
        }));
    }

    fn refuse(&mut self, command: &str, error: &str) {
        let id = self.wrote(command)["id"].clone();
        self.feed(json!({
            "type": "response", "command": command, "id": id, "success": false, "error": error,
        }));
    }

    fn settle(&mut self) {
        self.feed(json!({"type": "agent_settled", "aborted": false}));
    }

    fn ids(&mut self) -> SendIds {
        self.sends += 1;
        SendIds {
            message_id: format!("user-{}", self.sends),
            turn_id: format!("turn-{}", self.sends),
        }
    }

    fn send(&mut self, text: &str) {
        let ids = self.ids();
        let effects = self.driver.send(ids, text).expect("accepted");
        self.absorb(effects);
    }

    fn steer(&mut self, text: &str) {
        let ids = self.ids();
        let message = UserMessage {
            text: text.into(),
            ..Default::default()
        };
        let effects = self
            .driver
            .follow_up_prepared(ids, &message, &[])
            .unwrap()
            .expect("steerable");
        self.absorb(effects);
    }

    fn interrupt(&mut self) {
        let effects = self.driver.interrupt();
        self.absorb(effects);
    }

    fn respond(&mut self, decision: &Decision) {
        let id = self.snapshot().requests[0].id.clone();
        let effects = self.driver.respond(&id, decision).expect("accepted");
        self.absorb(effects);
    }

    fn choose(&mut self, option: &str) {
        self.respond(&Decision {
            option_id: Some(option.into()),
            ..Default::default()
        });
    }

    /// The approval extension reports a tool call.
    fn tool_call(&mut self, id: &str, tool: &str, input: Value) {
        self.feed(json!({
            "type": "extension_ui_request", "id": id, "method": "confirm",
            "title": "byo-agent-kit/approve",
            "message": json!({"toolCallId": id, "toolName": tool, "input": input}).to_string(),
        }));
    }

    /// Whether pi was told to go ahead; None while a person is asked.
    fn verdict(&self, id: &str) -> Option<bool> {
        self.writes
            .iter()
            .find(|w| w["type"] == "extension_ui_response" && w["id"] == id)
            .and_then(|w| w["confirmed"].as_bool())
    }

    fn snapshot(&self) -> &Snapshot {
        self.conversation.snapshot()
    }

    fn bodies(&self) -> Vec<&ItemBody> {
        self.snapshot()
            .items
            .iter()
            .map(|item| &item.body)
            .collect()
    }

    fn notices(&self) -> Vec<&str> {
        self.bodies()
            .into_iter()
            .filter_map(|body| match body {
                ItemBody::Notice { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn outcomes(&self) -> Vec<(TurnStatus, Option<&str>)> {
        self.events
            .iter()
            .filter_map(|event| match event {
                Event::TurnEnded { status, error, .. } => Some((*status, error.as_deref())),
                _ => None,
            })
            .collect()
    }

    /// Play a recording: the driver must send what it sent then, in the same
    /// places.
    fn replay(&mut self, fixture: &str) {
        for (index, line) in fixture.lines().enumerate() {
            let line: Value = serde_json::from_str(line).unwrap();
            let number = index + 1;
            let text = |key: &str| line[key].as_str().unwrap().to_owned();
            match line["call"].as_str() {
                Some("send") => self.send(&text("text")),
                Some("steer") => self.steer(&text("text")),
                Some("interrupt") => self.interrupt(),
                Some("respond") => self.choose(&text("option")),
                Some("set_mode") => {
                    let effects = self.driver.set_mode(&text("mode")).unwrap();
                    self.absorb(effects);
                }
                Some("set_model") => {
                    let effects = self.driver.set_model(&text("value")).unwrap();
                    self.absorb(effects);
                }
                Some("set_effort") => {
                    let effects = self.driver.set_effort(&text("value")).unwrap();
                    self.absorb(effects);
                }
                Some("set_setting") => {
                    let effects = self
                        .driver
                        .set_setting(AUTO_COMPACTION, &text("value"))
                        .unwrap();
                    self.absorb(effects);
                }
                Some("rename") => {
                    let action = ConversationAction::Rename {
                        title: text("text"),
                    };
                    let effects = self.driver.action(ActionToken(1), &action).unwrap();
                    self.absorb(effects);
                }
                Some("stats") => {
                    let effects = self
                        .driver
                        .action(ActionToken(2), &ConversationAction::Stats)
                        .unwrap();
                    self.absorb(effects);
                }
                Some(other) => panic!("line {number}: unknown call {other}"),
                None if line["dir"] == "out" => {
                    let written = self.unmatched.pop_front();
                    assert_eq!(written.as_ref(), Some(&line["frame"]), "line {number}");
                }
                None => self.feed(line["frame"].clone()),
            }
        }
        assert!(self.unmatched.is_empty(), "extra: {:?}", self.unmatched);
    }
}

#[cfg(unix)]
fn file_change(body: &ItemBody) -> &FileChange {
    match body {
        ItemBody::FileChange { changes } => &changes[0],
        other => panic!("not a file change: {other:?}"),
    }
}

// The recordings name files relative to `/work`, which is absolute only here.
#[cfg(unix)]
#[test]
fn given_recorded_tools_should_ask_steer_and_show_each_as_what_it_did() {
    // given
    let mut h = Harness::new(options());

    // when
    h.replay(TOOLS);

    // then
    let s = h.snapshot();
    assert_eq!(s.thread.native_session_id.as_deref(), Some(SESSION));
    assert_eq!(s.thread.model.as_deref(), Some("fake/org/fake-1"));
    assert_eq!(s.session.current_mode.as_deref(), Some("accept_edits"));
    assert!(s.requests.is_empty());
    assert!(
        h.outcomes()
            .iter()
            .all(|outcome| *outcome == (TurnStatus::Completed, None))
    );
    // Asked about the first command, the refused write and the allowed one.
    // The second command was allowed for the session, the edit by the mode,
    // and reading never asks.
    let asked = h
        .events
        .iter()
        .filter(
            |e| matches!(e, Event::Request { request } if request.status == RequestStatus::Pending),
        )
        .count();
    assert_eq!(asked, 3);

    let bodies = h.bodies();
    assert!(matches!(bodies[1], ItemBody::Reasoning { text, .. } if text == "think hard"));
    assert!(matches!(bodies[2], ItemBody::AssistantMessage { text } if text == "Reply to: hi"));
    assert!(matches!(
        bodies[4],
        ItemBody::Command { command, output, exit_code: Some(0) }
            if command.starts_with("echo one") && output == "one\ntwo\n"
    ));
    let steered = bodies
        .iter()
        .position(|body| matches!(body, ItemBody::UserMessage { text, .. } if text == "mid steer"))
        .unwrap();
    assert!(
        matches!(bodies[steered + 2], ItemBody::AssistantMessage { text } if text == "Reply to: mid steer")
    );
    assert_eq!(h.accepted, ["user-4"]);

    let refused = s
        .items
        .iter()
        .find(|item| item.status == ItemStatus::Failed)
        .unwrap();
    assert!(matches!(
        &refused.body,
        ItemBody::Tool { name, category: ToolCategory::Edit, title, .. }
            if name == "write" && title == "a.txt"
    ));
    let changes: Vec<_> = bodies
        .iter()
        .filter(|body| matches!(body, ItemBody::FileChange { .. }))
        .map(|body| file_change(body))
        .collect();
    assert_eq!(changes[0].diff, "+hello\n+world\n");
    assert_eq!(changes[1].diff, "-hello\n+bye\n world\n");
    assert_eq!(changes[1].hunks.len(), 1);

    let usage = s.session.usage.as_ref().unwrap();
    assert_eq!(usage.total.unwrap().input_tokens, 1300);
    assert_eq!(usage.context_window, Some(32_000));
    // Every message learned pi's own ID, so any of them can be forked from.
    for user in 1..=8 {
        assert!(h.driver.native_id(&format!("user-{user}")).is_some());
    }
}

#[test]
fn given_recorded_controls_should_stop_fail_compact_and_change_model() {
    // given
    let mut h = Harness::new(options());

    // when
    h.replay(CONTROL);

    // then: stopped while writing, while asking and while retrying
    assert_eq!(
        h.outcomes(),
        [
            (TurnStatus::Interrupted, None),
            (TurnStatus::Interrupted, None),
            (TurnStatus::Failed, Some("401: bad key")),
            (TurnStatus::Interrupted, None),
            (TurnStatus::Completed, None),
            (TurnStatus::Completed, None),
            (TurnStatus::Completed, None),
        ]
    );
    assert!(h.events.iter().any(|event| matches!(
        event,
        Event::TurnEnded {
            failure: Some(FailureKind::Auth),
            ..
        }
    )));
    assert!(h.events.iter().any(|event| matches!(
        event,
        Event::Activity { activity: Some(activity) }
            if activity.kind == ActivityKind::Overloaded && activity.attempt == Some(1)
    )));
    assert!(h.snapshot().session.activity.is_none());
    assert!(h.snapshot().requests.is_empty());
    let compaction = h
        .snapshot()
        .items
        .iter()
        .find(|item| matches!(item.body, ItemBody::Compaction { .. }))
        .unwrap();
    assert_eq!(compaction.status, ItemStatus::Completed);
    assert!(matches!(
        &compaction.body,
        ItemBody::Compaction { summary: Some(summary), stats: Some(stats) }
            if summary.starts_with("A summary.")
                && stats.trigger == Some(CompactionTrigger::Manual)
                && stats.tokens_before == Some(107)
    ));

    let session = &h.snapshot().session;
    assert_eq!(session.current_model.as_deref(), Some("fake/org/fake-1"));
    assert_eq!(session.current_effort.as_deref(), Some("high"));
    assert_eq!(session.efforts.len(), 5);
    assert_eq!(session.title.as_deref(), Some("My title"));
    assert!(matches!(
        &h.results[0],
        Ok(ActionReply::Result(ActionResult::Ok))
    ));
    assert!(matches!(
        &h.results[1],
        Ok(ActionReply::Result(ActionResult::Stats { stats }))
            if stats.cost.as_ref().is_some_and(|cost| cost.amount > 0.0)
    ));
}

#[test]
fn given_an_ephemeral_session_should_not_save_it() {
    let driver = PiDriver::new(OpenOptions {
        ephemeral: true,
        ..options()
    });
    assert!(driver.launch_args().contains(&"--no-session".to_owned()));
}

#[test]
fn given_a_recorded_resume_should_import_the_history() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some(SESSION.into()),
        import_history: true,
        ..options()
    });
    let args = h.driver.launch_args();
    assert!(args.windows(2).any(|pair| pair == ["--session", SESSION]));

    // when
    h.replay(RESUME);

    // then
    let users: Vec<_> = h
        .history
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::UserMessage { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        users,
        [
            "hi",
            "BASH",
            "BASH",
            "mid steer",
            "WRITE",
            "WRITE",
            "EDIT",
            "READ"
        ]
    );
    assert!(h.history.iter().any(|item| {
        matches!(&item.body, ItemBody::Command { output, .. } if output == "one\ntwo\n")
    }));
    assert!(
        h.history
            .iter()
            .any(|item| item.status == ItemStatus::Failed)
    );
    assert_eq!(
        h.snapshot().thread.native_session_id.as_deref(),
        Some(SESSION)
    );
}

#[test]
fn given_a_recorded_fork_should_cut_the_copy_before_the_message() {
    // given
    let mut h = Harness::new(OpenOptions {
        fork: Some(SessionOrigin::Fork {
            session_id: SESSION.into(),
            native_at: Some("145e36ce".into()),
        }),
        ..options()
    });
    let args = h.driver.launch_args();
    assert!(args.windows(2).any(|pair| pair == ["--fork", SESSION]));

    // when
    h.replay(FORK);

    // then: only the exchange before the message is left
    assert_eq!(h.history.len(), 3);
    assert_eq!(h.outcomes(), [(TurnStatus::Completed, None)]);
    let native = h.snapshot().thread.native_session_id.as_deref();
    assert!(native.is_some_and(|id| id != SESSION));
}

#[test]
fn given_no_approval_extension_should_open_only_when_nothing_needs_asking() {
    for (permission, opens) in [
        (PermissionMode::Ask, false),
        (PermissionMode::AcceptEdits, false),
        (PermissionMode::Plan, false),
        (PermissionMode::Auto, true),
        (PermissionMode::AgentDefault, true),
    ] {
        // given
        let mut h = Harness::new(OpenOptions {
            permission,
            approval_extension: None,
            ..options()
        });
        h.send("hi");

        // when
        h.answer("get_state", json!({"sessionId": "s1", "messageCount": 0}));

        // then
        assert_eq!(h.driver.session_opened(), opens, "{permission:?}");
        assert_eq!(h.driver.broken(), !opens, "{permission:?}");
        assert_eq!(h.count("prompt"), usize::from(opens), "{permission:?}");
        assert!(!h.driver.capabilities().set_mode);
    }
}

#[test]
fn given_host_mcp_servers_should_open_only_with_their_file() {
    let servers = McpServers::new(vec![HostMcpServer {
        name: "host".into(),
        command: "/bin/host".into(),
        ..Default::default()
    }])
    .unwrap();
    for file in [None, Some("/servers.ts")] {
        // given
        let mut h = Harness::new(OpenOptions {
            mcp_servers: match file {
                Some(path) => servers.clone().written_to(path),
                None => servers.clone(),
            },
            ..options()
        });
        h.send("hi");

        // then
        assert_eq!(h.driver.broken(), file.is_none());
        assert_eq!(h.count("get_state"), usize::from(file.is_some()));
        let args = h.driver.launch_args();
        // The approvals come first, so that they see every call.
        assert_eq!(args[..2], ["--extension", "/ext.ts"]);
        assert_eq!(
            args.windows(2).any(|a| a == ["--extension", "/servers.ts"]),
            file.is_some()
        );
    }
}

#[test]
fn given_what_the_extension_says_of_the_host_servers_should_pass_it_on() {
    // given
    let mut h = Harness::running(options());
    let mut status = |key: &str, text: Value| {
        h.feed(json!({
            "type": "extension_ui_request", "id": key, "method": "setStatus",
            "statusKey": key, "statusText": text.to_string(),
        }));
    };

    // when
    status(MCP_RENAMED_STATUS, json!([["host", "host-2"]]));
    status(MCP_STATUS, json!([["host-2", true], ["other", false]]));

    // then
    let servers = h.snapshot().session.mcp_servers.clone();
    let servers: Vec<_> = servers
        .iter()
        .map(|s| (s.name.as_str(), s.status))
        .collect();
    assert_eq!(
        servers,
        [
            ("host-2", McpServerStatus::Connected),
            ("other", McpServerStatus::Failed)
        ]
    );
    assert!(h.snapshot().items.iter().any(|item| matches!(
        &item.body,
        ItemBody::Notice { level: NoticeLevel::Info, text } if text.contains("host-2")
    )));
}

#[test]
fn given_a_session_with_no_reply_yet_should_not_report_an_id_that_cannot_be_reopened() {
    // given
    let mut h = Harness::running(options());
    assert_eq!(h.snapshot().thread.native_session_id, None);
    assert!(
        h.driver
            .action(
                ActionToken(1),
                &ConversationAction::Fork { at_item_id: None }
            )
            .is_err()
    );

    // when
    h.feed(json!({"type": "message_end", "message": {
        "role": "assistant", "content": [{"type": "text", "text": "ok"}], "stopReason": "stop",
    }}));

    // then
    assert_eq!(h.snapshot().thread.native_session_id.as_deref(), Some("s1"));
}

#[test]
fn given_a_mode_change_should_apply_to_the_next_tool_and_ask_again_should_forget() {
    // given
    let mut h = Harness::running(options());
    let bash = json!({"command": "ls"});
    h.tool_call("a", "bash", bash.clone());
    assert_eq!(h.verdict("a"), None);
    h.choose(ALLOW_SESSION);
    h.tool_call("b", "bash", bash.clone());
    assert_eq!(h.verdict("b"), Some(true));

    // when: another command was never allowed
    h.tool_call("c", "bash", json!({"command": "ls -a"}));
    assert_eq!(h.verdict("c"), None);
    h.choose(DENY);
    assert_eq!(h.verdict("c"), Some(false));
    let effects = h.driver.set_mode("auto").unwrap();
    h.absorb(effects);
    h.tool_call("d", "custom", json!({}));
    assert_eq!(h.verdict("d"), Some(true));
    let effects = h.driver.set_mode("ask").unwrap();
    h.absorb(effects);
    h.tool_call("e", "bash", bash);

    // then
    assert_eq!(h.verdict("e"), None);
    assert!(h.driver.set_mode("plan").is_err());
}

#[test]
fn given_accept_edits_should_ask_about_paths_outside_the_workspace() {
    // given
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("src")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(outside.path(), root.path().join("link")).unwrap();
        symlink(outside.path(), root.path().join("a link")).unwrap();
        symlink(outside.path().join("new"), root.path().join("dangling")).unwrap();
    }
    let mut h = Harness::running(OpenOptions {
        cwd: root.path().to_string_lossy().into_owned(),
        permission: PermissionMode::AcceptEdits,
        ..options()
    });
    let inside = root.path().join("src/b.rs").to_string_lossy().into_owned();
    let away = outside.path().join("c").to_string_lossy().into_owned();
    let mut cases = vec![
        ("a.txt", Some(true)),
        ("src/new/deep.rs", Some(true)),
        (inside.as_str(), Some(true)),
        ("src/../a.txt", Some(true)),
        ("../a.txt", None),
        ("src/../../a.txt", None),
        (away.as_str(), None),
        ("~/a.txt", None),
        ("@a.txt", None),
        ("file:///etc/hosts", None),
        (".git/hooks/pre-commit", None),
        ("src/.PI/extensions/x.ts", None),
        ("", None),
    ];
    if cfg!(unix) {
        // pi writes to "a link", whichever space the path has.
        cases.extend([
            ("link/a.txt", None),
            ("dangling", None),
            ("a\u{a0}link/x", None),
            ("a\u{3000}link/x", None),
            ("a\u{a0}file", Some(true)),
        ]);
    }
    for (index, (path, expected)) in cases.into_iter().enumerate() {
        // when
        let id = format!("call-{index}");
        h.tool_call(&id, "write", json!({"path": path, "content": "x"}));

        // then
        assert_eq!(h.verdict(&id), expected, "{path}");
    }
}

#[test]
fn given_a_malformed_approval_should_ask_and_never_offer_to_remember_it() {
    // given
    let mut h = Harness::running(options());

    // when
    h.feed(json!({
        "type": "extension_ui_request", "id": "q", "method": "confirm",
        "title": "byo-agent-kit/approve", "message": "not json",
    }));

    // then
    let request = h.snapshot().requests[0].clone();
    let ids: Vec<_> = request.options.iter().map(|o| o.id.as_str()).collect();
    assert_eq!(ids, [ALLOW, DENY]);
    let always = Decision {
        option_id: Some(ALLOW_SESSION.into()),
        ..Default::default()
    };
    assert!(h.driver.respond(&request.id, &always).is_err());
}

#[test]
fn given_other_extensions_dialogs_should_answer_each_in_its_own_shape() {
    for (dialog, answer, expected) in [
        (
            json!({"method": "select", "title": "Pick", "options": ["a", "b"]}),
            Some("b"),
            json!({"value": "b"}),
        ),
        (
            json!({"method": "confirm", "title": "Sure?", "message": "Really"}),
            Some("No"),
            json!({"confirmed": false}),
        ),
        (
            json!({"method": "input", "title": "Name", "placeholder": "yours"}),
            Some("typed"),
            json!({"value": "typed"}),
        ),
        (
            json!({"method": "editor", "title": "Edit", "prefill": "text"}),
            None,
            json!({"cancelled": true}),
        ),
    ] {
        // given
        let mut h = Harness::running(options());
        let mut frame = dialog.clone();
        frame["type"] = "extension_ui_request".into();
        frame["id"] = "d1".into();
        h.feed(frame);
        assert_eq!(h.snapshot().requests[0].kind, RequestKind::Question);

        // when
        let mut decision = Decision::default();
        if let Some(answer) = answer {
            decision
                .answers
                .insert(ANSWER.into(), vec![answer.to_owned()]);
        }
        h.respond(&decision);

        // then
        let mut reply = h.wrote("extension_ui_response").clone();
        let reply = reply.as_object_mut().unwrap();
        reply.remove("type");
        assert_eq!(reply.remove("id"), Some(json!("d1")));
        assert_eq!(Value::Object(reply.clone()), expected);
        assert!(h.snapshot().requests.is_empty());
        let outcome = h.bodies().into_iter().find_map(|body| match body {
            ItemBody::Question { outcome, .. } => Some(*outcome),
            _ => None,
        });
        if let Some(outcome) = outcome {
            assert_eq!(outcome == QuestionOutcome::Answered, answer.is_some());
        }
    }
}

#[test]
fn given_an_answer_that_is_not_a_choice_should_refuse_it() {
    // given
    let mut h = Harness::running(options());
    h.feed(json!({
        "type": "extension_ui_request", "id": "d1", "method": "select",
        "title": "Pick", "options": ["a", "b"],
    }));
    let id = h.snapshot().requests[0].id.clone();
    let mut decision = Decision::default();
    decision.answers.insert(ANSWER.into(), vec!["c".into()]);

    // when / then
    assert!(h.driver.respond(&id, &decision).is_err());
    assert_eq!(h.snapshot().requests.len(), 1);
}

#[test]
fn given_a_steer_pi_never_read_should_take_it_back_and_send_it() {
    // given: pi queued the message just as its run ended
    let mut h = Harness::running(options());
    h.steer("one more thing");
    h.feed(json!({"type": "queue_update", "steering": ["one more thing"], "followUp": []}));
    h.answer("steer", json!({"disposition": "queued"}));

    // when
    h.settle();
    assert_eq!(h.count("clear_queue"), 1);
    assert!(h.driver.busy());
    // pi 1.1.0 empties the queue first, then answers.
    h.feed(json!({"type": "queue_update", "steering": [], "followUp": []}));
    h.answer("clear_queue", json!({"steering": ["one more thing"]}));

    // then
    assert_eq!(h.wrote("prompt")["message"], "one more thing");
    assert_eq!(h.count("prompt"), 2);
    let shown = h
        .bodies()
        .into_iter()
        .filter(|b| matches!(b, ItemBody::UserMessage { text, .. } if text == "one more thing"))
        .count();
    assert_eq!(shown, 1);
    h.answer("prompt", json!({"disposition": "started"}));
    h.feed(json!({"type": "agent_start"}));
    h.settle();
    assert!(!h.driver.busy());
    assert!(!h.snapshot().is_running());
}

#[test]
fn given_a_steer_pi_read_should_not_send_it_again() {
    // given
    let mut h = Harness::running(options());
    h.steer("more");
    h.feed(json!({"type": "queue_update", "steering": ["more"], "followUp": []}));
    h.answer("steer", json!({"disposition": "queued"}));
    h.feed(json!({"type": "queue_update", "steering": [], "followUp": []}));

    // when
    h.settle();

    // then
    assert_eq!(h.count("clear_queue"), 0);
    assert_eq!(h.count("prompt"), 1);
}

#[test]
fn given_a_refused_steer_should_hand_it_back_for_the_next_turn() {
    // given
    let mut h = Harness::running(options());
    h.steer("more");
    assert!(h.driver.busy());

    // when
    h.refuse("steer", "no");

    // then
    assert_eq!(
        h.steers,
        [("user-2".to_owned(), SteerOutcome::QueuedForNextTurn, true)]
    );
    assert!(h.accepted.is_empty());
}

#[test]
fn given_a_stop_with_a_steer_unread_should_drop_it_and_say_so() {
    // given
    let mut h = Harness::running(options());
    h.steer("more");
    h.feed(json!({"type": "queue_update", "steering": ["more"], "followUp": []}));
    h.answer("steer", json!({"disposition": "queued"}));

    // when
    h.interrupt();
    h.feed(json!({"type": "queue_update", "steering": [], "followUp": []}));
    h.answer("clear_queue", json!({"steering": ["more"]}));
    h.feed(json!({"type": "agent_settled", "aborted": true}));

    // then
    assert_eq!(h.count("abort"), 1);
    assert_eq!(h.count("prompt"), 1);
    assert!(h.notices()[0].contains("before it read your last message"));
    assert_eq!(h.outcomes(), [(TurnStatus::Interrupted, None)]);
}

#[test]
fn given_a_stop_before_pi_starts_the_run_should_hold_it_until_there_is_one() {
    // given
    let mut h = Harness::open(options());
    h.send("go");

    // when
    h.interrupt();
    assert_eq!(h.count("abort"), 0);
    h.feed(json!({"type": "agent_start"}));

    // then
    assert_eq!(h.count("abort"), 1);
}

#[test]
fn given_a_command_an_extension_handled_should_end_the_turn_without_a_run() {
    // given
    let mut h = Harness::open(options());
    h.send("/mine");

    // when
    h.answer("prompt", json!({"disposition": "handled"}));

    // then
    assert_eq!(h.outcomes(), [(TurnStatus::Completed, None)]);
    assert!(!h.driver.busy());
}

#[test]
fn given_a_pi_that_does_not_say_whether_a_run_follows_should_not_wait_for_one() {
    // given: 0.98 answers a prompt without `disposition`
    let mut h = Harness::open(options());
    h.send("/mine");
    h.send("next");

    // when
    h.answer("prompt", Value::Null);

    // then
    assert!(h.driver.broken());
    assert!(!h.driver.busy());
    let outcomes = h.outcomes();
    assert_eq!(outcomes.len(), 2);
    for (status, error) in outcomes {
        assert_eq!(status, TurnStatus::Failed);
        assert!(error.unwrap().contains("0.99.0"));
    }
    assert_eq!(h.count("abort"), 1);
    assert_eq!(h.count("prompt"), 1);
}

#[test]
fn given_a_pi_known_to_be_too_old_should_not_open() {
    for (version, opens) in [("0.80.4", false), ("0.98.9", false), ("0.99.0", true)] {
        // when
        let mut h = Harness::new(OpenOptions {
            agent_version: Some(version.into()),
            ..options()
        });
        h.send("hi");

        // then
        assert_eq!(h.driver.broken(), !opens, "{version}");
        assert_eq!(h.writes.is_empty(), !opens, "{version}");
        assert_eq!(h.driver.busy(), opens, "{version}");
        if !opens {
            assert!(h.notices()[0].contains("Update it to 0.99.0"));
        }
    }
}

#[test]
fn given_another_session_than_the_one_asked_for_should_not_use_it() {
    for (opened, right) in [("abcd-1", false), ("abcd", true)] {
        // given: pi takes "abcd" as the start of an ID
        let mut h = Harness::new(OpenOptions {
            resume: Some("abcd".into()),
            import_history: true,
            ..options()
        });
        h.announce();
        h.send("hi");

        // when
        h.answer("get_state", json!({"sessionId": opened, "messageCount": 2}));
        h.answer(
            "get_entries",
            json!({"entries": [
            {"id": "e1", "type": "message", "message": {"role": "user", "content": "theirs"}},
        ], "leafId": "e1"}),
        );

        // then
        assert_eq!(h.driver.broken(), !right, "{opened}");
        assert_eq!(h.history.is_empty(), !right, "{opened}");
        assert_eq!(h.count("prompt"), usize::from(right), "{opened}");
        // What the host has saved still names the session it asked for.
        assert_eq!(
            h.snapshot().thread.native_session_id.as_deref(),
            Some("abcd")
        );
    }
}

#[test]
fn given_an_extension_command_that_switched_sessions_should_name_the_new_one() {
    for (messages, reported) in [(4, Some("s2")), (0, None)] {
        // given
        let mut h = Harness::running(options());
        h.tool_call("a", "bash", json!({"command": "ls"}));
        h.choose(ALLOW_SESSION);
        h.feed(json!({"type": "message_end", "message": {
            "role": "assistant", "content": [{"type": "text", "text": "ok"}], "stopReason": "stop",
        }}));
        h.settle();
        assert_eq!(h.snapshot().thread.native_session_id.as_deref(), Some("s1"));

        // when
        h.send("/switch");
        h.answer("prompt", json!({"disposition": "handled"}));
        h.answer(
            "get_state",
            json!({"sessionId": "s2", "messageCount": messages}),
        );

        // then: with the new ID, and nothing allowed there yet
        assert_eq!(h.snapshot().thread.native_session_id.as_deref(), reported);
        h.send("go");
        h.tool_call("b", "bash", json!({"command": "ls"}));
        assert_eq!(h.verdict("b"), None);
    }
}

#[test]
fn given_a_history_too_long_to_arrive_should_open_and_say_so() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("s1".into()),
        import_history: true,
        ..options()
    });
    h.announce();
    h.answer("get_state", json!({"sessionId": "s1", "messageCount": 2}));
    assert!(!h.driver.session_opened());

    // when: the host dropped the line, and the next answer comes
    h.answer("get_session_stats", json!({}));

    // then
    assert!(h.driver.session_opened());
    assert!(
        h.notices()
            .iter()
            .any(|text| text.contains("could not be shown"))
    );
    h.answer(
        "get_fork_messages",
        json!({"messages": [{"entryId": "u1", "text": "a"}]}),
    );
    h.send("go");
    h.answer("prompt", json!({"disposition": "started"}));
    h.feed(json!({"type": "agent_start"}));
    h.settle();
    assert_eq!(h.wrote("get_entries")["since"], "u1");
}

#[test]
fn given_a_resume_without_history_should_not_ask_for_all_of_it() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("s1".into()),
        ..options()
    });

    // then
    assert_eq!(h.count("get_entries"), 0);
    h.announce();
    h.answer("get_state", json!({"sessionId": "s1", "messageCount": 2}));
    assert!(h.driver.session_opened());
}

#[test]
fn given_a_refused_prompt_should_fail_the_turn_and_send_the_next() {
    // given
    let mut h = Harness::open(options());
    h.send("one");
    h.send("two");
    assert_eq!(h.count("prompt"), 1);

    // when
    h.refuse("prompt", "No API key found for p.");

    // then
    assert_eq!(
        h.outcomes(),
        [(TurnStatus::Failed, Some("No API key found for p."))]
    );
    assert_eq!(h.wrote("prompt")["message"], "two");
}

#[test]
fn given_a_model_change_should_hold_the_next_prompt_until_pi_confirms_it() {
    // given
    let mut h = Harness::open(options());
    let effects = h.driver.set_model("p/org/two").unwrap();
    h.absorb(effects);
    let command = h.wrote("set_model");
    assert_eq!(command["provider"], "p");
    assert_eq!(command["modelId"], "org/two");

    // when
    h.send("hi");
    assert_eq!(h.count("prompt"), 0);
    h.answer("set_model", json!({"provider": "p", "id": "org/two"}));

    // then
    assert_eq!(h.count("prompt"), 1);
    assert_eq!(
        h.snapshot().session.current_model.as_deref(),
        Some("p/org/two")
    );
}

#[test]
fn given_a_refused_model_change_should_warn_and_keep_the_model() {
    // given
    let mut h = Harness::open(options());
    let effects = h.driver.set_model("p/org/two").unwrap();
    h.absorb(effects);

    // when
    h.refuse("set_model", "Model not found");

    // then
    assert_eq!(h.snapshot().session.current_model.as_deref(), Some("p/one"));
    assert_eq!(h.notices(), ["The model was not changed: Model not found"]);
}

#[test]
fn given_the_compaction_setting_should_show_the_confirmed_value() {
    // given
    let mut h = Harness::open(options());
    let current = |h: &Harness| h.snapshot().session.settings[0].current.clone();
    assert_eq!(current(&h).as_deref(), Some("true"));

    // when
    let effects = h.driver.set_setting(AUTO_COMPACTION, "false").unwrap();
    h.absorb(effects);
    assert_eq!(current(&h).as_deref(), Some("true"));
    h.answer("set_auto_compaction", Value::Null);

    // then
    assert_eq!(current(&h).as_deref(), Some("false"));
}

#[test]
fn given_an_image_and_a_file_should_send_the_image_and_say_the_file_was_not() {
    // given
    let mut h = Harness::open(options());
    let attachment = |path: &str, mime: &str| Attachment {
        path: path.into(),
        mime: mime.into(),
    };
    let message = UserMessage {
        text: "look".into(),
        attachments: vec![
            attachment("/t/red.png", "image/png"),
            attachment("/t/doc.pdf", "application/pdf"),
        ],
        ..Default::default()
    };
    let bytes = || PreparedAttachment::Bytes(b"abc".to_vec().into());

    // when
    let ids = h.ids();
    let effects = h
        .driver
        .send_prepared(ids, &message, &[bytes(), bytes()])
        .unwrap();
    h.absorb(effects);

    // then
    assert_eq!(
        h.wrote("prompt")["images"],
        json!([{"type": "image", "mimeType": "image/png", "data": "YWJj"}])
    );
    assert_eq!(h.notices(), ["doc.pdf was not sent: pi takes images only."]);
}

#[test]
fn given_history_with_a_left_branch_or_a_parent_loop_should_show_the_active_branch() {
    // given
    let user = |id: &str, parent: Value, text: &str| {
        json!({"type": "message", "id": id, "parentId": parent, "message": {
            "role": "user", "content": [{"type": "text", "text": text}],
        }})
    };
    let mut driver = PiDriver::new(options());
    let texts = |items: Vec<Item>| -> Vec<String> {
        items
            .into_iter()
            .map(|item| match item.body {
                ItemBody::UserMessage { text, .. } => text,
                other => panic!("{other:?}"),
            })
            .collect()
    };

    // when / then
    let tree = [
        user("a", Value::Null, "first"),
        user("b", json!("a"), "left behind"),
        user("c", json!("a"), "second"),
    ];
    assert_eq!(texts(driver.history(&tree, "c")), ["first", "second"]);
    let looped = [user("a", json!("b"), "one"), user("b", json!("a"), "two")];
    assert_eq!(driver.history(&looped, "b").len(), 2);
}

#[test]
fn given_a_missing_session_should_say_it_may_be_gone() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("nope".into()),
        ..options()
    });
    h.send("hi");

    // when
    let effects = h.driver.closed(Some(1));
    h.absorb(effects);

    // then
    assert!(h.driver.broken());
    let outcomes = h.outcomes();
    assert_eq!(outcomes.len(), 1);
    assert!(outcomes[0].1.unwrap().contains("may no longer exist"));
}

#[test]
fn given_a_reopen_while_signed_out_should_say_to_sign_in() {
    for (stderr, kind, says) in [
        (
            "No models available. Use /login to log into a provider",
            FailureKind::Auth,
            "/login",
        ),
        (
            "No session found matching 'old'",
            FailureKind::Other,
            "may no longer exist",
        ),
        ("", FailureKind::Other, "may not be signed in"),
    ] {
        // given
        let mut h = Harness::new(OpenOptions {
            resume: Some("old".into()),
            ..options()
        });
        h.send("hi");

        // when
        h.driver.stderr(stderr);
        let effects = h.driver.closed(Some(1));
        h.absorb(effects);

        // then
        let ended = h.events.iter().find_map(|event| match event {
            Event::TurnEnded { failure, error, .. } => Some((*failure, error.clone())),
            _ => None,
        });
        let (failure, error) = ended.unwrap();
        assert_eq!(failure, Some(kind), "{stderr}");
        assert!(error.unwrap().contains(says), "{stderr}");
    }
}

#[test]
fn given_pi_before_1_1_should_tell_a_stop_without_the_aborted_field() {
    // given
    let mut h = Harness::running(options());
    h.interrupt();

    // when
    h.feed(json!({"type": "agent_settled"}));

    // then
    assert_eq!(h.outcomes(), [(TurnStatus::Interrupted, None)]);
}

#[test]
fn given_launch_options_should_become_pi_flags() {
    // given
    let driver = PiDriver::new(OpenOptions {
        session_id: Some("mine".into()),
        model: Some("p/one".into()),
        workspace_instructions: Some("note".into()),
        ..options()
    });

    // when / then
    assert_eq!(
        driver.launch_args(),
        [
            "--extension",
            "/ext.ts",
            "--session-id",
            "mine",
            "--model",
            "p/one",
            "--append-system-prompt",
            "note",
        ]
    );
}

#[test]
fn given_a_providers_error_should_show_its_message_and_know_what_kind_it_is() {
    for (error, shown, kind) in [
        (
            r#"401 {"error":{"message":"Bad key"}}"#,
            "401: Bad key",
            FailureKind::Auth,
        ),
        (
            r#"429: {"message":"Slow down"}"#,
            "429: Slow down",
            FailureKind::UsageLimit,
        ),
        ("401 Unauthorized", "401 Unauthorized", FailureKind::Auth),
        ("4010 things broke", "4010 things broke", FailureKind::Other),
        ("héé", "héé", FailureKind::Other),
    ] {
        assert_eq!(provider_error(error), shown);
        assert_eq!(failure(shown), kind, "{error}");
    }
}

#[test]
fn given_a_mode_restored_before_pi_opens_should_ask_from_the_first_tool() {
    // given: a host reopens a chat that was left asking
    let restore = || {
        let mut h = Harness::new(OpenOptions {
            permission: PermissionMode::AgentDefault,
            ..options()
        });
        let effects = h.driver.set_mode("ask").unwrap();
        h.absorb(effects);
        h
    };
    let state = json!({"sessionId": "s1", "messageCount": 0});
    let mut h = restore();
    h.announce();

    // when
    h.answer("get_state", state.clone());
    h.send("go");
    h.tool_call("a", "bash", json!({"command": "ls"}));

    // then
    assert_eq!(h.snapshot().session.current_mode.as_deref(), Some("ask"));
    assert_eq!(h.verdict("a"), None);
    let mut without_extension = restore();
    without_extension.answer("get_state", state);
    assert!(without_extension.driver.broken());
}

#[test]
fn given_history_was_asked_for_should_be_open_only_once_it_has_come() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("s1".into()),
        import_history: true,
        ..options()
    });
    h.announce();

    // when
    h.answer("get_state", json!({"sessionId": "s1", "messageCount": 2}));

    // then
    assert!(!h.driver.session_opened());
    h.answer("get_entries", json!({"entries": [], "leafId": null}));
    assert!(h.driver.session_opened());
}

#[test]
fn given_a_new_session_was_asked_for_should_name_it_before_the_first_reply() {
    for persist_fresh in [true, false] {
        // given
        let mut h = Harness::new(OpenOptions {
            persist_fresh,
            ..options()
        });
        h.announce();

        // when
        h.answer("get_state", json!({"sessionId": "s1", "messageCount": 0}));

        // then
        assert_eq!(
            h.snapshot().thread.native_session_id.as_deref(),
            persist_fresh.then_some("s1")
        );
    }
}
