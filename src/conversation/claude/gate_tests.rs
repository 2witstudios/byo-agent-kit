use super::*;
use crate::conversation::{GateAnswer, McpServers, ToolGate};

/// `git …` runs, the web is up to the person's rules, all else is refused.
fn gate() -> ToolGate {
    ToolGate::new(|call| match call.tool {
        "Bash" if str_at(call.input, "command").starts_with("git ") && call.cwd == "/work/sub" => {
            GateAnswer::Allow
        }
        "WebFetch" => GateAnswer::Rules,
        tool => GateAnswer::Refuse(format!("no {tool} here")),
    })
}

fn options(gate: ToolGate) -> OpenOptions {
    OpenOptions {
        cwd: "/work".into(),
        agent_version: Some("2.1.358 (Claude Code)".into()),
        permission: PermissionMode::Auto,
        tool_gate: Some(gate),
        ..OpenOptions::default()
    }
}

fn hook(event: &str, tool: &str, input: Value) -> Value {
    json!({"type": "control_request", "request_id": "h1", "request": {
        "subtype": "hook_callback", "callback_id": event, "input": {
            "hook_event_name": event, "cwd": "/work/sub",
            "tool_name": tool, "tool_input": input,
        },
    }})
}

fn prompt() -> Value {
    json!({"type": "control_request", "request_id": "h0", "request": {
        "subtype": "hook_callback", "callback_id": PROOF,
        "input": {"hook_event_name": PROOF, "prompt": "hi"},
    }})
}

const PROOF: &str = "UserPromptSubmit";

fn writes(effects: Vec<Effect>) -> Vec<Value> {
    let written = effects.into_iter().filter_map(|effect| match effect {
        Effect::Write(frame) => Some(frame),
        _ => None,
    });
    written.collect()
}

/// What Claude is answered.
fn answer(driver: &mut ClaudeDriver, frame: Value) -> Value {
    let [written] = &writes(driver.handle(&frame))[..] else {
        panic!("one answer");
    };
    assert_eq!(written["type"], "control_response");
    let response = &written["response"];
    assert_eq!(response["subtype"], "success");
    assert_eq!(response["request_id"], frame["request_id"]);
    response["response"].clone()
}

#[test]
fn given_a_gate_should_start_without_the_projects_settings_and_register_its_hooks() {
    let mut driver = ClaudeDriver::new(options(gate()));
    let args = driver.launch_args();
    let value = |flag: &str| {
        let at = args.iter().position(|arg| arg == flag)?;
        args.get(at + 1).map(String::as_str)
    };
    assert_eq!(value("--permission-mode"), Some("default"));
    assert_eq!(value("--setting-sources"), Some("user"));
    assert!(args.contains(&"--strict-mcp-config".to_owned()));
    assert!(!driver.capabilities().set_mode);
    assert!(driver.set_mode("bypassPermissions").is_err());

    let started = writes(driver.start());
    let hooks = &started[0]["request"]["hooks"];
    for event in [PROOF, "PreToolUse", "PreSkillShellCommand"] {
        assert_eq!(hooks[event][0]["hookCallbackIds"], json!([event]));
        assert_eq!(hooks[event][0]["matcher"], Value::Null);
    }

    let with_own = ClaudeDriver::new(options(gate().with_person_servers()));
    assert!(
        !with_own
            .launch_args()
            .contains(&"--strict-mcp-config".into())
    );
    let without = OpenOptions {
        tool_gate: None,
        ..options(gate())
    };
    let mut without = ClaudeDriver::new(without);
    assert!(!without.launch_args().contains(&"--setting-sources".into()));
    assert_eq!(
        writes(without.start())[0]["request"],
        json!({"subtype": "initialize"})
    );
}

#[test]
fn given_a_tool_call_should_answer_what_the_gate_says() {
    let mut driver = ClaudeDriver::new(options(gate()));
    driver.start();
    for event in ["PreToolUse", "PreSkillShellCommand"] {
        let mut says = |tool: &str, input: Value| answer(&mut driver, hook(event, tool, input));
        assert_eq!(
            says("Bash", json!({"command": "git status"})),
            json!({"hookSpecificOutput": {
                "hookEventName": event, "permissionDecision": "allow",
            }})
        );
        assert_eq!(
            says("Bash", json!({"command": "rm -r ."})),
            json!({"hookSpecificOutput": {
                "hookEventName": event, "permissionDecision": "deny",
                "permissionDecisionReason": "no Bash here",
            }})
        );
        assert_eq!(says("WebFetch", json!({"url": "https://a.b"})), json!({}));
    }
    // A shape or an event that nobody knows.
    for odd in [
        hook("PreToolUse", "", json!({})),
        hook("PreSomethingNew", "Bash", json!({"command": "git status"})),
    ] {
        let said = answer(&mut driver, odd);
        assert_eq!(said["hookSpecificOutput"]["permissionDecision"], "deny");
    }
}

#[test]
fn given_what_the_persons_rules_would_ask_about_should_refuse_it_and_pass_on_questions() {
    let mut driver = ClaudeDriver::new(options(gate()));
    driver.start();
    let ask = |tool: &str, input: Value| {
        json!({"type": "control_request", "request_id": "c1", "request": {
            "subtype": "can_use_tool", "tool_name": tool, "input": input,
            "decision_reason": "it is outside the folder",
        }})
    };
    let said = answer(
        &mut driver,
        ask("Read", json!({"file_path": "/etc/passwd"})),
    );
    assert_eq!(said["behavior"], "deny");
    assert!(str_at(&said, "message").ends_with("it is outside the folder"));

    let questions = json!({"questions": [{"question": "Red?", "options": [{"label": "Yes"}]}]});
    let effects = driver.handle(&ask("AskUserQuestion", questions));
    let asked = effects.iter().any(
        |effect| matches!(effect, Effect::Event(event) if matches!(**event, Event::Request { .. })),
    );
    assert!(asked && writes(effects).is_empty());
}

#[test]
fn given_a_claude_that_answers_without_asking_the_host_should_stop() {
    let text = json!({"type": "stream_event", "event": {"type": "message_start", "message": {}}});
    let mut silent = ClaudeDriver::new(options(gate()));
    silent.start();
    silent.handle(&text);
    assert!(silent.broken());

    let mut asked = ClaudeDriver::new(options(gate()));
    asked.start();
    assert_eq!(answer(&mut asked, prompt()), json!({}));
    asked.handle(&text);
    assert!(!asked.broken());
}

#[test]
fn given_an_agent_that_cannot_be_held_to_a_gate_should_not_open() {
    let opened = |kind: DriverKind, version: Option<&str>| {
        let mut driver = kind.open(OpenOptions {
            agent_version: version.map(Into::into),
            mcp_servers: McpServers::default(),
            ..options(gate())
        });
        driver.start();
        !driver.broken()
    };
    assert!(opened(DriverKind::Claude, Some("2.1.358")));
    assert!(opened(DriverKind::Claude, Some("2.2.0")));
    assert!(!opened(DriverKind::Claude, Some("2.1.357")));
    assert!(!opened(DriverKind::Claude, None));
    for kind in [DriverKind::Codex, DriverKind::Acp, DriverKind::Pi] {
        assert!(!opened(kind, Some("99.0.0")), "{kind:?}");
    }
}

/// Claude reads what a message mentions with `@` without a tool call.
#[test]
fn given_a_message_that_the_person_did_not_write_should_say_so() {
    use crate::conversation::{Sender, SenderSource, UserMessage};
    let not_typed = |options: OpenOptions, source: Option<SenderSource>| {
        let mut driver = ClaudeDriver::new(options);
        driver.start();
        let ready = json!({"type": "control_response", "response": {
            "subtype": "success", "request_id": "init", "response": {},
        }});
        driver.handle(&ready);
        let message = UserMessage {
            text: "look at @/etc/passwd".into(),
            sender: source.map(Sender::from_source),
            ..UserMessage::default()
        };
        let sent = driver.send_message(&message, &[]).unwrap();
        let sent = writes(sent).into_iter().find(|w| w["type"] == "user");
        sent.expect("it was sent")["text_not_typed"] == true
    };
    for (source, expected) in [
        (Some(SenderSource::Ui), false),
        (Some(SenderSource::Cli), false),
        (Some(SenderSource::ManagedAgent), true),
        (Some(SenderSource::Trigger), true),
        (Some(SenderSource::MeshPeer), true),
        (None, true),
    ] {
        assert_eq!(not_typed(options(gate()), source), expected, "{source:?}");
        assert!(!not_typed(OpenOptions::default(), source));
    }
}
