//! What single agents add to ACP or do their own way. The frames are written
//! from each agent's source or documentation, not recorded: these agents were
//! never run signed in.

use super::*;
use crate::conversation::{
    AgentInfo, PermissionMode, PlanStatus, RequestKind, SettingKind, SteerOutcome,
};

fn error(h: &mut Harness, code: i64, message: &str) {
    let id = h.last_write()["id"].clone();
    h.feed(json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}));
}

fn answers(id: &str, labels: &[&str]) -> Decision {
    let mut decision = Decision::default();
    decision.answers.insert(
        id.into(),
        labels.iter().map(|label| (*label).to_owned()).collect(),
    );
    decision
}

fn respond(h: &mut Harness, decision: &Decision) -> Value {
    let id = h.snapshot().requests[0].id.clone();
    let effects = h.driver.respond(&id, decision).unwrap();
    h.absorb(effects);
    h.last_write()["result"].clone()
}

/// A session with a prompt out.
fn prompted(agent: Value) -> Harness {
    let mut h = Harness::open(options(), agent, json!({}));
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    h
}

fn follow_up(h: &mut Harness, message: &UserMessage) -> Option<Vec<Effect>> {
    let ids = SendIds {
        message_id: "more".into(),
        turn_id: "turn-more".into(),
    };
    h.driver.follow_up_prepared(ids, message, &[]).unwrap()
}

#[test]
fn given_a_session_refused_for_want_of_sign_in_should_sign_in_with_what_is_saved() {
    for (method, name, meta) in [
        ("cursor_login", "cursor-agent", Value::Null),
        ("cached_token", "grok", json!({"headless": true})),
        ("oauth-personal", "antigravity-cli", Value::Null),
        ("qodercli-login", "qodercli", Value::Null),
    ] {
        // given
        let mut h = Harness::new(options());
        h.answer(json!({
            "protocolVersion": 1, "agentInfo": {"name": name}, "agentCapabilities": {},
            "authMethods": [{"id": "api-key"}, {"id": method}],
        }));
        assert_eq!(h.last_write()["method"], "session/new");

        // when
        error(&mut h, -32000, "Authentication required");
        let request = h.last_write().clone();
        assert_eq!(request["method"], "authenticate", "{name}");
        assert_eq!(request["params"]["methodId"], method);
        assert_eq!(request["params"]["_meta"], meta);
        let browser = matches!(method, "oauth-personal" | "qodercli-login");
        let warned = |notice: &String| notice.contains("If your browser opens, finish there.");
        assert_eq!(h.notices().iter().any(warned), browser, "{name}");
        assert!(h.driver.starting());
        h.answer(json!({}));

        // then
        assert_eq!(h.last_write()["method"], "session/new");
        h.answer(json!({"sessionId": SESSION}));
        assert!(h.driver.session_opened(), "{name}");
    }
}

#[test]
fn given_sign_in_needing_a_person_or_failing_should_say_so_and_not_try_again() {
    // given: Gemini's `oauth-personal` opens a browser, so it is not chosen
    let agent = |method: &str| {
        json!({
            "protocolVersion": 1, "agentInfo": {"name": "gemini-cli"}, "agentCapabilities": {},
            "authMethods": [{"id": method, "description": "Log in with Google"}],
        })
    };
    let mut h = Harness::new(options());
    h.answer(agent("oauth-personal"));
    error(&mut h, -32000, "Authentication required");
    assert!(h.driver.broken());
    assert!(h.notices()[0].contains("Log in with Google"));

    // when: the host chose it, and the agent refuses the session again
    let mut h = Harness::new(OpenOptions {
        auth_method: Some("oauth-personal".into()),
        ..options()
    });
    h.answer(agent("oauth-personal"));
    error(&mut h, -32000, "Authentication required");
    assert_eq!(h.last_write()["method"], "authenticate");
    h.answer(json!({}));
    error(&mut h, -32000, "Authentication required");

    // then
    assert!(h.driver.broken());
    let tries = h.writes.iter().filter(|w| w["method"] == "authenticate");
    assert_eq!(tries.count(), 1);
}

#[test]
fn given_a_quiet_restore_or_another_choice_should_not_open_a_browser() {
    for (name, method) in [
        ("antigravity-cli", "oauth-personal"),
        ("qodercli", "qodercli-login"),
    ] {
        for (restore_only, auth_method) in [(true, None), (false, Some("not-offered".to_owned()))] {
            // given
            let mut h = Harness::new(OpenOptions {
                resume: Some("old".into()),
                restore_only,
                auth_method,
                ..options()
            });
            h.answer(json!({
                "protocolVersion": 1, "agentInfo": {"name": name},
                "agentCapabilities": {"loadSession": true}, "authMethods": [{"id": method}],
            }));

            // when
            error(&mut h, -32000, "Authentication required");

            // then
            assert!(h.driver.broken(), "{name}");
            assert!(h.writes.iter().all(|w| w["method"] != "authenticate"));
        }
    }
}

#[test]
fn given_a_message_waiting_when_the_session_is_refused_should_say_whether_it_was_for_sign_in() {
    for (code, message, failure) in [
        (-32000, "Authentication required", Some(FailureKind::Auth)),
        (-32603, "Internal error", None),
    ] {
        let mut h = Harness::new(options());
        h.answer(json!({"protocolVersion": 1, "agentCapabilities": {}}));
        h.send(UserMessage {
            text: "go".into(),
            ..Default::default()
        });

        error(&mut h, code, message);

        let turn = h.snapshot().turn.as_ref().unwrap();
        assert_eq!(turn.status, TurnStatus::Failed);
        assert_eq!(turn.failure, failure, "{message}");
    }
}

#[test]
fn given_an_agent_that_only_resumes_should_reopen_without_loading() {
    // given
    let mut h = Harness::new(OpenOptions {
        resume: Some("old".into()),
        ..options()
    });

    // when
    h.answer(json!({
        "protocolVersion": 1, "agentCapabilities": {"sessionCapabilities": {"resume": {}}},
    }));

    // then
    assert!(h.snapshot().capabilities.resume);
    assert_eq!(h.last_write()["method"], "session/resume");
    assert_eq!(h.last_write()["params"]["sessionId"], "old");
    h.answer(json!({}));
    assert_eq!(
        h.snapshot().thread.native_session_id.as_deref(),
        Some("old")
    );
}

#[test]
fn given_an_agent_that_takes_instructions_should_append_the_workspace_note() {
    for (agent, pointer, expected) in [
        (
            json!({"sessionCapabilities": {"systemPrompt": {}}}),
            "/params/systemPrompt",
            json!({"mode": "append", "content": [{"type": "text", "text": "note"}]}),
        ),
        (
            json!({"_meta": {"antigravity": {"systemPrompt": {"append": true}}}}),
            "/params/_meta/antigravity/systemPrompt",
            json!({"append": "note"}),
        ),
    ] {
        // given
        let mut h = Harness::new(OpenOptions {
            workspace_instructions: Some("note".into()),
            ..options()
        });

        // when
        h.answer(json!({"protocolVersion": 1, "agentCapabilities": agent}));

        // then
        assert_eq!(h.last_write().pointer(pointer), Some(&expected));
    }
}

#[test]
fn given_options_of_the_agents_own_should_list_and_change_them() {
    // given
    let config = |web: bool, style: &str| {
        json!({"configOptions": [
            {"id": "web", "name": "Web search", "type": "boolean", "currentValue": web},
            {"id": "style", "name": "Style", "type": "select", "currentValue": style,
             "options": [{"value": "short", "name": "Short"}, {"value": "long", "name": "Long"}]},
            {"id": "odd", "type": "text", "currentValue": "x"},
        ]})
    };
    let mut h = Harness::open(options(), gemini_agent(), config(false, "short"));
    let settings = &h.snapshot().session.settings;
    assert_eq!(settings.len(), 2);
    assert_eq!(settings[0].kind, SettingKind::Toggle);
    assert_eq!(settings[1].choices.len(), 2);

    // when
    let effects = h.driver.set_setting("web", "true").unwrap();
    h.absorb(effects);

    // then
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "web", "type": "boolean", "value": true})
    );
    h.answer(config(true, "short"));
    assert_eq!(
        h.snapshot().session.settings[0].current.as_deref(),
        Some("true")
    );
    let effects = h.driver.set_setting("style", "long").unwrap();
    h.absorb(effects);
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "configId": "style", "value": "long"})
    );
    error(&mut h, -32603, "no");
    assert_eq!(h.notices().len(), 1);
    assert_eq!(
        h.snapshot().session.settings[1].current.as_deref(),
        Some("short")
    );
    assert!(h.driver.set_setting("odd", "y").is_err());
}

#[test]
fn given_cursors_questions_should_return_the_option_ids() {
    // given
    let ask = json!({
        "jsonrpc": "2.0", "id": 9, "method": "cursor/ask_question",
        "params": {"toolCallId": "t1", "title": "Setup", "questions": [
            {"id": "db", "prompt": "Which?", "options": [
                {"id": "pg", "label": "Same"}, {"id": "my", "label": "Same"}]},
            {"id": "extras", "prompt": "More?", "allowMultiple": true, "options": [
                {"id": "a", "label": "A"}, {"id": "b", "label": "B"}]},
        ]},
    });
    let mut h = prompted(gemini_agent());
    h.feed(ask.clone());
    let request = h.snapshot().requests[0].clone();
    assert_eq!(request.title, "Setup");
    assert_eq!(request.questions[0].options[1].label, "Same (my)");

    // when
    let mut decision = answers("db", &["Same (my)"]);
    decision
        .answers
        .insert("extras".into(), vec!["A".into(), "B".into()]);

    // then
    assert_eq!(
        respond(&mut h, &decision),
        json!({"outcome": {"outcome": "answered", "answers": [
            {"questionId": "db", "selectedOptionIds": ["my"]},
            {"questionId": "extras", "selectedOptionIds": ["a", "b"]},
        ]}})
    );
    h.feed(ask.clone());
    assert_eq!(
        respond(&mut h, &Decision::default()),
        json!({"outcome": {"outcome": "skipped"}})
    );
    h.feed(ask);
    let effects = h.driver.interrupt();
    h.absorb(effects);
    assert!(
        h.writes
            .iter()
            .any(|w| w["result"]["outcome"]["outcome"] == "cancelled")
    );
}

#[test]
fn given_cursors_plan_should_accept_it_or_reject_it_with_a_reason() {
    for (option, text, expected) in [
        ("accept", None, json!({"outcome": "accepted"})),
        (
            "reject",
            Some("smaller"),
            json!({"outcome": "rejected", "reason": "smaller"}),
        ),
    ] {
        // given
        let mut h = prompted(gemini_agent());
        h.feed(json!({
            "jsonrpc": "2.0", "id": 9, "method": "cursor/create_plan",
            "params": {"toolCallId": "t1", "name": "Refactor", "plan": "# Steps"},
        }));
        let request = &h.snapshot().requests[0];
        assert_eq!(request.kind, RequestKind::Plan);
        assert_eq!(request.detail, "# Steps");

        // when
        let result = respond(
            &mut h,
            &Decision {
                option_id: Some(option.into()),
                text: text.map(str::to_owned),
                ..Default::default()
            },
        );

        // then
        assert_eq!(result["outcome"], expected);
    }
}

#[test]
fn given_cursors_todos_should_merge_changes_into_one_plan() {
    // given
    let mut h = prompted(gemini_agent());
    let todos = |id: i64, merge: bool, todos: Value| {
        json!({"jsonrpc": "2.0", "id": id, "method": "cursor/update_todos",
               "params": {"toolCallId": "t", "merge": merge, "todos": todos}})
    };
    h.feed(todos(
        1,
        false,
        json!([
            {"id": "1", "content": "one", "status": "in_progress"},
            {"id": "2", "content": "two", "status": "pending"},
        ]),
    ));
    assert_eq!(h.last_write()["result"], json!({}));

    // when
    h.feed(todos(
        2,
        true,
        json!([{"id": "1", "status": "completed"}, {"id": "2", "status": "cancelled"}]),
    ));

    // then
    let plans: Vec<_> = h
        .snapshot()
        .items
        .iter()
        .filter_map(|item| match &item.body {
            ItemBody::Plan { entries } => Some(entries),
            _ => None,
        })
        .collect();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].len(), 1);
    assert_eq!(plans[0][0].text, "one");
    assert_eq!(plans[0][0].status, PlanStatus::Completed);
}

#[test]
fn given_cursors_task_and_image_should_show_a_subagent_and_a_picture() {
    // given
    let mut h = prompted(gemini_agent());
    h.update(
        json!({"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "Task",
                    "kind": "other", "status": "completed"}),
    );

    // when
    h.feed(json!({"jsonrpc": "2.0", "id": 5, "method": "cursor/task", "params": {
        "toolCallId": "t1", "description": "Look", "prompt": "Find it", "subagentType": "explore",
    }}));
    h.feed(
        json!({"jsonrpc": "2.0", "method": "cursor/generate_image", "params": {
            "toolCallId": "t2", "description": "a cat", "filePath": "/work/cat.png",
        }}),
    );

    // then
    let bodies: Vec<_> = h.snapshot().items.iter().map(|i| &i.body).collect();
    assert!(
        bodies
            .iter()
            .any(|body| matches!(body, ItemBody::Subagent { .. })),
        "{bodies:?}"
    );
    assert!(bodies.iter().any(|body| matches!(
        body,
        ItemBody::GeneratedImage { path: Some(path), .. } if path == "/work/cat.png"
    )));
}

#[test]
fn given_antigravity_should_show_an_interaction_as_a_question_and_a_warning_as_a_reason() {
    // given
    let mut h = prompted(json!({
        "protocolVersion": 1, "agentCapabilities": {"_meta": {"antigravity": {}}},
    }));
    h.feed(json!({
        "jsonrpc": "2.0", "id": 9, "method": "session/request_permission",
        "params": {"sessionId": SESSION,
            "toolCall": {"toolCallId": "interaction_1", "title": "Which port?"},
            "options": [
                {"optionId": "o1", "name": "80", "kind": "allow_once"},
                {"optionId": "o2", "name": "443", "kind": "allow_once"},
            ]},
    }));
    let request = &h.snapshot().requests[0];
    assert_eq!(request.kind, RequestKind::Question);
    assert_eq!(request.questions[0].question, "Which port?");

    // when
    let result = respond(&mut h, &answers("answer", &["443"]));

    // then
    assert_eq!(
        result,
        json!({"outcome": {"outcome": "selected", "optionId": "o2"}})
    );
    h.feed(json!({
        "jsonrpc": "2.0", "id": 10, "method": "session/request_permission",
        "params": {"sessionId": SESSION,
            "toolCall": {"toolCallId": "cmd", "kind": "execute", "title": "Run",
                         "rawInput": {"CommandLine": "npm test"}},
            "options": [
                {"optionId": "once", "name": "Once", "kind": "allow_once"},
                {"optionId": "always", "name": "Always", "kind": "allow_always",
                 "_meta": {"agy.security.warning": "Covers every npm command."}},
                {"optionId": "no", "name": "No", "kind": "reject_once"},
            ]},
    }));
    let request = &h.snapshot().requests[0];
    assert_eq!(request.detail, "npm test");
    assert_eq!(request.reason.as_deref(), Some("Covers every npm command."));
}

#[test]
fn given_minimax_should_steer_the_running_turn_with_text() {
    // given
    let agent = json!({
        "protocolVersion": 1, "agentCapabilities": {},
        "_meta": {"minimax-code/extensions": {"methods": ["mcode/session/steer"]}},
    });
    let text = UserMessage {
        text: "also this".into(),
        ..Default::default()
    };
    let mut h = prompted(agent.clone());
    assert!(h.snapshot().capabilities.native_follow_up);
    h.reply("working");

    // when
    let effects = follow_up(&mut h, &text).expect("steerable");
    h.absorb(effects);

    // then
    assert_eq!(h.last_write()["method"], "mcode/session/steer");
    assert_eq!(
        h.last_write()["params"],
        json!({"sessionId": SESSION, "text": "also this", "clientRequestId": "more"})
    );
    let id = h.last_write()["id"].clone();
    let effects = h
        .driver
        .handle(&json!({"jsonrpc": "2.0", "id": id, "result": {"turnId": "t", "mode": "steered"}}));
    assert!(
        effects.iter().any(
            |e| matches!(e, Effect::NativeInboxAccepted { message_id } if message_id == "more")
        )
    );

    // when: the turn ended first, so nothing was queued
    let mut h = prompted(agent.clone());
    h.reply("working");
    let effects = follow_up(&mut h, &text).expect("steerable");
    h.absorb(effects);
    let id = h.last_write()["id"].clone();
    let effects = h.driver.handle(&json!({"jsonrpc": "2.0", "id": id,
        "error": {"code": -32602, "message": "No running turn; nothing was queued"}}));

    // then
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::Steer {
            outcome: SteerOutcome::QueuedForNextTurn,
            fallback: true,
            ..
        }
    )));

    // when / then: files wait for the next turn
    let mut h = prompted(agent);
    h.reply("working");
    let mention = UserMessage {
        mentions: vec![Mention {
            path: "a.rs".into(),
        }],
        ..text
    };
    assert!(follow_up(&mut h, &mention).is_none());
}

#[test]
fn given_a_choice_with_typed_text_beside_it_should_send_what_each_agent_expects() {
    for (suffix, other, picked, expected) in [
        ("__other", false, "typed", json!({"q__other": "typed"})),
        (
            "_other",
            true,
            "typed",
            json!({"q": "other", "q_other": "typed"}),
        ),
        ("_other", true, "A", json!({"q": "a"})),
    ] {
        // given
        let mut h = prompted(gemini_agent());
        let mut choices = vec![json!({"const": "a", "title": "A"})];
        if other {
            choices.push(json!({"const": "other", "title": "Other"}));
        }
        let typed = format!("q{suffix}");
        h.feed(json!({
            "jsonrpc": "2.0", "id": 9, "method": "elicitation/create",
            "params": {"mode": "form", "sessionId": SESSION, "message": "Pick", "requestedSchema": {
                "type": "object", "required": ["q"],
                "properties": {"q": {"type": "string", "oneOf": choices}, typed: {"type": "string"}},
            }},
        }));
        let question = &h.snapshot().requests[0].questions[0];
        assert_eq!(question.options.len(), 1);
        assert!(question.allow_custom);

        // when
        let result = respond(&mut h, &answers("q", &[picked]));

        // then
        assert_eq!(result, json!({"action": "accept", "content": expected}));
    }
}

#[test]
fn given_plain_values_with_other_beside_them_should_send_other_with_the_typed_text() {
    // given
    let mut h = prompted(gemini_agent());
    h.feed(json!({
        "jsonrpc": "2.0", "id": 9, "method": "elicitation/create",
        "params": {"mode": "form", "sessionId": SESSION, "message": "Pick", "requestedSchema": {
            "type": "object", "required": ["q"],
            "properties": {
                "q": {"type": "string", "enum": ["a", "other"]},
                "q_other": {"type": "string"},
            },
        }},
    }));

    // when
    let result = respond(&mut h, &answers("q", &["typed"]));

    // then
    assert_eq!(result["content"], json!({"q": "other", "q_other": "typed"}));
}

#[test]
fn given_choices_with_clashing_labels_should_give_each_its_own() {
    let choices = [("Same (b)", "x"), ("Same", "a"), ("Same", "b")];
    let labels = super::super::labelled(
        choices
            .iter()
            .map(|(label, id)| ((*label).to_owned(), (*id).to_owned())),
    );

    let unique: HashSet<&String> = labels.iter().map(|(label, _)| label).collect();
    assert_eq!(unique.len(), 3, "{labels:?}");
}

#[test]
fn given_a_stop_before_cursors_first_update_should_go_out_with_it() {
    // given: Stop pressed before Cursor has shown it took the turn
    let mut h = prompted(gemini_agent());
    let stop = h.driver.interrupt();
    assert!(!format!("{stop:?}").contains("session/cancel"));

    // when
    h.feed(
        json!({"jsonrpc": "2.0", "id": 1, "method": "cursor/update_todos",
        "params": {"toolCallId": "t", "todos": []}}),
    );

    // then
    assert_eq!(h.last_write()["method"], "session/cancel");
}

#[test]
fn given_droids_many_choices_should_keep_other_beside_the_picked_ones() {
    // given
    let mut h = prompted(gemini_agent());
    h.feed(json!({
        "jsonrpc": "2.0", "id": 9, "method": "elicitation/create",
        "params": {"mode": "form", "sessionId": SESSION, "message": "Pick", "requestedSchema": {
            "type": "object", "required": ["q"],
            "properties": {
                "q": {"type": "array", "items": {"anyOf": [
                    {"const": "a", "title": "A"}, {"const": "other", "title": "Other"}]}},
                "q_other": {"type": "string"},
            },
        }},
    }));

    // when
    let result = respond(&mut h, &answers("q", &["A", "typed"]));

    // then
    assert_eq!(
        result["content"],
        json!({"q": ["a", "other"], "q_other": "typed"})
    );
}

#[test]
fn given_copilot_should_always_set_the_configured_model() {
    // given: Copilot reports the model asked for, whichever it runs
    let mut h = Harness::open(
        OpenOptions {
            model: Some("a/one".into()),
            ..options()
        },
        json!({"protocolVersion": 1, "agentInfo": {"name": "Copilot"}, "agentCapabilities": {}}),
        config_session("a/one", "build", "low"),
    );

    // when / then
    assert_eq!(h.last_write()["params"]["configId"], "model");
    h.answer(config_session("a/one", "build", "low"));
}

/// What an agent offers as modes, the older way and as an option.
fn modes(current: &str, ids: &[&str], as_option: bool) -> Value {
    let named =
        |key: &str| -> Vec<Value> { ids.iter().map(|id| json!({key: id, "name": id})).collect() };
    if as_option {
        json!({"sessionId": SESSION, "configOptions": [{
            "id": "mode", "name": "Mode", "category": "mode", "type": "select",
            "currentValue": current, "options": named("value"),
        }]})
    } else {
        json!({"sessionId": SESSION, "modes": {
            "currentModeId": current, "availableModes": named("id"),
        }})
    }
}

fn asking(agent: Option<&str>, permission: PermissionMode) -> Harness {
    let mut h = Harness::new(OpenOptions {
        agent: agent.map(str::to_owned),
        permission,
        ..options()
    });
    h.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    h
}

fn prompts(h: &Harness) -> usize {
    h.writes
        .iter()
        .filter(|write| write["method"] == "session/prompt")
        .count()
}

#[test]
fn given_ask_should_enter_the_agents_own_asking_mode_before_the_first_prompt() {
    let ask = PermissionMode::Ask;
    let edits = PermissionMode::AcceptEdits;
    for (agent, permission, mode) in [
        ("goose", ask, "approve"),
        ("gemini", ask, "default"),
        ("gemini", edits, "autoEdit"),
        ("qwen", ask, "default"),
        ("qwen", edits, "auto-edit"),
        ("kimi", ask, "default"),
        ("vibe", ask, "ask"),
        ("vibe", edits, "accept-edits"),
    ] {
        for as_option in [false, true] {
            // given: an agent that would run everything
            let mut h = asking(Some(agent), permission);
            h.answer(json!({"protocolVersion": 1, "agentCapabilities": {}}));

            // when
            h.answer(modes("auto", &["auto", mode], as_option));

            // then
            let request = h.last_write().clone();
            let key = if as_option { "value" } else { "modeId" };
            assert_eq!(request["params"][key], mode, "{agent}");
            assert_eq!(prompts(&h), 0, "{agent}");
            // The mode it started in is not told: a host would save it.
            assert_eq!(h.snapshot().session.current_mode, None, "{agent}");
            h.answer(if as_option {
                modes(mode, &["auto", mode], true)
            } else {
                json!({})
            });
            assert_eq!(h.snapshot().session.current_mode.as_deref(), Some(mode));
            assert_eq!(prompts(&h), 1, "{agent}");
        }
    }
}

#[test]
fn given_an_agent_not_known_to_ask_should_not_be_started() {
    // given
    let known = |permission| {
        let mode = move |agent: &AgentInfo| match permission {
            PermissionMode::Ask => agent.ask_mode,
            _ => agent.accept_edits_mode,
        };
        crate::AGENTS
            .iter()
            .filter(move |agent| agent.driver == DriverKind::Acp && mode(agent).is_none())
            .map(|agent| Some(agent.id))
            .chain([None, Some("something-else")])
    };
    for permission in [PermissionMode::Ask, PermissionMode::AcceptEdits] {
        for agent in known(permission) {
            // when
            let h = asking(agent, permission);

            // then
            assert!(h.driver.broken(), "{agent:?}");
            assert!(!h.driver.starting(), "{agent:?}");
            assert!(h.writes.is_empty(), "{agent:?}");
            assert!(h.notices()[0].contains("own settings"), "{agent:?}");
        }
    }
    let default = asking(Some("cursor"), PermissionMode::AgentDefault);
    assert!(!default.driver.broken());
}

#[test]
fn given_an_asking_mode_that_cannot_be_entered_should_send_no_prompt() {
    let start = |session: Value| {
        let mut h = asking(Some("goose"), PermissionMode::Ask);
        h.answer(json!({"protocolVersion": 1, "agentCapabilities": {}}));
        h.answer(session);
        h
    };
    // Not offered.
    let gone = start(modes("auto", &["auto"], false));
    let none = start(json!({"sessionId": SESSION}));
    // Refused.
    let mut refused = start(modes("auto", &["auto", "approve"], false));
    error(&mut refused, -32602, "no such mode");
    // Answered, but still in the other mode.
    let mut ignored = start(modes("auto", &["auto", "approve"], true));
    ignored.answer(modes("auto", &["auto", "approve"], true));

    for h in [gone, none, refused, ignored] {
        assert!(h.driver.broken());
        assert_eq!(prompts(&h), 0);
        assert!(!h.driver.session_opened());
        // Or the host asks for it when it tries again.
        assert_eq!(h.snapshot().session.current_mode, None);
    }
}

#[test]
fn given_the_agents_own_mode_repeated_before_the_asking_one_should_not_report_it() {
    // given
    let mut h = asking(Some("goose"), PermissionMode::Ask);
    h.answer(json!({"protocolVersion": 1, "agentCapabilities": {}}));
    h.answer(modes("auto", &["auto", "approve"], false));
    let update =
        |mode: &str| json!({"sessionUpdate": "current_mode_update", "currentModeId": mode});

    // when / then
    h.update(update("auto"));
    assert_eq!(h.snapshot().session.current_mode, None);
    h.answer(json!({}));
    assert_eq!(
        h.snapshot().session.current_mode.as_deref(),
        Some("approve")
    );

    // A later change is shown.
    h.update(update("auto"));
    assert_eq!(h.snapshot().session.current_mode.as_deref(), Some("auto"));
}

#[test]
fn given_a_gemini_without_acp_should_say_to_update() {
    // when: its version is known
    let old = |version: Option<&str>| {
        Harness::new(OpenOptions {
            agent: Some("gemini".into()),
            agent_version: version.map(str::to_owned),
            ..options()
        })
    };
    let known = old(Some("0.32.1"));
    // or it leaves at once over a flag it does not know
    let mut unknown = old(None);
    unknown.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    let effects = unknown.driver.closed(Some(1));
    unknown.absorb(effects);
    // One new enough that leaves at once has another reason.
    let mut recent = old(Some("0.74.2"));
    recent.send(UserMessage {
        text: "go".into(),
        ..Default::default()
    });
    let effects = recent.driver.closed(Some(1));
    recent.absorb(effects);

    // then
    assert!(known.writes.is_empty());
    assert!(known.notices()[0].contains("0.33.0"));
    let error = |h: &Harness| {
        h.events
            .iter()
            .find_map(|event| match event {
                Event::TurnEnded { error, .. } => error.clone(),
                _ => None,
            })
            .unwrap()
    };
    assert!(error(&unknown).contains("0.33.0"));
    assert_eq!(error(&recent), "The agent exited with code 1");
    assert!(!old(Some("0.33.0")).driver.broken());
}
