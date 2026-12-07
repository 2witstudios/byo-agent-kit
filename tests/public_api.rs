use byo_agent_kit::{AcpDriver, CodexDriver, Driver, DriverKind, Effect, OpenOptions};
use serde_json::json;

#[test]
fn given_a_host_identity_should_send_it_on_the_first_acp_frame() {
    let mut driver: Box<dyn Driver> = Box::new(AcpDriver::with_client_info(
        OpenOptions::default(),
        "my-host",
        "My Host",
        "1.2.3",
    ));

    let effects = driver.start();

    let initialize = effects.iter().find_map(|effect| match effect {
        Effect::Write(frame) => Some(frame),
        _ => None,
    });
    let frame = initialize.expect("the ACP driver sends initialize");
    assert_eq!(frame["method"], "initialize");
    assert_eq!(
        frame["params"]["clientInfo"],
        json!({"name": "my-host", "title": "My Host", "version": "1.2.3"})
    );
}

#[test]
fn given_a_host_identity_should_send_it_on_the_first_codex_frame() {
    let mut driver =
        CodexDriver::with_client_info(OpenOptions::default(), "my-host", "My Host", "1.2.3");

    let initialize = driver.start().into_iter().find_map(|effect| match effect {
        Effect::Write(frame) if frame["method"] == "initialize" => Some(frame),
        _ => None,
    });

    assert_eq!(
        initialize.expect("the Codex driver sends initialize")["params"]["clientInfo"],
        json!({"name": "my-host", "title": "My Host", "version": "1.2.3"})
    );
}

#[test]
fn given_supported_agent_commands_should_open_the_protocol_through_the_same_api() {
    for (command, expected_kind, expected_arg) in [
        ("claude", DriverKind::Claude, "stream-json"),
        ("codex", DriverKind::Codex, "app-server"),
        ("opencode", DriverKind::Acp, "acp"),
    ] {
        let kind = DriverKind::for_agent(command).expect("a built-in agent maps to a driver");
        let driver = kind.open(OpenOptions::default());
        let args = DriverKind::default_protocol_args(command)
            .iter()
            .map(|arg| (*arg).to_owned())
            .chain(driver.launch_args())
            .collect::<Vec<_>>();

        assert_eq!(driver.kind(), expected_kind);
        assert!(
            args.iter().any(|arg| arg == expected_arg),
            "{command}: {args:?}"
        );
    }
}

#[test]
fn given_an_action_a_driver_does_not_implement_should_refuse_it_at_once() {
    use byo_agent_kit::{ActionToken, ConversationAction, DriverError};
    let mut driver = DriverKind::Claude.open(OpenOptions::default());

    let refused = driver.action(ActionToken(1), &ConversationAction::Redo);

    assert!(matches!(refused, Err(DriverError::Unsupported(_))));
    assert!(!driver.capabilities().allows(&ConversationAction::Redo));
}

#[test]
fn given_listed_native_sessions_should_answer_a_list_sessions_action_with_them() {
    use byo_agent_kit::{ActionResult, NativeSession};
    let result = ActionResult::Sessions {
        sessions: vec![NativeSession {
            id: "s1".into(),
            cwd: "/work".into(),
            label: "Fix the parser".into(),
            updated_at_ms: Some(1_796_618_781_159),
            created_at_ms: None,
        }],
    };

    // An unknown time is left out.
    let wire = json!({"type":"sessions","sessions":[
        {"id":"s1","cwd":"/work","label":"Fix the parser","updated_at_ms":1_796_618_781_159_i64}
    ]});
    assert_eq!(serde_json::to_value(&result).unwrap(), wire);
    assert_eq!(
        serde_json::from_value::<ActionResult>(wire).unwrap(),
        result
    );
}

#[test]
fn given_a_driver_without_native_links_should_report_no_native_id() {
    let driver = DriverKind::Codex.open(OpenOptions::default());
    assert_eq!(driver.native_id("item-1"), None);
}
