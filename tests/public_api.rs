use byo_agent_kit::{AcpDriver, Driver, Effect, OpenOptions};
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
