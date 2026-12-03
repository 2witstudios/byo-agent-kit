use std::error::Error;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use byo_agent_kit::{
    AcpDriver, Conversation, Decision, Driver, Effect, Event, ItemBody, OpenOptions, OptionKind,
    RequestStatus, RuntimeRequest, SendIds, Thread, TurnStatus,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn Error>> {
    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    if prompt.trim().is_empty() {
        return Err("Pass a prompt after -- to cargo run.".into());
    }

    let workspace = tempfile::tempdir()?;
    let cwd = workspace.path().canonicalize()?;
    std::fs::write(cwd.join("demo.txt"), "Replace this line.\n")?;
    std::fs::write(
        cwd.join("opencode.json"),
        json!({"permissions": [
            {"action": "edit", "resource": "*", "effect": "ask"},
            {"action": "shell", "resource": "*", "effect": "ask"}
        ]})
        .to_string(),
    )?;
    eprintln!("Temporary workspace: {}", cwd.display());
    let mut agent = Command::new("opencode")
        .arg("acp")
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = chat(&mut agent, &cwd, &prompt);
    let _ = agent.kill();
    let reaped = agent.wait();
    result?;
    reaped?;
    Ok(())
}

fn chat(agent: &mut Child, cwd: &Path, prompt: &str) -> Result<(), Box<dyn Error>> {
    let mut input = agent.stdin.take().expect("OpenCode stdin is piped");
    let output = agent.stdout.take().expect("OpenCode stdout is piped");
    let mut driver = AcpDriver::new(OpenOptions {
        cwd: cwd
            .to_str()
            .ok_or("The workspace path must be UTF-8.")?
            .into(),
        ..Default::default()
    });
    let mut conversation = Conversation::new(
        "opencode-example",
        Thread {
            driver: driver.kind(),
            agent_version: None,
            native_session_id: None,
            model: None,
        },
        driver.capabilities(),
    );
    let mut effects = driver.start();
    effects.extend(driver.send(
        SendIds {
            message_id: "message-1".into(),
            turn_id: "turn-1".into(),
        },
        prompt,
    )?);
    apply(effects, &mut driver, &mut conversation, &mut input)?;

    for line in BufReader::new(output).lines() {
        let frame = serde_json::from_str(&line?)?;
        let effects = driver.handle(&frame);
        apply(effects, &mut driver, &mut conversation, &mut input)?;
        if let Some(turn) = &conversation.snapshot().turn
            && turn.status != TurnStatus::Running
        {
            if turn.status != TurnStatus::Completed {
                return Err(turn
                    .error
                    .as_deref()
                    .unwrap_or("The turn did not complete.")
                    .into());
            }
            let mut has_reply = false;
            for item in &conversation.snapshot().items {
                if let ItemBody::AssistantMessage { text } = &item.body
                    && !text.trim().is_empty()
                {
                    println!("{text}");
                    has_reply = true;
                }
            }
            return if has_reply {
                Ok(())
            } else {
                Err("OpenCode completed the turn without a text reply.".into())
            };
        }
    }
    Err("OpenCode closed the connection before the turn completed.".into())
}

fn apply(
    effects: Vec<Effect>,
    driver: &mut AcpDriver,
    conversation: &mut Conversation,
    input: &mut impl Write,
) -> Result<(), Box<dyn Error>> {
    for effect in effects {
        match effect {
            Effect::Write(frame) => {
                serde_json::to_writer(&mut *input, &frame)?;
                writeln!(input)?;
                input.flush()?;
            }
            Effect::Event(event) => {
                conversation.apply(&event, 0);
                if let Event::Request { request } = &*event
                    && request.status == RequestStatus::Pending
                {
                    let replies = driver.respond(&request.id, &approve(request)?)?;
                    apply(replies, driver, conversation, input)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn approve(request: &RuntimeRequest) -> Result<Decision, Box<dyn Error>> {
    let options = request
        .options
        .iter()
        .filter(|option| {
            matches!(
                option.kind,
                OptionKind::AllowOnce | OptionKind::Deny | OptionKind::Cancel
            )
        })
        .collect::<Vec<_>>();
    eprintln!("Permission requested: {}", request.title);
    if !request.detail.is_empty() {
        eprintln!("{}", request.detail);
    }
    for (index, option) in options.iter().enumerate() {
        eprintln!("  {}. {}", index + 1, option.label);
    }
    eprintln!("Enter a number, or press Enter to stop the example.");
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    let index = answer.trim().parse::<usize>().unwrap_or_default();
    let option = index
        .checked_sub(1)
        .and_then(|index| options.get(index))
        .ok_or("No approval option selected.")?;
    Ok(Decision {
        option_id: Some(option.id.clone()),
        ..Default::default()
    })
}
