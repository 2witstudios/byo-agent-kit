use std::collections::{HashSet, VecDeque};
use std::error::Error;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use byo_agent_kit::{
    AGENTS, CodexSandbox, Conversation, Decision, Driver, DriverKind, Effect, Event, Item,
    ItemBody, OpenOptions, OptionKind, PermissionMode, RequestStatus, RuntimeRequest, SendIds,
    Thread, TurnStatus, pi,
};
use serde_json::json;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const TURN_ID: &str = "turn-1";
const MESSAGE_ID: &str = "message-1";

pub fn run(agent: &str, prompt: &str) -> Result<()> {
    if prompt.trim().is_empty() {
        return Err("Pass a prompt after -- to cargo run.".into());
    }
    let info = AGENTS
        .iter()
        .find(|known| known.id == agent)
        .ok_or_else(|| {
            let known: Vec<_> = AGENTS.iter().map(|known| known.id).collect();
            format!("Choose one of: {}.", known.join(", "))
        })?;
    let kind = info.driver;

    let workspace = tempfile::tempdir()?;
    let cwd = workspace.path().canonicalize()?;
    std::fs::write(cwd.join("demo.txt"), "Replace this line.\n")?;
    if agent == "opencode" {
        std::fs::write(
            cwd.join("opencode.json"),
            json!({"permissions": [
                {"action": "edit", "resource": "*", "effect": "ask"},
                {"action": "shell", "resource": "*", "effect": "ask"}
            ]})
            .to_string(),
        )?;
    }
    // pi asks before tools only with this extension loaded.
    let extension = tempfile::tempdir()?;
    let approvals = extension.path().join("approvals.ts");
    std::fs::write(&approvals, pi::APPROVAL_EXTENSION)?;
    eprintln!("Temporary workspace: {}", cwd.display());

    let mut driver = kind.open(OpenOptions {
        cwd: cwd
            .to_str()
            .ok_or("The workspace path must be UTF-8.")?
            .into(),
        agent: Some(info.id.into()),
        // An ACP agent not known to have an asking mode refuses to open with
        // `Ask`, so it runs with its own settings.
        permission: if kind == DriverKind::Acp && info.ask_mode.is_none() {
            PermissionMode::AgentDefault
        } else {
            PermissionMode::Ask
        },
        codex_sandbox: (kind == DriverKind::Codex).then_some(CodexSandbox::ReadOnly),
        approval_extension: (kind == DriverKind::Pi)
            .then(|| approvals.to_string_lossy().into_owned()),
        ..Default::default()
    });
    let mut child = start(info.programs, |program| {
        let mut command = Command::new(program);
        command
            .args(info.protocol_args)
            .args(driver.launch_args())
            .current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        command
    })?;

    let result = chat(&mut child, driver.as_mut(), prompt);
    let _ = child.kill();
    let reaped = child.wait();
    result?;
    reaped?;
    Ok(())
}

/// Start the first of an agent's programs that is installed.
fn start(programs: &[&str], command: impl Fn(&str) -> Command) -> Result<Child> {
    for program in programs {
        match command(program).spawn() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            started => return Ok(started?),
        }
    }
    Err(format!("Install {} and put it on your PATH.", programs.join(" or ")).into())
}

fn chat(child: &mut Child, driver: &mut dyn Driver, prompt: &str) -> Result<()> {
    let mut input = child.stdin.take().ok_or("Agent stdin is not piped.")?;
    let output = child.stdout.take().ok_or("Agent stdout is not piped.")?;
    let mut conversation = Conversation::new(
        "example",
        Thread {
            driver: driver.kind(),
            agent_version: None,
            native_session_id: None,
            model: None,
        },
        driver.capabilities(),
    );
    let mut prompted = HashSet::new();

    let mut effects = driver.start();
    effects.extend(driver.send(
        SendIds {
            message_id: MESSAGE_ID.into(),
            turn_id: TURN_ID.into(),
        },
        prompt,
    )?);
    if apply(
        effects,
        driver,
        &mut conversation,
        &mut input,
        &mut prompted,
    )? {
        return Ok(());
    }

    for line in BufReader::new(output).lines() {
        // Some agents print a line of plain text among their frames.
        let Ok(frame) = serde_json::from_str(&line?) else {
            continue;
        };
        let effects = driver.handle(&frame);
        if apply(
            effects,
            driver,
            &mut conversation,
            &mut input,
            &mut prompted,
        )? {
            return Ok(());
        }
        if driver.broken() {
            return Err("The agent could not open the conversation.".into());
        }
    }

    let exit_code = child.try_wait()?.and_then(|status| status.code());
    for effect in driver.closed(exit_code) {
        if let Effect::Event(event) = effect {
            conversation.apply(&event, now_ms()?);
            turn_result(&event)?;
        }
    }
    Err("The agent closed the connection before the turn completed.".into())
}

// One transport for every backend. Most UI hosts publish the new snapshot after
// each event and send user decisions later through the same effect loop.
fn apply(
    effects: Vec<Effect>,
    driver: &mut dyn Driver,
    conversation: &mut Conversation,
    input: &mut impl Write,
    prompted: &mut HashSet<String>,
) -> Result<bool> {
    let mut effects = VecDeque::from(effects);
    let mut finished = false;
    while let Some(effect) = effects.pop_front() {
        match effect {
            Effect::Write(frame) => {
                serde_json::to_writer(&mut *input, &frame)?;
                writeln!(input)?;
                input.flush()?;
            }
            Effect::Event(event) => {
                render(conversation, &event)?;
                finished |= turn_result(&event)?;
                if let Event::Request { request } = &*event
                    && request.status == RequestStatus::Pending
                    && prompted.insert(request.id.clone())
                {
                    effects.extend(driver.respond(&request.id, &approve(request)?)?);
                }
            }
            Effect::ControlComplete { message_id, error } if message_id == MESSAGE_ID => {
                if let Some(error) = error {
                    return Err(error.into());
                }
                finished = true;
            }
            // This single-prompt example does not open history or steer.
            _ => {}
        }
    }
    Ok(finished)
}

fn turn_result(event: &Event) -> Result<bool> {
    let Event::TurnEnded {
        turn_id,
        status,
        error,
        ..
    } = event
    else {
        return Ok(false);
    };
    if turn_id != TURN_ID {
        return Ok(false);
    }
    match status {
        TurnStatus::Completed => {
            println!();
            Ok(true)
        }
        _ => Err(error
            .as_deref()
            .unwrap_or("The turn did not complete.")
            .into()),
    }
}

fn render(conversation: &mut Conversation, event: &Event) -> Result<()> {
    let item_id = match event {
        Event::Item { item } => Some(&item.id),
        Event::TextDelta { item_id, .. } => Some(item_id),
        _ => None,
    };
    let old = item_id.and_then(|id| item(conversation, id));
    let previous_status = old.map(|item| item.status);
    let previous_text = old
        .and_then(|item| match &item.body {
            ItemBody::AssistantMessage { text } => Some(text.clone()),
            _ => None,
        })
        .unwrap_or_default();

    if !conversation.apply(event, now_ms()?) {
        return Ok(());
    }
    let Some(item) = item_id.and_then(|id| item(conversation, id)) else {
        return Ok(());
    };
    if let ItemBody::AssistantMessage { text } = &item.body {
        let mut stdout = io::stdout().lock();
        if let Some(delta) = text.strip_prefix(&previous_text) {
            write!(stdout, "{delta}")?;
        } else {
            writeln!(stdout, "\n{text}")?;
        }
        stdout.flush()?;
    } else if previous_status != Some(item.status) {
        match &item.body {
            ItemBody::Command { command, .. } => eprintln!("[{:?}] {command}", item.status),
            ItemBody::FileChange { changes } => {
                for change in changes {
                    eprintln!("[{:?}] Edit {}", item.status, change.path);
                }
            }
            ItemBody::Tool { title, .. } => eprintln!("[{:?}] {title}", item.status),
            _ => {}
        }
    }
    Ok(())
}

fn item<'a>(conversation: &'a Conversation, id: &str) -> Option<&'a Item> {
    conversation
        .snapshot()
        .items
        .iter()
        .find(|item| item.id == id)
}

fn now_ms() -> Result<i64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

fn approve(request: &RuntimeRequest) -> Result<Decision> {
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
    if options.is_empty() {
        return Err(format!(
            "This approval demo cannot answer {:?}: {}",
            request.kind, request.title
        )
        .into());
    }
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
    let option = answer
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|index| index.checked_sub(1))
        .and_then(|index| options.get(index))
        .ok_or("No approval option selected.")?;
    Ok(Decision {
        option_id: Some(option.id.clone()),
        ..Default::default()
    })
}
