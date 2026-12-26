//! MCP servers a host adds to a session, beside the person's own.
//!
//! Codex and ACP agents take them over the connection. Claude and pi read
//! them from a file ([`McpServersFile`]), because the other way in is the
//! command line, which other programs can read.

use std::{collections::HashSet, fmt, time::Duration};

use serde_json::{Map, Value, json};

use super::DriverKind;

/// Agents keep limits in JavaScript timers, which fire at once beyond this.
const LONGEST: Duration = Duration::from_millis(i32::MAX as u64);
/// Claude ignores a shorter limit.
const SHORTEST: Duration = Duration::from_secs(1);
/// Model providers limit a tool's whole name (`mcp__<server>__<tool>`), some
/// to 64 characters.
const LONGEST_NAME: usize = 32;
/// Names Claude keeps for itself: it drops a host's server that has one.
const RESERVED: [&str; 5] = [
    "__proto__",
    "claude-in-chrome",
    "computer-use",
    "ide",
    "workspace",
];

/// An MCP server the agent starts as a local program that speaks MCP on its
/// stdin and stdout.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct HostMcpServer {
    /// Up to 32 letters, digits, `-` and `_`: agents build the tools' names
    /// from it. Pick one the person is unlikely to use. When they have a
    /// server of this name, Codex and pi get yours as `<name>-2` and the
    /// session says so; Claude uses yours in place of theirs; an ACP agent
    /// decides for itself.
    pub name: String,
    /// The program's absolute path. An agent would look for any other in the
    /// folder it works in, where anyone's code may be.
    pub command: String,
    pub args: Vec<String>,
    /// Variables for the server, passed on exactly as given. They are put in
    /// neither the agent's own environment nor a command line. The agent runs
    /// as the same person, though, and can find them if it looks: give a
    /// server a credential that is worth no more than the agent's own access.
    /// For Codex and ACP agents they are in the frames written to the agent
    /// ([`Effect::Write`](super::Effect::Write)), so do not log those.
    pub env: Vec<(String, String)>,
    /// How long the server may take to start. Only Codex takes a limit for
    /// one server; the others use their own.
    pub start_timeout: Option<Duration>,
    /// How long one tool call may take. Claude, Codex and pi take it, and for
    /// pi it also covers each request made to start the server. ACP has no
    /// such field. Set it if a call can take long: pi's own limit is 60
    /// seconds.
    pub call_timeout: Option<Duration>,
}

/// Leaves out the variables' values and the arguments, which may be secret.
impl fmt::Debug for HostMcpServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let env: Vec<&str> = self
            .env
            .iter()
            .map(|(name, _)| before_equals(name))
            .collect();
        f.debug_struct("HostMcpServer")
            .field("name", &self.name)
            .field("command", &self.command)
            .field("env", &env)
            .field("start_timeout", &self.start_timeout)
            .field("call_timeout", &self.call_timeout)
            .finish_non_exhaustive()
    }
}

/// Why a server cannot be given to every agent. Never holds a value.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum McpServerError {
    #[error("{0:?} is not a server name: use 1 to 32 letters, digits, \"-\" and \"_\"")]
    InvalidName(String),
    #[error("Claude Code keeps the server name {0:?} for itself")]
    ReservedName(String),
    /// Agents read `-` as `_` in a tool's name.
    #[error("the servers {0:?} and {1:?} would give their tools the same names")]
    SameName(String, String),
    #[error("the server {0:?} needs its command as an absolute path")]
    CommandNotAbsolute(String),
    /// The name is empty, set twice, or holds a character it cannot. What
    /// follows a `=` in it is left out: it may be the value.
    #[error("the server {server:?} has a variable that cannot be set: {variable:?}")]
    InvalidVariable { server: String, variable: String },
    /// Claude replaces `${NAME}` anywhere and pi a leading `~` in the command
    /// and arguments, with no way to write either literally. No program can
    /// be given a NUL.
    #[error(
        "the server {server:?} has text in {part} that some agent would not pass on as written: \"${{\", a leading \"~\" or a NUL"
    )]
    NotLiteral { server: String, part: String },
    #[error("the server {0:?} has a time limit under 1 second or over 24 days")]
    InvalidTimeout(String),
}

/// Servers every agent can be given: checked when made, so opening a session
/// never leaves one out.
///
/// Whether one then starts is the agent's to say: Claude, Codex and pi report
/// it in [`SessionInfo::mcp_servers`](super::SessionInfo::mcp_servers). There,
/// treat a missing server as one that failed. The person or their
/// administrator can also turn a server off in the agent's own settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpServers {
    servers: Vec<HostMcpServer>,
    file: Option<String>,
}

impl McpServers {
    pub fn new(servers: Vec<HostMcpServer>) -> Result<Self, McpServerError> {
        for (at, server) in servers.iter().enumerate() {
            check(server)?;
            if let Some(other) = servers[..at]
                .iter()
                .find(|other| plain(&other.name) == plain(&server.name))
            {
                return Err(McpServerError::SameName(
                    other.name.clone(),
                    server.name.clone(),
                ));
            }
        }
        Ok(Self {
            servers,
            file: None,
        })
    }

    /// The same servers, once their [`McpServersFile`] is at `path`.
    pub fn written_to(mut self, path: impl Into<String>) -> Self {
        self.file = Some(path.into());
        self
    }

    pub fn as_slice(&self) -> &[HostMcpServer] {
        &self.servers
    }

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }

    /// The file for the agent's command line. None is named without servers.
    pub(super) fn file(&self) -> Option<&str> {
        self.file.as_deref().filter(|_| !self.is_empty())
    }

    /// Why a session cannot open with these servers.
    pub(super) fn refused(&self, kind: DriverKind) -> Option<String> {
        (self.file.is_none() && kind.mcp_servers_file(self).is_some()).then(|| {
            "The app's MCP servers were not written to a file for this agent, so the session was not opened.".into()
        })
    }

    /// Give each server whose name the person already uses a free one. Codex
    /// would merge the two into one server that is neither.
    pub(super) fn avoid(&mut self, persons: &[&str]) -> Vec<(String, String)> {
        let persons: HashSet<String> = persons.iter().map(|name| plain(name)).collect();
        let mut taken = persons.clone();
        taken.extend(self.servers.iter().map(|server| plain(&server.name)));
        let mut renamed = Vec::new();
        for server in &mut self.servers {
            if !persons.contains(&plain(&server.name)) {
                continue;
            }
            let free = (2..)
                .map(|n| format!("{}-{n}", server.name))
                .find(|name| taken.insert(plain(name)))
                .expect("numbers do not run out");
            renamed.push((std::mem::replace(&mut server.name, free.clone()), free));
        }
        renamed
    }

    /// As config overrides of one Codex thread. Each server is a key of its
    /// own, so the person's others in `config.toml` stay.
    pub(super) fn codex_config(&self) -> Option<Value> {
        let config: Map<String, Value> = self
            .servers
            .iter()
            .map(|server| {
                let mut entry = json!({
                    "command": server.command, "args": server.args,
                    "env": env(server, str::to_owned), "enabled": true,
                });
                if let Some(limit) = server.start_timeout {
                    entry["startup_timeout_sec"] = limit.as_secs_f64().into();
                }
                if let Some(limit) = server.call_timeout {
                    entry["tool_timeout_sec"] = limit.as_secs_f64().into();
                }
                (format!("mcp_servers.{}", server.name), entry)
            })
            .collect();
        (!config.is_empty()).then(|| config.into())
    }

    /// As the `mcpServers` of ACP's session requests.
    pub(super) fn acp(&self) -> Vec<Value> {
        self.servers
            .iter()
            .map(|server| {
                let env: Vec<Value> = server
                    .env
                    .iter()
                    .map(|(name, value)| json!({"name": name, "value": value}))
                    .collect();
                json!({
                    "name": server.name, "command": server.command,
                    "args": server.args, "env": env,
                })
            })
            .collect()
    }

    /// What `claude --mcp-config` reads.
    fn claude_file(&self) -> String {
        let servers: Map<String, Value> = self
            .servers
            .iter()
            .map(|server| {
                let mut entry = json!({
                    "type": "stdio", "command": server.command, "args": server.args,
                    "env": env(server, str::to_owned),
                });
                if let Some(limit) = server.call_timeout {
                    entry["timeout"] = (limit.as_millis() as u64).into();
                }
                (server.name.clone(), entry)
            })
            .collect();
        json!({"mcpServers": servers}).to_string()
    }

    /// An extension that registers the servers with pi's own MCP support.
    fn pi_file(&self) -> String {
        let servers: Vec<Value> = self
            .servers
            .iter()
            .map(|server| {
                let mut entry = json!({
                    "command": server.command, "args": server.args,
                    "env": env(server, pi_literal),
                    // Otherwise the model must search for the tools first.
                    "exposure": "direct",
                });
                if let Some(limit) = server.call_timeout {
                    entry["timeout"] = limit.as_secs_f64().into();
                }
                json!([server.name, entry])
            })
            .collect();
        // Parsed rather than written as code, where a variable named
        // `__proto__` would vanish.
        const NONE: &str = r#"JSON.parse("[]")"#;
        let extension = include_str!("pi/mcp_servers.ts");
        debug_assert_eq!(extension.matches(NONE).count(), 1);
        let text = Value::from(Value::from(servers).to_string());
        extension.replacen(NONE, &format!("JSON.parse({text})"), 1)
    }
}

/// Servers in the form an agent reads from a file.
///
/// It holds the variables' values. So the host writes it anew for each launch,
/// outside the folder the agent works in and where only the person can read it
/// (on Unix, mode 0600 from the moment it is created). It tells the servers
/// with [`McpServers::written_to`], and deletes the file once the agent has
/// exited, not before: pi reads it again on `/reload`.
#[derive(Clone, PartialEq, Eq)]
pub struct McpServersFile {
    /// What the file's name must end in, without the dot.
    pub extension: &'static str,
    pub contents: String,
}

impl fmt::Debug for McpServersFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpServersFile")
            .field("extension", &self.extension)
            .finish_non_exhaustive()
    }
}

impl DriverKind {
    /// The file this agent needs in order to be given `servers`, or `None`
    /// when it takes them over the connection or there are none.
    pub fn mcp_servers_file(self, servers: &McpServers) -> Option<McpServersFile> {
        if servers.is_empty() {
            return None;
        }
        let (extension, contents) = match self {
            Self::Claude => ("json", servers.claude_file()),
            Self::Pi => ("ts", servers.pi_file()),
            Self::Codex | Self::Acp => return None,
        };
        Some(McpServersFile {
            extension,
            contents,
        })
    }
}

/// What the person is told of a server that got a free name.
pub(super) fn renamed(from: &str, to: &str) -> String {
    format!("You have an MCP server named {from}, so the app's is named {to} in this chat.")
}

fn check(server: &HostMcpServer) -> Result<(), McpServerError> {
    let name = &server.name;
    let allowed = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
    if name.is_empty() || name.len() > LONGEST_NAME || !name.bytes().all(allowed) {
        return Err(McpServerError::InvalidName(name.clone()));
    }
    if RESERVED
        .iter()
        .any(|reserved| plain(reserved) == plain(name))
    {
        return Err(McpServerError::ReservedName(name.clone()));
    }
    let not_literal = |part: &str| McpServerError::NotLiteral {
        server: name.clone(),
        part: part.to_owned(),
    };
    let rewritten = |text: &str| text.contains("${") || text.contains('\0');
    let home = |text: &str| text == "~" || text.starts_with("~/") || text.starts_with("~\\");
    if rewritten(&server.command) || home(&server.command) {
        return Err(not_literal("its command"));
    }
    if !is_absolute(&server.command) {
        return Err(McpServerError::CommandNotAbsolute(name.clone()));
    }
    if server.args.iter().any(|arg| rewritten(arg) || home(arg)) {
        return Err(not_literal("an argument"));
    }
    for (at, (variable, value)) in server.env.iter().enumerate() {
        if variable.is_empty()
            || variable.contains(['=', '\0', '$'])
            // Windows reads `Path` and `PATH` as one.
            || server.env[..at]
                .iter()
                .any(|(other, _)| other.eq_ignore_ascii_case(variable))
        {
            return Err(McpServerError::InvalidVariable {
                server: name.clone(),
                variable: before_equals(variable).to_owned(),
            });
        }
        if rewritten(value) {
            return Err(not_literal(&format!("the variable {variable:?}")));
        }
    }
    let limits = [server.start_timeout, server.call_timeout];
    if limits
        .into_iter()
        .flatten()
        .any(|limit| !(SHORTEST..=LONGEST).contains(&limit))
    {
        return Err(McpServerError::InvalidTimeout(name.clone()));
    }
    Ok(())
}

/// A server's name as agents compare it and write it in a tool's name.
fn plain(name: &str) -> String {
    name.replace('-', "_")
}

fn before_equals(variable: &str) -> &str {
    variable.split('=').next().unwrap_or_default()
}

/// Absolute on Unix or Windows, whichever this runs on.
fn is_absolute(path: &str) -> bool {
    let drive =
        matches!(path.as_bytes(), [letter, b':', b'/' | b'\\', ..] if letter.is_ascii_alphabetic());
    drive || path.starts_with('/') || path.starts_with("\\\\")
}

fn env(server: &HostMcpServer, write: impl Fn(&str) -> String) -> Map<String, Value> {
    server
        .env
        .iter()
        .map(|(name, value)| (name.clone(), write(value).into()))
        .collect()
}

/// pi fills in `$NAME` and runs a value that starts with `!`. It reads `$$`
/// and `$!` as the plain characters.
fn pi_literal(value: &str) -> String {
    let escaped = value.replace('$', "$$");
    match escaped.strip_prefix('!') {
        Some(rest) => format!("$!{rest}"),
        None => escaped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> HostMcpServer {
        HostMcpServer {
            name: "host".into(),
            command: "/bin/host".into(),
            args: vec!["mcp".into()],
            env: vec![("KEY".into(), "s3cret".into())],
            start_timeout: Some(Duration::from_secs(30)),
            call_timeout: Some(Duration::from_millis(90_500)),
        }
    }

    fn servers(server: HostMcpServer) -> McpServers {
        McpServers::new(vec![server]).unwrap()
    }

    fn refusal(change: impl FnOnce(&mut HostMcpServer)) -> String {
        let mut server = server();
        change(&mut server);
        let error = McpServers::new(vec![server]).unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("s3cret"), "{shown}");
        shown
    }

    #[test]
    fn given_a_server_some_agent_would_change_or_drop_should_refuse_it() {
        for name in ["", "a b", "a.b", &"x".repeat(33)] {
            assert!(refusal(|s| s.name = name.into()).contains("InvalidName"));
        }
        for name in RESERVED.into_iter().chain(["computer_use"]) {
            assert!(refusal(|s| s.name = name.into()).contains("ReservedName"));
        }
        for command in ["", " ", "host", "bin/host", "./host", r"bin\host", "C:host"] {
            let shown = refusal(|s| s.command = command.into());
            assert!(shown.contains("CommandNotAbsolute"), "{command}: {shown}");
        }
        for text in ["~", "~/x", r"~\x", "/a/${HOME}", "/a\0"] {
            assert!(refusal(|s| s.command = text.into()).contains("NotLiteral"));
            assert!(refusal(|s| s.args = vec![text.into()]).contains("NotLiteral"));
        }
        for value in ["s3cret${HOME}", "s3cret\0"] {
            let shown = refusal(|s| s.env = vec![("A".into(), value.into())]);
            assert!(shown.contains("NotLiteral"), "{shown}");
        }
        for env in [
            vec![("", "s3cret")],
            vec![("A=s3cret", "")],
            vec![("A$", "s3cret")],
            vec![("Path", "s3cret"), ("PATH", "s3cret")],
        ] {
            let env = env.into_iter().map(|(k, v)| (k.into(), v.into()));
            assert!(refusal(|s| s.env = env.collect()).contains("InvalidVariable"));
        }
        for limit in [Duration::from_millis(999), Duration::from_secs(3_000_000)] {
            assert!(refusal(|s| s.call_timeout = Some(limit)).contains("InvalidTimeout"));
            assert!(refusal(|s| s.start_timeout = Some(limit)).contains("InvalidTimeout"));
        }
    }

    #[test]
    fn given_what_every_agent_passes_on_should_accept_it() {
        for command in [
            "/bin/host",
            r"C:\Program Files\host.exe",
            "c:/host.exe",
            r"\\pc\host",
        ] {
            let accepted = HostMcpServer {
                command: command.into(),
                args: vec!["a~".into(), "$HOME".into(), "!x".into(), String::new()],
                env: vec![("A".into(), "~/x $HOME !".into())],
                ..server()
            };
            assert!(McpServers::new(vec![accepted]).is_ok(), "{command}");
        }
    }

    #[test]
    fn given_names_the_person_uses_should_take_free_ones() {
        let named = |name: &str| HostMcpServer {
            name: name.into(),
            ..server()
        };
        let mut servers =
            McpServers::new(vec![named("my-host"), named("my-host-3"), named("other")]).unwrap();
        let renamed = servers.avoid(&["my_host", "my-host-2", "another"]);
        assert_eq!(renamed, [("my-host".into(), "my-host-4".into())]);
        let names: Vec<_> = servers.as_slice().iter().map(|s| &s.name).collect();
        assert_eq!(names, ["my-host-4", "my-host-3", "other"]);
        assert!(servers.avoid(&["another"]).is_empty());
    }

    #[test]
    fn given_no_servers_should_not_name_a_file_left_from_before() {
        assert_eq!(McpServers::default().written_to("/old.json").file(), None);
        let some = servers(server()).written_to("/new.json");
        assert_eq!(some.file(), Some("/new.json"));
    }

    #[test]
    fn given_names_whose_tools_would_clash_should_refuse_them() {
        let named = |name: &str| HostMcpServer {
            name: name.into(),
            ..server()
        };
        assert_eq!(
            McpServers::new(vec![named("a-b"), named("c"), named("a_b")]),
            Err(McpServerError::SameName("a-b".into(), "a_b".into()))
        );
    }

    #[test]
    fn given_a_secret_should_keep_it_out_of_debug_output() {
        let servers = servers(HostMcpServer {
            args: vec!["--token=s3cret".into()],
            ..server()
        });
        let file = DriverKind::Claude.mcp_servers_file(&servers).unwrap();
        assert!(file.contents.contains("s3cret"));
        let shown = format!("{servers:?} {file:?}");
        assert!(
            shown.contains("KEY") && !shown.contains("s3cret"),
            "{shown}"
        );
    }

    #[test]
    fn given_claude_should_write_its_config_file() {
        let file = DriverKind::Claude
            .mcp_servers_file(&servers(server()))
            .unwrap();
        assert_eq!(file.extension, "json");
        assert_eq!(
            serde_json::from_str::<Value>(&file.contents).unwrap(),
            json!({"mcpServers": {"host": {
                "type": "stdio", "command": "/bin/host", "args": ["mcp"],
                "env": {"KEY": "s3cret"}, "timeout": 90_500,
            }}})
        );
    }

    #[test]
    fn given_pi_should_write_an_extension_with_every_value_literal() {
        let file = DriverKind::Pi
            .mcp_servers_file(&servers(HostMcpServer {
                env: vec![
                    ("A".into(), "!rm $HOME $$".into()),
                    ("B".into(), "a!b \"\\\n".into()),
                    ("__proto__".into(), "c".into()),
                ],
                ..server()
            }))
            .unwrap();
        assert_eq!(file.extension, "ts");
        let list = file
            .contents
            .lines()
            .find_map(|line| line.strip_prefix("const servers: [string, unknown][] = JSON.parse("))
            .and_then(|line| line.strip_suffix(");"))
            .unwrap();
        let list: String = serde_json::from_str(list).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&list).unwrap(),
            json!([["host", {
                "command": "/bin/host", "args": ["mcp"], "exposure": "direct",
                "env": {"A": "$!rm $$HOME $$$$", "B": "a!b \"\\\n", "__proto__": "c"}, "timeout": 90.5,
            }]])
        );
    }

    #[test]
    fn given_an_agent_that_needs_no_file_should_ask_for_none() {
        let some = servers(server());
        assert_eq!(DriverKind::Codex.mcp_servers_file(&some), None);
        assert_eq!(DriverKind::Acp.mcp_servers_file(&some), None);
        let none = McpServers::default();
        assert_eq!(DriverKind::Claude.mcp_servers_file(&none), None);
        assert_eq!(DriverKind::Pi.mcp_servers_file(&none), None);
    }
}
