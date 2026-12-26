//! MCP servers a host adds to a session, beside the person's own.
//!
//! Codex and ACP agents take them over the connection. Claude and pi read
//! them from a file ([`McpServersFile`]), because the other way in is the
//! command line, which other programs can read.

use std::{fmt, time::Duration};

use serde_json::{Map, Value, json};

use super::DriverKind;

/// Agents keep limits in JavaScript timers, which fire at once beyond this.
const LONGEST: Duration = Duration::from_millis(i32::MAX as u64);

/// An MCP server the agent starts as a local program that speaks MCP on its
/// stdin and stdout.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct HostMcpServer {
    /// Letters, digits, `-` and `_`: agents build the tools' names from it.
    /// Pick one the person is unlikely to use. When they have a server of
    /// this name, Claude and Codex use the host's and pi uses theirs; an ACP
    /// agent decides for itself.
    pub name: String,
    /// The program, as an absolute path.
    pub command: String,
    pub args: Vec<String>,
    /// Variables for the server, passed on exactly as given. They reach the
    /// server only: not the agent's own environment, nor any command line.
    pub env: Vec<(String, String)>,
    /// How long the server may take to start. Only Codex takes a limit for
    /// one server (10 seconds without it); the others use their own.
    pub start_timeout: Option<Duration>,
    /// How long one tool call may take. Claude, Codex and pi take it; without
    /// it Codex and pi stop a call after 60 seconds. ACP has no such field.
    pub call_timeout: Option<Duration>,
}

/// Leaves out the variables' values and the arguments, which may be secret.
impl fmt::Debug for HostMcpServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let env: Vec<&str> = self.env.iter().map(|(name, _)| name.as_str()).collect();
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
pub enum McpServerError {
    #[error("{0:?} is not a server name: use letters, digits, \"-\" and \"_\"")]
    InvalidName(String),
    /// Agents read `-` as `_` in a tool's name.
    #[error("the servers {0:?} and {1:?} would give their tools the same names")]
    SameName(String, String),
    #[error("the server {0:?} has no command")]
    NoCommand(String),
    #[error("the server {server:?} has a variable that cannot be set: {variable:?}")]
    InvalidVariable { server: String, variable: String },
    /// Claude replaces `${NAME}` with a variable of its own and has no way to
    /// write it literally.
    #[error("the server {server:?} has \"${{\" in {part}, which Claude Code would replace")]
    Expands { server: String, part: String },
    #[error("the server {0:?} has a time limit under 1 ms or over 24 days")]
    InvalidTimeout(String),
}

/// Servers every agent can be given: checked when made, so opening a session
/// never has to leave one out.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpServers(Vec<HostMcpServer>);

impl McpServers {
    pub fn new(servers: Vec<HostMcpServer>) -> Result<Self, McpServerError> {
        for (at, server) in servers.iter().enumerate() {
            check(server)?;
            let tools = server.name.replace('-', "_");
            if let Some(other) = servers[..at]
                .iter()
                .find(|other| other.name.replace('-', "_") == tools)
            {
                return Err(McpServerError::SameName(
                    other.name.clone(),
                    server.name.clone(),
                ));
            }
        }
        Ok(Self(servers))
    }

    pub fn as_slice(&self) -> &[HostMcpServer] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// As config overrides of one Codex thread. Each server is a key of its
    /// own, so the person's others in `config.toml` stay.
    pub(super) fn codex_config(&self) -> Option<Value> {
        let config: Map<String, Value> = self
            .0
            .iter()
            .map(|server| {
                let mut entry = json!({
                    "command": server.command, "args": server.args,
                    "env": env(server, str::to_owned),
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
        self.0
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
            .0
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
            .0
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
        const EMPTY: &str = "= [];";
        let extension = include_str!("pi/mcp_servers.ts");
        debug_assert_eq!(extension.matches(EMPTY).count(), 1);
        extension.replacen(EMPTY, &format!("= {};", Value::from(servers)), 1)
    }
}

/// Servers in the form an agent reads from a file.
///
/// The host writes it before starting the agent, where only the person can
/// read it (mode 0600 from the moment it is created), since it holds the
/// variables' values. It passes the path as
/// [`OpenOptions::mcp_servers_file`](super::OpenOptions::mcp_servers_file)
/// and deletes the file once the agent has exited, not before: pi reads it
/// again on `/reload`.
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

fn check(server: &HostMcpServer) -> Result<(), McpServerError> {
    let name = &server.name;
    let allowed = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
    if name.is_empty() || !name.bytes().all(allowed) {
        return Err(McpServerError::InvalidName(name.clone()));
    }
    if server.command.trim().is_empty() {
        return Err(McpServerError::NoCommand(name.clone()));
    }
    for (at, (variable, value)) in server.env.iter().enumerate() {
        if variable.is_empty()
            || variable.contains(['=', '\0'])
            || value.contains('\0')
            || server.env[..at].iter().any(|(other, _)| other == variable)
        {
            return Err(McpServerError::InvalidVariable {
                server: name.clone(),
                variable: variable.clone(),
            });
        }
    }
    let parts = std::iter::once(("its command".to_owned(), &server.command))
        .chain(
            server
                .args
                .iter()
                .map(|arg| ("an argument".to_owned(), arg)),
        )
        .chain(server.env.iter().map(|(name, value)| (name.clone(), value)));
    for (part, text) in parts {
        if text.contains("${") {
            return Err(McpServerError::Expands {
                server: name.clone(),
                part,
            });
        }
    }
    let limits = [server.start_timeout, server.call_timeout];
    if limits
        .into_iter()
        .flatten()
        .any(|limit| limit.as_millis() == 0 || limit > LONGEST)
    {
        return Err(McpServerError::InvalidTimeout(name.clone()));
    }
    Ok(())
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

    #[test]
    fn given_a_server_no_agent_could_take_as_written_should_refuse_it() {
        let text = |text: &str| text.to_owned();
        for (change, error) in [
            (
                HostMcpServer {
                    name: "a b".into(),
                    ..server()
                },
                McpServerError::InvalidName(text("a b")),
            ),
            (
                HostMcpServer {
                    name: String::new(),
                    ..server()
                },
                McpServerError::InvalidName(String::new()),
            ),
            (
                HostMcpServer {
                    command: " ".into(),
                    ..server()
                },
                McpServerError::NoCommand(text("host")),
            ),
            (
                HostMcpServer {
                    env: vec![("A=B".into(), "s3cret".into())],
                    ..server()
                },
                McpServerError::InvalidVariable {
                    server: text("host"),
                    variable: text("A=B"),
                },
            ),
            (
                HostMcpServer {
                    env: vec![("A".into(), "1".into()), ("A".into(), "2".into())],
                    ..server()
                },
                McpServerError::InvalidVariable {
                    server: text("host"),
                    variable: text("A"),
                },
            ),
            (
                HostMcpServer {
                    env: vec![("A".into(), "x${HOME}".into())],
                    ..server()
                },
                McpServerError::Expands {
                    server: text("host"),
                    part: text("A"),
                },
            ),
            (
                HostMcpServer {
                    args: vec!["${HOME}".into()],
                    ..server()
                },
                McpServerError::Expands {
                    server: text("host"),
                    part: text("an argument"),
                },
            ),
            (
                HostMcpServer {
                    call_timeout: Some(Duration::from_micros(10)),
                    ..server()
                },
                McpServerError::InvalidTimeout(text("host")),
            ),
            (
                HostMcpServer {
                    start_timeout: Some(Duration::from_secs(3_000_000)),
                    ..server()
                },
                McpServerError::InvalidTimeout(text("host")),
            ),
        ] {
            assert_eq!(McpServers::new(vec![change]), Err(error));
        }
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
        let servers = servers(server());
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
                    ("B".into(), "a!b".into()),
                ],
                ..server()
            }))
            .unwrap();
        assert_eq!(file.extension, "ts");
        let list = file
            .contents
            .lines()
            .find_map(|line| line.strip_prefix("const servers: [string, unknown][] = "))
            .and_then(|line| line.strip_suffix(';'))
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(list).unwrap(),
            json!([["host", {
                "command": "/bin/host", "args": ["mcp"], "exposure": "direct",
                "env": {"A": "$!rm $$HOME $$$$", "B": "a!b"}, "timeout": 90.5,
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
