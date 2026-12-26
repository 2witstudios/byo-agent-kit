//! A host's say over each tool call, before the agent makes it.

use std::sync::Arc;

use serde_json::Value;

use super::{DriverKind, OpenOptions};

/// A tool call the agent is about to make, or a shell command a skill or
/// slash command brings along (`tool` is `Bash`).
#[derive(Debug, Clone, Copy)]
pub struct GatedCall<'a> {
    /// The tool's name in the agent's own words, such as `Bash` or
    /// `mcp__github__list_issues`.
    pub tool: &'a str,
    pub input: &'a Value,
    /// The folder the agent is in, which its commands may have changed.
    pub cwd: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateAnswer {
    /// Without asking the person. Their own rules can still refuse it.
    Allow,
    /// The agent is told why.
    Refuse(String),
    /// As the agent's own rules have it. What they would ask the person
    /// about is refused.
    Rules,
}

type Decide = dyn Fn(GatedCall<'_>) -> GateAnswer + Send + Sync;

/// Asked before every tool call, sub-agents' too, whatever the person's rules
/// allow. A session with one cannot change its permission mode, asks the
/// person nothing but the agent's own questions, and takes no settings, hooks,
/// skills or MCP servers from the project's folder: those could change what
/// the agent runs. Its instructions (`CLAUDE.md`) are left out with them, so a
/// host that wants them read says so.
///
/// Claude puts the contents of a file that a message mentions (`@path`) into
/// it without a tool call. In such a session it does so, and takes a message
/// for a command, only when the message's `sender` is [`SenderSource::Ui`] or
/// [`SenderSource::Cli`].
///
/// [`SenderSource::Ui`]: super::SenderSource::Ui
/// [`SenderSource::Cli`]: super::SenderSource::Cli
///
/// Only Claude Code, from [`ToolGate::MIN_CLAUDE`], can be held to one. Every
/// other session does not open.
#[derive(Clone)]
pub struct ToolGate {
    decide: Arc<Decide>,
    person_servers: bool,
}

impl std::fmt::Debug for ToolGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolGate")
            .field("person_servers", &self.person_servers)
            .finish_non_exhaustive()
    }
}

impl ToolGate {
    /// The oldest version known to ask for every call, a skill's own commands
    /// among them.
    pub const MIN_CLAUDE: &'static str = "2.1.358";

    /// `decide` holds up the agent, so it should be quick.
    pub fn new(decide: impl Fn(GatedCall<'_>) -> GateAnswer + Send + Sync + 'static) -> Self {
        Self {
            decide: Arc::new(decide),
            person_servers: false,
        }
    }

    /// Start the person's own MCP servers too. Without this the session has
    /// the host's alone.
    pub fn with_person_servers(mut self) -> Self {
        self.person_servers = true;
        self
    }

    pub(super) fn has_person_servers(&self) -> bool {
        self.person_servers
    }

    pub(super) fn ask(&self, call: GatedCall<'_>) -> GateAnswer {
        (self.decide)(call)
    }

    /// Why a session of `kind` can't open with the gate in `options`.
    pub(super) fn refused(kind: DriverKind, options: &OpenOptions) -> Option<String> {
        options.tool_gate.as_ref()?;
        if kind != DriverKind::Claude {
            return Some(
                "This agent can't be held to a list of allowed tools, so the session was not opened."
                    .into(),
            );
        }
        let version = options.agent_version.as_deref();
        let known = version.and_then(super::version_parts);
        (known < super::version_parts(Self::MIN_CLAUDE)).then(|| {
            format!(
                "Claude Code can be held to a list of allowed tools from version {}, and this is {}, so the session was not opened. Update Claude Code.",
                Self::MIN_CLAUDE,
                version.unwrap_or("unknown"),
            )
        })
    }
}
