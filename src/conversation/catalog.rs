//! The coding agents this package can drive, and how to start each.
//!
//! A host reads this instead of keeping its own list: which program to look
//! for, how to start it, and what to tell someone who is not signed in.

use serde::Serialize;

use super::DriverKind;

/// How far an agent has been checked with this package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Checked {
    /// Whole conversations with the real program: replies, tools, approvals.
    Conversation,
    /// The real program, set to use a stand-in for its model, took a message
    /// and replied, and was asked for a session title. Its tools and approvals
    /// follow its documentation.
    Reply,
    /// The real program answered the opening handshake while signed out.
    /// Its conversations follow its documentation, not a recording.
    Handshake,
    /// Only its documented command. Nothing was run.
    Documented,
}

/// One agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct AgentInfo {
    /// The agent type a host saves, such as `gemini`.
    pub id: &'static str,
    /// What people call it.
    pub name: &'static str,
    pub driver: DriverKind,
    /// The names its program is installed under, likeliest first.
    pub programs: &'static [&'static str],
    /// The arguments that put the program into its structured mode.
    /// [`Driver::launch_args`](super::Driver::launch_args) go after them.
    pub protocol_args: &'static [&'static str],
    /// What a person runs in a terminal to sign in. Absent where it depends
    /// on their provider.
    pub login: Option<&'static str>,
    pub docs: &'static str,
    pub checked: Checked,
    /// The version it was checked with.
    pub version: Option<&'static str>,
    /// The oldest version this package can drive, where one is known.
    pub min_version: Option<&'static str>,
    /// The ACP session mode in which the agent asks before it edits a file
    /// or runs a command, read from its source. Without one,
    /// [`PermissionMode::Ask`](super::PermissionMode::Ask) is refused: the
    /// agent may act without asking. Always absent for agents with a driver
    /// of their own, which sets this itself.
    pub ask_mode: Option<&'static str>,
    /// The same for [`PermissionMode::AcceptEdits`](super::PermissionMode::AcceptEdits):
    /// edits run, commands are asked about.
    pub accept_edits_mode: Option<&'static str>,
    /// The arguments that delete a saved session from the command line, for
    /// an agent that does not offer it over ACP. Use
    /// [`delete_session`](Self::delete_session), which adds the session.
    pub delete_args: Option<&'static [&'static str]>,
}

impl AgentInfo {
    /// The arguments that make the program delete the saved session
    /// `session_id` and no other. Run it without
    /// [`protocol_args`](Self::protocol_args), in the folder the session ran
    /// in (Gemini looks nowhere else) and once the process that had the
    /// session has ended.
    ///
    /// The program may exit with success when it found no such session, as
    /// Gemini does, so that alone does not say it is gone.
    ///
    /// None where no such command is known, and for an ID it could take for
    /// something else: Gemini reads a number as a place in its list, and any
    /// program reads a leading `-` as an option.
    pub fn delete_session(&self, session_id: &str) -> Option<Vec<String>> {
        let args = self.delete_args?;
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
        let exact = session_id.starts_with(|c: char| c.is_ascii_alphanumeric())
            && session_id.chars().all(plain)
            && session_id.contains(|c: char| !c.is_ascii_digit());
        exact.then(|| {
            args.iter()
                .copied()
                .chain([session_id])
                .map(str::to_owned)
                .collect()
        })
    }

    /// What to tell the person when `version` is too old to drive. None
    /// when it is new enough, or either version is not known.
    pub fn outdated(&self, version: &str) -> Option<String> {
        let needed = self.min_version?;
        (super::version_parts(version)? < super::version_parts(needed)?).then(|| {
            format!(
                "{} {version} is too old. Update it to {needed} or later.",
                self.name
            )
        })
    }

    const fn asks(mut self, ask: &'static str, accept_edits: Option<&'static str>) -> Self {
        self.ask_mode = Some(ask);
        self.accept_edits_mode = accept_edits;
        self
    }

    const fn deletes(mut self, args: &'static [&'static str]) -> Self {
        self.delete_args = Some(args);
        self
    }

    const fn since(mut self, version: &'static str) -> Self {
        self.min_version = Some(version);
        self
    }
}

const fn acp(
    id: &'static str,
    name: &'static str,
    programs: &'static [&'static str],
    protocol_args: &'static [&'static str],
    login: Option<&'static str>,
    docs: &'static str,
    checked: (Checked, Option<&'static str>),
) -> AgentInfo {
    AgentInfo {
        id,
        name,
        driver: DriverKind::Acp,
        programs,
        protocol_args,
        login,
        docs,
        checked: checked.0,
        version: checked.1,
        min_version: None,
        ask_mode: None,
        accept_edits_mode: None,
        delete_args: None,
    }
}

const fn reply(version: &'static str) -> (Checked, Option<&'static str>) {
    (Checked::Reply, Some(version))
}

const fn handshake(version: &'static str) -> (Checked, Option<&'static str>) {
    (Checked::Handshake, Some(version))
}

/// Every agent with a known command.
pub const AGENTS: &[AgentInfo] = &[
    AgentInfo {
        id: "claude",
        name: "Claude Code",
        driver: DriverKind::Claude,
        programs: &["claude"],
        protocol_args: &[],
        login: Some("claude auth login"),
        docs: "https://code.claude.com/docs",
        checked: Checked::Conversation,
        version: None,
        min_version: None,
        ask_mode: None,
        accept_edits_mode: None,
        delete_args: None,
    },
    AgentInfo {
        id: "codex",
        name: "Codex",
        driver: DriverKind::Codex,
        programs: &["codex"],
        protocol_args: &["app-server"],
        login: Some("codex login"),
        docs: "https://developers.openai.com/codex/cli",
        checked: Checked::Conversation,
        version: None,
        min_version: None,
        ask_mode: None,
        accept_edits_mode: None,
        delete_args: None,
    },
    acp(
        "opencode",
        "OpenCode",
        &["opencode"],
        &["acp"],
        Some("opencode auth login"),
        "https://opencode.ai/docs/cli/acp/",
        (Checked::Conversation, Some("2.1.3")),
    )
    .deletes(&["session", "delete"]),
    AgentInfo {
        id: "pi",
        name: "pi",
        driver: DriverKind::Pi,
        programs: &["pi"],
        protocol_args: &["--mode", "rpc"],
        login: None,
        docs: "https://github.com/earendil-works/pi",
        checked: Checked::Conversation,
        version: Some("1.1.0"),
        // The first to say whether a prompt starts a run (`disposition`).
        min_version: Some("0.99.0"),
        ask_mode: None,
        accept_edits_mode: None,
        delete_args: None,
    },
    acp(
        "antigravity",
        "Antigravity",
        &["agy", "antigravity"],
        &["acp"],
        Some("agy acp --login"),
        "https://antigravity.google/docs/ide/extensions",
        handshake("1.6.4"),
    ),
    acp(
        "minimax",
        "MiniMax Code",
        &["mcode"],
        &["acp"],
        Some("mcode login"),
        "https://agent.minimax.io",
        handshake("0.9.2"),
    ),
    acp(
        "cursor",
        "Cursor",
        &["cursor-agent", "agent"],
        &["acp"],
        Some("cursor-agent login"),
        "https://cursor.com/docs/cli/acp",
        handshake("2026.12.23"),
    ),
    acp(
        "copilot",
        "GitHub Copilot",
        &["copilot"],
        &["--acp"],
        Some("copilot login"),
        "https://github.com/github/copilot-cli",
        reply("1.0.129"),
    ),
    acp(
        "grok",
        "Grok Build",
        &["grok"],
        &["agent", "stdio"],
        Some("grok login"),
        "https://x.ai/cli",
        handshake("1.0.118"),
    ),
    acp(
        "gemini",
        "Gemini CLI",
        &["gemini"],
        &["--acp"],
        Some("gemini"),
        "https://github.com/google-gemini/gemini-cli",
        reply("0.74.1"),
    )
    .deletes(&["--delete-session"])
    // `--acp` was `--experimental-acp` before.
    .since("0.33.0")
    .asks("default", Some("autoEdit")),
    acp(
        "kimi",
        "Kimi Code",
        &["kimi"],
        &["acp"],
        Some("kimi login"),
        "https://github.com/MoonshotAI/kimi-code",
        reply("2.11.0"),
    )
    .asks("default", None),
    acp(
        "qwen",
        "Qwen Code",
        &["qwen"],
        &["--acp"],
        Some("qwen"),
        "https://github.com/QwenLM/qwen-code",
        reply("0.31.0"),
    )
    .asks("default", Some("auto-edit")),
    acp(
        "droid",
        "Droid",
        &["droid"],
        &["exec", "--output-format", "acp-daemon"],
        Some("droid"),
        "https://factory.ai/product/cli",
        handshake("1.41.0"),
    ),
    acp(
        "kilo",
        "Kilo Code",
        &["kilo"],
        &["acp"],
        Some("kilo auth login"),
        "https://github.com/Kilo-Org/kilocode",
        reply("7.11.3"),
    )
    .deletes(&["session", "delete"]),
    acp(
        "qoder",
        "Qoder",
        &["qodercli"],
        &["--acp"],
        Some("qodercli"),
        "https://qoder.com",
        handshake("1.2.4"),
    ),
    acp(
        "auggie",
        "Auggie",
        &["auggie"],
        &["--acp"],
        Some("auggie auth login"),
        "https://github.com/augmentcode/auggie",
        handshake("1.3.1"),
    ),
    acp(
        "goose",
        "Goose",
        &["goose"],
        &["acp"],
        Some("goose configure"),
        "https://github.com/block/goose",
        reply("1.64.0"),
    )
    // Without this it runs everything: its own default is `auto`.
    .asks("approve", None),
    acp(
        "kiro",
        "Kiro",
        &["kiro-cli"],
        &["acp"],
        Some("kiro-cli login"),
        "https://github.com/kirodotdev/Kiro",
        handshake("3.14.0"),
    ),
    acp(
        "cline",
        "Cline",
        &["cline"],
        &["--acp"],
        Some("cline auth"),
        "https://github.com/cline/cline",
        handshake("3.0.77"),
    ),
    acp(
        "devin",
        "Devin",
        &["devin"],
        &["acp"],
        Some("devin auth login"),
        "https://github.com/CognitionAI/devin-cli",
        handshake("3000.18.2"),
    ),
    acp(
        "vibe",
        "Mistral Vibe",
        &["vibe-acp"],
        &[],
        Some("vibe --setup"),
        "https://github.com/mistralai/mistral-vibe",
        reply("3.2.9"),
    )
    .asks("ask", Some("accept-edits")),
];

/// The agent a host saved as `id`.
pub fn agent(id: &str) -> Option<&'static AgentInfo> {
    AGENTS.iter().find(|agent| agent.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_the_catalog_should_name_each_agent_and_program_once() {
        let mut seen = std::collections::HashSet::new();
        for agent in AGENTS {
            assert!(seen.insert(agent.id), "{} is listed twice", agent.id);
            assert!(!agent.programs.is_empty(), "{}", agent.id);
            for program in agent.programs {
                assert!(
                    seen.insert(program) || *program == agent.id,
                    "{program} belongs to two agents"
                );
            }
            // A version is a claim that something was run.
            if agent.checked == Checked::Documented {
                assert_eq!(agent.version, None, "{}", agent.id);
            }
        }
    }

    #[test]
    fn given_a_version_should_refuse_only_one_known_to_be_too_old() {
        for (id, version, outdated) in [
            ("pi", "0.98.9", true),
            ("pi", "0.99.0", false),
            ("pi", "1.1.0", false),
            ("pi", "unknown", false),
            ("gemini", "0.32.1", true),
            ("gemini", "0.33.0", false),
            ("goose", "0.0.1", false),
        ] {
            let message = agent(id).unwrap().outdated(version);
            assert_eq!(message.is_some(), outdated, "{id} {version}");
        }
        let message = agent("pi").unwrap().outdated("0.80.4").unwrap();
        assert!(message.contains("0.99.0"), "{message}");
    }

    #[test]
    fn given_a_session_should_delete_that_one_or_nothing() {
        const ID: &str = "3f2c1d8a-9b7e-4c55-8a10-6f0b2d9e4c71";
        for (id, session, args) in [
            ("gemini", ID, Some(vec!["--delete-session", ID])),
            (
                "opencode",
                "ses_01Ab",
                Some(vec!["session", "delete", "ses_01Ab"]),
            ),
            (
                "kilo",
                "ses_01Ab",
                Some(vec!["session", "delete", "ses_01Ab"]),
            ),
            // A place in Gemini's list.
            ("gemini", "3", None),
            ("gemini", "", None),
            ("gemini", " 3", None),
            ("kilo", "--help", None),
            ("kilo", "ses_1 ses_2", None),
            // No command that takes an ID.
            ("copilot", ID, None),
            // Asked over ACP.
            ("qwen", ID, None),
        ] {
            let args = args.map(|args| args.into_iter().map(str::to_owned).collect());
            assert_eq!(
                agent(id).unwrap().delete_session(session),
                args,
                "{id} {session:?}"
            );
        }
    }

    #[test]
    fn given_an_agent_type_should_find_its_driver_and_arguments() {
        for (id, driver, args) in [
            ("claude", DriverKind::Claude, vec![]),
            ("codex", DriverKind::Codex, vec!["app-server"]),
            ("pi", DriverKind::Pi, vec!["--mode", "rpc"]),
            ("gemini", DriverKind::Acp, vec!["--acp"]),
            ("grok", DriverKind::Acp, vec!["agent", "stdio"]),
        ] {
            assert_eq!(DriverKind::for_agent(id), Some(driver));
            assert_eq!(DriverKind::default_protocol_args(id), args);
        }
        assert_eq!(DriverKind::for_agent("terminal"), None);
        assert!(DriverKind::default_protocol_args("terminal").is_empty());
    }
}
