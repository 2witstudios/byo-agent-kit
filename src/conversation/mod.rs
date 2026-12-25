//! The shared conversation model for structured agent protocols.
//!
//! The protocol drivers turn native frames into [Event]s.
//! [Conversation] folds those events into a [Snapshot].

pub mod acp;
mod acp_form;
pub mod action;
pub mod catalog;
pub mod claude;
pub mod codex;
pub mod driver;
pub mod input;
pub mod pi;
mod reduce;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use action::{
    ActionReply, ActionResult, ActionToken, ContextCategory, ConversationAction, ModelUsage,
    PermissionAction, ReviewTarget, SavedPermission, SessionOrigin, SessionStats, ToolUsage,
};
pub use catalog::{AGENTS, AgentInfo, Checked};
pub use driver::{
    CodexSandbox, Driver, DriverError, Effect, HostMcpServer, NativeSession, OpenOptions,
    PermissionMode, PreparedAttachment, RemoteControl, SendIds,
};
pub use input::{Attachment, Mention, Sender, SenderSource, UserMessage};
pub use reduce::Conversation;

pub const CONVERSATION_SCHEMA_VERSION: u32 = 1;
/// Maximum number of transcript items retained by the daemon.
pub const MAX_TRANSCRIPT_ITEMS: usize = 5_000;

/// Which protocol the daemon speaks to the agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum DriverKind {
    /// Claude Code's `stream-json` input/output with its control channel.
    Claude,
    /// Codex `app-server` JSON-RPC.
    Codex,
    /// Agent Client Protocol: OpenCode, Gemini, Cursor and any other ACP agent.
    Acp,
    /// pi's RPC mode.
    Pi,
}

/// The first dotted number in a version string, as comparable parts.
pub fn version_parts(text: &str) -> Option<Vec<u64>> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .find(|part| part.contains('.') && part.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .map(|part| part.split('.').filter_map(|n| n.parse().ok()).collect())
}

impl DriverKind {
    /// Create the protocol state machine with its default client identity.
    pub fn open(self, options: OpenOptions) -> Box<dyn Driver> {
        match self {
            Self::Claude => Box::new(claude::ClaudeDriver::new(options)),
            Self::Codex => Box::new(codex::CodexDriver::new(options)),
            Self::Acp => Box::new(acp::AcpDriver::new(options)),
            Self::Pi => Box::new(pi::PiDriver::new(options)),
        }
    }

    /// Whether the driver passes [`OpenOptions::mcp_servers`] on to the agent.
    /// pi has no setting for one.
    pub fn takes_mcp_servers(self) -> bool {
        match self {
            Self::Claude | Self::Codex | Self::Acp => true,
            Self::Pi => false,
        }
    }

    /// The driver an agent type uses by default, if it has one ([`AGENTS`]).
    pub fn for_agent(agent_type: &str) -> Option<Self> {
        catalog::agent(agent_type).map(|agent| agent.driver)
    }

    /// Args that put the agent's own command into its structured mode.
    pub fn default_protocol_args(agent_type: &str) -> &'static [&'static str] {
        catalog::agent(agent_type).map_or(&[], |agent| agent.protocol_args)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    Read,
    Search,
    Edit,
    Execute,
    Fetch,
    Think,
    Agent,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum FileChangeKind {
    Add,
    Modify,
    Delete,
}

/// One file touched by an edit. `diff` holds lines prefixed `+`, `-` or a space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct FileChange {
    pub path: String,
    pub kind: FileChangeKind,
    pub diff: String,
    /// The same change with line numbers, when the agent gave them. Empty
    /// when it did not; `diff` is always there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hunks: Vec<Hunk>,
    /// What the agent's language servers reported for the file after this
    /// change (OpenCode's post-edit LSP diagnostics). Empty when none were.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Info,
    Hint,
}

/// One problem a language server found in a file. Lines and columns start at 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Diagnostic {
    pub severity: DiagnosticSeverity,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub line: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub column: Option<u32>,
    /// The server or tool that reported it, such as `rust-analyzer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub source: Option<String>,
}

/// One contiguous part of a file change, as a unified diff's `@@ -old_start,old_lines
/// +new_start,new_lines @@` header says. `lines` are prefixed `+`, `-` or a
/// space; line numbers start at 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Hunk {
    pub old_start: u32,
    pub old_lines: u32,
    pub new_start: u32,
    pub new_lines: u32,
    pub lines: Vec<String>,
}

/// One page a web search found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct WebResult {
    pub title: String,
    pub url: String,
    /// A short excerpt of the page, when the agent gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub snippet: Option<String>,
}

/// Live progress of a subagent while it works (Claude `task_progress`,
/// OpenCode child-session updates). Every field is what the agent last said.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SubagentProgress {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tool_uses: Option<u32>,
    /// The tool it ran last, such as `Grep`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub last_tool: Option<String>,
    /// A one-line summary of what it is doing or did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub summary: Option<String>,
}

/// How a hook ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum HookOutcome {
    Success,
    Error,
    Cancelled,
    /// Any outcome this build does not know.
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Pending,
    InProgress,
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct PlanEntry {
    pub text: String,
    pub status: PlanStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum NoticeLevel {
    Info,
    Warning,
    Error,
}

/// What an item is. Unknown native tools become `Tool`, never an error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ItemBody {
    UserMessage {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        attachments: Option<Vec<Attachment>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        mentions: Option<Vec<Mention>>,
        /// The `SessionInfo::rewind_options` IDs that can rewind to this
        /// message. Absent or empty: it cannot be rewound to.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        rewind: Option<Vec<String>>,
        /// The review this message asked for (Codex `/review`): its turn is
        /// a code review of this target. Absent for an ordinary message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        review: Option<ReviewTarget>,
    },
    AssistantMessage {
        text: String,
    },
    Reasoning {
        text: String,
        /// The agent's summary of its reasoning (Codex reasoning summaries),
        /// not the raw reasoning text.
        #[serde(default, skip_serializing_if = "is_false")]
        #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
        summary: bool,
    },
    Command {
        command: String,
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        exit_code: Option<i32>,
    },
    FileChange {
        changes: Vec<FileChange>,
    },
    Tool {
        name: String,
        category: ToolCategory,
        /// Short human label, e.g. the path read or the pattern searched.
        title: String,
        input: String,
        output: String,
    },
    Plan {
        entries: Vec<PlanEntry>,
    },
    Notice {
        level: NoticeLevel,
        text: String,
    },
    WebSearch {
        query: String,
        #[serde(default)]
        results: Vec<WebResult>,
    },
    /// The agent summarized the conversation so far to free its context.
    Compaction {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        summary: Option<String>,
        /// What started it and what it freed, as far as the agent says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        stats: Option<CompactionStats>,
    },
    /// Work handed to another agent. Its own items name this one in
    /// `parent_item_id`.
    Subagent {
        title: String,
        /// Which kind of agent, when the agent says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        agent: Option<String>,
        /// Live progress while it runs; the item status says whether it does.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        progress: Option<SubagentProgress>,
        /// How long it ran, when the agent said.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
        duration_ms: Option<u64>,
    },
    /// A hook the agent ran around one of its own events (Claude
    /// `hook_started` / `hook_response`, Codex `hook/started` /
    /// `hook/completed`). Running until it ends.
    Hook {
        /// The agent's event name, such as `PreToolUse`.
        event: String,
        /// The hook's name or command.
        name: String,
        #[serde(default)]
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        exit_code: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        outcome: Option<HookOutcome>,
    },
    /// A tool call the agent's permission rules refused without asking.
    PermissionDenied {
        tool: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        reason: Option<String>,
        /// What the call would have done, such as the command or path.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        input_summary: Option<String>,
    },
    /// Every file the turn changed so far, as one diff (Codex
    /// `turn/diff/updated`). One per turn, with the ID `turn-diff:{turn_id}`;
    /// each update replaces it.
    TurnDiff {
        changes: Vec<FileChange>,
    },
    /// An image the agent generated. Its bytes are read with
    /// `conversation_attachment_read` at index 0.
    GeneratedImage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        prompt: Option<String>,
        /// The prompt as the image model rewrote it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        revised_prompt: Option<String>,
        /// The image itself, base64, only when the agent saved no file
        /// (`path` absent). A host keeps it as its own private copy and
        /// strips it before the snapshot leaves the host.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        data_base64: Option<String>,
    },
    /// A plan the agent proposes and waits to have approved (Codex plan mode).
    /// Approving it is the `implement_plan` action with this item's ID.
    PlanProposal {
        text: String,
    },
    /// A question the agent asked (or an MCP server's request) and how it
    /// ended, left in the transcript once it is no longer pending. The item
    /// ID is `question:` and the request's ID.
    Question {
        /// The request's title.
        title: String,
        /// The MCP server that asked, for an MCP elicitation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        server: Option<String>,
        /// Answered on a page the person opened (an MCP URL elicitation,
        /// such as a sign-in).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        page: bool,
        outcome: QuestionOutcome,
        /// The answers given, comma-separated, or the text typed instead.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        summary: String,
    },
    /// An item type added after this client was built (CONV-006): read so
    /// the rest of the conversation still decodes, and shown as nothing.
    /// Never sent.
    #[serde(other)]
    #[cfg_attr(feature = "ts", ts(skip))]
    Unknown,
}

/// One entry in the conversation. Sent whole; the same `id` replaces the
/// earlier copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Item {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub turn_id: Option<String>,
    pub status: ItemStatus,
    /// The subagent item this one was done under, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub parent_item_id: Option<String>,
    /// When the item was first seen. The reducer stamps it if the driver did not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub started_at_ms: Option<i64>,
    /// When the item stopped running. The reducer stamps it if the driver did not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub ended_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sender: Option<Sender>,
    #[serde(flatten)]
    pub body: ItemBody,
}

impl Item {
    /// An item with no parent and no times yet.
    pub fn new(
        id: impl Into<String>,
        turn_id: Option<String>,
        status: ItemStatus,
        body: ItemBody,
    ) -> Self {
        Self {
            id: id.into(),
            turn_id,
            status,
            sender: None,
            parent_item_id: None,
            started_at_ms: None,
            ended_at_ms: None,
            body,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum RequestKind {
    Command,
    FileChange,
    Tool,
    Question,
    Plan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum OptionKind {
    AllowOnce,
    AllowSession,
    AllowAlways,
    Deny,
    Cancel,
    Other,
}

/// A choice the agent offers. `id` is the agent's own option ID where it has
/// one, and is what a [`Decision`] sends back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RequestOption {
    pub id: String,
    pub label: String,
    pub kind: OptionKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct QuestionOption {
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Question {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub header: String,
    pub question: String,
    pub options: Vec<QuestionOption>,
    #[serde(default)]
    pub multi_select: bool,
    #[serde(default)]
    pub allow_custom: bool,
    /// The answer is a secret (a password or key): a UI should mask the
    /// input. Only Codex marks questions this way (`isSecret`); Claude's
    /// `AskUserQuestion` and MCP/ACP form elicitations have no equivalent.
    /// Older daemons do not send it, so TypeScript sees it as optional.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub secret: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    Pending,
    Resolved,
    Cancelled,
}

/// Something the agent is waiting on a person for: an approval or a question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RuntimeRequest {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub turn_id: Option<String>,
    /// The tool item this request is about, when the agent says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub item_id: Option<String>,
    pub kind: RequestKind,
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
    /// Why the agent asks, in its own words when it gives them: Claude's
    /// `decision_reason` (a safety check says so), Codex's approval `reason`.
    /// Shown beside the title, which says only what is asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<RequestOption>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<Question>,
    pub status: RequestStatus,
    /// The MCP server asking, for an MCP elicitation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub server: Option<String>,
    /// A page to open to answer (an MCP URL elicitation). Answered with the
    /// request's options once the person has finished there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub url: Option<String>,
}

/// How a question ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum QuestionOutcome {
    Answered,
    Declined,
    /// Cancelled by the person, or withdrawn by the agent (such as when the
    /// turn was stopped).
    Cancelled,
}

impl RuntimeRequest {
    /// A question (an MCP form included) or a page to open, rather than an
    /// approval. An MCP tool approval names its server but is not one.
    pub fn is_question(&self) -> bool {
        self.kind == RequestKind::Question || self.url.is_some()
    }

    /// The transcript item a question leaves once it ends: answered with
    /// `decision`, or cancelled when there is none. `None` for approvals,
    /// which their tool items already show.
    pub fn outcome_item(&self, decision: Option<&Decision>) -> Option<Item> {
        if !self.is_question() {
            return None;
        }
        let (outcome, summary) = match decision {
            None => (QuestionOutcome::Cancelled, String::new()),
            Some(decision) => question_outcome(self, decision),
        };
        Some(Item::new(
            format!("question:{}", self.id),
            self.turn_id.clone(),
            ItemStatus::Completed,
            ItemBody::Question {
                title: self.title.clone(),
                server: self.server.clone(),
                page: self.url.is_some(),
                outcome,
                summary,
            },
        ))
    }

    /// The events for this request ending: the request itself, no longer
    /// pending, then the question item it leaves, if any. `decision` is the
    /// person's answer; `None` means the request was cancelled.
    pub fn end(mut self, decision: Option<&Decision>) -> Vec<Event> {
        self.status = if decision.is_some() {
            RequestStatus::Resolved
        } else {
            RequestStatus::Cancelled
        };
        let item = self.outcome_item(decision);
        let mut events = vec![Event::Request { request: self }];
        events.extend(item.map(|item| Event::Item { item }));
        events
    }
}

/// What a secret question's answer shows as in the transcript.
pub const SECRET_ANSWER: &str = "(hidden)";

/// Declined or cancelled by the option's kind, whatever input came with it
/// (the driver sends the refusal); otherwise answered with the answers (or
/// typed text). An empty decision declines, as an MCP form takes it.
fn question_outcome(request: &RuntimeRequest, decision: &Decision) -> (QuestionOutcome, String) {
    let refusal = decision.option_id.as_deref().and_then(|option| {
        let kind = request
            .options
            .iter()
            .find(|o| o.id == option)
            .map(|o| o.kind);
        match (kind, option) {
            (Some(OptionKind::Deny), _) | (None, "decline") => Some(QuestionOutcome::Declined),
            (Some(OptionKind::Cancel), _) | (None, "cancel") => Some(QuestionOutcome::Cancelled),
            _ => None,
        }
    });
    if let Some(outcome) = refusal {
        return (outcome, String::new());
    }
    // A secret question's answer never reaches the transcript, nor does
    // typed text when any question is secret: it may be that answer.
    let secret = |id: &str| request.questions.iter().any(|q| q.id == id && q.secret);
    let answers: Vec<&str> = decision
        .answers
        .iter()
        .flat_map(|(id, answers)| {
            let shown = answers
                .iter()
                .map(|answer| answer.trim())
                .filter(|answer| !answer.is_empty());
            if secret(id) {
                // Even a blank secret is what Codex got: answered, hidden.
                let given = answers.iter().any(|answer| !answer.is_empty());
                given
                    .then_some(SECRET_ANSWER)
                    .into_iter()
                    .collect::<Vec<_>>()
            } else {
                shown.collect()
            }
        })
        .collect();
    if !answers.is_empty() {
        return (QuestionOutcome::Answered, answers.join(", "));
    }
    let any_secret = request.questions.iter().any(|q| q.secret);
    if let Some(text) = decision
        .text
        .as_deref()
        .map(|t| if any_secret { t } else { t.trim() })
        .filter(|t| !t.is_empty())
    {
        let shown = if any_secret { SECRET_ANSWER } else { text };
        return (QuestionOutcome::Answered, shown.to_owned());
    }
    if decision.option_id.is_none() {
        return (QuestionOutcome::Declined, String::new());
    }
    (QuestionOutcome::Answered, String::new())
}

/// A person's answer to a [`RuntimeRequest`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Decision {
    /// One of the request's option IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub option_id: Option<String>,
    /// Question ID to chosen labels (or typed text).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub answers: BTreeMap<String, Vec<String>>,
    /// Free text, such as the reason for a denial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    Running,
    Completed,
    Failed,
    Interrupted,
}

/// Why a turn failed, when the agent said enough to tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    /// The account's plan or rate limit is used up.
    UsageLimit,
    /// The agent is not signed in, or its sign-in was refused.
    Auth,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Turn {
    pub id: String,
    pub status: TurnStatus,
    /// False from the moment a message is submitted until the agent shows
    /// it has taken it. Until then the turn is starting, not working.
    #[serde(default = "default_true")]
    pub acknowledged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub failure: Option<FailureKind>,
    /// When a usage limit resets, if the agent said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub retry_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub stop_reason: Option<String>,
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub started_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub ended_at_ms: Option<i64>,
    /// What this turn used, when the agent said at its end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub usage: Option<Usage>,
}

/// Facts about the agent's own session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Thread {
    pub driver: DriverKind,
    /// The agent's own session or thread ID: the resume key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub native_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub model: Option<String>,
    /// The agent program's version, as it reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub agent_version: Option<String>,
}

/// What this agent supports. Clients show only what is true here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Capabilities {
    /// Reply text arrives as it is written.
    #[serde(default)]
    pub streaming: bool,
    /// A running turn can be stopped without ending the session.
    #[serde(default)]
    pub interrupt: bool,
    /// Approval requests can be answered.
    #[serde(default)]
    pub approvals: bool,
    /// Multiple-choice questions can be answered.
    #[serde(default)]
    pub questions: bool,
    /// The session can be reopened after the process exits.
    #[serde(default)]
    pub resume: bool,
    /// The model can be changed during the session.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub set_model: bool,
    /// The mode (such as the permission mode) can be changed during the session.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub set_mode: bool,
    /// The reasoning effort can be changed during the session.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub set_effort: bool,
    /// Images can be sent with a message.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub attachments: bool,
    /// A queued message can be sent into the running turn.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub steer: bool,
    /// Ordinary input can join the current turn without interrupting tools.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub native_follow_up: bool,
    /// The conversation can be compacted on request.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub compact: bool,
    /// The agent reports what the session cost.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub cost: bool,
    // Actions (`conversation_action`). Each gates its action family; all
    // default off and are left out of the JSON when off.
    /// `list_sessions` and `open_session`: [`Driver::list_sessions`] works.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub list_sessions: bool,
    /// `fork`. Some agents copy only a whole session: such a driver refuses
    /// a fork with `at_item_id` (`DriverError::Unsupported`), and a host
    /// should still offer a whole-session fork when that is refused. The
    /// ACP driver copies whole sessions only.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub fork: bool,
    /// `rewind`, with the choices in `SessionInfo::rewind_options`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub rewind: bool,
    /// `redo`: undo the last rewind.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub redo: bool,
    /// `SessionInfo::background_tasks` is reported and `stop_task` works.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub background_tasks: bool,
    /// `context_breakdown`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub context_breakdown: bool,
    /// `mcp_reconnect` and `mcp_authenticate`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub mcp_actions: bool,
    /// `review` with every `ReviewTarget`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub review_targets: bool,
    /// `implement_plan` on a `plan_proposal` item.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub implement_plan: bool,
    /// `share` and `unshare`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub share: bool,
    /// `rename`: the session title can be changed.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub rename: bool,
    /// `stats`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub stats: bool,
    /// `saved_permissions` and `revoke_permission`.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub saved_permissions: bool,
}

impl Capabilities {
    /// Whether this agent offers `action` (CONV-005: a client shows only
    /// what is true here, and the daemon refuses the rest).
    pub fn allows(&self, action: &ConversationAction) -> bool {
        use ConversationAction as A;
        match action {
            A::ListSessions | A::OpenSession { .. } => self.list_sessions,
            A::Fork { .. } => self.fork,
            A::Rewind { .. } => self.rewind,
            A::Redo => self.redo,
            A::StopTask { .. } => self.background_tasks,
            A::ContextBreakdown => self.context_breakdown,
            A::McpReconnect { .. } | A::McpAuthenticate { .. } => self.mcp_actions,
            A::Review { .. } => self.review_targets,
            A::ImplementPlan { .. } => self.implement_plan,
            A::Share | A::Unshare => self.share,
            A::Rename { .. } => self.rename,
            A::Stats => self.stats,
            A::SavedPermissions | A::RevokePermission { .. } => self.saved_permissions,
            A::Unknown => false,
        }
    }

    /// Every capability either side reports. For a host that serves some
    /// actions itself (such as the OpenCode server connection) on top of
    /// what the driver reports.
    pub fn union(self, other: Self) -> Self {
        Self {
            streaming: self.streaming || other.streaming,
            interrupt: self.interrupt || other.interrupt,
            approvals: self.approvals || other.approvals,
            questions: self.questions || other.questions,
            resume: self.resume || other.resume,
            set_model: self.set_model || other.set_model,
            set_mode: self.set_mode || other.set_mode,
            set_effort: self.set_effort || other.set_effort,
            attachments: self.attachments || other.attachments,
            steer: self.steer || other.steer,
            native_follow_up: self.native_follow_up || other.native_follow_up,
            compact: self.compact || other.compact,
            cost: self.cost || other.cost,
            list_sessions: self.list_sessions || other.list_sessions,
            fork: self.fork || other.fork,
            rewind: self.rewind || other.rewind,
            redo: self.redo || other.redo,
            background_tasks: self.background_tasks || other.background_tasks,
            context_breakdown: self.context_breakdown || other.context_breakdown,
            mcp_actions: self.mcp_actions || other.mcp_actions,
            review_targets: self.review_targets || other.review_targets,
            implement_plan: self.implement_plan || other.implement_plan,
            share: self.share || other.share,
            rename: self.rename || other.rename,
            stats: self.stats || other.stats,
            saved_permissions: self.saved_permissions || other.saved_permissions,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum CommandKind {
    Command,
    Skill,
    Agent,
}

/// Something the person can invoke with `/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SessionCommand {
    /// Without the leading `/`.
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// What to type after the name, e.g. `<file>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub argument_hint: Option<String>,
    pub kind: CommandKind,
}

/// A model the agent offers. `id` is what a model change sends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ModelOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
}

/// A mode the agent offers, such as a permission mode. `id` is what a mode change sends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ModeOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
}

/// A reasoning effort the agent offers for the current model. `id` is what an
/// effort change sends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct EffortOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
}

/// Tokens one span of work used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct TokenCounts {
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub input_tokens: u64,
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub output_tokens: u64,
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub cache_read_tokens: u64,
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub cache_write_tokens: u64,
    /// Output spent on reasoning, when the agent counts it apart (Codex).
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub reasoning_tokens: u64,
}

/// An amount of money in the agent's own currency, such as `USD`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Cost {
    pub amount: f64,
    pub currency: String,
}

/// One compaction's facts, as the agent reports them (Claude
/// `compact_metadata`). Every field is absent when the agent does not say.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct CompactionStats {
    /// Whether the agent compacted by itself or was asked to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub trigger: Option<CompactionTrigger>,
    /// Tokens in the context before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub tokens_before: Option<u64>,
    /// Tokens in the context after.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub tokens_after: Option<u64>,
    /// How long it took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    /// The agent compacted by itself as the context filled.
    Auto,
    /// Someone asked for it (`/compact`, Compact now).
    Manual,
}

/// Tokens used, how full the context is, and what it cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Usage {
    /// Everything so far in the session (Claude's `result`, Codex `total`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub total: Option<TokenCounts>,
    /// The most recent model call or turn (Codex `last`, Claude per message).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub last: Option<TokenCounts>,
    /// Tokens now in the context.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub context_used: u64,
    /// The context's size, when the agent says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub context_window: Option<u64>,
    /// The tokens in the context at which the agent compacts by itself, as
    /// the agent reports it (Claude `autoCompactThreshold`). Absent when the
    /// agent does not say or auto-compaction is off: never estimated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub compact_at: Option<u64>,
    /// What the session has cost so far, only when the agent reports cost
    /// (`Capabilities::cost`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub cost: Option<Cost>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum RateLimitStatus {
    Ok,
    /// Close to the limit.
    Warning,
    /// At the limit: turns are refused until it resets.
    Limited,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RateLimit {
    pub status: RateLimitStatus,
    /// How much of the limit is used, from 0 to 1, when the agent says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub utilization: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub resets_at_ms: Option<i64>,
}

/// Utilization at or above which a window reads as `warning` when the agent
/// gives a number but no status of its own.
pub const RATE_LIMIT_WARNING_AT: f64 = 0.8;

impl RateLimitStatus {
    /// The status to show: the agent's own when it gave one, else derived
    /// from utilization (≥ 1 limited, ≥ [`RATE_LIMIT_WARNING_AT`] warning).
    pub fn derive(reported: Option<Self>, utilization: Option<f64>) -> Self {
        let derived = match utilization {
            Some(used) if used >= 1.0 => Self::Limited,
            Some(used) if used >= RATE_LIMIT_WARNING_AT => Self::Warning,
            _ => Self::Ok,
        };
        match reported {
            // An agent that says ok while the number says otherwise still warns.
            Some(Self::Ok) | None => derived,
            Some(status) => status,
        }
    }

    fn severity(self) -> u8 {
        match self {
            Self::Ok => 0,
            Self::Warning => 1,
            Self::Limited => 2,
        }
    }
}

/// One usage-limit window: Claude's five-hour and weekly limits, Codex's
/// primary and secondary windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RateLimitWindow {
    /// Stable across updates: `five_hour`, `weekly`, `opus_weekly`,
    /// `primary`, `secondary`, or the agent's own name for any other.
    pub id: String,
    /// What to show for it, such as "5-hour limit".
    pub label: String,
    pub status: RateLimitStatus,
    /// How much of it is used, from 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub utilization: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub resets_at_ms: Option<i64>,
    /// The window's length, when the agent says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub window_minutes: Option<u64>,
}

impl RateLimitWindow {
    /// A window whose status is derived with [`RateLimitStatus::derive`].
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        reported: Option<RateLimitStatus>,
        utilization: Option<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            status: RateLimitStatus::derive(reported, utilization),
            utilization,
            resets_at_ms: None,
            window_minutes: None,
        }
    }
}

/// The single `rate_limit` older clients read: the most constrained window
/// (worst status, then highest use, then soonest reset).
pub fn most_constrained(windows: &[RateLimitWindow]) -> Option<RateLimit> {
    windows
        .iter()
        .max_by(|a, b| {
            a.status
                .severity()
                .cmp(&b.status.severity())
                .then(
                    a.utilization
                        .unwrap_or(0.0)
                        .total_cmp(&b.utilization.unwrap_or(0.0)),
                )
                .then(
                    b.resets_at_ms
                        .unwrap_or(i64::MAX)
                        .cmp(&a.resets_at_ms.unwrap_or(i64::MAX)),
                )
        })
        .map(|window| RateLimit {
            status: window.status,
            utilization: window.utilization,
            resets_at_ms: window.resets_at_ms,
        })
}

/// What a transient pause is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ActivityKind {
    /// Retrying a failed request.
    Retrying,
    /// Compacting the conversation.
    Compacting,
    /// The provider is overloaded; waiting to try again.
    Overloaded,
    /// Waiting for a rate limit.
    RateLimited,
    /// A provider error the agent is reporting while it carries on.
    Error,
    /// Any kind this build does not know.
    #[serde(other)]
    Other,
}

/// What the agent is doing right now besides its normal work, such as
/// retrying after an overload. Set and cleared by the driver; cleared at
/// the end of every turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Activity {
    pub kind: ActivityKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub attempt: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub max_attempts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub next_retry_at_ms: Option<i64>,
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub since_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum SettingKind {
    /// One of `choices`.
    Choice,
    /// On or off: the value is `"true"` or `"false"`.
    Toggle,
}

/// When a setting change takes effect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum SettingApplies {
    #[default]
    NextTurn,
    Immediately,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SettingChoice {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
}

/// A session setting the agent offers beyond model, mode and effort: output
/// style, fast mode, Codex sandbox, service tier, reasoning summaries.
/// Changed with `conversation_set_setting`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SessionSetting {
    /// Stable: `output_style`, `fast_mode`, `sandbox`, `service_tier`,
    /// `reasoning_summary`, or the agent's own name.
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    pub kind: SettingKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<SettingChoice>,
    /// A choice ID, or `"true"`/`"false"` for a toggle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current: Option<String>,
    #[serde(default)]
    pub applies: SettingApplies,
}

impl SessionSetting {
    /// Whether `value` is one this setting takes.
    pub fn accepts(&self, value: &str) -> bool {
        match self.kind {
            SettingKind::Toggle => matches!(value, "true" | "false"),
            SettingKind::Choice => self.choices.iter().any(|choice| choice.id == value),
        }
    }
}

/// One way the agent can rewind to an earlier message, stating exactly what
/// it restores (SES-F).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RewindOption {
    /// What `rewind` sends: `files`, `conversation`, `undo`, or the agent's own.
    pub id: String,
    pub label: String,
    /// What it does and does not restore, in a sentence.
    pub description: String,
    /// Files go back to how they were before the message.
    pub restores_files: bool,
    /// The message and everything after it leave the conversation.
    pub rewinds_conversation: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum BackgroundTaskKind {
    Shell,
    Agent,
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum BackgroundTaskStatus {
    Running,
    Completed,
    Failed,
    Stopped,
}

/// Work the agent left running in the background, such as a shell started
/// with `run_in_background`. Stopped with the `stop_task` action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BackgroundTask {
    pub id: String,
    pub kind: BackgroundTaskKind,
    pub description: String,
    pub status: BackgroundTaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub started_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub command: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum McpServerStatus {
    Connected,
    Failed,
    Pending,
    Disabled,
    /// Waiting for the person to sign the server in.
    NeedsAuth,
    /// Any status this build does not know.
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct McpServer {
    pub name: String,
    pub status: McpServerStatus,
}

/// The account the agent is signed into.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Account {
    /// What to show for it, such as an email address.
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub plan: Option<String>,
}

/// Provider-reported state, scoped to the current native session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Goal {
    pub objective: String,
    pub status: String,
}

/// An empty current goal means the provider confirmed that it has none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct GoalState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current: Option<Goal>,
}

/// What the agent has said about its session: title, what can be invoked,
/// models, modes, usage and account. Every field is empty until it says.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SessionInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub goal: Option<GoalState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<SessionCommand>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modes: Vec<ModeOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efforts: Vec<EffortOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub rate_limit: Option<RateLimit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub account: Option<Account>,
    /// Every usage-limit window the agent reports. `rate_limit` mirrors the
    /// most constrained one for older clients.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rate_limits: Vec<RateLimitWindow>,
    /// A transient pause, such as a retry or compaction; absent when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub activity: Option<Activity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub settings: Vec<SessionSetting>,
    /// The mode IDs Shift+Tab steps through, in order, as the agent's own
    /// terminal UI does. Empty: Shift+Tab does nothing special.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mode_cycle: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rewind_options: Vec<RewindOption>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub background_tasks: Vec<BackgroundTask>,
}

impl SessionInfo {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// A change to [`SessionInfo`]: fields left out keep their old value.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SessionInfoUpdate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub goal: Option<GoalState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub commands: Option<Vec<SessionCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub models: Option<Vec<ModelOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub modes: Option<Vec<ModeOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub efforts: Option<Vec<EffortOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub current_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub rate_limit: Option<RateLimit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub mcp_servers: Option<Vec<McpServer>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub account: Option<Account>,
    /// Replaces every window. Without `rate_limit` in the same update,
    /// `rate_limit` becomes the most constrained of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub rate_limits: Option<Vec<RateLimitWindow>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub settings: Option<Vec<SessionSetting>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub mode_cycle: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub rewind_options: Option<Vec<RewindOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub background_tasks: Option<Vec<BackgroundTask>>,
}

impl SessionInfo {
    /// Apply an update field by field. Returns whether anything changed.
    pub fn merge(&mut self, update: &SessionInfoUpdate) -> bool {
        let before = self.clone();
        fn set<T: Clone>(field: &mut T, value: &Option<T>) {
            if let Some(value) = value {
                *field = value.clone();
            }
        }
        fn set_some<T: Clone>(field: &mut Option<T>, value: &Option<T>) {
            if value.is_some() {
                field.clone_from(value);
            }
        }
        set_some(&mut self.title, &update.title);
        set(&mut self.commands, &update.commands);
        set(&mut self.models, &update.models);
        set_some(&mut self.current_model, &update.current_model);
        set(&mut self.modes, &update.modes);
        set_some(&mut self.current_mode, &update.current_mode);
        set(&mut self.efforts, &update.efforts);
        set_some(&mut self.current_effort, &update.current_effort);
        set_some(&mut self.usage, &update.usage);
        set_some(&mut self.rate_limit, &update.rate_limit);
        set(&mut self.mcp_servers, &update.mcp_servers);
        set_some(&mut self.account, &update.account);
        set_some(&mut self.goal, &update.goal);
        set(&mut self.rate_limits, &update.rate_limits);
        if update.rate_limits.is_some() && update.rate_limit.is_none() {
            self.rate_limit = most_constrained(&self.rate_limits);
        }
        set(&mut self.settings, &update.settings);
        set(&mut self.mode_cycle, &update.mode_cycle);
        set(&mut self.rewind_options, &update.rewind_options);
        set(&mut self.background_tasks, &update.background_tasks);
        // An effort the current model does not offer is no selection.
        if update.efforts.is_some()
            && self
                .current_effort
                .as_ref()
                .is_some_and(|current| !self.efforts.iter().any(|e| e.id == *current))
        {
            self.current_effort = None;
        }
        *self != before
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum QueueState {
    /// The daemon still holds it: removing it just drops it.
    #[default]
    Held,
    /// Given to the agent, which queued it itself (Claude): removing it asks
    /// the agent to cancel it.
    HandedOver,
}

/// A message the person sent while a turn was running, waiting its turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct QueuedMessage {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub state: QueueState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sender: Option<Sender>,
}

/// A retained receipt for one submitted message, even after newer turns run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Delivery {
    pub request_id: String,
    pub message_id: String,
    /// The turn reserved when the message was queued. This ID is never reassigned.
    pub turn_id: String,
    /// Set if native steering admits the message to an already running turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub accepted_turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub steer_outcome: Option<SteerOutcome>,
    /// The provider accepted the input into its inbox without identifying a receiving turn.
    #[serde(default, skip_serializing_if = "is_false")]
    #[cfg_attr(feature = "ts", ts(as = "Option<bool>", optional))]
    pub native_inbox_accepted: bool,
    pub state: DeliveryState,
    #[serde(default)]
    pub acknowledged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub stop_reason: Option<String>,
}

/// Evidence for follow-up or explicit steering, independent of the turn result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum SteerOutcome {
    Pending,
    JoinedRunningTurn,
    InterruptedAndSentNext,
    QueuedForNextTurn,
    Uncertain,
}

impl Delivery {
    pub fn pending(&self) -> bool {
        !self.native_inbox_accepted && self.state.pending()
    }

    pub fn effective_turn_id(&self) -> &str {
        self.accepted_turn_id.as_deref().unwrap_or(&self.turn_id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum DeliveryState {
    Queued,
    Starting,
    Accepted,
    Completed,
    Failed,
    Interrupted,
    Uncertain,
    Withdrawn,
}

impl DeliveryState {
    pub fn pending(self) -> bool {
        matches!(self, Self::Queued | Self::Starting | Self::Accepted)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Snapshot {
    pub schema_version: u32,
    pub agent_id: String,
    /// Increases by one with every change; clients use it to detect gaps.
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub revision: u64,
    pub thread: Thread,
    pub capabilities: Capabilities,
    /// The current turn, or the last one that ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub turn: Option<Turn>,
    pub items: Vec<Item>,
    /// Requests still waiting for an answer.
    pub requests: Vec<RuntimeRequest>,
    #[serde(default, skip_serializing_if = "SessionInfo::is_empty")]
    pub session: SessionInfo,
    /// Messages waiting for the running turn to end, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued: Vec<QueuedMessage>,
    /// Total number of queued messages when returning a bounded queue preview.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub queued_total: Option<usize>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    #[cfg_attr(
        feature = "ts",
        ts(as = "Option<std::collections::BTreeMap<String, Delivery>>", optional)
    )]
    pub deliveries: std::collections::BTreeMap<String, Delivery>,
    /// Older items left out because the client asked for the newest only.
    #[serde(default, skip_serializing_if = "is_zero")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub omitted_items: u64,
}

fn default_true() -> bool {
    true
}

fn is_false(value: &bool) -> bool {
    !value
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Snapshot {
    /// Remove the oldest items beyond this limit and return the number removed.
    pub fn retain_latest_items(&mut self, limit: usize) -> usize {
        let removed = self.items.len().saturating_sub(limit);
        self.items.drain(..removed);
        removed
    }

    /// The same conversation with only its newest `limit` items.
    pub fn tail(mut self, limit: usize) -> Self {
        self.omitted_items += self.retain_latest_items(limit) as u64;
        self
    }

    pub fn is_running(&self) -> bool {
        self.turn
            .as_ref()
            .is_some_and(|t| t.status == TurnStatus::Running)
    }
}

/// One change to a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Thread {
        thread: Thread,
    },
    TurnStarted {
        turn_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
        started_at_ms: Option<i64>,
    },
    /// The agent has taken the turn's message: it is now working on it.
    TurnAcknowledged {
        turn_id: String,
    },
    TurnEnded {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        stop_reason: Option<String>,
        turn_id: String,
        status: TurnStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
        ended_at_ms: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        error: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        failure: Option<FailureKind>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
        retry_at_ms: Option<i64>,
        /// What the turn used, when the agent said.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        usage: Option<Usage>,
    },
    /// What the agent supports, once it has said (some only say after a handshake).
    Capabilities {
        capabilities: Capabilities,
    },
    /// Insert the item, or replace the one with the same ID.
    Item {
        item: Item,
    },
    /// Append to an item's text (message, reasoning) or output (command, tool).
    TextDelta {
        item_id: String,
        text: String,
    },
    /// Insert or replace a request. One that is no longer pending is removed.
    Request {
        request: RuntimeRequest,
    },
    /// Merge into the session info: fields left out keep their old value.
    SessionInfo {
        session: Box<SessionInfoUpdate>,
    },
    /// Add a message to the end of the queue, or replace the one with its ID.
    Queued {
        message: QueuedMessage,
    },
    /// The queued message left the queue: sent, steered in or withdrawn.
    Unqueued {
        id: String,
    },
    Delivery {
        delivery: Box<Delivery>,
    },
    /// Take items out of the transcript: the conversation was rewound or
    /// undone. Items nested under them, and requests raised from them, go
    /// too. Unknown IDs are ignored. A redo restores items by sending them
    /// again as [`Event::Item`].
    ItemsRemoved {
        item_ids: Vec<String>,
    },
    /// Set `SessionInfo::activity`, or clear it when absent. Every turn end
    /// clears it too.
    Activity {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        activity: Option<Activity>,
    },
    /// Internal signal to replace the transcript with a fresh snapshot.
    #[serde(skip)]
    #[cfg_attr(feature = "ts", ts(skip))]
    SnapshotChanged,
    /// An event type added after this client was built (CONV-006): read so
    /// the rest of the stream still decodes, and ignored. Never sent.
    #[serde(other)]
    #[cfg_attr(feature = "ts", ts(skip))]
    Unknown,
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn given_a_request_saved_before_reason_existed_should_load_with_no_reason() {
        let wire = serde_json::json!({
            "id": "r1", "kind": "command", "title": "Run a command",
            "detail": "rm -rf build", "status": "pending"
        });
        let request: RuntimeRequest = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(request.reason, None);
        assert_eq!(serde_json::to_value(&request).unwrap(), wire);

        let reasoned = RuntimeRequest {
            reason: Some("Claude's safety check: Dangerous rm operation".into()),
            ..request
        };
        let mut expected = wire;
        expected["reason"] = "Claude's safety check: Dangerous rm operation".into();
        assert_eq!(serde_json::to_value(&reasoned).unwrap(), expected);
    }

    #[test]
    fn given_a_question_saved_before_secret_existed_should_load_as_not_secret() {
        let question: Question = serde_json::from_value(serde_json::json!({
            "id": "q0", "question": "Which?", "options": []
        }))
        .unwrap();
        assert!(!question.secret);
        let secret = Question {
            secret: true,
            ..question
        };
        assert_eq!(serde_json::to_value(&secret).unwrap()["secret"], true);
    }

    #[test]
    fn given_a_review_request_should_carry_its_target_on_the_wire() {
        let item = Item::new(
            "user-1",
            Some("turn-1".into()),
            ItemStatus::Completed,
            ItemBody::UserMessage {
                text: "Review the changes against main".into(),
                attachments: None,
                mentions: None,
                rewind: None,
                review: Some(ReviewTarget::BaseBranch {
                    branch: "main".into(),
                }),
            },
        );
        let wire = serde_json::to_value(&item).unwrap();
        assert_eq!(
            wire["review"],
            serde_json::json!({"type": "base_branch", "branch": "main"})
        );
        assert_eq!(serde_json::from_value::<Item>(wire).unwrap(), item);
        // An ordinary message leaves it out, and one without it reads as none.
        let plain: Item = serde_json::from_value(serde_json::json!(
            {"id": "user-2", "status": "completed", "type": "user_message", "text": "hi"}))
        .unwrap();
        assert!(matches!(
            plain.body,
            ItemBody::UserMessage { review: None, .. }
        ));
        assert!(
            serde_json::to_value(&plain)
                .unwrap()
                .get("review")
                .is_none()
        );
    }

    fn asked(kind: RequestKind, url: Option<&str>) -> RuntimeRequest {
        RuntimeRequest {
            id: "r1".into(),
            turn_id: Some("t1".into()),
            item_id: None,
            kind,
            title: "Where should I deploy?".into(),
            detail: String::new(),
            reason: None,
            options: vec![
                RequestOption {
                    id: "go".into(),
                    label: "Done".into(),
                    kind: OptionKind::AllowOnce,
                },
                RequestOption {
                    id: "no".into(),
                    label: "Decline".into(),
                    kind: OptionKind::Deny,
                },
                RequestOption {
                    id: "stop".into(),
                    label: "Cancel".into(),
                    kind: OptionKind::Cancel,
                },
            ],
            questions: Vec::new(),
            status: RequestStatus::Pending,
            server: Some("deploy".into()),
            url: url.map(str::to_owned),
        }
    }

    fn ended(request: &RuntimeRequest, decision: Option<Decision>) -> (QuestionOutcome, String) {
        match request.outcome_item(decision.as_ref()).unwrap().body {
            ItemBody::Question {
                outcome, summary, ..
            } => (outcome, summary),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn given_a_secret_question_should_keep_its_answer_and_typed_text_out_of_the_transcript() {
        // given: one secret question beside a plain one
        let question = |id: &str, secret: bool| Question {
            id: id.into(),
            header: String::new(),
            question: id.into(),
            options: Vec::new(),
            multi_select: false,
            allow_custom: true,
            secret,
        };
        let mut request = asked(RequestKind::Question, None);
        request.questions = vec![question("key", true), question("region", false)];
        let answered = Decision {
            answers: [
                ("key".to_owned(), vec!["hunter2".to_owned()]),
                ("region".to_owned(), vec!["eu-west".to_owned()]),
            ]
            .into(),
            ..Default::default()
        };
        let typed = Decision {
            text: Some("hunter2".into()),
            ..Default::default()
        };

        // when: it ends through the public helpers
        let (outcome, summary) = ended(&request, Some(answered.clone()));
        let kept = serde_json::to_string(&request.clone().end(Some(&answered))).unwrap()
            + &serde_json::to_string(&request.clone().end(Some(&typed))).unwrap();

        // then: answered, the plain answer shown, the secret one hidden
        assert_eq!(outcome, QuestionOutcome::Answered);
        assert!(summary.contains("eu-west"), "{summary}");
        assert!(summary.contains(SECRET_ANSWER), "{summary}");
        assert!(!kept.contains("hunter2"), "{kept}");
        assert_eq!(
            ended(&request, Some(typed)),
            (QuestionOutcome::Answered, SECRET_ANSWER.to_owned())
        );
        // a blank secret answer is still an answer Codex got: answered, hidden
        let blank = |answers: Vec<(String, Vec<String>)>, text: Option<String>| Decision {
            answers: answers.into_iter().collect(),
            text,
            ..Default::default()
        };
        assert_eq!(
            ended(
                &request,
                Some(blank(vec![("key".into(), vec![" ".into()])], None))
            ),
            (QuestionOutcome::Answered, SECRET_ANSWER.to_owned())
        );
        assert_eq!(
            ended(&request, Some(blank(Vec::new(), Some(" ".into())))),
            (QuestionOutcome::Answered, SECRET_ANSWER.to_owned())
        );
        // while typed text to a request without secrets stays visible
        let mut plain = request.clone();
        plain.questions[0].secret = false;
        let typed = Decision {
            text: Some("hello".into()),
            ..Default::default()
        };
        assert_eq!(
            ended(&plain, Some(typed)),
            (QuestionOutcome::Answered, "hello".to_owned())
        );
    }

    #[test]
    fn given_how_a_question_ended_should_record_the_outcome_and_answers() {
        let question = asked(RequestKind::Question, None);
        let answers = Decision {
            answers: [
                ("a".to_owned(), vec!["staging".to_owned(), " ".to_owned()]),
                ("b".to_owned(), vec!["after lunch".to_owned()]),
            ]
            .into(),
            ..Default::default()
        };
        let option = |id: &str| Decision {
            option_id: Some(id.into()),
            ..Default::default()
        };
        let typed = Decision {
            text: Some(" blue please ".into()),
            ..Default::default()
        };
        let answered = |summary: &str| (QuestionOutcome::Answered, summary.to_owned());
        assert_eq!(
            ended(&question, Some(answers)),
            answered("staging, after lunch")
        );
        assert_eq!(ended(&question, Some(typed)), answered("blue please"));
        assert_eq!(ended(&question, Some(option("go"))), answered(""));
        assert_eq!(
            ended(&question, Some(option("no"))).0,
            QuestionOutcome::Declined
        );
        assert_eq!(
            ended(&question, Some(option("stop"))).0,
            QuestionOutcome::Cancelled
        );
        // An MCP form's own decline and cancel, which it does not list.
        assert_eq!(
            ended(&question, Some(option("decline"))).0,
            QuestionOutcome::Declined
        );
        assert_eq!(
            ended(&question, Some(option("cancel"))).0,
            QuestionOutcome::Cancelled
        );
        // Nothing given declines, as an MCP form takes it.
        assert_eq!(
            ended(&question, Some(Decision::default())).0,
            QuestionOutcome::Declined
        );
        assert_eq!(ended(&question, None).0, QuestionOutcome::Cancelled);
    }

    #[test]
    fn given_a_refusal_option_with_answers_or_text_should_record_the_refusal() {
        // given: a decline or cancel chosen while the form still held input,
        // which the driver sends as the refusal
        let question = asked(RequestKind::Question, None);
        let with = |option: &str| Decision {
            option_id: Some(option.into()),
            text: Some("not now".into()),
            answers: [("a".to_owned(), vec!["staging".to_owned()])].into(),
        };

        // then: the refusal is what happened, and no answer is kept
        let declined = (QuestionOutcome::Declined, String::new());
        let cancelled = (QuestionOutcome::Cancelled, String::new());
        assert_eq!(ended(&question, Some(with("no"))), declined);
        assert_eq!(ended(&question, Some(with("decline"))), declined);
        assert_eq!(ended(&question, Some(with("stop"))), cancelled);
        assert_eq!(ended(&question, Some(with("cancel"))), cancelled);
        // an accepting option keeps the answers
        assert_eq!(
            ended(&question, Some(with("go"))),
            (QuestionOutcome::Answered, "staging".to_owned())
        );
    }

    #[test]
    fn given_a_request_ending_should_leave_a_question_item_only_for_questions_and_pages() {
        // An approval (even an MCP tool's, which names its server) leaves none.
        let approval = asked(RequestKind::Tool, None);
        let events = approval.end(None);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0],
            Event::Request { request } if request.status == RequestStatus::Cancelled));

        // A page to open does, marked as one.
        let page = asked(RequestKind::Tool, Some("https://auth.example/start"));
        let decision = Decision {
            option_id: Some("go".into()),
            ..Default::default()
        };
        let events = page.end(Some(&decision));
        assert!(matches!(&events[0],
            Event::Request { request } if request.status == RequestStatus::Resolved));
        let Event::Item { item } = &events[1] else {
            panic!("{events:?}")
        };
        assert_eq!(item.id, "question:r1");
        assert_eq!(item.turn_id.as_deref(), Some("t1"));
        assert_eq!(item.status, ItemStatus::Completed);

        // and reads on the wire as `question`, the page URL left out.
        let wire = serde_json::to_value(item).unwrap();
        assert_eq!(wire["type"], "question");
        assert_eq!(wire["title"], "Where should I deploy?");
        assert_eq!(wire["server"], "deploy");
        assert_eq!(wire["page"], true);
        assert_eq!(wire["outcome"], "answered");
        assert!(wire.get("summary").is_none());
        assert!(!wire.to_string().contains("auth.example"));
        assert_eq!(serde_json::from_value::<Item>(wire).unwrap(), *item);
    }

    #[test]
    fn given_an_ended_question_should_stay_in_a_reduced_and_restored_conversation() {
        let mut c = Conversation::new(
            "ag-1",
            Thread {
                agent_version: None,
                driver: DriverKind::Acp,
                native_session_id: None,
                model: None,
            },
            Capabilities::default(),
        );
        let question = asked(RequestKind::Question, None);
        c.apply(
            &Event::Request {
                request: question.clone(),
            },
            1,
        );
        for event in question.end(None) {
            c.apply(&event, 2);
        }
        assert!(c.snapshot().requests.is_empty());
        let saved = serde_json::to_string(c.snapshot()).unwrap();
        let restored = Conversation::from_snapshot(serde_json::from_str(&saved).unwrap());
        assert!(
            restored
                .snapshot()
                .items
                .iter()
                .any(|item| item.id == "question:r1"
                    && matches!(
                        item.body,
                        ItemBody::Question {
                            outcome: QuestionOutcome::Cancelled,
                            ..
                        }
                    ))
        );
    }

    fn window(id: &str, status: RateLimitStatus, used: Option<f64>) -> RateLimitWindow {
        RateLimitWindow {
            status,
            ..RateLimitWindow::new(id, id, None, used)
        }
    }

    #[test]
    fn given_only_utilization_should_derive_the_status_from_it() {
        assert_eq!(RateLimitStatus::derive(None, None), RateLimitStatus::Ok);
        assert_eq!(
            RateLimitStatus::derive(None, Some(0.79)),
            RateLimitStatus::Ok
        );
        assert_eq!(
            RateLimitStatus::derive(None, Some(0.8)),
            RateLimitStatus::Warning
        );
        assert_eq!(
            RateLimitStatus::derive(None, Some(1.0)),
            RateLimitStatus::Limited
        );
    }

    #[test]
    fn given_a_reported_status_should_keep_it_unless_ok_contradicts_the_number() {
        assert_eq!(
            RateLimitStatus::derive(Some(RateLimitStatus::Limited), Some(0.1)),
            RateLimitStatus::Limited
        );
        assert_eq!(
            RateLimitStatus::derive(Some(RateLimitStatus::Warning), None),
            RateLimitStatus::Warning
        );
        assert_eq!(
            RateLimitStatus::derive(Some(RateLimitStatus::Ok), Some(0.92)),
            RateLimitStatus::Warning
        );
    }

    #[test]
    fn given_windows_without_a_single_limit_should_mirror_the_most_constrained() {
        // given
        let mut session = SessionInfo::default();
        let mut weekly = window("weekly", RateLimitStatus::Warning, Some(0.85));
        weekly.resets_at_ms = Some(9_000);
        let update = SessionInfoUpdate {
            rate_limits: Some(vec![
                window("five_hour", RateLimitStatus::Ok, Some(0.95)),
                weekly,
            ]),
            ..Default::default()
        };

        // when
        let changed = session.merge(&update);

        // then: a warning outranks a higher number that is still ok
        assert!(changed);
        assert_eq!(
            session.rate_limit,
            Some(RateLimit {
                status: RateLimitStatus::Warning,
                utilization: Some(0.85),
                resets_at_ms: Some(9_000),
            })
        );
        assert_eq!(session.rate_limits.len(), 2);
    }

    #[test]
    fn given_an_empty_window_list_should_clear_the_mirrored_limit() {
        // given: a limit mirrored from the windows
        let mut session = SessionInfo::default();
        session.merge(&SessionInfoUpdate {
            rate_limits: Some(vec![window("primary", RateLimitStatus::Limited, Some(1.0))]),
            ..Default::default()
        });
        assert!(session.rate_limit.is_some());

        // when: the windows are replaced by none
        session.merge(&SessionInfoUpdate {
            rate_limits: Some(Vec::new()),
            ..Default::default()
        });

        // then
        assert!(session.rate_limits.is_empty());
        assert_eq!(session.rate_limit, None);
    }

    #[test]
    fn given_windows_and_an_explicit_single_limit_should_keep_the_explicit_one() {
        // given
        let mut session = SessionInfo::default();
        let explicit = RateLimit {
            status: RateLimitStatus::Limited,
            utilization: None,
            resets_at_ms: Some(1),
        };

        // when
        session.merge(&SessionInfoUpdate {
            rate_limit: Some(explicit.clone()),
            rate_limits: Some(vec![window("primary", RateLimitStatus::Ok, Some(0.2))]),
            ..Default::default()
        });

        // then
        assert_eq!(session.rate_limit, Some(explicit));
    }

    fn effort(id: &str) -> EffortOption {
        EffortOption {
            id: id.into(),
            label: id.into(),
            description: None,
        }
    }

    #[test]
    fn given_new_efforts_without_the_current_one_should_clear_the_selection() {
        // given: high is selected on a model that offers it
        let mut session = SessionInfo {
            efforts: vec![effort("low"), effort("high")],
            current_effort: Some("high".into()),
            ..Default::default()
        };

        // when: the model changes to one that offers only low and medium
        session.merge(&SessionInfoUpdate {
            efforts: Some(vec![effort("low"), effort("medium")]),
            ..Default::default()
        });

        // then
        assert_eq!(session.current_effort, None);
    }

    #[test]
    fn given_new_efforts_with_a_new_current_one_should_keep_that_selection() {
        // given
        let mut session = SessionInfo {
            efforts: vec![effort("high")],
            current_effort: Some("high".into()),
            ..Default::default()
        };

        // when
        session.merge(&SessionInfoUpdate {
            efforts: Some(vec![effort("low"), effort("medium")]),
            current_effort: Some("medium".into()),
            ..Default::default()
        });

        // then
        assert_eq!(session.current_effort.as_deref(), Some("medium"));
    }

    #[test]
    fn given_new_efforts_still_offering_the_current_one_should_keep_it() {
        let mut session = SessionInfo {
            efforts: vec![effort("high")],
            current_effort: Some("high".into()),
            ..Default::default()
        };
        session.merge(&SessionInfoUpdate {
            efforts: Some(vec![effort("low"), effort("high")]),
            ..Default::default()
        });
        assert_eq!(session.current_effort.as_deref(), Some("high"));
    }

    #[test]
    fn given_a_setting_should_accept_only_its_own_values() {
        let toggle = SessionSetting {
            id: "fast_mode".into(),
            label: "Fast mode".into(),
            description: None,
            kind: SettingKind::Toggle,
            choices: Vec::new(),
            current: Some("false".into()),
            applies: SettingApplies::Immediately,
        };
        let choice = SessionSetting {
            id: "sandbox".into(),
            kind: SettingKind::Choice,
            choices: vec![SettingChoice {
                id: "read-only".into(),
                label: "Read only".into(),
                description: None,
            }],
            ..toggle.clone()
        };
        assert!(toggle.accepts("true") && toggle.accepts("false"));
        assert!(!toggle.accepts("yes"));
        assert!(choice.accepts("read-only"));
        assert!(!choice.accepts("true"));
    }

    #[test]
    fn given_capabilities_should_gate_each_action_family_by_its_flag() {
        use ConversationAction as A;
        let none = Capabilities::default();
        let actions = [
            A::ListSessions,
            A::OpenSession {
                session_id: "s".into(),
            },
            A::Fork { at_item_id: None },
            A::Rewind {
                item_id: "i".into(),
                option_id: "files".into(),
            },
            A::Redo,
            A::StopTask {
                task_id: "t".into(),
            },
            A::ContextBreakdown,
            A::McpReconnect { server: "s".into() },
            A::McpAuthenticate { server: "s".into() },
            A::Review {
                target: ReviewTarget::Uncommitted,
            },
            A::ImplementPlan {
                item_id: "i".into(),
            },
            A::Share,
            A::Unshare,
            A::Rename { title: "t".into() },
            A::Stats,
            A::SavedPermissions,
            A::RevokePermission { id: "r".into() },
            A::Unknown,
        ];
        assert!(actions.iter().all(|a| !none.allows(a)));
        let all = Capabilities {
            list_sessions: true,
            fork: true,
            rewind: true,
            redo: true,
            background_tasks: true,
            context_breakdown: true,
            mcp_actions: true,
            review_targets: true,
            implement_plan: true,
            share: true,
            rename: true,
            stats: true,
            saved_permissions: true,
            ..Default::default()
        };
        let allowed: Vec<&str> = actions
            .iter()
            .filter(|a| !all.allows(a))
            .map(|a| a.name())
            .collect();
        assert_eq!(allowed, ["unknown"]);
        let only_fork = Capabilities {
            fork: true,
            ..Default::default()
        };
        assert!(only_fork.allows(&A::Fork { at_item_id: None }));
        assert!(!only_fork.allows(&A::Redo));
    }

    #[test]
    fn given_two_capability_sets_should_union_every_flag() {
        let driver = Capabilities {
            streaming: true,
            ..Default::default()
        };
        let server = Capabilities {
            share: true,
            stats: true,
            ..Default::default()
        };
        let both = driver.union(server);
        assert!(both.streaming && both.share && both.stats);
        assert!(!both.fork);
    }

    #[test]
    fn given_an_old_capabilities_object_should_read_every_action_flag_as_off() {
        let caps: Capabilities = serde_json::from_str(r#"{"streaming":true}"#).unwrap();
        assert!(!caps.fork && !caps.rewind && !caps.saved_permissions);
        let json = serde_json::to_string(&Capabilities::default()).unwrap();
        assert!(
            !json.contains("fork"),
            "off action flags are left out: {json}"
        );
    }

    #[test]
    fn given_each_new_item_body_should_round_trip_with_its_wire_name() {
        let cases = [
            r#"{"id":"h","status":"completed","type":"hook","event":"PreToolUse","name":"lint","output":"ok","exit_code":0,"outcome":"success"}"#,
            r#"{"id":"p","status":"completed","type":"permission_denied","tool":"Bash","reason":"denied by rule","input_summary":"rm -rf /"}"#,
            r#"{"id":"d","status":"running","type":"turn_diff","changes":[{"path":"a.rs","kind":"modify","diff":"+x\n","diagnostics":[{"severity":"error","message":"boom","line":3,"column":1,"source":"rustc"}]}]}"#,
            r#"{"id":"g","status":"completed","type":"generated_image","path":"/tmp/a.png","prompt":"a cat","revised_prompt":"a small cat"}"#,
            r#"{"id":"pp","status":"completed","type":"plan_proposal","text":"1. do it"}"#,
            r#"{"id":"r","status":"completed","type":"reasoning","text":"thought","summary":true}"#,
            r#"{"id":"s","status":"running","type":"subagent","title":"Explore","progress":{"tokens":1200,"tool_uses":3,"last_tool":"Grep","summary":"searching"},"duration_ms":40}"#,
            r#"{"id":"u","status":"completed","type":"user_message","text":"hi","rewind":["files"]}"#,
            r#"{"id":"w","status":"completed","type":"web_search","query":"q","results":[{"title":"T","url":"https://x","snippet":"s"}]}"#,
        ];
        for json in cases {
            let item: Item = serde_json::from_str(json).unwrap_or_else(|e| panic!("{e}: {json}"));
            assert!(!matches!(item.body, ItemBody::Unknown), "{json}");
            let back: serde_json::Value = serde_json::to_value(&item).unwrap();
            let want: serde_json::Value = serde_json::from_str(json).unwrap();
            assert_eq!(back, want, "{json}");
        }
    }

    #[test]
    fn given_a_session_with_every_new_field_should_round_trip() {
        let json = r#"{
            "rate_limits":[{"id":"five_hour","label":"5-hour limit","status":"warning","utilization":0.83,"resets_at_ms":10,"window_minutes":300}],
            "activity":{"kind":"retrying","message":"Overloaded","attempt":1,"max_attempts":10,"next_retry_at_ms":20,"since_ms":5},
            "settings":[{"id":"sandbox","label":"Sandbox","kind":"choice","choices":[{"id":"read-only","label":"Read only"}],"current":"read-only","applies":"next_turn"}],
            "mode_cycle":["default","acceptEdits","plan"],
            "rewind_options":[{"id":"files","label":"Restore files","description":"Restore files to before this message. The conversation is kept.","restores_files":true,"rewinds_conversation":false}],
            "background_tasks":[{"id":"b1","kind":"shell","description":"npm run dev","status":"running","started_at_ms":3,"command":"npm run dev"}]
        }"#;
        let session: SessionInfo = serde_json::from_str(json).unwrap();
        let back = serde_json::to_value(&session).unwrap();
        assert_eq!(
            back,
            serde_json::from_str::<serde_json::Value>(json).unwrap()
        );
        let activity: Activity =
            serde_json::from_str(r#"{"kind":"thinking_hard","message":"m","since_ms":1}"#).unwrap();
        assert_eq!(activity.kind, ActivityKind::Other);
    }

    #[test]
    fn given_an_elicitation_request_should_carry_its_server_and_url() {
        let json = r#"{"id":"e1","kind":"question","title":"Sign in","status":"pending","server":"github","url":"https://example.test/auth"}"#;
        let request: RuntimeRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.server.as_deref(), Some("github"));
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            serde_json::from_str::<serde_json::Value>(json).unwrap()
        );
    }

    #[test]
    fn given_each_action_and_result_should_round_trip_with_its_wire_name() {
        let actions = [
            r#"{"type":"list_sessions"}"#,
            r#"{"type":"open_session","session_id":"s1"}"#,
            r#"{"type":"fork","at_item_id":"u1"}"#,
            r#"{"type":"rewind","item_id":"u1","option_id":"files"}"#,
            r#"{"type":"redo"}"#,
            r#"{"type":"stop_task","task_id":"b1"}"#,
            r#"{"type":"context_breakdown"}"#,
            r#"{"type":"mcp_reconnect","server":"github"}"#,
            r#"{"type":"mcp_authenticate","server":"github"}"#,
            r#"{"type":"review","target":{"type":"base_branch","branch":"main"}}"#,
            r#"{"type":"review","target":{"type":"commit","sha":"abc","title":"fix"}}"#,
            r#"{"type":"review","target":{"type":"uncommitted"}}"#,
            r#"{"type":"review","target":{"type":"custom","instructions":"look at auth"}}"#,
            r#"{"type":"implement_plan","item_id":"pp"}"#,
            r#"{"type":"share"}"#,
            r#"{"type":"unshare"}"#,
            r#"{"type":"rename","title":"New"}"#,
            r#"{"type":"stats"}"#,
            r#"{"type":"saved_permissions"}"#,
            r#"{"type":"revoke_permission","id":"p1"}"#,
        ];
        for json in actions {
            let action: ConversationAction = serde_json::from_str(json).unwrap();
            assert!(json.contains(action.name()), "{json}");
            assert_eq!(serde_json::to_string(&action).unwrap(), json);
        }
        let results = [
            r#"{"type":"ok"}"#,
            r#"{"type":"sessions","sessions":[{"id":"s1","cwd":"/work","label":"Fix the parser"}]}"#,
            r#"{"type":"spawned","agent_id":"ag-2"}"#,
            r#"{"type":"context_breakdown","categories":[{"name":"System prompt","tokens":3000,"color_hint":"promptBorder"}],"total":3000,"window":200000}"#,
            r#"{"type":"auth_url","url":"https://x"}"#,
            r#"{"type":"share_url","url":"https://opncd.ai/s/1"}"#,
            r#"{"type":"stats","stats":{"period":"last 7 days","sessions":4,"messages":20,"days":7,"tokens":{"input_tokens":1,"output_tokens":2,"cache_read_tokens":0,"cache_write_tokens":0,"reasoning_tokens":0},"cost":{"amount":0.5,"currency":"USD"},"models":[{"model":"m","messages":3}],"tools":[{"name":"bash","calls":5,"failures":1}]}}"#,
            r#"{"type":"saved_permissions","rules":[{"id":"p1","permission":"bash","pattern":"git *","action":"allow"}]}"#,
        ];
        for json in results {
            let result: ActionResult = serde_json::from_str(json).unwrap();
            assert_eq!(serde_json::to_string(&result).unwrap(), json);
        }
        let unknown: ConversationAction = serde_json::from_str(r#"{"type":"teleport"}"#).unwrap();
        assert_eq!(unknown, ConversationAction::Unknown);
    }
}
