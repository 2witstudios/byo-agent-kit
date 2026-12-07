//! Actions and queries on a conversation (`conversation_action`): one
//! request carrying a tagged [`ConversationAction`], answered with a tagged
//! [`ActionResult`]. Each action family is gated by a flag in
//! [`Capabilities`](super::Capabilities) (see `Capabilities::allows`).
//!
//! A driver answers an action through [`Effect::ActionResult`](super::Effect)
//! with the [`ActionToken`] it was handed, at once or when the agent's reply
//! arrives. Actions a driver cannot do itself (an agent's server API, its
//! on-disk session list) are answered by a route the host registers for the
//! agent type. Fork and open-session answers ask the host to spawn a new chat
//! agent ([`ActionReply::Spawn`]).

use serde::{Deserialize, Serialize};

use super::{Cost, NativeSession, TokenCounts};

/// Where to point a review (Codex `/review`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReviewTarget {
    /// Staged, unstaged and untracked changes.
    Uncommitted,
    /// Everything on this branch since it left `branch`.
    BaseBranch { branch: String },
    Commit {
        sha: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        title: Option<String>,
    },
    /// The person's own review instructions.
    Custom { instructions: String },
}

/// Something to do to, or ask of, the agent's session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConversationAction {
    /// The agent's own sessions for this working directory. Answers `sessions`.
    /// A host serves it with [`Driver::list_sessions`](super::Driver::list_sessions)
    /// and its [`Effect::NativeSessions`](super::Effect::NativeSessions), so
    /// [`Driver::action`](super::Driver::action) never receives it.
    ListSessions,
    /// Open one of those sessions as a new chat agent in the same place.
    /// Answers `spawned`. The host does this itself, opening a driver with
    /// `OpenOptions::resume`.
    OpenSession {
        session_id: String,
    },
    /// Copy this session into a new chat agent, whole or cut at an item.
    /// Answers `spawned`. From a person's message the copy holds only the
    /// conversation before it, and the host puts that message's text in the
    /// new chat's composer. Before the first message there is nothing to
    /// copy, so drivers refuse it (`Unsupported`) and UIs hide it.
    Fork {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional))]
        at_item_id: Option<String>,
    },
    /// Go back to before a user message, the way `option_id` (one of
    /// `SessionInfo::rewind_options`) says.
    Rewind {
        item_id: String,
        option_id: String,
    },
    /// Undo the last rewind.
    Redo,
    /// Stop one of `SessionInfo::background_tasks`.
    StopTask {
        task_id: String,
    },
    /// What fills the context window. Answers `context_breakdown`.
    ContextBreakdown,
    McpReconnect {
        server: String,
    },
    /// Start signing an MCP server in. Answers `ok`, or `auth_url` to open.
    McpAuthenticate {
        server: String,
    },
    Review {
        target: ReviewTarget,
    },
    /// Approve a `plan_proposal` item and start carrying it out.
    ImplementPlan {
        item_id: String,
    },
    /// Publish the session. Answers `share_url`.
    Share,
    Unshare,
    Rename {
        title: String,
    },
    /// Usage statistics. Answers `stats`.
    Stats,
    /// The agent's remembered permission rules. Answers `saved_permissions`.
    SavedPermissions,
    RevokePermission {
        id: String,
    },
    /// An action added after this build (CONV-006): read, and refused as not
    /// supported. Never sent.
    #[serde(other)]
    #[cfg_attr(feature = "ts", ts(skip))]
    Unknown,
}

impl ConversationAction {
    /// The wire name, for messages and logs.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ListSessions => "list_sessions",
            Self::OpenSession { .. } => "open_session",
            Self::Fork { .. } => "fork",
            Self::Rewind { .. } => "rewind",
            Self::Redo => "redo",
            Self::StopTask { .. } => "stop_task",
            Self::ContextBreakdown => "context_breakdown",
            Self::McpReconnect { .. } => "mcp_reconnect",
            Self::McpAuthenticate { .. } => "mcp_authenticate",
            Self::Review { .. } => "review",
            Self::ImplementPlan { .. } => "implement_plan",
            Self::Share => "share",
            Self::Unshare => "unshare",
            Self::Rename { .. } => "rename",
            Self::Stats => "stats",
            Self::SavedPermissions => "saved_permissions",
            Self::RevokePermission { .. } => "revoke_permission",
            Self::Unknown => "unknown",
        }
    }
}

/// One part of the context window, such as system prompt, tools or messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ContextCategory {
    pub name: String,
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub tokens: u64,
    /// The agent's colour name for it, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub color_hint: Option<String>,
}

/// Usage of one model in [`SessionStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ModelUsage {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub messages: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tokens: Option<TokenCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub cost: Option<Cost>,
}

/// How often one tool ran, and how often it failed, in [`SessionStats`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ToolUsage {
    pub name: String,
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub calls: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub failures: Option<u64>,
}

/// Usage statistics (OpenCode `opencode stats --json`). Every field is
/// what the agent reported; absent when it did not.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SessionStats {
    /// The span covered, as the agent names it (such as "last 7 days").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub period: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub sessions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub messages: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    pub days: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tokens: Option<TokenCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub cost: Option<Cost>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelUsage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolUsage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum PermissionAction {
    Allow,
    Deny,
    Ask,
    #[serde(other)]
    Other,
}

/// A permission rule the agent remembers, such as "always allow `git *`".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct SavedPermission {
    pub id: String,
    /// The permission it is about, such as `bash` or `edit`.
    pub permission: String,
    pub pattern: String,
    pub action: PermissionAction,
}

/// The answer to a [`ConversationAction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ActionResult {
    /// Done; nothing more to say.
    Ok,
    /// The agent's own sessions, as [`Driver::list_sessions`](super::Driver::list_sessions)
    /// reports them.
    Sessions {
        sessions: Vec<NativeSession>,
    },
    /// A new chat agent was started.
    Spawned {
        agent_id: String,
    },
    ContextBreakdown {
        categories: Vec<ContextCategory>,
        #[cfg_attr(feature = "ts", ts(type = "number"))]
        total: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
        window: Option<u64>,
    },
    /// Open this page to finish (MCP sign-in).
    AuthUrl {
        url: String,
    },
    ShareUrl {
        url: String,
    },
    Stats {
        stats: SessionStats,
    },
    SavedPermissions {
        rules: Vec<SavedPermission>,
    },
    /// A result added after this client was built (CONV-006). Never sent.
    #[serde(other)]
    #[cfg_attr(feature = "ts", ts(skip))]
    Unknown,
}

/// How a chat agent opened its session: as an existing native session, or as
/// a fork of one. Stored with the agent so a restart opens it the same way.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionOrigin {
    /// Resume `session_id` as is.
    Open { session_id: String },
    /// Open a copy of `session_id`, cut after `native_at` (the agent's own
    /// message ID) when set.
    Fork {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        native_at: Option<String>,
    },
}

impl SessionOrigin {
    /// The native session the agent is opened from.
    pub fn session_id(&self) -> &str {
        match self {
            Self::Open { session_id } | Self::Fork { session_id, .. } => session_id,
        }
    }
}

/// Identifies one action handed to a driver, so its answer finds its way back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActionToken(pub u64);

/// What a driver or host route answers an action with.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionReply {
    /// Send this to the client.
    Result(ActionResult),
    /// Start a new chat agent of the same type in the same place, opened
    /// this way; the client is sent `spawned` with its ID.
    Spawn(SessionOrigin),
}

impl From<ActionResult> for ActionReply {
    fn from(result: ActionResult) -> Self {
        Self::Result(result)
    }
}
