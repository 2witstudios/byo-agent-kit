//! What a person sends to a chat agent: text, plus images and files it names.
//!
//! The drivers turn a [`UserMessage`] into each agent's own input (Claude
//! content blocks, Codex input items, ACP prompt parts).

use serde::{Deserialize, Serialize};

#[doc(hidden)]
// The marker is stored in native conversation history and must stay compatible
// with sessions started before the drivers moved into this crate.
pub const SENDER_CONTEXT_PREFIX: &str = "PurePoint sender context (informational): ";

/// One message from the person.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct UserMessage {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sender: Option<Sender>,
    /// Images sent with it, sent only when the agent takes them
    /// (`Capabilities::attachments`).
    #[serde(default)]
    pub attachments: Vec<Attachment>,
    /// Files the person named with `@`.
    #[serde(default)]
    pub mentions: Vec<Mention>,
}

/// Best-effort context from the project manifest or the submission path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Sender {
    pub source: SenderSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub worktree_id: Option<String>,
    /// The computer the message came from, for a message sent from another
    /// computer ([`SenderSource::MeshPeer`]). The receiving computer fills
    /// it from the caller's verified identity, never from the message
    /// itself; `id` and `name` are then what the caller claimed. Absent on
    /// a message from this computer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub machine: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum SenderSource {
    ManagedAgent,
    UnresolvedAgent,
    Cli,
    Ui,
    Trigger,
    /// Sent from another computer. `machine` names that computer; the
    /// agent `id` it gives is informational, since only the computer is
    /// verified.
    MeshPeer,
}

impl Sender {
    pub fn from_source(source: SenderSource) -> Self {
        Self {
            source,
            id: None,
            name: None,
            worktree_id: None,
            machine: None,
        }
    }
}

impl UserMessage {
    /// Fingerprint the client payload before resolving provenance or paths.
    pub fn submission_fingerprint(&self, sender_agent_id: Option<&str>, ui: bool) -> String {
        use sha2::{Digest, Sha256};
        let payload = serde_json::to_vec(&(
            &self.text,
            &self.attachments,
            &self.mentions,
            sender_agent_id,
            ui,
        ))
        .expect("a conversation input contains only serializable data");
        use base64::Engine as _;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(payload))
    }

    /// Whether the host says that the person at this computer wrote it.
    pub(crate) fn is_the_persons(&self) -> bool {
        let source = self.sender.as_ref().map(|sender| sender.source);
        matches!(source, Some(SenderSource::Ui | SenderSource::Cli))
    }

    /// Send identity as separate native text, after the original prompt and
    /// its native parts. Drivers decide whether a native command can take it.
    #[doc(hidden)]
    pub fn sender_context(&self) -> Option<String> {
        let sender = self.sender.as_ref()?;
        Some(format!(
            "{SENDER_CONTEXT_PREFIX}{sender_json}",
            sender_json = serde_json::json!(sender)
        ))
    }
}

/// A file uploaded with a message, already on the daemon's disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Attachment {
    pub path: String,
    /// Its media type, such as `image/png`.
    pub mime: String,
}

/// A file the person named with `@`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Mention {
    pub path: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_a_sender_from_before_machine_should_read_and_write_the_same_shape() {
        // given: a sender as an older version writes it
        let old = r#"{"source":"managed_agent","id":"ag-1","name":"Builder","worktree_id":"wt-1"}"#;

        // when
        let sender: Sender = serde_json::from_str(old).unwrap();

        // then: no machine, and it writes back byte for byte
        assert_eq!(sender.machine, None);
        assert_eq!(serde_json::to_string(&sender).unwrap(), old);
        assert_eq!(
            serde_json::to_string(&Sender::from_source(SenderSource::Cli)).unwrap(),
            r#"{"source":"cli"}"#
        );
    }

    #[test]
    fn given_a_sender_from_another_computer_should_round_trip_its_machine() {
        // given
        let sender = Sender {
            source: SenderSource::MeshPeer,
            id: Some("ag-1".into()),
            name: None,
            worktree_id: None,
            machine: Some("m-mini".into()),
        };

        // when
        let json = serde_json::to_string(&sender).unwrap();

        // then
        assert_eq!(
            json,
            r#"{"source":"mesh_peer","id":"ag-1","machine":"m-mini"}"#
        );
        assert_eq!(serde_json::from_str::<Sender>(&json).unwrap(), sender);
        let message = UserMessage {
            sender: Some(sender),
            ..Default::default()
        };
        assert_eq!(
            message.sender_context().unwrap(),
            format!(
                r#"{SENDER_CONTEXT_PREFIX}{{"id":"ag-1","machine":"m-mini","source":"mesh_peer"}}"#
            )
        );
    }

    #[test]
    fn given_a_message_with_attachments_and_mentions_should_round_trip_through_json() {
        // given
        let message = UserMessage {
            sender: None,
            text: "What is in this screenshot?".into(),
            attachments: vec![Attachment {
                path: "/tmp/pu/attachments/shot.png".into(),
                mime: "image/png".into(),
            }],
            mentions: vec![Mention {
                path: "src/main.rs".into(),
            }],
        };

        // when
        let json = serde_json::to_value(&message).unwrap();
        let back: UserMessage = serde_json::from_value(json.clone()).unwrap();

        // then
        assert_eq!(back, message);
        assert_eq!(
            json,
            serde_json::json!({
                "text": "What is in this screenshot?",
                "attachments": [{"path": "/tmp/pu/attachments/shot.png", "mime": "image/png"}],
                "mentions": [{"path": "src/main.rs"}],
            })
        );
    }

    #[test]
    fn given_text_alone_should_read_with_no_attachments_or_mentions() {
        // when
        let message: UserMessage = serde_json::from_str(r#"{"text":"hi"}"#).unwrap();

        // then
        assert_eq!(
            message,
            UserMessage {
                text: "hi".into(),
                ..Default::default()
            }
        );
    }
}
