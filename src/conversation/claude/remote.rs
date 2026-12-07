//! Remote Control, asked for at launch (`OpenOptions::remote_control`).
//!
//! In `-p` stream-json mode Claude Code 2.1.335 ignores `--remote-control`
//! and `--rc`: no bridge starts. It turns Remote Control on for a
//! `remote_control` control request instead, replies with the session's
//! link and reports the bridge on `system/bridge_state`. Proven live
//! (`tests/fixtures/conversation/live/claude-remote-control.ndjson`).

use serde_json::{Value, json};

use super::super::driver::str_at;
use super::ClaudeDriver;
use crate::conversation::{Effect, Event, Item, ItemBody, ItemStatus, NoticeLevel};

impl ClaudeDriver {
    /// The request that turns Remote Control on, if it was asked for.
    pub(super) fn remote_control_request(&mut self) -> Option<Effect> {
        let asked = self.options.remote_control.clone()?;
        let mut request = json!({"enabled": true});
        if let Some(name) = asked.name.filter(|name| !name.trim().is_empty()) {
            request["name"] = json!(name);
        }
        Some(self.control("remote_control", request))
    }

    /// Claude's reply to it. Only the session's link is shown: the connect
    /// link carries the environment, so it is neither shown nor kept.
    pub(super) fn remote_control_answered(
        &mut self,
        id: &str,
        response: &Value,
        out: &mut Vec<Effect>,
    ) {
        let (level, text) = if str_at(response, "subtype") == "success" {
            let url = str_at(&response["response"], "session_url");
            (
                NoticeLevel::Info,
                if url.is_empty() {
                    "Remote Control is on.".to_owned()
                } else {
                    format!("Remote Control is on: {url}")
                },
            )
        } else {
            let error = str_at(response, "error");
            (
                NoticeLevel::Warning,
                if error.is_empty() {
                    "Remote Control didn't start.".to_owned()
                } else {
                    format!("Remote Control didn't start: {error}")
                },
            )
        };
        let id = self.id(id);
        out.push(remote_notice(id, level, text));
    }

    /// `system/bridge_state`: a bridge that fails is a warning; the states
    /// of one that works are not news.
    pub(super) fn bridge_state(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        if str_at(frame, "state") != "failed" {
            return;
        }
        let detail = str_at(frame, "detail");
        let text = if detail.is_empty() {
            "Remote Control stopped.".to_owned()
        } else {
            format!("Remote Control stopped: {detail}")
        };
        let uuid = str_at(frame, "uuid");
        let id = if uuid.is_empty() {
            self.id(&format!("bridge-{}", self.control_seq))
        } else {
            self.id(uuid)
        };
        out.push(remote_notice(id, NoticeLevel::Warning, text));
    }
}

fn remote_notice(id: String, level: NoticeLevel, text: String) -> Effect {
    Effect::event(Event::Item {
        item: Item::new(
            id,
            None,
            ItemStatus::Completed,
            ItemBody::Notice { level, text },
        ),
    })
}
