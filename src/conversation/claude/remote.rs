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
        // The reply says it all, a failure the bridge already reported too.
        self.bridge_failed = None;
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
            let why = remote_control_why(
                str_at(response, "error"),
                str_at(response, "error_code") == "remote_control_auth",
            );
            (
                NoticeLevel::Warning,
                match why {
                    Some(why) => format!("Remote Control didn't start: {why}"),
                    None => "Remote Control didn't start.".to_owned(),
                },
            )
        };
        let id = self.id(id);
        out.push(remote_notice(id, level, text));
    }

    /// `system/bridge_state`: a bridge that fails is a warning; the states
    /// of one that works are not news. A failure while our request waits is
    /// held for Claude's reply, which follows it and says the same, and is
    /// reported if Claude exits before replying.
    pub(super) fn bridge_state(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        if str_at(frame, "state") != "failed" {
            return;
        }
        let why = remote_control_why(
            str_at(frame, "detail"),
            str_at(frame, "failure_kind") == "auth",
        );
        if self.remote_control_asking() {
            self.bridge_failed = Some(why);
            return;
        }
        let text = match why {
            Some(why) => format!("Remote Control stopped: {why}"),
            None => "Remote Control stopped.".to_owned(),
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

impl ClaudeDriver {
    fn remote_control_asking(&self) -> bool {
        self.controls
            .values()
            .any(|request| request["subtype"] == "remote_control")
    }

    /// Claude exits with our request unanswered: the bridge failure it
    /// reported meanwhile, if any, is all the person will hear of it.
    pub(super) fn remote_control_unanswered(&mut self) -> Option<Effect> {
        let why = self.bridge_failed.take()?;
        if !self.remote_control_asking() {
            return None;
        }
        let text = match why {
            Some(why) => format!("Remote Control didn't start: {why}"),
            None => "Remote Control didn't start.".to_owned(),
        };
        let id = self.id(&format!("bridge-{}", self.control_seq));
        Some(remote_notice(id, NoticeLevel::Warning, text))
    }
}

/// Why, in words. For a lost sign-in Claude says only "/login"
/// (`remote_control_auth`, failure kind `auth`: "sign in again").
fn remote_control_why(text: &str, sign_in: bool) -> Option<String> {
    if sign_in {
        return Some("sign in to Claude Code again (/login).".to_owned());
    }
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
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
