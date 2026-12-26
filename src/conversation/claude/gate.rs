//! Claude Code held to the host's [`ToolGate`].
//!
//! The host registers hooks in `initialize` and is asked as `hook_callback`
//! control requests (2.1.358; not documented, the form is the Agent SDK's).
//! `PreToolUse` comes before every call, sub-agents' and allowed ones too, and
//! its refusal wins over every rule. The commands a skill or slash command
//! brings (`` !`…` ``) skip it and come as `PreSkillShellCommand`. Hooks of the
//! host's run even where `disableAllHooks` is set. A hook that fails leaves the
//! call to the person's rules, and what those would ask about is refused here.

use super::*;
use crate::conversation::{GateAnswer, GatedCall};

/// Long for a function call: Claude refuses the tool when it runs out.
const TIMEOUT_SECS: u32 = 30;
/// Comes with every message, before Claude answers it: that Claude asks the
/// host at all.
const PROOF: &str = "UserPromptSubmit";
const TOOL: &str = "PreToolUse";
const SKILL_COMMAND: &str = "PreSkillShellCommand";

impl ClaudeDriver {
    pub(super) fn initialize_request(&self) -> Value {
        let mut request = json!({"subtype": "initialize"});
        if self.options.tool_gate.is_some() {
            let hook = |event: &str| {
                let hook = json!([{
                    "matcher": null,
                    "hookCallbackIds": [event],
                    "timeout": TIMEOUT_SECS,
                }]);
                (event.to_owned(), hook)
            };
            let hooks = [PROOF, TOOL, SKILL_COMMAND].map(hook);
            request["hooks"] = Value::Object(hooks.into_iter().collect());
        }
        request
    }

    /// Answer a `hook_callback`.
    pub(super) fn gated(&mut self, frame: &Value, out: &mut Vec<Effect>) {
        self.gate_seen = true;
        let input = &frame["request"]["input"];
        let event = str_at(input, "hook_event_name");
        let request_id = str_at(frame, "request_id");
        let answer = match event {
            PROOF => json!({}),
            _ => self.gate_answer(event, input),
        };
        out.push(answered(request_id, answer));
    }

    fn gate_answer(&self, event: &str, input: &Value) -> Value {
        let cwd = match str_at(input, "cwd") {
            "" => &self.options.cwd,
            cwd => cwd,
        };
        let answer = match (&self.options.tool_gate, str_at(input, "tool_name")) {
            (Some(gate), tool) if matches!(event, TOOL | SKILL_COMMAND) && !tool.is_empty() => gate
                .ask(GatedCall {
                    tool,
                    input: &input["tool_input"],
                    cwd,
                }),
            _ => GateAnswer::Refuse("the app could not tell what this would run".into()),
        };
        let (decision, reason) = match answer {
            GateAnswer::Rules => return json!({}),
            GateAnswer::Allow => ("allow", None),
            GateAnswer::Refuse(reason) => ("deny", Some(reason)),
        };
        let mut output = json!({"hookEventName": event, "permissionDecision": decision});
        if let Some(reason) = reason {
            output["permissionDecisionReason"] = reason.into();
        }
        json!({"hookSpecificOutput": output})
    }

    /// Refuse what neither the gate nor the person's rules allowed. The
    /// agent's own questions still go to the person.
    pub(super) fn refuse_unlisted(&self, frame: &Value, out: &mut Vec<Effect>) -> bool {
        let body = &frame["request"];
        if self.options.tool_gate.is_none() || str_at(body, "tool_name") == "AskUserQuestion" {
            return false;
        }
        let why = without_escapes(str_at(body, "decision_reason"));
        let mut message = "This session can't do that, and nobody is asked for more.".to_owned();
        if !why.is_empty() {
            message.push(' ');
            message.push_str(&why);
        }
        out.push(answered(
            str_at(frame, "request_id"),
            json!({"behavior": "deny", "message": message}),
        ));
        true
    }

    /// Stop a session whose model answers though Claude never asked the host
    /// anything: it would not ask about its tools either.
    pub(super) fn ungated(&mut self, frame: &Value, out: &mut Vec<Effect>) -> bool {
        if self.options.tool_gate.is_none()
            || self.gate_seen
            || str_at(frame, "type") != "stream_event"
        {
            return false;
        }
        let error = "Claude Code did not ask the app about its tools, so the session was stopped. Its managed settings may not allow it.";
        out.push(Effect::event(Event::Item {
            item: Item::new(
                self.id("open-error"),
                None,
                ItemStatus::Completed,
                ItemBody::Notice {
                    level: NoticeLevel::Error,
                    text: error.into(),
                },
            ),
        }));
        out.extend(self.interrupt());
        self.open_error = Some(error.into());
        self.pump(out);
        true
    }
}

fn answered(request_id: &str, response: Value) -> Effect {
    Effect::Write(json!({
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": request_id,
            "response": response,
        },
    }))
}
