# BYO Agent Kit

**Build your own UI for Claude Code, Codex, and OpenCode.** Design the chat, workflows, and approval experience around your product. Users connect through their agent’s supported setup, and inference runs under their provider account.

BYO Agent Kit gives your Rust app one conversation model for streaming replies, tool activity, edits, approval prompts, and session controls. Each driver reports the capabilities its agent supports.

[Run the quickstart](#run-the-quickstart) · [Install the Rust crate](#install) · [Try ACP chat in PurePoint](#try-acp-chat-in-purepoint)

## Run the quickstart

Clone this repository and install Rust 1.91 or later. Put the agent you want to try on your `PATH` and set up its provider account in that agent. Each command opens a fresh temporary workspace and sends one prompt.

| Agent | Protocol | Try it |
| --- | --- | --- |
| Claude Code | Native `stream-json` | `cargo run --locked --example agent_chat -- claude "Reply with a short greeting."` |
| Codex | Native `codex app-server` | `cargo run --locked --example agent_chat -- codex "Reply with a short greeting."` |
| OpenCode | Agent Client Protocol (`opencode acp`) | `cargo run --locked --example agent_chat -- opencode "Reply with a short greeting."` |
| pi | Native `pi --mode rpc` | `cargo run --locked --example agent_chat -- pi "Reply with a short greeting."` |

The example also takes the ID of any agent under [Supported agents](#supported-agents). It asks before edits and commands where the kit knows how to make the agent do so (`AgentInfo::ask_mode`); the others run with their own settings.

To try an approval with OpenCode, set a default model in OpenCode, then ask it to edit the demo file. The example configures OpenCode to ask before edits. [OpenCode ACP setup](https://opencode.ai/docs/cli/acp/#authentication)

```sh
cargo run --locked --example agent_chat -- opencode "Use the edit tool to change demo.txt to Hello from OpenCode."
```

Choose the one-time approval to let OpenCode update the file and reply.

## Try ACP chat in PurePoint

[PurePoint](https://github.com/2witstudios/PurePoint) is the reference app. It gives coding agents a workspace with custom prompts, isolated worktrees, and live diffs. In Point Guard, you can connect a compatible agent such as OpenCode, follow its replies and tool activity in chat, and approve an edit from the conversation. [See the ACP integration](https://github.com/2witstudios/PurePoint/pull/384).

To try an approval in Point Guard, install [PurePoint](https://github.com/2witstudios/PurePoint/releases) and connect OpenCode as described below.

1. In a test workspace, create `demo.txt` with a line of sample text. Add an `opencode.json` that asks before edits and shell commands. See [OpenCode permissions](https://opencode.ai/docs/permissions/).

   ```json
   {
     "permissions": [
       { "action": "edit", "resource": "*", "effect": "ask" },
       { "action": "shell", "resource": "*", "effect": "ask" }
     ]
   }
   ```

2. In **Settings → Point Guard**, choose **Custom ACP agent**. Set the command to the absolute path of OpenCode and enter `acp` as the argument. See [Point Guard setup](https://github.com/2witstudios/PurePoint/blob/main/docs/product/point-guard-setup.md#choosing-an-acp-backend).
3. Open Point Guard in the test workspace and send “Use the edit tool to change `demo.txt` to `Hello from OpenCode.`” Review the permission request in the chat and approve it to continue the edit.

## Supported agents

`AGENTS` lists every agent the kit knows: its program, the arguments that start its structured mode, how to sign in, and how far it has been checked. Read it instead of keeping your own list.

| Checked | Agents |
| --- | --- |
| Whole conversations with the real program | Claude Code, Codex, OpenCode, pi (with a scripted model) |
| A message, its reply and a session title from the real program, with a stand-in for its model | GitHub Copilot, Gemini CLI, Kimi Code, Qwen Code, Kilo Code, Goose, Mistral Vibe |
| The opening handshake only, signed out | Antigravity, MiniMax Code, Cursor, Grok Build, Droid, Qoder, Auggie, Kiro, Cline, Devin |

For the last two rows, tools and approvals follow the protocol and each agent's documentation, and so do replies in the last. None has been tried in a signed-in session.

**Signing in.** When an ACP agent refuses a session because nobody is signed in, the driver signs in once with a saved login. Set `OpenOptions::auth_method` to choose the method. Antigravity and Qoder can open a browser to finish, but not with `OpenOptions::restore_only` unless you chose the method.

**pi runs tools without asking.** To get approvals, write `pi::APPROVAL_EXTENSION` to a file and pass its path as `OpenOptions::approval_extension`. Without it, a pi session opens only with `PermissionMode::Auto` or `AgentDefault`. pi 0.99.0 or later is needed. Another pi extension can still change a tool call after you approved it.

**Asking first.** `PermissionMode::Ask` and `AcceptEdits` open an ACP agent only when the kit knows which of its modes does that, and only once the agent confirms it is in that mode. Set `OpenOptions::agent` to the agent's `id`. Any other ACP agent, OpenCode and Cursor included, refuses these two and says why; open it with `AgentDefault` to keep its own settings, which may let it act without asking.

| Agent | `Ask` | `AcceptEdits` |
| --- | --- | --- |
| Gemini CLI | `default` | `autoEdit` |
| Qwen Code | `default` | `auto-edit` |
| Mistral Vibe | `ask` | `accept-edits` |
| Kimi Code | `default` | refused |
| Goose | `approve` | refused |

These come from each agent's source. The real programs confirmed the `Ask` ones, with a stand-in for the model; the `AcceptEdits` ones have not been tried. The agent's own rules still apply: a command its settings allow runs without asking.

## Install

```toml
[dependencies]
byo-agent-kit = "0.1.0-alpha.4"
```

To pin the exact release commit instead, depend on the release tag:

```toml
byo-agent-kit = { version = "=0.1.0-alpha.4", git = "https://github.com/2witstudios/byo-agent-kit.git", tag = "v0.1.0-alpha.4" }
```

The optional `ts` feature adds `ts_rs::TS` implementations to the shared conversation types. The minimum supported Rust version is 1.91.

## Embed it in your app

The [agent chat example](examples/agent_chat.rs) has one [process and conversation loop](examples/chat/mod.rs) for all three agents. Pass `claude`, `codex`, or `opencode` to `DriverKind::for_agent`, then construct the driver with `DriverKind::open`. Run the corresponding executable in your workspace with `DriverKind::default_protocol_args` followed by `Driver::launch_args`. Your app owns the child process, working directory, storage, and access controls.

1. Start the driver and write each `Effect::Write` as a JSON line to the agent’s stdin. Decode each line from stdout and pass it to `Driver::handle`.
2. Process effects in order. Apply each `Effect::Event` to a `Conversation` and render its `Snapshot` in your UI.
3. When the snapshot contains a pending approval, render its options and pass the user’s choice to `Driver::respond`. Use the driver’s reported capabilities to decide which controls to show.

To resume a conversation, pass its native session ID as `OpenOptions::resume` and reuse the original working directory. Set `require_exact_resume` when a failed load should leave the original session selected until the user chooses another. Use `AcpDriver::with_client_info` or `CodexDriver::with_client_info` to send your app’s name, title, and version.

### Adding your own MCP servers

Give a session tools from your app with `OpenOptions::mcp_servers`. They are added to new, resumed and forked sessions, beside the person's own servers.

1. Build the list with `McpServers::new`. It refuses anything some agent would change or drop, such as a name with a space or a command that is not an absolute path.
2. Call `DriverKind::mcp_servers_file`. For Claude Code and pi it returns the contents of a file. Write it anew for each launch, outside the working folder, where only the person can read it, and pass its path with `McpServers::written_to`. Codex and ACP agents return `None`: they get the servers over the connection.
3. Delete the file once the agent has exited.

For Claude Code, Codex and pi, `SessionInfo::mcp_servers` says whether each server connected; for pi, once its first turn starts. Treat a server that is not listed as one that failed.

If the person already has a server of the same name:

| Agent | What happens |
| --- | --- |
| Codex, pi | Yours is named `<name>-2`, and the session says so |
| Claude Code | Yours is used in place of theirs |
| ACP agents | Up to the agent |

**Credentials.** A server's variables are put in neither the agent's own environment nor a command line. But the agent runs as the same person and can find them if it looks, so give a server nothing worth more than the agent's own access. For Codex and ACP agents they are in the frames you write to the agent: do not log those.

### Session controls and actions

Show a control only when the agent offers it. `Snapshot::capabilities` says which controls the agent takes, and `SessionInfo` carries what it offers for them.

- **Model, mode and effort.** Pick from `SessionInfo::models`, `modes` and `efforts`, then call `Driver::set_model`, `set_mode` or `set_effort`. `mode_cycle` is the order Shift+Tab steps through modes.
- **Settings.** `SessionInfo::settings` lists the agent's own options, such as Claude Code's output style or Codex's sandbox. Each setting has its choices and says whether it applies at once or from the next turn. Change one with `Driver::set_setting`.
- **Actions.** Once `Capabilities::allows` accepts a `ConversationAction`, hand it to `Driver::action` with an `ActionToken`. Actions cover rewind, fork, review, rename, MCP sign-in and more. The answer comes back as `Effect::ActionResult` with the same token, at once or after the agent replies. A reply of `ActionReply::Spawn` asks your app to open a new chat from its `SessionOrigin`, such as a fork through `OpenOptions::fork`. Give up after a timeout of your choice.
- **Sessions.** Two session actions are your app's own, not `Driver::action`'s. For `ListSessions`, call `Driver::list_sessions` and read the answer from `Effect::NativeSessions`. For `OpenSession`, open a new driver with the session's ID as `OpenOptions::resume`.
- **Limits and activity.** `SessionInfo::rate_limits` lists every usage window the agent reports. `SessionInfo::activity` says what the agent is doing between replies, such as retrying or compacting.

`Conversation` applies every transcript change for you. `Event::ItemsRemoved` takes rewound or undone items out of the snapshot. Each question that ends leaves an `ItemBody::Question` with its outcome. A message that asked for a code review carries its target in `ItemBody::UserMessage::review`. `NativeSession::updated_at_ms` and `created_at_ms` give the age of each listed session, when the agent reports it.

## Provider terms

Each person connects their own account using the agent’s supported setup. Usage and billing follow that account’s plan and provider terms. Commercial resale of subscription access is outside the intended use.

## Build and release

```sh
cargo build --locked
cargo test --locked --all-features
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo package --locked --all-features
```

Update the manifest, lockfile, and changelog for each release, then push a matching `v<version>` tag. CI builds and tests the tagged code on Linux, macOS, and Windows. The release job publishes the verified Cargo source archive and its SHA-256 checksum on GitHub. Versions with a SemVer prerelease suffix are marked as prereleases.
