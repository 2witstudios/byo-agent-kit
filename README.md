# BYO Agent Kit

Give your users an in-app assistant powered by an AI agent they already use. They connect a compatible agent through their existing account, so you can offer AI features without managing inference billing.

BYO Agent Kit is a Rust library for the Agent Client Protocol (ACP). Your app launches the agent. The kit turns its replies, tool calls, and approval requests into structured conversation state you can render in your own UI.

## See it in PurePoint

[PurePoint](https://github.com/2witstudios/PurePoint) is the reference app. BYO Agent Kit was extracted from its ACP driver. Point Guard shows the experience an app can build around an agent's streaming replies, tool activity, and approval prompts. PurePoint’s switch to the standalone crate is tracked in [PR #384](https://github.com/2witstudios/PurePoint/pull/384).

To try an approval in Point Guard, install and connect OpenCode as described below.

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

The same approach works for a personal research workbench or project dashboard that puts your agent beside the files and controls you use every day.

## Try a reply and an approval with OpenCode

From a checkout of this repository, have Rust 1.91 or later and OpenCode on your `PATH`. Connect a provider account in OpenCode with `opencode auth login` and set a default model if needed. The example uses OpenCode’s built-in `opencode acp` command. See the [OpenCode ACP authentication guide](https://opencode.ai/docs/cli/acp/#authentication).

```sh
cargo run --locked --example opencode_chat -- "Reply with a short greeting."
```

The example sends your prompt and prints the agent’s reply. It also creates a sample file in a temporary workspace and configures OpenCode to ask before editing. To try the approval path, run the command below and choose the one-time approval when OpenCode asks.

```sh
cargo run --locked --example opencode_chat -- "Use the edit tool to change demo.txt to Hello from OpenCode."
```

With OpenCode 2.1.3 and a local test provider, the edit paused at this prompt. Choosing **Allow once** let OpenCode update the file and reply.

```text
Permission requested: Edit a file
  1. Allow once
  2. Reject
```

## Install

```toml
[dependencies]
byo-agent-kit = { version = "=0.1.0-alpha.1", git = "https://github.com/2witstudios/byo-agent-kit.git", tag = "v0.1.0-alpha.1" }
```

The optional `ts` feature adds `ts_rs::TS` implementations to the shared conversation types. The minimum supported Rust version is 1.91.

## Use the driver

The [OpenCode example](examples/opencode_chat.rs) shows the full loop from launching the child process to sending a prompt and handling an approval. Your host owns the working directory, app storage, and access controls.

Write each `Effect::Write` as a JSON line to the agent’s stdin. Decode each line from its stdout and pass it to `Driver::handle`. Process effects in order and apply each `Effect::Event` to a `Conversation` to produce a `Snapshot` for your UI.

For an existing conversation, pass its native session ID as `OpenOptions::resume` and reuse the original working directory. Set `require_exact_resume` when a failed load should leave the original session selected until the user explicitly chooses another. Use `AcpDriver::with_client_info` to send your host's ACP client name, title, and version.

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
