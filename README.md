# BYO Agent Kit

Give your app a rich, custom chat interface backed by the AI agent you already use and subscribe to. BYO Agent Kit is a Rust library that connects your app to an agent through the Agent Client Protocol (ACP). You design the chat experience, and the agent runs with the account and plan its user has set up.

## What you can build

- **Bring-your-own-agent support for your app.** Let people connect a compatible agent they already use, then give them streaming replies, tool activity, approval prompts, and resumable threads in your own interface.
- **A custom tool for yourself.** Build a personal research workbench or project dashboard that puts your agent beside the files and controls you use every day.

Each person uses their own agent account, subject to their provider’s terms. Commercial resale of subscription access is outside the intended use.

## How it fits into your app

Choose an agent that speaks ACP directly or through a compatible adapter. Your Rust host launches it as a child process and manages its working directory, app storage, and access controls. BYO Agent Kit handles the ACP exchange over stdin and stdout and turns replies into typed events. Apply those events to a `Conversation` and render its snapshot to show streaming text, tool activity, approvals, and supported forms. The driver also sends prompts, interrupts turns, and can reopen an existing native session when the agent supports it.

## Install

```toml
[dependencies]
byo-agent-kit = { version = "=0.1.0-alpha.1", git = "https://github.com/2witstudios/byo-agent-kit.git", tag = "v0.1.0-alpha.1" }
```

The optional `ts` feature adds `ts_rs::TS` implementations to the shared conversation types. The minimum supported Rust version is 1.91.

## Use the driver

```rust
use byo_agent_kit::{AcpDriver, Driver, Effect, OpenOptions};

let mut driver = AcpDriver::new(OpenOptions {
    cwd: std::env::current_dir()?.display().to_string(),
    ..OpenOptions::default()
});

for effect in driver.start() {
    if let Effect::Write(frame) = effect {
        // Write this JSON frame as one line to the ACP agent's stdin.
        println!("{frame}");
    }
}
# Ok::<(), std::io::Error>(())
```

Decode each line from the agent's stdout as a JSON object and pass it to `Driver::handle`. Process effects in order. Write each `Effect::Write` back to the agent and apply each `Effect::Event` to a `Conversation` to produce a `Snapshot`.

For an existing conversation, pass its native session ID as `OpenOptions::resume` and reuse the original working directory. Set `require_exact_resume` when a failed load should leave the original session selected until the user explicitly chooses another. Use `AcpDriver::with_client_info` to send your host's ACP client name, title, and version.

## Build and release

```sh
cargo build --locked
cargo test --locked --all-features
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo package --locked --all-features
```

Update the manifest, lockfile, and changelog for each release, then push a matching `v<version>` tag. CI builds and tests the tagged code on Linux, macOS, and Windows. The release job publishes the verified Cargo source archive and its SHA-256 checksum on GitHub. Versions with a SemVer prerelease suffix are marked as prereleases.
