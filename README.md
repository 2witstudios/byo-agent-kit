# BYO Agent Kit

BYO Agent Kit is a Rust library for hosting agents that speak the Agent Client Protocol (ACP). It turns JSON-RPC frames into typed conversation events and provides a reducer for rendering or persisting the conversation.

The driver handles initialization, opening and resuming native sessions, prompts, streams, interrupts, permission requests, and supported forms. Optional agent controls depend on negotiated capabilities. The embedding host runs the child process, owns its working directory and storage, and decides who can submit input or answer permission requests.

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
