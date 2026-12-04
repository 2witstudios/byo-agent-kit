mod chat;

fn main() -> chat::Result<()> {
    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    chat::run("opencode", &prompt)
}
