mod chat;

fn main() -> chat::Result<()> {
    let mut args = std::env::args().skip(1);
    let agent = args
        .next()
        .ok_or("Pass an agent (such as claude, codex, opencode or pi) and a prompt after --.")?;
    let prompt = args.collect::<Vec<_>>().join(" ");
    chat::run(&agent, &prompt)
}
