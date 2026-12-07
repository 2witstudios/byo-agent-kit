//! Claude Code's own saved sessions, read from disk (SES-A).
//!
//! No stream-json control request lists the local sessions of a folder; the
//! Agent SDK's `listSessions` reads the transcripts Claude Code writes to
//! `<config>/projects/<folder>/<session-id>.jsonl`, and so does this. The
//! folder name is the working directory with every character that is not an
//! ASCII letter or digit replaced by `-`. Names longer than 200 characters
//! are cut and given a hash suffix, which is matched here by prefix.
//!
//! The title is the latest `custom-title` record (`-n`, `/rename`,
//! `rename_session`), else the latest `ai-title`, else the latest
//! `last-prompt`, else the first prompt the person typed.
//! See `docs/research/cli-parity-audits/claude-captures.md` §4 in PurePoint.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde_json::Value;

use crate::conversation::NativeSession;

const LONGEST_NAME: usize = 200;

/// Where Claude Code keeps its state: `$CLAUDE_CONFIG_DIR` when set, else
/// `~/.claude`.
pub fn config_dir(home: &Path, claude_config_dir: Option<&str>) -> PathBuf {
    match claude_config_dir.filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => home.join(".claude"),
    }
}

/// The folder name Claude Code gives a working directory's sessions.
pub fn project_folder(cwd: &str) -> String {
    cwd.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// The folders that may hold `cwd`'s sessions. A long name is cut and given
/// a hash suffix, so several working directories can share its prefix:
/// `shared` says their sessions must be checked against `cwd`.
fn project_dirs(config_dir: &Path, cwd: &str) -> (Vec<PathBuf>, bool) {
    let projects = config_dir.join("projects");
    let name = project_folder(cwd);
    if name.len() <= LONGEST_NAME {
        let dir = projects.join(&name);
        return (dir.is_dir().then_some(dir).into_iter().collect(), false);
    }
    let prefix = format!("{}-", &name[..LONGEST_NAME]);
    let dirs = fs::read_dir(&projects)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
        .map(|entry| entry.path())
        .collect();
    (dirs, true)
}

/// Claude Code's sessions for `cwd`, newest first. A folder Claude Code never
/// worked in has none. `cwd` is resolved through symlinks first, as Claude
/// Code does (`/tmp` is `/private/tmp` on macOS).
pub fn list_sessions(config_dir: &Path, cwd: &str) -> std::io::Result<Vec<NativeSession>> {
    let real = fs::canonicalize(cwd)
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| cwd.to_owned());
    let (mut dirs, mut shared) = project_dirs(config_dir, &real);
    if dirs.is_empty() {
        (dirs, shared) = project_dirs(config_dir, cwd);
    }
    let mut found: Vec<(SystemTime, NativeSession)> = Vec::new();
    for entry in dirs
        .iter()
        .map(fs::read_dir)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
    {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") || !path.is_file() {
            continue;
        }
        // The ID goes to `--resume`: never one that reads as a flag.
        let Some(id) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|id| !id.is_empty() && !id.starts_with('-'))
        else {
            continue;
        };
        let modified = fs::metadata(&path)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let file = match fs::File::open(&path) {
            Ok(file) => file,
            Err(_) => continue,
        };
        let Some((recorded, mut session)) = scan(id, BufReader::new(file)) else {
            continue;
        };
        // Folder names are not unique (`/w/a-b` and `/w/a/b` share one, and
        // long names share a prefix): a working directory the transcript
        // records must be this one. A shared folder needs that evidence; in
        // this cwd's own folder, the folder is the evidence.
        let verified = match recorded.as_deref() {
            Some(recorded) => recorded == real || recorded == cwd,
            None => !shared,
        };
        if verified {
            session.cwd = recorded.unwrap_or_else(|| real.clone());
            session.updated_at_ms = modified
                .duration_since(SystemTime::UNIX_EPOCH)
                .ok()
                .and_then(|since| i64::try_from(since.as_millis()).ok());
            found.push((modified, session));
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(found.into_iter().map(|(_, session)| session).collect())
}

/// One transcript's session, or none when nobody ever typed into it.
/// `cwd` stands in when the transcript records no working directory.
pub fn read_session(id: &str, cwd: &str, transcript: impl BufRead) -> Option<NativeSession> {
    let (recorded, mut session) = scan(id, transcript)?;
    session.cwd = recorded.unwrap_or_else(|| cwd.to_owned());
    Some(session)
}

/// One transcript's session and the working directory it records, if any.
/// The session's `cwd` is left empty.
fn scan(id: &str, transcript: impl BufRead) -> Option<(Option<String>, NativeSession)> {
    let mut custom = None;
    let mut ai = None;
    let mut last_prompt = None;
    let mut first_prompt = None;
    let mut session_cwd = None;
    let mut created = None;
    for line in transcript.lines() {
        let Ok(line) = line else { break };
        let Ok(record) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        match record["type"].as_str() {
            Some("custom-title") => custom = text(&record["customTitle"]).or(custom),
            Some("ai-title") => ai = text(&record["aiTitle"]).or(ai),
            Some("last-prompt") => last_prompt = text(&record["lastPrompt"]).or(last_prompt),
            Some("user") => {
                if session_cwd.is_none() {
                    session_cwd = text(&record["cwd"]);
                }
                if created.is_none() {
                    created = record["timestamp"]
                        .as_str()
                        .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok())
                        .map(|at| at.timestamp_millis());
                }
                if first_prompt.is_none() && record["isMeta"].as_bool() != Some(true) {
                    first_prompt = prompt(&record["message"]["content"]);
                }
            }
            _ => {}
        }
    }
    let label = custom.or(ai).or(last_prompt).or(first_prompt)?;
    Some((
        session_cwd,
        NativeSession {
            id: id.to_owned(),
            cwd: String::new(),
            label: one_line(&label),
            // The listing fills this in from the transcript file.
            updated_at_ms: None,
            created_at_ms: created,
        },
    ))
}

fn text(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// What the person typed: plain text, not a tool result, a command echo or
/// a reminder Claude Code added (those start with `<`).
fn prompt(content: &Value) -> Option<String> {
    let typed = match content {
        Value::String(text) => Some(text.as_str()),
        Value::Array(blocks) => blocks
            .iter()
            .find(|block| block["type"] == "text")
            .and_then(|block| block["text"].as_str()),
        _ => None,
    }?;
    let typed = typed.trim();
    (!typed.is_empty() && !typed.starts_with('<')).then(|| typed.to_owned())
}

fn one_line(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() > 120 {
        let cut: String = line.chars().take(119).collect();
        format!("{cut}…")
    } else {
        line
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn transcript(lines: &[Value]) -> String {
        lines.iter().map(|line| line.to_string() + "\n").collect()
    }

    #[test]
    fn given_a_cwd_should_name_its_folder_as_claude_code_does() {
        assert_eq!(
            project_folder("/private/tmp/pu-cc/work"),
            "-private-tmp-pu-cc-work"
        );
        assert_eq!(project_folder("/a b/c_d.e"), "-a-b-c-d-e");
    }

    #[test]
    fn given_titles_of_each_kind_should_prefer_the_custom_title() {
        // given: the records `claude-sessions` and `claude-rewind` left behind
        let text = transcript(&[
            serde_json::json!({"type":"permission-mode","permissionMode":"default"}),
            serde_json::json!({"type":"user","cwd":"/work","timestamp":"2026-12-07T04:46:21.159Z","message":{"role":"user","content":[{"type":"text","text":"Create a file notes.txt"}]}}),
            serde_json::json!({"type":"user","cwd":"/work","timestamp":"2026-12-07T05:00:00.000Z","message":{"role":"user","content":"again"}}),
            serde_json::json!({"type":"last-prompt","lastPrompt":"Overwrite notes.txt"}),
            serde_json::json!({"type":"ai-title","aiTitle":"Notes file edits"}),
            serde_json::json!({"type":"custom-title","customTitle":"Demo session"}),
            serde_json::json!({"type":"custom-title","customTitle":"Renamed by host"}),
        ]);

        // when
        let session = read_session("s1", "/fallback", text.as_bytes()).unwrap();

        // then: the latest custom title wins
        assert_eq!(
            session,
            NativeSession {
                id: "s1".into(),
                cwd: "/work".into(),
                label: "Renamed by host".into(),
                updated_at_ms: None,
                created_at_ms: Some(1_796_618_781_159),
            }
        );
    }

    #[test]
    fn given_no_title_should_fall_back_to_the_latest_then_the_first_prompt() {
        let ai = transcript(&[
            serde_json::json!({"type":"user","message":{"content":"first"}}),
            serde_json::json!({"type":"ai-title","aiTitle":"An AI title"}),
        ]);
        assert_eq!(
            read_session("a", "/w", ai.as_bytes()).unwrap().label,
            "An AI title"
        );
        let latest = transcript(&[
            serde_json::json!({"type":"user","message":{"content":"first"}}),
            serde_json::json!({"type":"last-prompt","lastPrompt":"latest"}),
        ]);
        assert_eq!(
            read_session("b", "/w", latest.as_bytes()).unwrap().label,
            "latest"
        );
        let first = transcript(&[
            serde_json::json!({"type":"user","isMeta":true,"message":{"content":"meta"}}),
            serde_json::json!({"type":"user","message":{"content":"<command-name>/cost</command-name>"}}),
            serde_json::json!({"type":"user","message":{"content":[{"type":"tool_result","content":"x"}]}}),
            serde_json::json!({"type":"user","message":{"content":"  what I typed\nover two lines "}}),
        ]);
        let session = read_session("c", "/w", first.as_bytes()).unwrap();
        assert_eq!(session.label, "what I typed over two lines");
        assert_eq!(session.cwd, "/w");
    }

    #[test]
    fn given_a_transcript_nobody_typed_into_should_list_nothing() {
        let text = transcript(&[serde_json::json!({"type":"session-owner"})]);
        assert_eq!(read_session("x", "/w", text.as_bytes()), None);
    }

    #[test]
    fn given_a_config_folder_should_list_the_cwds_sessions_newest_first() {
        // given
        let config = tempfile::tempdir().unwrap();
        let work = tempfile::tempdir().unwrap();
        let cwd = fs::canonicalize(work.path()).unwrap();
        let cwd = cwd.to_string_lossy();
        let dir = config.path().join("projects").join(project_folder(&cwd));
        fs::create_dir_all(&dir).unwrap();
        for (id, title) in [("old", "Older"), ("new", "Newer")] {
            let mut file = fs::File::create(dir.join(format!("{id}.jsonl"))).unwrap();
            writeln!(file, r#"{{"type":"custom-title","customTitle":"{title}"}}"#).unwrap();
            drop(file);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        fs::write(dir.join("notes.txt"), "not a session").unwrap();

        // when
        let sessions = list_sessions(config.path(), &cwd).unwrap();

        // then
        let labels: Vec<&str> = sessions.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(labels, ["Newer", "Older"]);
        assert_eq!(sessions[0].id, "new");
        // The last update is the transcript's modification time.
        let modified = fs::metadata(dir.join("new.jsonl"))
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        assert_eq!(sessions[0].updated_at_ms, Some(modified));
        assert!(sessions[0].updated_at_ms > sessions[1].updated_at_ms);
    }

    #[test]
    fn given_long_cwds_sharing_a_folder_prefix_should_list_only_this_ones_sessions() {
        // given: two working directories whose folder names agree for the
        // first 200 characters, each with a session.
        let config = tempfile::tempdir().unwrap();
        let base = format!("/w/{}", "a".repeat(220));
        let (mine, theirs) = (format!("{base}/one"), format!("{base}/two"));
        let prefix = &project_folder(&mine)[..LONGEST_NAME];
        for (hash, cwd, title) in [("h1", &theirs, "Theirs"), ("h2", &mine, "Mine")] {
            let dir = config
                .path()
                .join("projects")
                .join(format!("{prefix}-{hash}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join(format!("{hash}.jsonl")),
                format!(
                    r#"{{"type":"user","cwd":"{cwd}","timestamp":"2026-12-07T04:46:21.159Z","message":{{"content":"{title}"}}}}"#
                ),
            )
            .unwrap();
        }

        // when
        let sessions = list_sessions(config.path(), &mine).unwrap();

        // then
        let labels: Vec<&str> = sessions.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(labels, ["Mine"]);
        // Its ages come with it: the first prompt and the transcript's mtime.
        assert_eq!(sessions[0].created_at_ms, Some(1_796_618_781_159));
        assert!(sessions[0].updated_at_ms.is_some_and(|at| at > 0));
    }

    #[test]
    fn given_two_cwds_with_the_same_short_folder_should_list_only_this_ones_sessions() {
        // given: `/work/a-b` and `/work/a/b` both name the folder `-work-a-b`
        let config = tempfile::tempdir().unwrap();
        let dir = config
            .path()
            .join("projects")
            .join(project_folder("/work/a-b"));
        assert_eq!(project_folder("/work/a/b"), project_folder("/work/a-b"));
        fs::create_dir_all(&dir).unwrap();
        for (id, cwd, said) in [
            ("theirs", "/work/a/b", "Theirs"),
            ("mine", "/work/a-b", "Mine"),
        ] {
            fs::write(
                dir.join(format!("{id}.jsonl")),
                format!(r#"{{"type":"user","cwd":"{cwd}","message":{{"content":"{said}"}}}}"#),
            )
            .unwrap();
        }

        // when
        let sessions = list_sessions(config.path(), "/work/a-b").unwrap();

        // then
        let labels: Vec<&str> = sessions.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(labels, ["Mine"]);
    }

    #[test]
    fn given_a_shared_long_folder_should_not_list_a_transcript_that_names_no_cwd() {
        // given: a long name's shared folder, and a transcript with a title
        // but no recorded working directory
        let config = tempfile::tempdir().unwrap();
        let cwd = format!("/w/{}/one", "a".repeat(220));
        let prefix = &project_folder(&cwd)[..LONGEST_NAME];
        let dir = config.path().join("projects").join(format!("{prefix}-h1"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("unknown.jsonl"),
            r#"{"type":"custom-title","customTitle":"Whose?"}"#,
        )
        .unwrap();

        // then: nothing shows it belongs to this cwd
        assert!(list_sessions(config.path(), &cwd).unwrap().is_empty());
    }

    #[test]
    fn given_a_transcript_named_like_a_flag_should_not_list_it() {
        // given
        let config = tempfile::tempdir().unwrap();
        let work = tempfile::tempdir().unwrap();
        let cwd = fs::canonicalize(work.path()).unwrap();
        let cwd = cwd.to_string_lossy();
        let dir = config.path().join("projects").join(project_folder(&cwd));
        fs::create_dir_all(&dir).unwrap();
        for id in ["--dangerously-skip-permissions", "ok"] {
            fs::write(
                dir.join(format!("{id}.jsonl")),
                r#"{"type":"custom-title","customTitle":"T"}"#,
            )
            .unwrap();
        }

        // when
        let sessions = list_sessions(config.path(), &cwd).unwrap();

        // then
        let ids: Vec<&str> = sessions.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["ok"]);
        assert!(sessions[0].updated_at_ms.is_some_and(|at| at > 0));
    }

    #[test]
    fn given_a_folder_claude_never_used_should_list_nothing() {
        let config = tempfile::tempdir().unwrap();
        assert_eq!(
            list_sessions(config.path(), "/nowhere").unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn given_a_config_dir_override_should_use_it() {
        let home = Path::new("/home/user");
        assert_eq!(config_dir(home, None), PathBuf::from("/home/user/.claude"));
        assert_eq!(
            config_dir(home, Some("")),
            PathBuf::from("/home/user/.claude")
        );
        assert_eq!(config_dir(home, Some("/cfg")), PathBuf::from("/cfg"));
    }
}
