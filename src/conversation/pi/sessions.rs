//! pi's own saved sessions, read from disk.
//!
//! RPC mode has no command that lists sessions. pi keeps each one as
//! `<config>/sessions/<folder>/<time>_<id>.jsonl`. The first line is the
//! header `{type: "session", id, timestamp, cwd}`; the entries follow, a
//! `session_info` among them naming the session.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde_json::Value;

use crate::conversation::NativeSession;
use crate::conversation::driver::content_text;

/// Where pi keeps its state: `$PI_CODING_AGENT_DIR` when set, else
/// `~/.pi/agent`.
pub fn config_dir(home: &Path, pi_coding_agent_dir: Option<&str>) -> PathBuf {
    match pi_coding_agent_dir.filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => home.join(".pi").join("agent"),
    }
}

/// The folder name pi gives a working directory's sessions.
pub fn project_folder(cwd: &str) -> String {
    let name: String = cwd
        .strip_prefix(['/', '\\'])
        .unwrap_or(cwd)
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    format!("--{name}--")
}

/// pi's sessions for `cwd`, newest first. A folder pi never worked in has
/// none.
pub fn list_sessions(config_dir: &Path, cwd: &str) -> std::io::Result<Vec<NativeSession>> {
    let real = fs::canonicalize(cwd)
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| cwd.to_owned());
    let mut names = vec![project_folder(&real)];
    // `/w/a-b` linked to `/w/a/b` is another path in the same folder.
    let given = project_folder(cwd);
    if !names.contains(&given) {
        names.push(given);
    }
    let mut found = Vec::new();
    for name in names {
        let entries = match fs::read_dir(config_dir.join("sessions").join(name)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            let Some(mut session) = read_session(BufReader::new(file)) else {
                continue;
            };
            // `/a/b` and `/a-b` share a folder: the header says which it is.
            if session.cwd != real && session.cwd != cwd {
                continue;
            }
            session.updated_at_ms = fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|at| at.duration_since(SystemTime::UNIX_EPOCH).ok())
                .and_then(|since| i64::try_from(since.as_millis()).ok());
            found.push(session);
        }
    }
    found.sort_by_key(|session: &NativeSession| std::cmp::Reverse(session.updated_at_ms));
    Ok(found)
}

/// One saved session, or none when nobody ever typed into it.
pub fn read_session(file: impl BufRead) -> Option<NativeSession> {
    let mut lines = file.lines().map_while(Result::ok);
    let header: Value = serde_json::from_str(&lines.next()?).ok()?;
    // The ID goes to `--session`: never one that reads as a flag.
    let id = header["id"]
        .as_str()
        .filter(|id| header["type"] == "session" && !id.is_empty() && !id.starts_with('-'))?;
    let mut name = None;
    let mut first = None;
    for line in lines {
        let Ok(entry) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        match entry["type"].as_str() {
            // The latest wins; one without a name clears it.
            Some("session_info") => name = entry["name"].as_str().and_then(one_line),
            Some("message") if first.is_none() && entry["message"]["role"] == "user" => {
                first = one_line(&content_text(&entry["message"]["content"]));
            }
            _ => {}
        }
    }
    Some(NativeSession {
        id: id.to_owned(),
        cwd: header["cwd"].as_str().unwrap_or_default().to_owned(),
        label: name.or(first)?,
        // The listing fills this in from the file.
        updated_at_ms: None,
        created_at_ms: header["timestamp"]
            .as_str()
            .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok())
            .map(|at| at.timestamp_millis()),
    })
}

fn one_line(text: &str) -> Option<String> {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() {
        None
    } else if line.chars().count() > 120 {
        let cut: String = line.chars().take(119).collect();
        Some(format!("{cut}…"))
    } else {
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn file(id: &str, cwd: &str, entries: &[Value]) -> String {
        std::iter::once(&json!({
            "type": "session", "version": 3, "id": id,
            "timestamp": "2026-12-22T15:33:42.169Z", "cwd": cwd,
        }))
        .chain(entries)
        .map(|line| format!("{line}\n"))
        .collect()
    }

    fn said(text: &str) -> Value {
        json!({"type": "message", "message":
            {"role": "user", "content": [{"type": "text", "text": text}]}})
    }

    #[test]
    fn given_a_cwd_should_name_its_folder_as_pi_does() {
        assert_eq!(
            project_folder("/private/tmp/pi work"),
            "--private-tmp-pi work--"
        );
    }

    #[test]
    fn given_a_session_should_prefer_its_name_to_its_first_message() {
        let named = file(
            "s1",
            "/w",
            &[
                said("first\nmessage"),
                said("second"),
                json!({"type": "session_info", "name": "My title"}),
            ],
        );
        let session = read_session(named.as_bytes()).unwrap();
        assert_eq!(
            (session.id.as_str(), session.label.as_str()),
            ("s1", "My title")
        );
        assert_eq!(session.created_at_ms, Some(1_797_953_622_169));
        let plain = file("s2", "/w", &[said("first\nmessage")]);
        assert_eq!(
            read_session(plain.as_bytes()).unwrap().label,
            "first message"
        );
    }

    #[test]
    fn given_an_unused_or_foreign_file_should_list_nothing() {
        assert_eq!(read_session(file("s", "/w", &[]).as_bytes()), None);
        assert_eq!(
            read_session(file("--evil", "/w", &[said("x")]).as_bytes()),
            None
        );
        assert_eq!(read_session("not json\n".as_bytes()), None);
    }

    #[test]
    fn given_folders_that_share_a_name_should_list_only_this_ones_sessions() {
        // given: `/w/a-b` and `/w/a/b` have one folder
        let config = tempfile::tempdir().unwrap();
        let dir = config
            .path()
            .join("sessions")
            .join(project_folder("/w/a-b"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("1_x.jsonl"),
            file("x", "/w/a/b", &[said("theirs")]),
        )
        .unwrap();
        fs::write(dir.join("2_y.jsonl"), file("y", "/w/a-b", &[said("mine")])).unwrap();

        // when
        let sessions = list_sessions(config.path(), "/w/a-b").unwrap();

        // then
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].label, "mine");
        assert!(sessions[0].updated_at_ms.is_some());
        assert!(
            list_sessions(config.path(), "/never/used")
                .unwrap()
                .is_empty()
        );
    }

    #[cfg(unix)]
    #[test]
    fn given_a_link_that_encodes_like_its_target_should_list_each_session_once() {
        // given
        let work = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(work.path()).unwrap();
        let target = root.join("a/b");
        let link = root.join("a-b");
        fs::create_dir_all(&target).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let real = target.to_str().unwrap();
        let dir = root.join("sessions").join(project_folder(real));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("1_x.jsonl"), file("x", real, &[said("hi")])).unwrap();

        // when
        let sessions = list_sessions(&root, link.to_str().unwrap()).unwrap();

        // then
        assert_eq!(sessions.len(), 1);
    }
}
