use crate::models::{self, CATALOG};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
};

const STDERR_TAIL_LIMIT: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HfIdentity {
    pub username: String,
    pub fullname: Option<String>,
    pub token_name: Option<String>,
}

pub fn sanitize_token(raw: Option<&str>) -> Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > 512
        || trimmed
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
    {
        bail!("Invalid Hugging Face access token.");
    }
    Ok(Some(trimmed.to_owned()))
}

pub fn cli_token_path() -> Option<PathBuf> {
    std::env::var_os("HF_HOME")
        .filter(|s| !s.is_empty())
        .map(|home| PathBuf::from(home).join("token"))
        .or_else(|| {
            std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
                .filter(|s| !s.is_empty())
                .map(|home| PathBuf::from(home).join(".cache").join("huggingface").join("token"))
        })
}

pub fn read_cached_cli_token() -> Option<String> {
    let path = cli_token_path()?;
    let content = std::fs::read_to_string(path).ok()?;
    let trimmed = content.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub fn has_cached_cli_token() -> bool {
    read_cached_cli_token().is_some()
}

pub fn save_cli_token_at(path: &Path, token: &str) -> Result<()> {
    let parent = path
        .parent()
        .context("Invalid Hugging Face token path.")?;
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(token.as_bytes())?;
    tmp.flush()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o600))?;
    }
    tmp.persist(path)
        .map_err(|err| anyhow::anyhow!("Failed to save Hugging Face token: {}", err.error))?;
    Ok(())
}

pub fn save_cli_token(token: &str) -> Result<PathBuf> {
    let path = cli_token_path().context("Could not resolve Hugging Face token path.")?;
    save_cli_token_at(&path, token)?;
    Ok(path)
}

pub fn delete_cli_token_at(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

pub fn delete_cli_token() -> Result<bool> {
    let Some(path) = cli_token_path() else {
        return Ok(false);
    };
    delete_cli_token_at(&path)
}

pub fn parse_whoami_response(body: &Value) -> Result<HfIdentity> {
    let username = body["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("Unexpected Hugging Face user profile response.")?
        .to_owned();
    let fullname = body["fullname"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let token_name = body["auth"]["accessToken"]["displayName"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    Ok(HfIdentity {
        username,
        fullname,
        token_name,
    })
}

pub async fn verify_token(token: &str) -> Result<HfIdentity> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(15))
        .user_agent("local-mlx-a2ui")
        .build()?;
    let response = client
        .get("https://huggingface.co/api/whoami-v2")
        .bearer_auth(token)
        .send()
        .await
        .context("Could not reach huggingface.co to verify access token.")?;
    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("Invalid or expired Hugging Face access token. Create a Read token at huggingface.co/settings/tokens.");
    }
    if !status.is_success() {
        bail!("Hugging Face verification failed (HTTP {status}).");
    }
    let body: Value = response
        .json()
        .await
        .context("Invalid JSON response from Hugging Face.")?;
    parse_whoami_response(&body)
}

pub fn format_failure(stderr: &str, repo_id: Option<&str>) -> String {
    let lower = stderr.to_lowercase();
    let is_auth_error = [
        "401",
        "403",
        "gated",
        "gatedrepoerror",
        "unauthorized",
        "forbidden",
        "invalid credentials",
        "access to model",
        "repositorynotfounderror",
        "cannot access",
    ]
    .iter()
    .any(|needle| lower.contains(needle));

    if is_auth_error {
        if let Some(repo) = repo_id {
            return format!(
                "Hugging Face authorization required (401/403). Sign in with a Hugging Face token above and accept the model license at [huggingface.co/{repo}](https://huggingface.co/{repo})."
            );
        }
        return "Hugging Face authorization required (401/403). Sign in with a valid HF access token (hf_…) and ensure you have accepted the model's license on huggingface.co.".into();
    }

    let lines: Vec<&str> = stderr
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.contains("UserWarning:")
                && !line.contains("warnings.warn(")
                && !line.contains("%|")
        })
        .rev()
        .take(3)
        .collect();
    if lines.is_empty() {
        "Download incomplete. Check the Hugging Face CLI output and retry.".into()
    } else {
        let tail = lines.into_iter().rev().collect::<Vec<_>>().join(" | ");
        format!("Download failed: {tail}")
    }
}

fn valid_hf_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 120
        && segment != "."
        && segment != ".."
        && !segment.starts_with('-')
        && !segment.starts_with('.')
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn parse_repo_spec(raw: &str) -> Result<(String, String, u64)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Enter a Hugging Face repo (e.g. mlx-community/Qwen2.5-7B-Instruct-4bit) or select one from the catalog.");
    }
    if let Some(&(_, _, gib)) = CATALOG.iter().find(|item| item.0 == trimmed) {
        return Ok((format!("mlx-community/{trimmed}"), trimmed.to_owned(), gib));
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    match parts.as_slice() {
        [repo] => {
            if !valid_hf_segment(repo) {
                bail!("Invalid model name. Use letters, digits, '.', '_', or '-'.");
            }
            Ok((format!("mlx-community/{repo}"), (*repo).to_owned(), 1))
        }
        [owner, repo] => {
            if !valid_hf_segment(owner) || !valid_hf_segment(repo) {
                bail!("Invalid Hugging Face repo. Use 'owner/repo'.");
            }
            let local_name = if *owner == "mlx-community" {
                (*repo).to_owned()
            } else {
                format!("{owner}--{repo}")
            };
            Ok((format!("{owner}/{repo}"), local_name, 1))
        }
        _ => bail!("Use 'owner/repo' or an mlx-community model name."),
    }
}

pub fn validate(root: &Path, raw: &str) -> Result<()> {
    let (_, local_name, gib) = parse_repo_spec(raw)?;
    if !root.is_dir() {
        bail!("Model directory not found: {}", root.display());
    }
    if root.join(&local_name).symlink_metadata().is_ok() {
        bail!("Model destination already exists.");
    }
    let staged = models::directory_size(&root.join(".downloads").join(&local_name));
    if fs2::available_space(root)?.saturating_add(staged) < gib * 1024_u64.pow(3) {
        bail!("Free at least {gib} GiB for this model.");
    }
    Ok(())
}

pub async fn run(root: &Path, raw: &str, hf: &str, token: Option<&str>) -> Result<()> {
    let (repo_id, local_name, _) = parse_repo_spec(raw)?;
    let staging = root.join(".downloads").join(&local_name);
    tokio::fs::create_dir_all(&staging).await?;
    let mut command = Command::new(hf);
    command
        .args(["download", &repo_id, "--local-dir"])
        .arg(&staging)
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(tok) = token.filter(|s| !s.is_empty()) {
        command.env("HF_TOKEN", tok);
    }
    for pattern in [
        "*.safetensors",
        "*.json",
        "*.py",
        "*.txt",
        "*.model",
        "*.jinja",
        "README.md",
        "LICENSE*",
    ] {
        command.args(["--include", pattern]);
    }
    let mut child = command.spawn()?;
    let mut stderr_tail = String::new();
    let stderr_task = child.stderr.take().map(|stderr| {
        tokio::spawn(async move {
            let mut tail = String::new();
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                eprintln!("[hf] {line}");
                if !tail.is_empty() {
                    tail.push('\n');
                }
                tail.push_str(&line);
                if tail.len() > STDERR_TAIL_LIMIT {
                    let mut cut = tail.len() - STDERR_TAIL_LIMIT;
                    while cut < tail.len() && !tail.is_char_boundary(cut) {
                        cut += 1;
                    }
                    tail.drain(..cut);
                }
            }
            tail
        })
    });
    let status = child.wait().await?;
    if let Some(task) = stderr_task {
        if let Ok(captured) = task.await {
            stderr_tail = captured;
        }
    }
    if !status.success() || !models::valid(&staging) {
        bail!("{}", format_failure(&stderr_tail, Some(&repo_id)));
    }
    let destination = root.join(&local_name);
    if destination.symlink_metadata().is_ok() {
        bail!("Model destination already exists.");
    }
    tokio::fs::rename(staging, destination).await?;
    Ok(())
}

pub fn status(state: &str, model: Option<&str>, downloaded_bytes: u64, error: Option<String>) -> Value {
    json!({"status": state, "model": model, "downloaded_bytes": downloaded_bytes, "error": error})
}
