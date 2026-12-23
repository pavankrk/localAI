use crate::models;
use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::{Child, Command},
    time::{sleep, Instant},
};

const STDERR_TAIL_LIMIT: usize = 3072;

pub struct Runtime {
    child: Child,
    pub path: PathBuf,
    pub base: String,
    pub module: &'static str,
    stderr_tail: Arc<Mutex<String>>,
}

/// Resolves an MLX-capable Python interpreter.
/// If the user explicitly passed a custom `--python` or `MLX_PYTHON` (not `"python3"`),
/// it is used directly. Otherwise we probe common local MLX virtual environments and
/// pick the first interpreter that can import `mlx_lm`.
pub fn resolve_python(configured: &str) -> String {
    if configured != "python3" {
        return configured.to_owned();
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        candidates.push(home.join("AI/MLX/.venv312/bin/python"));
        candidates.push(home.join("AI/MLX/.venv/bin/python"));
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest.join(".venv/bin/python"));
    if let Some(parent) = manifest.parent() {
        candidates.push(parent.join(".venv/bin/python"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(".venv/bin/python"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join(".venv/bin/python"));
        }
    }

    for path in &candidates {
        if path.is_file() && has_mlx_lm(path.as_os_str()) {
            return path.to_string_lossy().into_owned();
        }
    }
    if has_mlx_lm(std::ffi::OsStr::new("python3")) {
        return "python3".into();
    }
    for path in &candidates {
        if path.is_file() {
            return path.to_string_lossy().into_owned();
        }
    }
    configured.to_owned()
}

fn has_mlx_lm(python: &std::ffi::OsStr) -> bool {
    std::process::Command::new(python)
        .args(["-c", "import mlx_lm"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn has_mlx_vlm(python: &std::ffi::OsStr) -> bool {
    std::process::Command::new(python)
        .args(["-c", "import mlx_vlm"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn probe_mlx_vlm_version(python: &std::ffi::OsStr) -> Option<String> {
    let out = std::process::Command::new(python)
        .args(["-c", "import mlx_vlm; print(getattr(mlx_vlm, '__version__', ''))"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ver = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!ver.is_empty()).then_some(ver)
}

pub fn version_at_least(ver: &str, min_parts: (u64, u64, u64)) -> bool {
    let mut nums = ver
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u64>().ok());
    let parsed = (
        nums.next().unwrap_or(0),
        nums.next().unwrap_or(0),
        nums.next().unwrap_or(0),
    );
    parsed >= min_parts
}

fn has_hf_transformers(python: &std::ffi::OsStr) -> bool {
    std::process::Command::new(python)
        .args(["-c", "import torch, transformers"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

#[derive(Clone, Debug, Serialize)]
pub struct RuntimeEnvStatus {
    pub mlx_python: String,
    pub hf_python: String,
    pub has_mlx_lm: bool,
    pub has_mlx_vlm: bool,
    pub mlx_vlm_version: Option<String>,
    pub has_hf_transformers: bool,
}

impl RuntimeEnvStatus {
    pub fn supports_backend(&self, backend: &str) -> bool {
        match backend {
            "hf_vlm_server" => self.has_hf_transformers,
            "mlx_vlm.server" => self.has_mlx_vlm,
            _ => self.has_mlx_lm,
        }
    }
}

pub fn probe_env(python: &str, hf_python: &str) -> RuntimeEnvStatus {
    let py = std::ffi::OsStr::new(python);
    let mlx_vlm_version = if has_mlx_vlm(py) {
        probe_mlx_vlm_version(py)
    } else {
        None
    };
    RuntimeEnvStatus {
        mlx_python: python.to_owned(),
        hf_python: hf_python.to_owned(),
        has_mlx_lm: has_mlx_lm(py),
        has_mlx_vlm: has_mlx_vlm(py),
        mlx_vlm_version,
        has_hf_transformers: has_hf_transformers(std::ffi::OsStr::new(hf_python)),
    }
}

pub fn resolve_hf_python(configured: Option<&str>, fallback: &str) -> String {
    if let Some(explicit) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return explicit.to_owned();
    }
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from(fallback)];
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        candidates.push(home.join("AI/MLX/.venv-hf/bin/python"));
        candidates.push(home.join("AI/MLX/.venv-patram/bin/python"));
        candidates.push(home.join("AI/MLX/.venv-torch/bin/python"));
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest.join(".venv-hf/bin/python"));
    candidates.push(manifest.join(".venv-patram/bin/python"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(".venv-hf/bin/python"));
    }
    for path in &candidates {
        let is_bare = path.as_os_str() == "python3";
        if (is_bare || path.is_file()) && has_hf_transformers(path.as_os_str()) {
            return path.to_string_lossy().into_owned();
        }
    }
    if has_hf_transformers(std::ffi::OsStr::new("python3")) {
        return "python3".into();
    }
    fallback.to_owned()
}

pub fn resolve_hf_vlm_server_script(env_override: Option<&str>, exe_path: Option<&Path>) -> PathBuf {
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let candidate = PathBuf::from(raw);
        if candidate.is_file() {
            return candidate;
        }
    }
    if let Some(exe_dir) = exe_path.and_then(Path::parent) {
        for candidate in [
            exe_dir.join("../scripts/hf_vlm_server.py"),
            exe_dir.join("scripts/hf_vlm_server.py"),
        ] {
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("hf_vlm_server.py")
}

pub fn hf_vlm_server_script() -> PathBuf {
    let env_override = std::env::var("MLX_HF_SERVER_SCRIPT").ok();
    let exe = std::env::current_exe().ok();
    resolve_hf_vlm_server_script(env_override.as_deref(), exe.as_deref())
}

impl Runtime {
    pub async fn start(
        path: PathBuf,
        python: &str,
        hf_python: &str,
        client: &reqwest::Client,
    ) -> Result<Self> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let module = models::backend(&path)?;
        drop(listener);

        let runner = if module == "hf_vlm_server" { hf_python } else { python };
        let mut cmd = command(python, hf_python, module, &path, "127.0.0.1", port);
        cmd.stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Start {module} using {runner}"))?;

        let log_prefix = if module == "hf_vlm_server" { "[hf-vlm]" } else { "[mlx]" };
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(stderr) = child.stderr.take() {
            let buffer = stderr_tail.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    eprintln!("{log_prefix} {line}");
                    let mut guard = buffer.lock().unwrap();
                    if !guard.is_empty() {
                        guard.push('\n');
                    }
                    guard.push_str(&line);
                    if guard.len() > STDERR_TAIL_LIMIT {
                        let mut cut = guard.len() - STDERR_TAIL_LIMIT;
                        while cut < guard.len() && !guard.is_char_boundary(cut) {
                            cut += 1;
                        }
                        guard.drain(..cut);
                    }
                }
            });
        }

        let base = format!("http://127.0.0.1:{port}/v1");
        let root_url = format!("http://127.0.0.1:{port}");
        let timeout_secs = if module == "hf_vlm_server" { 300 } else { 180 };
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait()? {
                sleep(Duration::from_millis(80)).await;
                let detail = tail_snippet(&stderr_tail);
                if detail.is_empty() {
                    bail!("{module} exited with {status} (python: {runner}). Check installation.");
                }
                bail!("{module} exited with {status}: {detail}");
            }
            if client
                .get(format!("{base}/models"))
                .timeout(Duration::from_secs(1))
                .send()
                .await
                .is_ok_and(|response| response.status().is_success())
            {
                let mut model_ready = true;
                if let Ok(resp) = client
                    .get(format!("{root_url}/health"))
                    .timeout(Duration::from_secs(1))
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(health) = resp.json::<Value>().await {
                            if let Some(failures) = health["preload_failures"].as_object() {
                                if !failures.is_empty() {
                                    let msg = failures
                                        .values()
                                        .filter_map(Value::as_str)
                                        .collect::<Vec<_>>()
                                        .join("; ");
                                    bail!("Failed to load {module} model: {msg}");
                                }
                            }
                            if health["model_ready"].as_bool() == Some(false)
                                || health["preload_in_progress"].as_bool() == Some(true)
                            {
                                model_ready = false;
                            }
                        }
                    }
                }
                if model_ready {
                    return Ok(Self {
                        child,
                        path,
                        base,
                        module,
                        stderr_tail,
                    });
                }
            }
            sleep(Duration::from_millis(250)).await;
        }
        let detail = tail_snippet(&stderr_tail);
        if detail.is_empty() {
            Err(anyhow!("Timed out waiting for {module}. Check the server logs."))
        } else {
            Err(anyhow!("Timed out waiting for {module}: {detail}"))
        }
    }

    /// Triggers eager weight loading for `mlx_lm.server`, which otherwise defers loading
    /// checkpoint weights until the first `/v1/chat/completions` request.
    pub async fn warmup(&self, client: &reqwest::Client) -> Result<()> {
        if self.module != "mlx_lm.server" {
            return Ok(());
        }
        let payload = json!({
            "model": self.path,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": false
        });
        let response = upstream(client, format!("{}/chat/completions", self.base), &payload).await?;
        let _ = response.bytes().await;
        Ok(())
    }

    pub fn running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    #[allow(dead_code)]
    pub fn last_stderr(&self) -> String {
        tail_snippet(&self.stderr_tail)
    }
}

pub fn process_memory_bytes(pid: u32) -> Option<u64> {
    #[cfg(unix)]
    {
        let output = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let kb: u64 = String::from_utf8_lossy(&output.stdout).trim().parse().ok()?;
        Some(kb.saturating_mul(1024))
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

fn tail_snippet(tail: &Arc<Mutex<String>>) -> String {
    let text = tail.lock().unwrap().trim().to_owned();
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.contains("UserWarning:") && !line.contains("warnings.warn("))
        .rev()
        .take(4)
        .collect();
    lines.into_iter().rev().collect::<Vec<_>>().join(" | ")
}

pub fn command(
    python: &str,
    hf_python: &str,
    module: &str,
    path: &Path,
    host: &str,
    port: u16,
) -> Command {
    let mut command = if module == "hf_vlm_server" {
        let mut cmd = Command::new(hf_python);
        cmd.arg(hf_vlm_server_script()).arg("--model");
        cmd
    } else {
        let mut cmd = Command::new(python);
        cmd.args(["-m", module, "--model"]);
        cmd
    };
    command
        .arg(path)
        .args(["--host", host, "--port", &port.to_string()])
        .kill_on_drop(true);
    command
}

pub async fn upstream(
    client: &reqwest::Client,
    url: String,
    payload: &Value,
) -> Result<reqwest::Response> {
    let response = client.post(url).json(payload).send().await?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        let detail = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| {
                v["error"]["message"]
                    .as_str()
                    .or_else(|| v["error"].as_str())
                    .or_else(|| v["detail"].as_str())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or(body);
        bail!("Inference server returned {status}: {detail}");
    }
    Ok(response)
}
