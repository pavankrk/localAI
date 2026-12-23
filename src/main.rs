mod a2ui;
mod config;
mod download;
mod models;
mod ollama;
mod project;
mod runtime;
mod sessions;

use anyhow::{bail, Context, Result};
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Query, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use clap::{Parser, Subcommand, ValueEnum};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use config::{LocalConfig, SavedConfig};
use models::ModelInfo;
use project::{AssistRequest, FileRequest, Project, SaveRequest};
use runtime::Runtime;
use serde::Deserialize;
use serde_json::{json, Value};
use sessions::SessionStore;
use std::{
    collections::BTreeMap,
    convert::Infallible,
    net::Ipv4Addr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};
use tower_http::services::ServeDir;

#[derive(Parser)]
#[command(about = "Local MLX utility with a Google A2UI browser client")]
struct Args {
    /// Directory containing downloaded model folders (overrides saved setting and MLX_MODEL_DIR)
    #[arg(long, global = true)]
    models: Option<PathBuf>,
    /// Optional extra read-only directory to scan for models
    #[arg(long, global = true)]
    existing_models: Option<PathBuf>,
    /// Python interpreter for mlx-lm / mlx-vlm (overrides saved setting and MLX_PYTHON)
    #[arg(long, global = true)]
    python: Option<String>,
    /// Python interpreter for HF Transformers PyTorch backend (overrides saved setting and MLX_HF_PYTHON)
    #[arg(long, global = true)]
    hf_python: Option<String>,
    /// Ollama server base URL (overrides saved setting and OLLAMA_HOST)
    #[arg(long, global = true)]
    ollama_url: Option<String>,
    #[command(subcommand)]
    command: Mode,
}

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Auto,
    Lm,
    Vlm,
    HfVlm,
}

#[derive(Subcommand)]
enum Mode {
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: Ipv4Addr,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long, conflicts_with = "host")]
        wifi: bool,
        #[arg(long)]
        api_only: bool,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long, requires = "project")]
        model_server: Option<String>,
        #[arg(long, env = "MLX_WORKSPACE_PASSWORD", hide_env_values = true)]
        workspace_password: Option<String>,
        #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/web/dist"))]
        web: PathBuf,
        #[arg(long, env = "MLX_HF", default_value = "hf")]
        hf: String,
        #[arg(long, env = "HF_TOKEN", hide_env_values = true)]
        hf_token: Option<String>,
    },
    List,
    Openai {
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: Ipv4Addr,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, value_enum, default_value = "auto")]
        backend: Backend,
    },
}

pub struct App {
    config: Mutex<LocalConfig>,
    startup_defaults: LocalConfig,
    config_path: Option<PathBuf>,
    project: Option<Project>,
    remote: Option<String>,
    client: reqwest::Client,
    runtime: Arc<AsyncMutex<Option<Runtime>>>,
    loaded: Mutex<Option<String>>,
    loaded_pid: Mutex<Option<u32>>,
    loading: Mutex<Option<String>>,
    active: Mutex<Option<String>>,
    download: Mutex<Value>,
    sessions: Mutex<SessionStore>,
    chat_search: Mutex<String>,
    env_status: Mutex<runtime::RuntimeEnvStatus>,
    hf: String,
    env_hf_token: Option<String>,
    session_hf_token: Mutex<Option<String>>,
    hf_user: Mutex<Option<download::HfIdentity>>,
    host: Ipv4Addr,
    port: u16,
    authorization: Option<String>,
}

impl App {
    pub fn config_snapshot(&self) -> LocalConfig {
        self.config.lock().unwrap().clone()
    }

    pub fn model_dir(&self) -> PathBuf {
        self.config.lock().unwrap().model_dir.clone()
    }

    pub fn existing_models_dir(&self) -> Option<PathBuf> {
        self.config.lock().unwrap().existing_models_dir.clone()
    }

    pub fn python_path(&self) -> String {
        self.config.lock().unwrap().python.clone()
    }

    pub fn hf_python_path(&self) -> String {
        self.config.lock().unwrap().hf_python.clone()
    }

    pub fn ollama_url(&self) -> String {
        self.config.lock().unwrap().ollama_url.clone()
    }

    pub fn openai_api_enabled(&self) -> bool {
        self.config.lock().unwrap().openai_api_enabled
    }

    fn installed(&self) -> BTreeMap<String, PathBuf> {
        let cfg = self.config_snapshot();
        models::installed(&cfg.model_dir, cfg.existing_models_dir.as_deref())
    }

    async fn model_names(&self) -> Result<Vec<String>, ApiError> {
        if let Some(url) = &self.remote {
            let response = self
                .client
                .get(format!("{url}/api/models"))
                .timeout(Duration::from_secs(15))
                .send()
                .await
                .map_err(ApiError::upstream)?
                .error_for_status()
                .map_err(ApiError::upstream)?;
            let body = response.json::<Value>().await.map_err(ApiError::upstream)?;
            serde_json::from_value(body["installed"].clone()).map_err(ApiError::upstream)
        } else {
            Ok(self.installed().into_keys().collect())
        }
    }

    pub async fn model_infos(&self) -> (Vec<ModelInfo>, String) {
        if self.remote.is_none() {
            let cfg = self.config_snapshot();
            return (
                models::installed_info(&cfg.model_dir, cfg.existing_models_dir.as_deref()),
                self.warning(),
            );
        }
        match self.model_names().await {
            Ok(names) => {
                let infos = names
                    .into_iter()
                    .map(|name| ModelInfo {
                        name,
                        path: PathBuf::new(),
                        backend: "remote",
                        kind: "Remote",
                        supports_vision: false,
                        model_type: None,
                        quantization_bits: None,
                        max_context_tokens: None,
                        size_bytes: 0,
                    })
                    .collect();
                (infos, String::new())
            }
            Err(error) => (Vec::new(), error.1),
        }
    }

    fn warning(&self) -> String {
        let dir = self.model_dir();
        if dir.is_dir() {
            String::new()
        } else {
            format!(
                "Model directory not found: {}. Update it in Settings → Local & API or set MLX_MODEL_DIR.",
                dir.display()
            )
        }
    }

    fn download_snapshot(&self) -> Value {
        let mut download = self.download.lock().unwrap().clone();
        if download["status"] == "downloading" {
            if let Some(name) = download["model"].as_str() {
                download["downloaded_bytes"] =
                    json!(models::directory_size(&self.model_dir().join(".downloads").join(name)));
            }
        }
        download
    }

    pub fn effective_hf_token(&self) -> Option<String> {
        self.session_hf_token
            .lock()
            .unwrap()
            .clone()
            .or_else(|| self.env_hf_token.clone())
    }

    pub fn has_session_hf_token(&self) -> bool {
        self.session_hf_token.lock().unwrap().is_some()
    }

    pub fn has_saved_hf_auth(&self) -> bool {
        self.has_session_hf_token() || download::has_cached_cli_token()
    }

    #[allow(dead_code)]
    pub fn has_any_hf_token(&self) -> bool {
        self.effective_hf_token().is_some() || download::has_cached_cli_token()
    }

    pub fn hf_token_status_text(&self) -> String {
        if let Some(identity) = self.hf_user.lock().unwrap().clone() {
            let source = if self.has_session_hf_token() || download::has_cached_cli_token() {
                "saved login"
            } else {
                "HF_TOKEN env"
            };
            return format!(
                "Signed in as **@{}** ({source}) · [Manage tokens](https://huggingface.co/settings/tokens)",
                identity.username
            );
        }
        if self.has_session_hf_token() {
            "HF token saved for this session · [Create read token](https://huggingface.co/settings/tokens/new?tokenType=read&description=Local+MLX)".into()
        } else if self.env_hf_token.is_some() {
            "Using HF_TOKEN from environment.".into()
        } else if download::has_cached_cli_token() {
            "Using cached Hugging Face login · [Manage tokens](https://huggingface.co/settings/tokens)".into()
        } else {
            "Not signed in (optional for public models) · [Create read token on Hugging Face](https://huggingface.co/settings/tokens/new?tokenType=read&description=Local+MLX)".into()
        }
    }

    fn runtime_memory_bytes(&self) -> Option<u64> {
        if self.remote.is_some() {
            return None;
        }
        let pid = (*self.loaded_pid.lock().unwrap())?;
        runtime::process_memory_bytes(pid)
    }

    fn selected_model_full(&self, model_name: Option<&str>) -> Option<ModelInfo> {
        if self.remote.is_some() {
            return None;
        }
        let name = model_name?;
        let path = self.installed().remove(name)?;
        Some(models::inspect(name.to_owned(), path))
    }

    fn selected_model_details(&self, model_name: Option<&str>) -> (Option<u64>, Option<&'static str>) {
        if self.remote.is_some() {
            return (None, model_name.map(|_| "Remote"));
        }
        if let Some(tag) = model_name.and_then(ollama::is_ollama_model) {
            return (None, Some(if ollama::name_looks_vision(tag) { "VLM" } else { "LM" }));
        }
        let Some(info) = self.selected_model_full(model_name) else {
            return (None, None);
        };
        (info.max_context_tokens, Some(info.kind))
    }

    fn context_meter_text(&self) -> String {
        let session = self.sessions.lock().unwrap().active().clone();
        let (max_ctx, _) = self.selected_model_details(session.model.as_deref());
        a2ui::format_context_meter(&session, max_ctx, self.runtime_memory_bytes())
    }

    fn status_patches(&self, warning: &str) -> Vec<Value> {
        let selected = self.sessions.lock().unwrap().selected_model();
        let loaded = self.loaded.lock().unwrap().clone();
        let loading = self.loading.lock().unwrap().clone();
        let active = self.active.lock().unwrap().clone();
        let download = self.download_snapshot();
        let memory_bytes = self.runtime_memory_bytes();
        let mut patches = vec![
            a2ui::update_data(
                "models",
                "/model",
                json!(selected.iter().collect::<Vec<_>>()),
            ),
            a2ui::update_data(
                "header",
                "/status_pill",
                json!(a2ui::format_header_pill(
                    selected.as_deref(),
                    loaded.as_deref(),
                    loading.as_deref(),
                    active.as_deref(),
                    memory_bytes,
                )),
            ),
            a2ui::update_data(
                "models",
                "/runtime_status",
                json!(a2ui::format_runtime_status(
                    selected.as_deref(),
                    loaded.as_deref(),
                    loading.as_deref(),
                    active.as_deref(),
                    memory_bytes,
                    warning,
                )),
            ),
            a2ui::update_data("models", "/has_loaded_model", json!(loaded.is_some())),
            a2ui::update_data(
                "models",
                "/generating",
                json!(active.is_some() || loading.is_some()),
            ),
            a2ui::update_data(
                "models",
                "/download_status",
                json!(a2ui::format_download_status(&download)),
            ),
        ];
        if self.remote.is_none() {
            patches.push(a2ui::update_data(
                "models",
                "/has_hf_token",
                json!(self.has_saved_hf_auth()),
            ));
            patches.push(a2ui::update_data(
                "models",
                "/hf_token_status",
                json!(self.hf_token_status_text()),
            ));
        }
        if self.project.is_none() {
            let ctx_text = self.context_meter_text();
            let model_dir_str = if self.remote.is_some() {
                String::new()
            } else {
                self.model_dir().display().to_string()
            };
            patches.extend([
                a2ui::update_data("models", "/loaded_model", json!(loaded.as_deref().unwrap_or(""))),
                a2ui::update_data("models", "/loading_model", json!(loading.as_deref().unwrap_or(""))),
                a2ui::update_data("models", "/active_model", json!(active.as_deref().unwrap_or(""))),
                a2ui::update_data("models", "/memory_bytes", json!(memory_bytes.unwrap_or(0))),
                a2ui::update_data("header", "/selected_model", json!(selected.as_deref().unwrap_or(""))),
                a2ui::update_data("header", "/loaded_model", json!(loaded.as_deref().unwrap_or(""))),
                a2ui::update_data("header", "/loading_model", json!(loading.as_deref().unwrap_or(""))),
                a2ui::update_data("header", "/active_model", json!(active.as_deref().unwrap_or(""))),
                a2ui::update_data("header", "/memory_bytes", json!(memory_bytes.unwrap_or(0))),
                a2ui::update_data("header", "/generating", json!(active.is_some() || loading.is_some())),
                a2ui::update_data("header", "/context_meter", json!(ctx_text)),
                a2ui::update_data("header", "/model_dir", json!(model_dir_str)),
                a2ui::update_data("chat", "/context_meter", json!(ctx_text)),
            ]);
        }
        patches
    }
}

#[derive(Debug)]
pub struct ApiError(StatusCode, String);

impl ApiError {
    fn bad(error: impl ToString) -> Self {
        Self(StatusCode::BAD_REQUEST, error.to_string())
    }
    fn upstream(error: impl ToString) -> Self {
        Self(StatusCode::BAD_GATEWAY, error.to_string())
    }
    fn conflict(message: &str) -> Self {
        Self(StatusCode::CONFLICT, message.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

#[derive(Deserialize)]
struct ModelRequest {
    model: String,
}

#[derive(Deserialize)]
struct DownloadRequest {
    model: String,
    #[serde(default)]
    token: Option<String>,
}

#[derive(Deserialize)]
struct HfTokenRequest {
    token: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    system: Option<String>,
}

#[derive(Deserialize, serde::Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ActionEnvelope {
    V10 {
        #[allow(dead_code)]
        version: String,
        action: ActionBody,
    },
    Flat(ActionBody),
}

#[derive(Deserialize)]
struct ActionBody {
    name: String,
    #[serde(default, rename = "surfaceId")]
    surface_id: String,
    #[serde(default)]
    context: Value,
}

impl ActionEnvelope {
    fn into_body(self) -> ActionBody {
        match self {
            Self::V10 { action, .. } => action,
            Self::Flat(body) => body,
        }
    }
}

#[derive(Deserialize)]
struct A2uiChatRequest {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    regenerate: bool,
    #[serde(default)]
    edit_index: Option<usize>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    files: Vec<sessions::FileAttachment>,
    model: Option<String>,
    system: Option<String>,
    tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    repetition_penalty: Option<f64>,
    #[serde(default)]
    seed: Value,
    thinking_mode: Option<String>,
}

fn validate_images(images: &[String]) -> Result<(), ApiError> {
    if images.len() > 4 {
        return Err(ApiError::bad("Attach up to 4 images per message."));
    }
    for image in images {
        if image.len() > 4_000_000 {
            return Err(ApiError::bad("Each attached image must be under 4 MB."));
        }
        let Some(payload) = [
            "data:image/png;base64,",
            "data:image/jpeg;base64,",
            "data:image/webp;base64,",
            "data:image/gif;base64,",
        ]
        .iter()
        .find_map(|prefix| image.strip_prefix(prefix)) else {
            return Err(ApiError::bad(
                "Only PNG, JPEG, WebP, or GIF base64 image attachments are supported.",
            ));
        };
        if payload.is_empty()
            || !payload
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
        {
            return Err(ApiError::bad("Attached image contains invalid base64 data."));
        }
    }
    Ok(())
}

fn validate_files(files: &[sessions::FileAttachment]) -> Result<Vec<sessions::FileAttachment>, ApiError> {
    if files.len() > 6 {
        return Err(ApiError::bad("Attach up to 6 text/code files per message."));
    }
    let mut total_bytes = 0usize;
    let mut cleaned = Vec::with_capacity(files.len());
    for file in files {
        let name = file.name.trim();
        if name.is_empty()
            || name.chars().count() > 180
            || name.contains('/')
            || name.contains('\\')
            || name.contains('\0')
        {
            return Err(ApiError::bad("Attached file has an invalid filename."));
        }
        if file.content.len() > 256_000 {
            return Err(ApiError::bad(format!("'{name}' exceeds the 256 KB per-file limit.")));
        }
        if file.content.contains('\0') {
            return Err(ApiError::bad(format!("'{name}' appears to be a binary file.")));
        }
        total_bytes = total_bytes.saturating_add(file.content.len());
        if total_bytes > 512_000 {
            return Err(ApiError::bad("Total attached file size must be under 512 KB."));
        }
        cleaned.push(sessions::FileAttachment {
            name: name.to_owned(),
            content: file.content.clone(),
        });
    }
    Ok(cleaned)
}

async fn model_list(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    let catalog: BTreeMap<_, _> = models::CATALOG.iter().map(|&(name, label, _)| (name, label)).collect();
    let installed = app.model_names().await?;
    let details = if app.remote.is_none() {
        let cfg = app.config_snapshot();
        models::installed_info(&cfg.model_dir, cfg.existing_models_dir.as_deref())
    } else {
        Vec::new()
    };
    let model_dir = app.model_dir();
    Ok(Json(json!({
        "installed": installed,
        "details": details,
        "catalog": catalog,
        "directory": model_dir,
        "directory_available": model_dir.is_dir(),
        "warning": if app.remote.is_some() { String::new() } else { app.warning() }
    })))
}

async fn status(State(app): State<Arc<App>>) -> Json<Value> {
    let download = app.download_snapshot();
    let selected = app.sessions.lock().unwrap().selected_model();
    let is_ollama = selected.as_deref().and_then(ollama::is_ollama_model);
    let selected_info = if is_ollama.is_some() {
        None
    } else {
        app.selected_model_full(selected.as_deref())
    };
    let (_, fallback_kind) = app.selected_model_details(selected.as_deref());
    let selected_kind = selected_info
        .as_ref()
        .map(|i| i.kind)
        .or(fallback_kind);
    let selected_backend = if is_ollama.is_some() {
        Some("ollama")
    } else {
        selected_info.as_ref().map(|i| i.backend)
    };
    let loaded_mem = app.runtime_memory_bytes();
    Json(json!({
        "loaded_model": *app.loaded.lock().unwrap(),
        "loading_model": *app.loading.lock().unwrap(),
        "active_model": *app.active.lock().unwrap(),
        "selected_model": selected,
        "selected_model_kind": selected_kind,
        "selected_model_backend": selected_backend,
        "selected_model_context": selected_info.as_ref().and_then(|i| i.max_context_tokens),
        "selected_model_size": selected_info.as_ref().map(|i| i.size_bytes),
        "runtime_memory_bytes": loaded_mem,
        "loaded_memory_bytes": loaded_mem,
        "host_memory_bytes": models::host_total_memory_bytes(),
        "ollama_url": app.ollama_url(),
        "openai_api_enabled": app.openai_api_enabled(),
        "openai_base_url": format!("http://{}:{}/v1", app.host, app.port),
        "has_hf_token": app.has_saved_hf_auth(),
        "hf_token_status": app.hf_token_status_text(),
        "model_dir": app.model_dir(),
        "download": download,
        "port": app.port
    }))
}

#[derive(Deserialize, Default)]
struct InspectQuery {
    refresh: Option<u8>,
}

async fn inspect_models(
    State(app): State<Arc<App>>,
    Query(query): Query<InspectQuery>,
) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        let names = app.model_names().await?;
        let selected = app.sessions.lock().unwrap().selected_model();
        let list: Vec<Value> = names
            .into_iter()
            .map(|name| {
                json!({
                    "name": name,
                    "backend": "remote",
                    "kind": "Remote",
                    "supports_vision": true,
                    "quantization_label": "Remote",
                    "ram_fit": "unknown",
                    "ram_fit_label": "Remote",
                    "readiness": "ready",
                    "issues": [],
                    "is_loaded": false,
                    "is_selected": selected.as_deref() == Some(name.as_str()),
                })
            })
            .collect();
        return Ok(Json(json!({
            "remote": true,
            "models": list,
            "catalog": [],
            "skipped": [],
            "host": {
                "loaded_model": *app.loaded.lock().unwrap(),
            }
        })));
    }

    if query.refresh == Some(1) {
        let cfg = app.config_snapshot();
        let py = cfg.python;
        let hf_py = cfg.hf_python;
        if let Ok(fresh) = tokio::task::spawn_blocking(move || runtime::probe_env(&py, &hf_py)).await {
            *app.env_status.lock().unwrap() = fresh;
        }
    }

    let cfg = app.config_snapshot();
    let host_ram = models::host_total_memory_bytes();
    let ollama_fut = ollama::probe(&app.client, &cfg.ollama_url, host_ram);
    let installed = app.installed();
    let installed_names: Vec<String> = installed.keys().cloned().collect();
    let catalog = models::catalog_recommendations(&installed_names, host_ram);
    let selected = app.sessions.lock().unwrap().selected_model();
    let loaded = app.loaded.lock().unwrap().clone();
    let loaded_mem = app.runtime_memory_bytes();
    let skipped = models::skipped_directories(&cfg.model_dir, cfg.existing_models_dir.as_deref());
    let env = app.env_status.lock().unwrap().clone();

    let mut total_models_bytes = 0u64;
    let mut model_rows = Vec::with_capacity(installed.len());
    for (name, path) in installed {
        let quick = models::inspect(name.clone(), path.clone());
        let env_ready = env.supports_backend(quick.backend);
        let mut check = models::inspect_for_check(name, path, host_ram, env_ready);
        if check.model_type.as_deref() == Some("granite_docling") {
            let needs_upgrade = env
                .mlx_vlm_version
                .as_deref()
                .is_some_and(|v| !runtime::version_at_least(v, (0, 8, 1)));
            if needs_upgrade {
                let ver = env.mlx_vlm_version.as_deref().unwrap_or("unknown");
                check.issues.push(format!(
                    "mlx-vlm {ver} is installed; granite_docling requires mlx-vlm >= 0.8.1."
                ));
                check.readiness = "error";
            }
        }
        total_models_bytes = total_models_bytes.saturating_add(check.size_bytes);
        let is_loaded = loaded.as_deref() == Some(check.name.as_str());
        let is_selected = selected.as_deref() == Some(check.name.as_str());
        let mut row = serde_json::to_value(&check).map_err(ApiError::bad)?;
        row["is_loaded"] = json!(is_loaded);
        row["is_selected"] = json!(is_selected);
        model_rows.push(row);
    }

    let (ollama_status, ollama_models) = ollama_fut.await;
    for om in ollama_models {
        total_models_bytes = total_models_bytes.saturating_add(om.info.size_bytes);
        let is_selected = selected.as_deref() == Some(om.info.name.as_str());
        let mut row = serde_json::to_value(&om.info).map_err(ApiError::bad)?;
        row["ollama_name"] = json!(om.ollama_name);
        row["is_loaded"] = json!(om.is_loaded);
        row["is_selected"] = json!(is_selected);
        if let Some(bytes) = om.loaded_memory_bytes {
            row["loaded_memory_bytes"] = json!(bytes);
        }
        if let Some(human) = om.loaded_memory_human {
            row["loaded_memory_human"] = json!(human);
        }
        model_rows.push(row);
    }

    Ok(Json(json!({
        "remote": false,
        "models": model_rows,
        "catalog": catalog,
        "skipped": skipped,
        "host": {
            "total_memory_bytes": host_ram,
            "total_memory_human": host_ram.map(models::format_bytes),
            "model_dir": cfg.model_dir,
            "total_models_bytes": total_models_bytes,
            "total_models_human": models::format_bytes(total_models_bytes),
            "loaded_model": loaded,
            "loaded_memory_bytes": loaded_mem,
            "loaded_memory_human": loaded_mem.map(models::format_bytes),
            "env": env,
            "ollama": ollama_status,
        }
    })))
}

struct ActiveGuard {
    app: Arc<App>,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        *self.app.active.lock().unwrap() = None;
    }
}

fn try_acquire_active(app: &Arc<App>, model_name: &str) -> Result<ActiveGuard, ApiError> {
    let mut active = app.active.lock().unwrap();
    if active.is_some() {
        return Err(ApiError::conflict("The model is still processing another request."));
    }
    *active = Some(model_name.to_owned());
    Ok(ActiveGuard { app: app.clone() })
}

fn ollama_event_delta(evt: &Value) -> Value {
    let msg = &evt["message"];
    let mut delta = json!({});
    if let Some(content) = msg["content"].as_str().filter(|s| !s.is_empty()) {
        delta["content"] = json!(content);
    }
    if let Some(thinking) = msg["thinking"].as_str().filter(|s| !s.is_empty()) {
        delta["reasoning_content"] = json!(thinking);
    }
    delta
}

fn ollama_event_usage(evt: &Value) -> Value {
    let mut usage = json!({});
    if let Some(p) = evt["prompt_eval_count"].as_u64() {
        usage["prompt_tokens"] = json!(p);
    }
    if let Some(c) = evt["eval_count"].as_u64() {
        usage["completion_tokens"] = json!(c);
    }
    usage
}

#[derive(Deserialize)]
struct OllamaUnloadRequest {
    model: String,
}

async fn ollama_unload(
    State(app): State<Arc<App>>,
    Json(data): Json<OllamaUnloadRequest>,
) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Ollama unload is disabled in remote mode."));
    }
    let raw = data.model.trim();
    let tag = ollama::is_ollama_model(raw).unwrap_or(raw);
    if tag.is_empty() {
        return Err(ApiError::bad("Specify an Ollama model name to unload."));
    }
    ollama::unload_model(&app.client, &app.ollama_url(), tag)
        .await
        .map_err(ApiError::upstream)?;
    Ok(Json(json!({ "unloaded": tag })))
}

#[derive(Deserialize)]
struct ModelCheckRequest {
    model: String,
    #[serde(default)]
    prompt: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
}

async fn check_model(
    State(app): State<Arc<App>>,
    Json(data): Json<ModelCheckRequest>,
) -> Result<Response, ApiError> {
    if app.project.is_some() {
        return Err(ApiError::bad("Model Check is disabled in --project workspace mode."));
    }
    if app.remote.is_some() {
        return Err(ApiError::bad("Model Check runs against local MLX, HF, and Ollama models."));
    }
    let model_name = data.model.trim().to_owned();
    if model_name.is_empty() {
        return Err(ApiError::bad("Select a model to check."));
    }
    let tokens = data.max_tokens.unwrap_or(96);
    let temperature = data.temperature.unwrap_or(0.0);
    if !(1..=1024).contains(&tokens) || !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::bad(
            "Check max tokens must be 1–1,024 and temperature must be 0–2.",
        ));
    }
    let prompt = data
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Reply with a single short sentence confirming you are ready.")
        .to_owned();

    if let Some(tag) = ollama::is_ollama_model(&model_name).map(ToOwned::to_owned) {
        let active_guard = try_acquire_active(&app, &model_name)?;
        let kind = if ollama::name_looks_vision(&tag) { "VLM" } else { "LM" };
        let stream = async_stream::stream! {
            let _guard = active_guard;
            let mut tracker = StreamTracker::new();
            let mut finished = false;
            let mut error_message: Option<String> = None;
            let mut load_ms = 0u64;
            let mut ollama_tps: Option<f64> = None;

            let ollama_base = app.ollama_url();
            let already_running = ollama::running_memory(&app.client, &ollama_base, &tag)
                .await
                .is_some();
            yield line(json!({
                "phase": "loading",
                "model": model_name,
                "backend": "ollama",
                "kind": kind,
                "reused": already_running
            }));

            let ollama_url = format!("{ollama_base}/api/chat");
            let payload = json!({
                "model": tag,
                "messages": [{"role": "user", "content": prompt}],
                "stream": true,
                "options": {
                    "num_predict": tokens,
                    "temperature": temperature
                }
            });

            match runtime::upstream(&app.client, ollama_url, &payload).await {
                Ok(response) => {
                    yield line(json!({
                        "phase": "generating",
                        "load_ms": 0,
                        "reused": already_running
                    }));
                    let mut byte_buf: Vec<u8> = Vec::new();
                    let chunks = response.bytes_stream();
                    futures_util::pin_mut!(chunks);
                    while let Some(chunk) = chunks.next().await {
                        match chunk {
                            Ok(bytes) => {
                                byte_buf.extend_from_slice(&bytes);
                                while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                                    let raw_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                                    let raw = String::from_utf8_lossy(&raw_bytes).trim().to_owned();
                                    if raw.is_empty() { continue; }
                                    let Ok(evt) = serde_json::from_str::<Value>(&raw) else {
                                        error_message = Some("Invalid Ollama stream event.".into());
                                        break;
                                    };
                                    if let Some(err) = evt["error"].as_str() {
                                        error_message = Some(err.to_owned());
                                        break;
                                    }
                                    let delta = ollama_event_delta(&evt);
                                    let delta_text = tracker.consume_delta(&delta);
                                    if !delta_text.is_empty() {
                                        yield line(json!({"text": delta_text}));
                                    }
                                    if evt["done"] == json!(true) {
                                        finished = true;
                                        tracker.record_usage(&ollama_event_usage(&evt));
                                        if let Some(ns) = evt["load_duration"].as_u64() {
                                            load_ms = ns / 1_000_000;
                                        }
                                        if let (Some(evals), Some(eval_ns)) =
                                            (evt["eval_count"].as_u64(), evt["eval_duration"].as_u64())
                                        {
                                            if evals > 0 && eval_ns > 0 {
                                                let tps = evals as f64 / (eval_ns as f64 / 1e9);
                                                ollama_tps = Some((tps * 10.0).round() / 10.0);
                                            }
                                        }
                                        break;
                                    }
                                }
                                if error_message.is_some() || finished { break; }
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(closing) = tracker.close_reasoning() {
                        yield line(json!({"text": closing}));
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }

            if let Some(err) = error_message {
                yield line(json!({
                    "done": true,
                    "ok": false,
                    "model": model_name,
                    "load_ms": load_ms,
                    "error": err
                }));
            } else if finished {
                let mem = ollama::running_memory(&app.client, &ollama_base, &tag).await;
                let mut summary = tracker.stats_json();
                if let Some(tps) = ollama_tps {
                    summary["generation_tps"] = json!(tps);
                }
                summary["ok"] = json!(true);
                summary["model"] = json!(model_name);
                summary["backend"] = json!("ollama");
                summary["kind"] = json!(kind);
                summary["reused"] = json!(already_running);
                summary["load_ms"] = json!(load_ms);
                if let Some(bytes) = mem {
                    summary["memory_bytes"] = json!(bytes);
                    summary["memory_human"] = json!(models::format_bytes(bytes));
                }
                yield line(summary);
            } else {
                yield line(json!({
                    "done": true,
                    "ok": false,
                    "model": model_name,
                    "load_ms": load_ms,
                    "error": "Ollama check ended before completion."
                }));
            }
        };
        return Ok(ndjson(Body::from_stream(stream)));
    }

    let path = app
        .installed()
        .remove(&model_name)
        .ok_or_else(|| ApiError::bad("Model not found on disk. Click Refresh scan."))?
        .canonicalize()
        .map_err(ApiError::bad)?;
    let info = models::inspect(model_name.clone(), path.clone());

    let slot = app
        .runtime
        .clone()
        .try_lock_owned()
        .map_err(|_| ApiError::conflict("The model is still processing another request."))?;
    let mut inference = Inference {
        app: app.clone(),
        runtime: slot,
        completed: false,
    };
    *app.active.lock().unwrap() = Some(model_name.clone());

    let stream = async_stream::stream! {
        let mut tracker = StreamTracker::new();
        let mut finished = false;
        let mut error_message: Option<String> = None;

        let reusable = inference
            .runtime
            .as_mut()
            .is_some_and(|process| process.path == path && process.running());
        yield line(json!({
            "phase": "loading",
            "model": model_name,
            "backend": info.backend,
            "kind": info.kind,
            "reused": reusable
        }));

        let load_started = Instant::now();
        if !reusable {
            *app.loading.lock().unwrap() = Some(model_name.clone());
            let _load_guard = LoadingGuard { app: app.clone() };
            inference.runtime.take();
            *app.loaded.lock().unwrap() = None;
            *app.loaded_pid.lock().unwrap() = None;
            let py = app.python_path();
            let hf_py = app.hf_python_path();
            match Runtime::start(path.clone(), &py, &hf_py, &app.client).await {
                Ok(rt) => {
                    if let Err(err) = rt.warmup(&app.client).await {
                        error_message = Some(err.to_string());
                    } else {
                        let pid = rt.pid();
                        *inference.runtime = Some(rt);
                        *app.loaded.lock().unwrap() = Some(model_name.clone());
                        *app.loaded_pid.lock().unwrap() = pid;
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        }
        let load_ms = if reusable { 0 } else { load_started.elapsed().as_millis() as u64 };
        let mem_after_load = app.runtime_memory_bytes();

        if error_message.is_none() {
            yield line(json!({
                "phase": "generating",
                "load_ms": load_ms,
                "reused": reusable,
                "memory_bytes": mem_after_load,
                "memory_human": mem_after_load.map(models::format_bytes)
            }));
            let check_messages = if info.model_type.as_deref() == Some("granite_docling") {
                const CHECK_TEST_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAAgCAIAAABiouoDAAACTklEQVR4nO3YsWviYBjH8fS2asEiuMShixShQ41ZDLG5gKGLg9Cli9LSxcV/pDjp4iAaXTLUpYvQaqdSq3+BWboUoRaHGmkxitZf4QIvclx9D27R4/1OefLkXT5oELcAcKzv+7Fix2JA9NgniBIDosSAKDEgSgyIEgOixIAoMSBKDOifgXRdF0VRkiRRFKvVqnNzd3fXuej1eoIgvL6+OqNlWefn5x6Phxwvl8tHR0ehUKjRaHAcNx6PT09PVVUVRbFer3PrH1Z2c3Mjy/JwOAQwHA5lWW42mwA8Hg8A27ZlWW632+T5aDSaz+edLYDBYKAoyufnp2mawWAQwOXlZTabBfDy8rK3t4e1jwIUi8UeHx/J2Gq1NE0jQGdnZ8Vicfn5fr9PtgBM07y6ugLw8fHh8/kAvL29TadTAM1mMxAIYNOBeJ63bZuMtm3zPO8Q5HK5dDr9x1MEiFSpVC4uLsiYTCZdLtfd3R3+M6DxeOz3+wFsb2/v7+8nEom/AXp6ejo4OBgMBss3r6+vU6kUNh1I07RWq0XGh4eH4+NjADs7O6PRSNO0QqGwGuj9/V0UxU6n44yZTGY2mwGYz+derxebDnR7eyvLsmVZ5CXtfC8cgl6vx/N8t9v9DmixWJycnBiGQVapVKpWqwG4v7+XJAmbDgSgVCoJghCJRMLhsK7rvxEYhnF4eDiZTJaPkG25XHa73T9/FY/HATw/P6uqqiiKpmmmaWLt22L/Sa+O/ZKmxIAoMSBKDIgSA6LEgCgxIEoMiBIDosSAKDEgbnVfGR5F23XxiZQAAAAASUVORK5CYII=";
                let doclang_prompt = if prompt.starts_with("<doclang>") {
                    prompt.clone()
                } else {
                    "<doclang>".to_owned()
                };
                json!([{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": CHECK_TEST_PNG}},
                        {"type": "text", "text": doclang_prompt}
                    ]
                }])
            } else {
                json!([{"role": "user", "content": prompt}])
            };
            let payload = json!({
                "model": path,
                "messages": check_messages,
                "max_tokens": tokens,
                "temperature": temperature,
                "stream": true,
                "stream_options": {"include_usage": true}
            });
            let url = format!("{}/chat/completions", inference.runtime.as_ref().unwrap().base);
            match runtime::upstream(&app.client, url, &payload).await {
                Ok(response) => {
                    let events = response.bytes_stream().eventsource();
                    futures_util::pin_mut!(events);
                    while let Some(event) = events.next().await {
                        match event {
                            Ok(event) if event.data.trim() == "[DONE]" => {
                                finished = true;
                                break;
                            }
                            Ok(event) => {
                                let Ok(chunk) = serde_json::from_str::<Value>(&event.data) else {
                                    error_message = Some("Invalid inference stream event.".into());
                                    break;
                                };
                                if !chunk["error"].is_null() {
                                    error_message = Some(
                                        chunk["error"]["message"]
                                            .as_str()
                                            .or_else(|| chunk["error"].as_str())
                                            .unwrap_or("Inference failed.")
                                            .to_owned(),
                                    );
                                    break;
                                }
                                let delta_text = tracker.consume_delta(&chunk["choices"][0]["delta"]);
                                if !delta_text.is_empty() {
                                    yield line(json!({"text": delta_text}));
                                }
                                finished |= chunk["choices"][0]["finish_reason"].is_string();
                                tracker.record_usage(&chunk["usage"]);
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(closing) = tracker.close_reasoning() {
                        yield line(json!({"text": closing}));
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        }

        if let Some(err) = error_message {
            yield line(json!({
                "done": true,
                "ok": false,
                "model": model_name,
                "load_ms": load_ms,
                "error": err
            }));
        } else if finished {
            inference.completed = true;
            let mem = app.runtime_memory_bytes();
            let mut summary = tracker.stats_json();
            summary["ok"] = json!(true);
            summary["model"] = json!(model_name);
            summary["backend"] = json!(info.backend);
            summary["kind"] = json!(info.kind);
            summary["reused"] = json!(reusable);
            summary["load_ms"] = json!(load_ms);
            if let Some(bytes) = mem {
                summary["memory_bytes"] = json!(bytes);
                summary["memory_human"] = json!(models::format_bytes(bytes));
            }
            yield line(summary);
        } else {
            yield line(json!({
                "done": true,
                "ok": false,
                "model": model_name,
                "load_ms": load_ms,
                "error": "Model check ended before completion."
            }));
        }
        drop(inference);
    };

    Ok(ndjson(Body::from_stream(stream)))
}

struct LoadingGuard {
    app: Arc<App>,
}

impl Drop for LoadingGuard {
    fn drop(&mut self) {
        *self.app.loading.lock().unwrap() = None;
    }
}

async fn ensure_loaded_runtime(
    app: &Arc<App>,
    name: &str,
    warmup: bool,
) -> Result<(OwnedMutexGuard<Option<Runtime>>, PathBuf), ApiError> {
    let path = app
        .installed()
        .remove(name)
        .ok_or_else(|| ApiError::bad("Select an installed model."))?
        .canonicalize()
        .map_err(ApiError::bad)?;
    let mut slot = app
        .runtime
        .clone()
        .try_lock_owned()
        .map_err(|_| ApiError::conflict("The model is still processing another request."))?;
    let reusable = slot.as_mut().is_some_and(|process| process.path == path && process.running());
    if !reusable {
        *app.loading.lock().unwrap() = Some(name.to_owned());
        let _guard = LoadingGuard { app: app.clone() };
        slot.take();
        *app.loaded.lock().unwrap() = None;
        *app.loaded_pid.lock().unwrap() = None;
        let py = app.python_path();
        let hf_py = app.hf_python_path();
        let runtime = Runtime::start(path.clone(), &py, &hf_py, &app.client)
            .await
            .map_err(ApiError::upstream)?;
        if warmup {
            runtime.warmup(&app.client).await.map_err(ApiError::upstream)?;
        }
        let pid = runtime.pid();
        *slot = Some(runtime);
        *app.loaded.lock().unwrap() = Some(name.to_owned());
        *app.loaded_pid.lock().unwrap() = pid;
    }
    Ok((slot, path))
}

async fn preload_model(
    State(app): State<Arc<App>>,
    Json(data): Json<ModelRequest>,
) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Preload models directly on the remote model server."));
    }
    let (_slot, _) = ensure_loaded_runtime(&app, &data.model, true).await?;
    Ok(Json(json!({"loaded_model": data.model})))
}

fn spawn_download(app: Arc<App>, name: String, token_override: Option<String>) -> Result<Value, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Start the download on the model server."));
    }
    let (_, local_name, _) = download::parse_repo_spec(&name).map_err(ApiError::bad)?;
    let mut state = app.download.lock().unwrap();
    if state["status"] == "downloading" {
        return Err(ApiError::conflict("Another download is already in progress."));
    }
    if app.installed().contains_key(&local_name) {
        return Ok(json!({"installed": local_name}));
    }
    let model_dir = app.model_dir();
    download::validate(&model_dir, &name).map_err(ApiError::bad)?;
    let token = token_override.or_else(|| app.effective_hf_token());
    *state = download::status("downloading", Some(&local_name), 0, None);
    drop(state);
    let reply = json!({"status": "downloading", "model": local_name});
    tokio::spawn(async move {
        let result = download::run(&model_dir, &name, &app.hf, token.as_deref()).await;
        let error = result.err().map(|error| error.to_string());
        let (state, path) = if error.is_some() {
            ("error", model_dir.join(".downloads").join(&local_name))
        } else {
            ("completed", model_dir.join(&local_name))
        };
        *app.download.lock().unwrap() =
            download::status(state, Some(&local_name), models::directory_size(&path), error);
    });
    Ok(reply)
}

async fn start_download(
    State(app): State<Arc<App>>,
    Json(data): Json<DownloadRequest>,
) -> Result<Response, ApiError> {
    let token = download::sanitize_token(data.token.as_deref()).map_err(ApiError::bad)?;
    let reply = spawn_download(app, data.model, token)?;
    if reply.get("installed").is_some() {
        Ok(Json(reply).into_response())
    } else {
        Ok((StatusCode::ACCEPTED, Json(reply)).into_response())
    }
}

async fn hf_login_api(
    State(app): State<Arc<App>>,
    Json(data): Json<HfTokenRequest>,
) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Sign in to Hugging Face on the model server."));
    }
    let tok = download::sanitize_token(Some(&data.token))
        .map_err(ApiError::bad)?
        .ok_or_else(|| ApiError::bad("Paste a Hugging Face access token (hf_…) first."))?;
    let identity = download::verify_token(&tok).await.map_err(ApiError::bad)?;
    let persisted = download::save_cli_token(&tok).is_ok();
    *app.session_hf_token.lock().unwrap() = Some(tok);
    *app.hf_user.lock().unwrap() = Some(identity.clone());
    Ok(Json(json!({
        "username": identity.username,
        "persisted": persisted
    })))
}

async fn hf_logout_api(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Sign out on the model server."));
    }
    *app.session_hf_token.lock().unwrap() = None;
    *app.hf_user.lock().unwrap() = None;
    let _ = download::delete_cli_token();
    Ok(Json(json!({"signed_out": true})))
}

struct Inference {
    app: Arc<App>,
    runtime: OwnedMutexGuard<Option<Runtime>>,
    completed: bool,
}

impl Drop for Inference {
    fn drop(&mut self) {
        if !self.completed && self.app.remote.is_none() {
            self.runtime.take();
            *self.app.loaded.lock().unwrap() = None;
            *self.app.loaded_pid.lock().unwrap() = None;
        }
        *self.app.active.lock().unwrap() = None;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HarmonyState {
    Normal,
    InHeader,
}

struct StreamTracker {
    started: Instant,
    first_token: Option<Instant>,
    in_reasoning: bool,
    reasoning_from_field: bool,
    harmony_state: HarmonyState,
    harmony_buf: String,
    completion_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
    approx_chunks: u64,
}

impl StreamTracker {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            first_token: None,
            in_reasoning: false,
            reasoning_from_field: false,
            harmony_state: HarmonyState::Normal,
            harmony_buf: String::new(),
            completion_tokens: None,
            prompt_tokens: None,
            approx_chunks: 0,
        }
    }

    fn consume_harmony_text(&mut self, incoming: &str) -> String {
        self.harmony_buf.push_str(incoming);
        let mut out = String::new();
        loop {
            match self.harmony_state {
                HarmonyState::InHeader => {
                    if let Some(pos) = self.harmony_buf.find("<|message|>") {
                        let header = &self.harmony_buf[..pos];
                        let channel = header
                            .find("<|channel|>")
                            .map(|idx| {
                                let after = &header[idx + "<|channel|>".len()..];
                                let end = after.find('<').unwrap_or(after.len());
                                after[..end].trim().to_ascii_lowercase()
                            })
                            .unwrap_or_default();
                        self.harmony_buf.drain(..pos + "<|message|>".len());
                        self.harmony_state = HarmonyState::Normal;
                        if channel == "analysis" || channel == "commentary" {
                            if !self.in_reasoning {
                                out.push_str("<think>\n");
                                self.in_reasoning = true;
                            }
                        } else if self.in_reasoning {
                            out.push_str("\n</think>\n\n");
                            self.in_reasoning = false;
                        }
                    } else if self.harmony_buf.len() > 256 {
                        out.push_str(&self.harmony_buf);
                        self.harmony_buf.clear();
                        self.harmony_state = HarmonyState::Normal;
                        break;
                    } else {
                        break;
                    }
                }
                HarmonyState::Normal => {
                    if let Some(idx) = self.harmony_buf.find("<|") {
                        if idx > 0 {
                            out.push_str(&self.harmony_buf[..idx]);
                            self.harmony_buf.drain(..idx);
                        }
                        if let Some(end) = self.harmony_buf.find("|>") {
                            let tag_end = end + 2;
                            let tag = &self.harmony_buf[..tag_end];
                            match tag {
                                "<|channel|>" | "<|start|>" => {
                                    self.harmony_state = HarmonyState::InHeader;
                                }
                                "<|end|>" | "<|return|>" | "<|call|>" => {
                                    self.harmony_buf.drain(..tag_end);
                                    if self.in_reasoning {
                                        out.push_str("\n</think>\n\n");
                                        self.in_reasoning = false;
                                    }
                                }
                                "<|message|>" | "<|constrain|>" => {
                                    self.harmony_buf.drain(..tag_end);
                                }
                                _ => {
                                    out.push_str(tag);
                                    self.harmony_buf.drain(..tag_end);
                                }
                            }
                        } else if self.harmony_buf.len() > 64 {
                            out.push_str("<|");
                            self.harmony_buf.drain(..2);
                        } else {
                            break;
                        }
                    } else if self.harmony_buf.ends_with('<') {
                        let keep_from = self.harmony_buf.len() - 1;
                        if keep_from > 0 {
                            out.push_str(&self.harmony_buf[..keep_from]);
                            self.harmony_buf.drain(..keep_from);
                        }
                        break;
                    } else {
                        out.push_str(&self.harmony_buf);
                        self.harmony_buf.clear();
                        break;
                    }
                }
            }
        }
        out
    }

    fn consume_delta(&mut self, delta: &Value) -> String {
        let mut emitted = String::new();
        let reasoning = delta["reasoning_content"]
            .as_str()
            .or_else(|| delta["reasoning"].as_str())
            .filter(|s| !s.is_empty());
        if let Some(reasoning) = reasoning {
            if self.first_token.is_none() {
                self.first_token = Some(Instant::now());
            }
            if !self.in_reasoning {
                emitted.push_str("<think>\n");
                self.in_reasoning = true;
            }
            self.reasoning_from_field = true;
            emitted.push_str(reasoning);
            self.approx_chunks += 1;
        }
        if let Some(text) = delta["content"].as_str().filter(|s| !s.is_empty()) {
            if self.first_token.is_none() {
                self.first_token = Some(Instant::now());
            }
            if self.reasoning_from_field && self.in_reasoning {
                emitted.push_str("\n</think>\n\n");
                self.in_reasoning = false;
                self.reasoning_from_field = false;
            }
            let parsed = self.consume_harmony_text(text);
            emitted.push_str(&parsed);
            self.approx_chunks += 1;
        }
        emitted
    }

    fn close_reasoning(&mut self) -> Option<String> {
        let mut out = String::new();
        if self.harmony_state == HarmonyState::Normal
            && !self.harmony_buf.is_empty()
            && !self.harmony_buf.starts_with("<|")
        {
            out.push_str(&self.harmony_buf);
        }
        self.harmony_buf.clear();
        self.harmony_state = HarmonyState::Normal;
        if self.in_reasoning {
            self.in_reasoning = false;
            self.reasoning_from_field = false;
            out.push_str("\n</think>\n\n");
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn record_usage(&mut self, usage: &Value) {
        if let Some(tokens) = usage["completion_tokens"].as_u64() {
            self.completion_tokens = Some(tokens);
        }
        if let Some(tokens) = usage["prompt_tokens"].as_u64() {
            self.prompt_tokens = Some(tokens);
        }
    }

    fn tps(&self) -> Option<f64> {
        let count = self.completion_tokens.unwrap_or(self.approx_chunks);
        if count == 0 {
            return None;
        }
        let elapsed = self
            .first_token
            .unwrap_or(self.started)
            .elapsed()
            .as_secs_f64();
        if elapsed > 0.01 {
            Some(count as f64 / elapsed)
        } else {
            None
        }
    }

    fn ttft_ms(&self) -> Option<u64> {
        self.first_token
            .map(|instant| instant.duration_since(self.started).as_millis() as u64)
    }

    fn stats_json(&self) -> Value {
        let mut stats = json!({
            "done": true,
            "elapsed_ms": self.started.elapsed().as_millis() as u64,
        });
        if let Some(tokens) = self.completion_tokens {
            stats["generation_tokens"] = json!(tokens);
        }
        if let Some(tokens) = self.prompt_tokens {
            stats["prompt_tokens"] = json!(tokens);
        }
        if let Some(tps) = self.tps() {
            stats["generation_tps"] = json!((tps * 10.0).round() / 10.0);
        }
        if let Some(ttft) = self.ttft_ms() {
            stats["ttft_ms"] = json!(ttft);
        }
        stats
    }

    fn summary_label(&self) -> String {
        let mut parts = Vec::new();
        if let Some(tokens) = self.completion_tokens {
            parts.push(format!("{tokens} tokens"));
        } else if self.approx_chunks > 0 {
            parts.push(format!("~{} chunks", self.approx_chunks));
        }
        if let Some(tps) = self.tps() {
            parts.push(format!("{tps:.1} tok/s"));
        }
        if let Some(ttft) = self.ttft_ms() {
            if ttft >= 1000 {
                parts.push(format!("{:.2}s TTFT", ttft as f64 / 1000.0));
            } else {
                parts.push(format!("{ttft} ms TTFT"));
            }
        }
        if parts.is_empty() {
            "Completed".into()
        } else {
            parts.join(" · ")
        }
    }
}

async fn open_stream(app: Arc<App>, name: &str, mut payload: Value) -> Result<Response, ApiError> {
    let path = if app.remote.is_none() {
        Some(
            app.installed()
                .remove(name)
                .ok_or_else(|| ApiError::bad("Select an installed model."))?
                .canonicalize()
                .map_err(ApiError::bad)?,
        )
    } else {
        None
    };
    let slot = app
        .runtime
        .clone()
        .try_lock_owned()
        .map_err(|_| ApiError::conflict("The model is still processing another request."))?;
    let mut inference = Inference {
        app: app.clone(),
        runtime: slot,
        completed: false,
    };
    *app.active.lock().unwrap() = Some(name.to_owned());

    if let Some(url) = &app.remote {
        let mut messages = payload["messages"].as_array().cloned().unwrap_or_default();
        if messages.first().is_some_and(|message| message["role"] == "system") {
            payload["system"] = messages.remove(0)["content"].clone();
        }
        payload["messages"] = json!(messages);
        let response = runtime::upstream(&app.client, format!("{url}/api/chat"), &payload)
            .await
            .map_err(ApiError::upstream)?;
        let stream = async_stream::stream! {
            let mut inference = inference;
            let chunks = response.bytes_stream();
            futures_util::pin_mut!(chunks);
            while let Some(chunk) = chunks.next().await { yield chunk; }
            inference.completed = true;
        };
        return Ok(ndjson(Body::from_stream(stream)));
    }

    let path = path.expect("local runtime requires a model path");
    let reusable = inference
        .runtime
        .as_mut()
        .is_some_and(|process| process.path == path && process.running());
    if !reusable {
        inference.runtime.take();
        *app.loaded.lock().unwrap() = None;
        *app.loaded_pid.lock().unwrap() = None;
        let py = app.python_path();
        let hf_py = app.hf_python_path();
        let runtime = Runtime::start(path.clone(), &py, &hf_py, &app.client)
            .await
            .map_err(ApiError::upstream)?;
        let pid = runtime.pid();
        *inference.runtime = Some(runtime);
        *app.loaded.lock().unwrap() = Some(name.to_owned());
        *app.loaded_pid.lock().unwrap() = pid;
    }
    payload["model"] = json!(path);
    payload["stream_options"] = json!({"include_usage": true});
    let url = format!("{}/chat/completions", inference.runtime.as_ref().unwrap().base);
    let response = runtime::upstream(&app.client, url, &payload)
        .await
        .map_err(ApiError::upstream)?;
    let stream = async_stream::stream! {
        let mut inference = inference;
        let events = response.bytes_stream().eventsource();
        futures_util::pin_mut!(events);
        let mut finished = false;
        let mut tracker = StreamTracker::new();
        while let Some(event) = events.next().await {
            match event {
                Ok(event) if event.data.trim() == "[DONE]" => {
                    finished = true;
                    break;
                }
                Ok(event) => {
                    let Ok(chunk) = serde_json::from_str::<Value>(&event.data) else {
                        yield line(json!({"error": "Invalid inference stream event."}));
                        return;
                    };
                    if !chunk["error"].is_null() {
                        yield line(json!({
                            "error": chunk["error"]["message"]
                                .as_str()
                                .or_else(|| chunk["error"].as_str())
                                .unwrap_or("Inference failed.")
                        }));
                        return;
                    }
                    let delta_text = tracker.consume_delta(&chunk["choices"][0]["delta"]);
                    if !delta_text.is_empty() {
                        yield line(json!({"text": delta_text}));
                    }
                    finished |= chunk["choices"][0]["finish_reason"].is_string();
                    tracker.record_usage(&chunk["usage"]);
                }
                Err(error) => {
                    yield line(json!({"error": error.to_string()}));
                    return;
                }
            }
        }
        if let Some(closing) = tracker.close_reasoning() {
            yield line(json!({"text": closing}));
        }
        if finished {
            inference.completed = true;
            yield line(tracker.stats_json());
        } else {
            yield line(json!({"error": "Inference ended before a completion event."}));
        }
    };
    Ok(ndjson(Body::from_stream(stream)))
}

fn line(event: Value) -> Result<Bytes, Infallible> {
    Ok(Bytes::from(format!("{event}\n")))
}

fn ndjson(body: Body) -> Response {
    (
        [
            (header::CONTENT_TYPE, "application/x-ndjson"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

fn generation_options(tokens: u32, temperature: f64) -> Result<(), ApiError> {
    if !(1..=16384).contains(&tokens) || !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::bad(
            "Max tokens must be 1–16,384 and temperature must be 0–2.",
        ));
    }
    Ok(())
}

fn parse_optional_seed(value: &Value) -> Result<Option<Option<i64>>, ApiError> {
    match value {
        Value::Null => Ok(None),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Some(None))
            } else {
                let parsed = trimmed
                    .parse::<i64>()
                    .map_err(|_| ApiError::bad("Seed must be a whole integer or blank."))?;
                Ok(Some(Some(parsed)))
            }
        }
        Value::Number(n) => n
            .as_i64()
            .map(|v| Ok(Some(Some(v))))
            .unwrap_or_else(|| Err(ApiError::bad("Seed must be a whole integer or blank."))),
        _ => Err(ApiError::bad("Seed must be a whole integer or blank.")),
    }
}

fn validate_advanced_options(
    top_p: f64,
    repetition_penalty: f64,
    thinking_mode: &str,
) -> Result<(), ApiError> {
    if !(0.05..=1.0).contains(&top_p) || !(1.0..=1.5).contains(&repetition_penalty) {
        return Err(ApiError::bad(
            "Top-p must be 0.05–1.0 and repetition penalty must be 1.0–1.5.",
        ));
    }
    if !matches!(thinking_mode, "auto" | "on" | "off") {
        return Err(ApiError::bad("Thinking mode must be auto, on, or off."));
    }
    Ok(())
}

fn apply_sampling_to_payload(
    payload: &mut Value,
    top_p: f64,
    repetition_penalty: f64,
    seed: Option<i64>,
    thinking_mode: &str,
) {
    if top_p < 1.0 {
        payload["top_p"] = json!(top_p);
    }
    if repetition_penalty > 1.0 {
        payload["repetition_penalty"] = json!(repetition_penalty);
    }
    if let Some(s) = seed {
        payload["seed"] = json!(s);
    }
    match thinking_mode {
        "on" => payload["chat_template_kwargs"] = json!({"enable_thinking": true}),
        "off" => payload["chat_template_kwargs"] = json!({"enable_thinking": false}),
        _ => {}
    }
}

async fn chat(State(app): State<Arc<App>>, Json(data): Json<ChatRequest>) -> Result<Response, ApiError> {
    if data.messages.len() % 2 == 0
        || data.messages.iter().enumerate().any(|(index, message)| {
            message.content.trim().is_empty()
                || message.role != if index % 2 == 0 { "user" } else { "assistant" }
        })
    {
        return Err(ApiError::bad(
            "Send alternating user and assistant messages ending with a user message.",
        ));
    }
    let system = data.system.unwrap_or_default();
    if system.chars().count() > 8000 {
        return Err(ApiError::bad("System prompt must be up to 8,000 characters."));
    }
    let mut messages = data.messages;
    if !system.trim().is_empty() {
        messages.insert(
            0,
            Message {
                role: "system".into(),
                content: system.trim().into(),
            },
        );
    }
    let tokens = data.max_tokens.unwrap_or(1024);
    let temperature = data.temperature.unwrap_or(0.7);
    generation_options(tokens, temperature)?;
    open_stream(
        app,
        &data.model,
        json!({
            "model": data.model,
            "messages": messages,
            "max_tokens": tokens,
            "temperature": temperature,
            "stream": true
        }),
    )
    .await
}

fn sync_session_patches(app: &App) -> Vec<Value> {
    let query = app.chat_search.lock().unwrap().clone();
    let (session, summaries) = {
        let sessions = app.sessions.lock().unwrap();
        (sessions.active().clone(), sessions.session_summaries_filtered(&query))
    };
    let mut patches = vec![
        a2ui::update_data("models", "/session_id", json!([session.id])),
        a2ui::update_data("models", "/sessions", json!(summaries)),
        a2ui::update_data("models", "/chat_title_input", json!(session.title)),
        a2ui::update_data("models", "/model", json!(session.model.iter().collect::<Vec<_>>())),
        a2ui::update_data("models", "/preset", json!([session.preset])),
        a2ui::update_data("models", "/system", json!(session.system)),
        a2ui::update_data("models", "/tokens", json!(session.tokens)),
        a2ui::update_data("models", "/temperature", json!(session.temperature)),
        a2ui::update_data("models", "/top_p", json!(session.top_p)),
        a2ui::update_data("models", "/repetition_penalty", json!(session.repetition_penalty)),
        a2ui::update_data(
            "models",
            "/seed",
            json!(session.seed.map(|s| s.to_string()).unwrap_or_default()),
        ),
        a2ui::update_data("models", "/thinking_mode", json!([session.thinking_mode])),
    ];
    if app.project.is_none() {
        let ctx_text = app.context_meter_text();
        patches.extend([
            a2ui::update_data("header", "/has_messages", json!(!session.messages.is_empty())),
            a2ui::update_data("header", "/context_meter", json!(ctx_text)),
            a2ui::update_data("header", "/selected_model", json!(session.model.as_deref().unwrap_or(""))),
            a2ui::update_data("chat", "/session_header", json!(a2ui::session_header_text(&session))),
            a2ui::update_data("chat", "/context_meter", json!(ctx_text)),
            a2ui::update_data("chat", "/messages", session.messages_json()),
            a2ui::update_data("chat", "/can_regenerate", json!(session.can_regenerate())),
            a2ui::update_data("chat", "/prompt", json!("")),
            a2ui::update_data("chat", "/thinking_mode", json!(session.thinking_mode)),
            a2ui::update_data("chat", "/activity", json!("Ready · Enter to send · Shift+Enter for newline")),
        ]);
    }
    patches
}

async fn rebuild_sidebar_message(app: &Arc<App>) -> (Value, String, usize) {
    let (infos, warning) = app.model_infos().await;
    let names: Vec<String> = infos.iter().map(|info| info.name.clone()).collect();
    let query = app.chat_search.lock().unwrap().clone();
    let session_options = {
        let mut sessions = app.sessions.lock().unwrap();
        sessions.ensure_valid_model(&names);
        sessions.session_options_filtered(&query)
    };
    let count = infos.len();
    if app.project.is_some() {
        let components = a2ui::build_models_components(
            &infos,
            app.remote.is_some(),
            true,
            session_options,
        );
        (a2ui::update_components("models", components), warning, count)
    } else {
        (
            a2ui::update_data("header", "/models", json!(a2ui::model_picker_items(&infos))),
            warning,
            count,
        )
    }
}

async fn selected_model_meta_patches(app: &Arc<App>) -> Vec<Value> {
    if app.project.is_some() {
        return Vec::new();
    }
    let (infos, _) = app.model_infos().await;
    let selected = app.sessions.lock().unwrap().selected_model();
    let (label, fit, kind) = a2ui::selected_model_empty_meta(
        selected.as_deref(),
        &infos,
        models::host_total_memory_bytes(),
    );
    vec![
        a2ui::update_data("chat", "/selected_model_label", json!(label)),
        a2ui::update_data("chat", "/selected_model_fit", json!(fit)),
        a2ui::update_data("chat", "/selected_model_kind", json!(kind)),
    ]
}

async fn a2ui_action(
    State(app): State<Arc<App>>,
    Json(envelope): Json<ActionEnvelope>,
) -> Result<Json<Vec<Value>>, ApiError> {
    let body = envelope.into_body();
    let _surface_id = body.surface_id;
    let context = body.context;
    let mut messages = Vec::new();

    match body.name.as_str() {
        "select" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Wait for the current request or stop it."));
            }
            let picked = context["model"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .or_else(|| context["model"].as_str())
                .map(ToOwned::to_owned);
            app.sessions.lock().unwrap().set_model(picked.clone());
            let note = match &picked {
                Some(name) => format!("Selected {name}."),
                None => "Select an installed model.".into(),
            };
            messages.push(a2ui::update_data(
                "models",
                "/model",
                json!(picked.iter().collect::<Vec<_>>()),
            ));
            messages.push(a2ui::update_data("models", "/model_action", json!(note)));
            let warning = if app.remote.is_none() { app.warning() } else { String::new() };
            messages.extend(app.status_patches(&warning));
            if app.project.is_none() {
                let session = app.sessions.lock().unwrap().active().clone();
                messages.push(a2ui::update_data(
                    "chat",
                    "/session_header",
                    json!(a2ui::session_header_text(&session)),
                ));
                messages.extend(selected_model_meta_patches(&app).await);
            }
        }
        "load" => {
            if app.remote.is_some() {
                return Err(ApiError::bad("Preload models directly on the remote model server."));
            }
            let picked = context["model"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .or_else(|| context["model"].as_str())
                .map(ToOwned::to_owned)
                .or_else(|| app.sessions.lock().unwrap().selected_model())
                .ok_or_else(|| ApiError::bad("Select an installed model first."))?;
            app.sessions.lock().unwrap().set_model(Some(picked.clone()));
            let (_slot, _) = ensure_loaded_runtime(&app, &picked, true).await?;
            messages.push(a2ui::update_data("models", "/model", json!([picked])));
            messages.push(a2ui::update_data(
                "models",
                "/model_action",
                json!(format!("Loaded {picked} into memory.")),
            ));
            messages.extend(app.status_patches(&app.warning()));
            if app.project.is_none() {
                let session = app.sessions.lock().unwrap().active().clone();
                messages.push(a2ui::update_data(
                    "chat",
                    "/session_header",
                    json!(a2ui::session_header_text(&session)),
                ));
                messages.extend(selected_model_meta_patches(&app).await);
            }
        }
        "refresh" => {
            let (sidebar, warning, count) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.push(a2ui::update_data(
                "models",
                "/models_hint",
                json!(if count == 0 {
                    "No Safetensors checkpoints found yet. Download one below or click Refresh.".to_owned()
                } else {
                    format!("{count} installed in {}", app.model_dir().display())
                }),
            ));
            messages.push(a2ui::update_data(
                "header",
                "/banner",
                json!(if warning.is_empty() {
                    format!("{count} model(s) discovered")
                } else {
                    warning.clone()
                }),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/model_action",
                json!("Model catalog refreshed."),
            ));
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "unload" => {
            if app.remote.is_some() {
                return Err(ApiError::bad("Unload the model on the model server."));
            }
            let mut runtime = app
                .runtime
                .try_lock()
                .map_err(|_| ApiError::conflict("The model is still processing a request."))?;
            runtime.take();
            let unloaded = app.loaded.lock().unwrap().take();
            *app.loaded_pid.lock().unwrap() = None;
            messages.push(a2ui::update_data(
                "models",
                "/model_action",
                json!(if unloaded.is_some() {
                    "Model unloaded from memory."
                } else {
                    "No model is currently loaded."
                }),
            ));
            messages.extend(app.status_patches(&app.warning()));
        }
        "download" => {
            let custom = context["custom_download_repo"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let selected = custom
                .or_else(|| {
                    context["download_model"]
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                })
                .ok_or_else(|| {
                    ApiError::bad("Select a catalog model or enter a Hugging Face repo.")
                })?;
            let entered_token = download::sanitize_token(context["hf_token"].as_str())
                .map_err(ApiError::bad)?;
            if let Some(tok) = entered_token {
                *app.session_hf_token.lock().unwrap() = Some(tok);
            }
            messages.push(a2ui::update_data("models", "/hf_token", json!("")));
            messages.push(a2ui::update_data(
                "models",
                "/has_hf_token",
                json!(app.has_saved_hf_auth()),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/hf_token_status",
                json!(app.hf_token_status_text()),
            ));
            let reply = spawn_download(app.clone(), selected.clone(), None)?;
            if reply.get("installed").is_some() {
                let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
                messages.push(sidebar);
                messages.push(a2ui::update_data(
                    "models",
                    "/model_action",
                    json!(format!("{} is already installed.", reply["installed"].as_str().unwrap_or(&selected))),
                ));
                messages.extend(app.status_patches(&warning));
            } else {
                messages.push(a2ui::update_data("models", "/custom_download_repo", json!("")));
                messages.push(a2ui::update_data(
                    "models",
                    "/model_action",
                    json!(format!("Started downloading {}…", reply["model"].as_str().unwrap_or(&selected))),
                ));
                messages.extend(app.status_patches(&app.warning()));
            }
        }
        "hf_login" => {
            if app.remote.is_some() {
                return Err(ApiError::bad("Sign in to Hugging Face on the model server."));
            }
            let tok = download::sanitize_token(context["hf_token"].as_str())
                .map_err(ApiError::bad)?
                .ok_or_else(|| ApiError::bad("Paste a Hugging Face access token (hf_…) first."))?;
            let identity = download::verify_token(&tok).await.map_err(ApiError::bad)?;
            let persisted = download::save_cli_token(&tok).is_ok();
            *app.session_hf_token.lock().unwrap() = Some(tok);
            *app.hf_user.lock().unwrap() = Some(identity.clone());
            messages.push(a2ui::update_data("models", "/hf_token", json!("")));
            messages.push(a2ui::update_data(
                "models",
                "/has_hf_token",
                json!(app.has_saved_hf_auth()),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/hf_token_status",
                json!(app.hf_token_status_text()),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/model_action",
                json!(if persisted {
                    format!("Signed in to Hugging Face as @{} (login saved).", identity.username)
                } else {
                    format!("Signed in to Hugging Face as @{} (session only).", identity.username)
                }),
            ));
        }
        "clear_hf_token" => {
            *app.session_hf_token.lock().unwrap() = None;
            *app.hf_user.lock().unwrap() = None;
            let removed = download::delete_cli_token().unwrap_or(false);
            messages.push(a2ui::update_data("models", "/hf_token", json!("")));
            messages.push(a2ui::update_data(
                "models",
                "/has_hf_token",
                json!(app.has_saved_hf_auth()),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/hf_token_status",
                json!(app.hf_token_status_text()),
            ));
            messages.push(a2ui::update_data(
                "models",
                "/model_action",
                json!(if app.env_hf_token.is_some() {
                    "Cleared saved Hugging Face login (HF_TOKEN environment variable is still active)."
                } else if removed {
                    "Signed out of Hugging Face and removed saved login."
                } else {
                    "Cleared session Hugging Face access token."
                }),
            ));
        }
        "new_chat" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            app.sessions.lock().unwrap().create_session();
            let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "switch_chat" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            let id = context["session_id"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .or_else(|| context["session_id"].as_str())
                .ok_or_else(|| ApiError::bad("Select a conversation."))?;
            app.sessions.lock().unwrap().switch_session(id);
            let warning = if app.remote.is_none() { app.warning() } else { String::new() };
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "delete_chat" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            if let Some(id) = context["session_id"].as_str().filter(|s| !s.is_empty()) {
                app.sessions.lock().unwrap().delete_session(id);
            } else {
                app.sessions.lock().unwrap().delete_active();
            }
            let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "clear" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            app.sessions.lock().unwrap().clear_active();
            let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "rename_chat" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            let title = context["chat_title_input"]
                .as_str()
                .ok_or_else(|| ApiError::bad("Enter a conversation title."))?;
            if let Some(id) = context["session_id"].as_str().filter(|s| !s.is_empty()) {
                app.sessions
                    .lock()
                    .unwrap()
                    .rename_session(id, title)
                    .ok_or_else(|| ApiError::bad("Enter a conversation title."))?;
            } else {
                app.sessions
                    .lock()
                    .unwrap()
                    .rename_active(title)
                    .ok_or_else(|| ApiError::bad("Enter a conversation title."))?;
            }
            let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "filter_chats" => {
            let query = context["chat_search"].as_str().unwrap_or("").to_owned();
            *app.chat_search.lock().unwrap() = query.clone();
            let (sidebar, _, _) = rebuild_sidebar_message(&app).await;
            let summaries = app.sessions.lock().unwrap().session_summaries_filtered(&query);
            messages.push(sidebar);
            messages.push(a2ui::update_data("models", "/sessions", json!(summaries)));
        }
        "delete_message" => {
            if app.active.lock().unwrap().is_some() {
                return Err(ApiError::conflict("Stop the current generation first."));
            }
            let index = context["index"]
                .as_u64()
                .or_else(|| context["index"].as_f64().map(|v| v.round() as u64))
                .ok_or_else(|| ApiError::bad("Missing message index."))? as usize;
            if !app.sessions.lock().unwrap().delete_turn(index) {
                return Err(ApiError::bad("Message not found."));
            }
            let (sidebar, warning, _) = rebuild_sidebar_message(&app).await;
            messages.push(sidebar);
            messages.extend(sync_session_patches(&app));
            messages.extend(app.status_patches(&warning));
        }
        "apply_preset" => {
            let preset_id = context["preset"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .or_else(|| context["preset"].as_str())
                .unwrap_or("default");
            if let Some(prompt) = app.sessions.lock().unwrap().apply_preset(preset_id) {
                messages.push(a2ui::update_data("models", "/preset", json!([preset_id])));
                messages.push(a2ui::update_data("models", "/system", json!(prompt)));
                messages.push(a2ui::update_data(
                    "models",
                    "/tune_note",
                    json!(format!("Applied '{preset_id}' system prompt preset.")),
                ));
            }
        }
        "update_params" => {
            let system = context["system"].as_str().map(ToOwned::to_owned);
            let tokens = context["tokens"]
                .as_u64()
                .or_else(|| context["tokens"].as_f64().map(|v| v.round() as u64))
                .or_else(|| context["tokens"].as_str().and_then(|s| s.parse().ok()))
                .map(|v| v as u32);
            let temperature = context["temperature"]
                .as_f64()
                .or_else(|| context["temperature"].as_str().and_then(|s| s.parse().ok()));
            let top_p = context["top_p"]
                .as_f64()
                .or_else(|| context["top_p"].as_str().and_then(|s| s.parse().ok()));
            let repetition_penalty = context["repetition_penalty"]
                .as_f64()
                .or_else(|| context["repetition_penalty"].as_str().and_then(|s| s.parse().ok()));
            let seed = parse_optional_seed(&context["seed"])?;
            let thinking_mode = context["thinking_mode"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .or_else(|| context["thinking_mode"].as_str())
                .map(ToOwned::to_owned);
            if let Some(sys) = &system {
                if sys.chars().count() > 8000 {
                    return Err(ApiError::bad("System prompt must be up to 8,000 characters."));
                }
            }
            if let (Some(tok), Some(temp)) = (tokens, temperature) {
                generation_options(tok, temp)?;
            }
            {
                let active = app.sessions.lock().unwrap().active().clone();
                validate_advanced_options(
                    top_p.unwrap_or(active.top_p),
                    repetition_penalty.unwrap_or(active.repetition_penalty),
                    thinking_mode.as_deref().unwrap_or(&active.thinking_mode),
                )?;
            }
            {
                let mut sessions = app.sessions.lock().unwrap();
                sessions.update_params(system, tokens, temperature);
                sessions.update_advanced_params(top_p, repetition_penalty, seed, thinking_mode);
            }
            if app.project.is_none() {
                let mode = app.sessions.lock().unwrap().active().thinking_mode.clone();
                messages.push(a2ui::update_data("chat", "/thinking_mode", json!(mode)));
            }
            messages.push(a2ui::update_data(
                "models",
                "/tune_note",
                json!("Saved tuning for this conversation."),
            ));
        }
        "reset_params" => {
            app.sessions.lock().unwrap().reset_params();
            let session = app.sessions.lock().unwrap().active().clone();
            messages.push(a2ui::update_data("models", "/preset", json!([session.preset])));
            messages.push(a2ui::update_data("models", "/system", json!(session.system)));
            messages.push(a2ui::update_data("models", "/tokens", json!(session.tokens)));
            messages.push(a2ui::update_data("models", "/temperature", json!(session.temperature)));
            messages.push(a2ui::update_data("models", "/top_p", json!(session.top_p)));
            messages.push(a2ui::update_data(
                "models",
                "/repetition_penalty",
                json!(session.repetition_penalty),
            ));
            messages.push(a2ui::update_data("models", "/seed", json!("")));
            messages.push(a2ui::update_data(
                "models",
                "/thinking_mode",
                json!([session.thinking_mode]),
            ));
            if app.project.is_none() {
                messages.push(a2ui::update_data(
                    "chat",
                    "/thinking_mode",
                    json!(session.thinking_mode),
                ));
            }
            messages.push(a2ui::update_data(
                "models",
                "/tune_note",
                json!("Reset to default parameters."),
            ));
        }
        "poll_status" => {
            let warning = if app.remote.is_none() { app.warning() } else { String::new() };
            messages.extend(app.status_patches(&warning));
        }
        other => {
            return Err(ApiError::bad(format!("Unknown A2UI action: {other}")));
        }
    }

    Ok(Json(messages))
}

struct A2uiChatGuard {
    app: Arc<App>,
    session_id: String,
    assistant_index: usize,
    answer: String,
    finalized: bool,
}

impl Drop for A2uiChatGuard {
    fn drop(&mut self) {
        if !self.finalized {
            self.app.sessions.lock().unwrap().abort_empty_turn(
                &self.session_id,
                self.assistant_index,
                self.answer.clone(),
                "Stopped".into(),
            );
        }
    }
}

async fn a2ui_chat(
    State(app): State<Arc<App>>,
    Json(data): Json<A2uiChatRequest>,
) -> Result<Response, ApiError> {
    if app.project.is_some() {
        return Err(ApiError::bad("Chat surface is disabled in --project workspace mode."));
    }

    // Apply any live tuning parameters sent with the chat request
    if let Some(sys) = &data.system {
        if sys.chars().count() > 8000 {
            return Err(ApiError::bad("System prompt must be up to 8,000 characters."));
        }
    }
    let parsed_seed = parse_optional_seed(&data.seed)?;
    let (model_name, tokens, temperature, top_p, repetition_penalty, seed, thinking_mode) = {
        let mut sessions = app.sessions.lock().unwrap();
        if let Some(model) = data.model.filter(|m| !m.is_empty()) {
            sessions.set_model(Some(model));
        }
        sessions.update_params(data.system, data.tokens, data.temperature);
        sessions.update_advanced_params(
            data.top_p,
            data.repetition_penalty,
            parsed_seed,
            data.thinking_mode,
        );
        let active = sessions.active();
        (
            active
                .model
                .clone()
                .ok_or_else(|| ApiError::bad("Select an installed model in the Models tab first."))?,
            active.tokens,
            active.temperature,
            active.top_p,
            active.repetition_penalty,
            active.seed,
            active.thinking_mode.clone(),
        )
    };
    generation_options(tokens, temperature)?;
    validate_advanced_options(top_p, repetition_penalty, &thinking_mode)?;

    validate_images(&data.images)?;
    let validated_files = validate_files(&data.files)?;

    let is_ollama = ollama::is_ollama_model(&model_name).is_some();
    let local_path = if app.remote.is_none() && !is_ollama {
        Some(
            app.installed()
                .remove(&model_name)
                .ok_or_else(|| ApiError::bad("Selected model is no longer installed. Click Refresh."))?
                .canonicalize()
                .map_err(ApiError::bad)?,
        )
    } else {
        None
    };

    let allow_images = match &local_path {
        Some(path) => models::supports_vision(path).map_err(ApiError::bad)?,
        None => true,
    };
    if !data.images.is_empty() && !allow_images {
        return Err(ApiError::bad(
            "This checkpoint has no vision encoder (vision_config is missing/null). Switch to a vision-enabled VLM checkpoint to send images.",
        ));
    }

    let ollama_guard = if is_ollama {
        Some(try_acquire_active(&app, &model_name)?)
    } else {
        None
    };
    let runtime_slot = if !is_ollama {
        Some(
            app.runtime
                .clone()
                .try_lock_owned()
                .map_err(|_| ApiError::conflict("The model is still processing another request."))?,
        )
    } else {
        None
    };

    let (session_id, assistant_index, api_messages, session_snapshot) = {
        let mut sessions = app.sessions.lock().unwrap();
        let (sid, idx) = if data.regenerate {
            sessions
                .prepare_regenerate(&model_name)
                .ok_or_else(|| ApiError::bad("Send a message before regenerating."))?
        } else if let Some(edit_idx) = data.edit_index {
            let trimmed = data.prompt.trim();
            if trimmed.is_empty() && data.images.is_empty() && validated_files.is_empty() {
                return Err(ApiError::bad("Enter a message."));
            }
            let effective = if !trimmed.is_empty() {
                trimmed
            } else if !data.images.is_empty() && !validated_files.is_empty() {
                "Analyze the attached content."
            } else if !data.images.is_empty() {
                "Describe this image."
            } else {
                "Summarize and review the attached file(s)."
            };
            sessions
                .edit_user_turn_for_resend(edit_idx, effective, &model_name, data.images)
                .ok_or_else(|| ApiError::bad("Message can no longer be edited."))?
        } else {
            let trimmed = data.prompt.trim();
            if trimmed.is_empty() && data.images.is_empty() && validated_files.is_empty() {
                return Err(ApiError::bad("Enter a message."));
            }
            let effective = if !trimmed.is_empty() {
                trimmed
            } else if !data.images.is_empty() && !validated_files.is_empty() {
                "Analyze the attached content."
            } else if !data.images.is_empty() {
                "Describe this image."
            } else {
                "Summarize and review the attached file(s)."
            };
            sessions.push_turn_with_attachments(effective, &model_name, data.images, validated_files)
        };
        let active = sessions.active();
        (sid, idx, active.api_messages_for(allow_images), active.clone())
    };

    let (sidebar_update, warning, _) = rebuild_sidebar_message(&app).await;
    let query = app.chat_search.lock().unwrap().clone();
    let summaries = app.sessions.lock().unwrap().session_summaries_filtered(&query);
    let mut inference = runtime_slot.map(|slot| {
        *app.active.lock().unwrap() = Some(model_name.clone());
        Inference {
            app: app.clone(),
            runtime: slot,
            completed: false,
        }
    });

    let stream = async_stream::stream! {
        let _ollama_guard = ollama_guard;
        let mut guard = A2uiChatGuard {
            app: app.clone(),
            session_id: session_id.clone(),
            assistant_index,
            answer: String::new(),
            finalized: false,
        };

        // 1. Immediately push A2UI surface state updates for the new user + assistant bubble
        yield line(sidebar_update);
        yield line(a2ui::update_data("models", "/sessions", json!(summaries)));
        yield line(a2ui::update_data("header", "/has_messages", json!(true)));
        yield line(a2ui::update_data("header", "/generating", json!(true)));
        yield line(a2ui::update_data("chat", "/prompt", json!("")));
        yield line(a2ui::update_data("chat", "/session_header", json!(a2ui::session_header_text(&session_snapshot))));
        yield line(a2ui::update_data("chat", "/messages", session_snapshot.messages_json()));
        yield line(a2ui::update_data("chat", "/generating", json!(true)));
        yield line(a2ui::update_data("chat", "/can_regenerate", json!(false)));
        yield line(a2ui::update_data("chat", "/activity", json!(format!("Connecting to {model_name}…"))));
        for patch in app.status_patches(&warning) {
            yield line(patch);
        }

        let content_path = format!("/messages/{assistant_index}/content");
        let display_content_path = format!("/messages/{assistant_index}/display_content");
        let meta_path = format!("/messages/{assistant_index}/meta");

        let mut payload = json!({
            "model": model_name,
            "messages": api_messages,
            "max_tokens": tokens,
            "temperature": temperature,
            "stream": true
        });
        apply_sampling_to_payload(&mut payload, top_p, repetition_penalty, seed, &thinking_mode);

        let mut tracker = StreamTracker::new();
        let mut last_flush = Instant::now() - Duration::from_secs(1);
        let mut finished = false;
        let mut error_message: Option<String> = None;

        if let Some(tag) = ollama::is_ollama_model(&model_name).map(ToOwned::to_owned) {
            let mut ollama_options = json!({
                "num_predict": tokens,
                "temperature": temperature
            });
            if top_p < 1.0 {
                ollama_options["top_p"] = json!(top_p);
            }
            if repetition_penalty > 1.0 {
                ollama_options["repeat_penalty"] = json!(repetition_penalty);
            }
            if let Some(s) = seed {
                ollama_options["seed"] = json!(s);
            }
            let msgs_slice = payload["messages"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let mut ollama_payload = json!({
                "model": tag,
                "messages": ollama::to_ollama_messages(msgs_slice),
                "stream": true,
                "options": ollama_options
            });
            if thinking_mode == "on" {
                ollama_payload["think"] = json!(true);
            } else if thinking_mode == "off" {
                ollama_payload["think"] = json!(false);
            }
            let url = format!("{}/api/chat", app.ollama_url());
            match runtime::upstream(&app.client, url, &ollama_payload).await {
                Ok(response) => {
                    let mut byte_buf: Vec<u8> = Vec::new();
                    let chunks = response.bytes_stream();
                    futures_util::pin_mut!(chunks);
                    while let Some(chunk) = chunks.next().await {
                        match chunk {
                            Ok(bytes) => {
                                byte_buf.extend_from_slice(&bytes);
                                while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                                    let raw_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                                    let raw = String::from_utf8_lossy(&raw_bytes).trim().to_owned();
                                    if raw.is_empty() { continue; }
                                    let Ok(evt) = serde_json::from_str::<Value>(&raw) else {
                                        error_message = Some("Invalid Ollama stream event.".into());
                                        break;
                                    };
                                    if let Some(err) = evt["error"].as_str() {
                                        error_message = Some(err.to_owned());
                                        break;
                                    }
                                    let delta = ollama_event_delta(&evt);
                                    let delta_text = tracker.consume_delta(&delta);
                                    if !delta_text.is_empty() {
                                        guard.answer.push_str(&delta_text);
                                        if last_flush.elapsed() >= Duration::from_millis(33) {
                                            last_flush = Instant::now();
                                            yield line(a2ui::update_data("chat", &content_path, json!(guard.answer)));
                                            yield line(a2ui::update_data("chat", &display_content_path, json!(guard.answer)));
                                            yield line(a2ui::update_data("chat", "/activity", json!(format!("Streaming · {}", tracker.summary_label()))));
                                        }
                                    }
                                    if evt["done"] == json!(true) {
                                        finished = true;
                                        tracker.record_usage(&ollama_event_usage(&evt));
                                        break;
                                    }
                                }
                                if error_message.is_some() || finished { break; }
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(closing) = tracker.close_reasoning() {
                        guard.answer.push_str(&closing);
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        } else if let Some(url) = &app.remote {
            let mut msgs = payload["messages"].as_array().cloned().unwrap_or_default();
            if msgs.first().is_some_and(|message| message["role"] == "system") {
                payload["system"] = msgs.remove(0)["content"].clone();
            }
            payload["messages"] = json!(msgs);
            match runtime::upstream(&app.client, format!("{url}/api/chat"), &payload).await {
                Ok(response) => {
                    let mut buffer = String::new();
                    let chunks = response.bytes_stream();
                    futures_util::pin_mut!(chunks);
                    while let Some(chunk) = chunks.next().await {
                        match chunk {
                            Ok(bytes) => {
                                buffer.push_str(&String::from_utf8_lossy(&bytes));
                                while let Some(pos) = buffer.find('\n') {
                                    let raw = buffer[..pos].trim().to_owned();
                                    buffer.drain(..=pos);
                                    if raw.is_empty() { continue; }
                                    if let Ok(evt) = serde_json::from_str::<Value>(&raw) {
                                        if let Some(err) = evt["error"].as_str() {
                                            error_message = Some(err.to_owned());
                                            break;
                                        }
                                        if let Some(text) = evt["text"].as_str() {
                                            if tracker.first_token.is_none() {
                                                tracker.first_token = Some(Instant::now());
                                            }
                                            guard.answer.push_str(text);
                                            tracker.approx_chunks += 1;
                                            if last_flush.elapsed() >= Duration::from_millis(33) {
                                                last_flush = Instant::now();
                                                yield line(a2ui::update_data("chat", &content_path, json!(guard.answer)));
                                                yield line(a2ui::update_data("chat", &display_content_path, json!(guard.answer)));
                                                yield line(a2ui::update_data("chat", "/activity", json!(format!("Streaming · {}", tracker.summary_label()))));
                                            }
                                        }
                                        if evt["done"] == json!(true) {
                                            if let Some(n) = evt["generation_tokens"].as_u64() {
                                                tracker.completion_tokens = Some(n);
                                            }
                                            finished = true;
                                        }
                                    }
                                }
                                if error_message.is_some() { break; }
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        } else {
            let path = local_path.expect("local runtime requires a model path");
            let inf = inference.as_mut().expect("local inference guard");
            let reusable = inf
                .runtime
                .as_mut()
                .is_some_and(|process| process.path == path && process.running());
            if !reusable {
                *app.loading.lock().unwrap() = Some(model_name.clone());
                let _load_guard = LoadingGuard { app: app.clone() };
                yield line(a2ui::update_data("chat", "/activity", json!(format!("Loading {model_name} into unified memory…"))));
                for patch in app.status_patches(&warning) {
                    yield line(patch);
                }
                inf.runtime.take();
                *app.loaded.lock().unwrap() = None;
                *app.loaded_pid.lock().unwrap() = None;
            let py = app.python_path();
            let hf_py = app.hf_python_path();
            match Runtime::start(path.clone(), &py, &hf_py, &app.client).await {
                    Ok(rt) => {
                        let pid = rt.pid();
                        *inf.runtime = Some(rt);
                        *app.loaded.lock().unwrap() = Some(model_name.clone());
                        *app.loaded_pid.lock().unwrap() = pid;
                        drop(_load_guard);
                        for patch in app.status_patches(&warning) {
                            yield line(patch);
                        }
                    }
                    Err(err) => {
                        error_message = Some(err.to_string());
                    }
                }
            }

            if error_message.is_none() {
                payload["model"] = json!(path);
                payload["stream_options"] = json!({"include_usage": true});
                let url = format!("{}/chat/completions", inf.runtime.as_ref().unwrap().base);
                match runtime::upstream(&app.client, url, &payload).await {
                    Ok(response) => {
                        let events = response.bytes_stream().eventsource();
                        futures_util::pin_mut!(events);
                        while let Some(event) = events.next().await {
                            match event {
                                Ok(event) if event.data.trim() == "[DONE]" => {
                                    finished = true;
                                    break;
                                }
                                Ok(event) => {
                                    let Ok(chunk) = serde_json::from_str::<Value>(&event.data) else {
                                        error_message = Some("Invalid inference stream event.".into());
                                        break;
                                    };
                                    if !chunk["error"].is_null() {
                                        error_message = Some(
                                            chunk["error"]["message"]
                                                .as_str()
                                                .or_else(|| chunk["error"].as_str())
                                                .unwrap_or("Inference failed.")
                                                .to_owned(),
                                        );
                                        break;
                                    }
                                    let delta_text = tracker.consume_delta(&chunk["choices"][0]["delta"]);
                                    if !delta_text.is_empty() {
                                        guard.answer.push_str(&delta_text);
                                        if last_flush.elapsed() >= Duration::from_millis(33) {
                                            last_flush = Instant::now();
                                            yield line(a2ui::update_data("chat", &content_path, json!(guard.answer)));
                                            yield line(a2ui::update_data("chat", &display_content_path, json!(guard.answer)));
                                            yield line(a2ui::update_data("chat", "/activity", json!(format!("Streaming · {}", tracker.summary_label()))));
                                        }
                                    }
                                    finished |= chunk["choices"][0]["finish_reason"].is_string();
                                    tracker.record_usage(&chunk["usage"]);
                                }
                                Err(err) => {
                                    error_message = Some(err.to_string());
                                    break;
                                }
                            }
                        }
                        if let Some(closing) = tracker.close_reasoning() {
                            guard.answer.push_str(&closing);
                        }
                    }
                    Err(err) => {
                        error_message = Some(err.to_string());
                    }
                }
            }
        }

        if let Some(err) = error_message {
            app.sessions.lock().unwrap().abort_empty_turn(
                &session_id,
                assistant_index,
                guard.answer.clone(),
                "Error".into(),
            );
            guard.finalized = true;
            let active = app.sessions.lock().unwrap().active().clone();
            yield line(a2ui::update_data("chat", "/messages", active.messages_json()));
            yield line(a2ui::update_data("chat", "/generating", json!(false)));
            yield line(a2ui::update_data("chat", "/can_regenerate", json!(active.can_regenerate())));
            yield line(a2ui::update_data("chat", "/activity", json!(format!("Error: {err}"))));
            yield line(a2ui::update_data("header", "/generating", json!(false)));
        } else if finished {
            if let Some(ref mut inf) = inference {
                inf.completed = true;
            }
            let summary = tracker.summary_label();
            {
                let mut sessions = app.sessions.lock().unwrap();
                sessions.finish_turn(
                    &session_id,
                    assistant_index,
                    guard.answer.clone(),
                    summary.clone(),
                );
                sessions.record_turn_usage(
                    &session_id,
                    tracker.prompt_tokens,
                    tracker.completion_tokens,
                );
            }
            guard.finalized = true;
            let ctx_text = app.context_meter_text();
            yield line(a2ui::update_data("chat", &content_path, json!(guard.answer)));
            yield line(a2ui::update_data("chat", &display_content_path, json!(guard.answer)));
            yield line(a2ui::update_data("chat", &meta_path, json!(summary)));
            yield line(a2ui::update_data("chat", "/generating", json!(false)));
            yield line(a2ui::update_data("chat", "/can_regenerate", json!(true)));
            yield line(a2ui::update_data("chat", "/activity", json!(summary)));
            yield line(a2ui::update_data("chat", "/context_meter", json!(ctx_text)));
            yield line(a2ui::update_data("header", "/generating", json!(false)));
            yield line(a2ui::update_data("header", "/context_meter", json!(ctx_text)));
        } else {
            app.sessions.lock().unwrap().abort_empty_turn(
                &session_id,
                assistant_index,
                guard.answer.clone(),
                "Incomplete".into(),
            );
            guard.finalized = true;
            let active = app.sessions.lock().unwrap().active().clone();
            yield line(a2ui::update_data("chat", "/messages", active.messages_json()));
            yield line(a2ui::update_data("chat", "/generating", json!(false)));
            yield line(a2ui::update_data("chat", "/can_regenerate", json!(active.can_regenerate())));
            yield line(a2ui::update_data("chat", "/activity", json!("Inference ended before a completion event.")));
            yield line(a2ui::update_data("header", "/generating", json!(false)));
        }

        // Release active flag & push final runtime telemetry
        drop(inference);
        for patch in app.status_patches(&warning) {
            yield line(patch);
        }
    };

    Ok(ndjson(Body::from_stream(stream)))
}

fn default_doc_task() -> String {
    "markdown".into()
}

#[derive(Deserialize)]
struct DocParseRequest {
    model: Option<String>,
    image: String,
    #[serde(default = "default_doc_task")]
    task: String,
    #[serde(default)]
    prompt: String,
    tokens: Option<u32>,
    temperature: Option<f64>,
}

#[allow(dead_code)]
pub fn doc_parse_prompt(task: &str, extra: &str) -> Result<String, ApiError> {
    doc_parse_prompt_for_model(None, task, extra)
}

pub fn doc_parse_prompt_for_model(
    model_type: Option<&str>,
    task: &str,
    extra: &str,
) -> Result<String, ApiError> {
    let extra_trimmed = extra.trim();
    if model_type == Some("granite_docling") {
        let normalized = task.trim().to_ascii_lowercase();
        if normalized == "custom" {
            if extra_trimmed.is_empty() {
                return Err(ApiError::bad(
                    "Enter a DocLang task prompt (e.g. <doclang> or <doclang> [<table>, <formula>]).",
                ));
            }
            if extra_trimmed.starts_with("<doclang>") {
                return Ok(extra_trimmed.to_owned());
            }
            if extra_trimmed.starts_with('[') && extra_trimmed.ends_with(']') {
                return Ok(format!("<doclang> {extra_trimmed}"));
            }
            if extra_trimmed.starts_with('<') {
                return Ok(format!("<doclang> [{extra_trimmed}]"));
            }
            return Ok(extra_trimmed.to_owned());
        }
        if extra_trimmed.starts_with("<doclang>") {
            return Ok(extra_trimmed.to_owned());
        }
        let doclang_prompt = match normalized.as_str() {
            "markdown" | "" | "json" | "html" => "<doclang>",
            "ocr" => "<doclang> [<ocr>]",
            "tables" => "<doclang> [<table>]",
            "kv" => "<doclang> [<detailed>]",
            other => {
                return Err(ApiError::bad(format!("Unknown document parsing task: {other}")));
            }
        };
        return Ok(doclang_prompt.to_owned());
    }

    let base = match task.trim().to_ascii_lowercase().as_str() {
        "markdown" | "" => "Parse this document to Markdown.",
        "ocr" => "Extract all text from this page.",
        "json" => "Parse this document to JSON.",
        "html" => "Parse this document page to HTML code.",
        "tables" => "Extract all tables from this document as Markdown.",
        "kv" => "Extract all key-value fields from this document as JSON.",
        "custom" => {
            if extra_trimmed.is_empty() {
                return Err(ApiError::bad("Enter a custom document parsing instruction."));
            }
            return Ok(extra_trimmed.to_owned());
        }
        other => {
            return Err(ApiError::bad(format!("Unknown document parsing task: {other}")));
        }
    };
    if extra_trimmed.is_empty() {
        Ok(base.to_owned())
    } else {
        Ok(format!("{base}\n\nAdditional instructions:\n{extra_trimmed}"))
    }
}

async fn doc_parse(
    State(app): State<Arc<App>>,
    Json(data): Json<DocParseRequest>,
) -> Result<Response, ApiError> {
    if app.project.is_some() {
        return Err(ApiError::bad("Document Parser is disabled in --project workspace mode."));
    }
    if app.remote.is_some() {
        return Err(ApiError::bad("Document Parser runs against local MLX/HF vision checkpoints."));
    }
    validate_images(&[data.image.clone()])?;
    let model_name = data
        .model
        .filter(|m| !m.trim().is_empty())
        .or_else(|| app.sessions.lock().unwrap().selected_model())
        .ok_or_else(|| ApiError::bad("Select an installed vision checkpoint in the Models tab first."))?;

    let tokens = data.tokens.unwrap_or(2048);
    let temperature = data.temperature.unwrap_or(0.0);
    generation_options(tokens, temperature)?;

    if let Some(tag) = ollama::is_ollama_model(&model_name).map(ToOwned::to_owned) {
        let instruction = doc_parse_prompt_for_model(None, &data.task, &data.prompt)?;
        let active_guard = try_acquire_active(&app, &model_name)?;
        let stream = async_stream::stream! {
            let _guard = active_guard;
            let mut tracker = StreamTracker::new();
            let mut finished = false;
            let mut error_message: Option<String> = None;

            let openai_msgs = vec![json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data.image}},
                    {"type": "text", "text": instruction}
                ]
            })];
            let payload = json!({
                "model": tag,
                "messages": ollama::to_ollama_messages(&openai_msgs),
                "stream": true,
                "options": {
                    "num_predict": tokens,
                    "temperature": temperature
                }
            });
            let url = format!("{}/api/chat", app.ollama_url());
            match runtime::upstream(&app.client, url, &payload).await {
                Ok(response) => {
                    let mut byte_buf: Vec<u8> = Vec::new();
                    let chunks = response.bytes_stream();
                    futures_util::pin_mut!(chunks);
                    while let Some(chunk) = chunks.next().await {
                        match chunk {
                            Ok(bytes) => {
                                byte_buf.extend_from_slice(&bytes);
                                while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                                    let raw_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                                    let raw = String::from_utf8_lossy(&raw_bytes).trim().to_owned();
                                    if raw.is_empty() { continue; }
                                    let Ok(evt) = serde_json::from_str::<Value>(&raw) else {
                                        error_message = Some("Invalid Ollama stream event.".into());
                                        break;
                                    };
                                    if let Some(err) = evt["error"].as_str() {
                                        error_message = Some(err.to_owned());
                                        break;
                                    }
                                    let delta = ollama_event_delta(&evt);
                                    let delta_text = tracker.consume_delta(&delta);
                                    if !delta_text.is_empty() {
                                        yield line(json!({"text": delta_text}));
                                    }
                                    if evt["done"] == json!(true) {
                                        finished = true;
                                        tracker.record_usage(&ollama_event_usage(&evt));
                                        break;
                                    }
                                }
                                if error_message.is_some() || finished { break; }
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(closing) = tracker.close_reasoning() {
                        yield line(json!({"text": closing}));
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }

            if let Some(err) = error_message {
                yield line(json!({"error": err}));
            } else if finished {
                yield line(tracker.stats_json());
            } else {
                yield line(json!({"error": "Document parsing ended before completion."}));
            }
        };
        return Ok(ndjson(Body::from_stream(stream)));
    }

    let path = app
        .installed()
        .remove(&model_name)
        .ok_or_else(|| ApiError::bad("Selected model is no longer installed. Click Refresh."))?
        .canonicalize()
        .map_err(ApiError::bad)?;
    if !models::supports_vision(&path).map_err(ApiError::bad)? {
        return Err(ApiError::bad(
            "Selected model is text-only (LM). Switch to a vision checkpoint such as bharatgenai--Patram1.5-7B to parse documents.",
        ));
    }
    let model_info = models::inspect(model_name.clone(), path.clone());
    let instruction = doc_parse_prompt_for_model(
        model_info.model_type.as_deref(),
        &data.task,
        &data.prompt,
    )?;

    let slot = app
        .runtime
        .clone()
        .try_lock_owned()
        .map_err(|_| ApiError::conflict("The model is still processing another request."))?;
    let mut inference = Inference {
        app: app.clone(),
        runtime: slot,
        completed: false,
    };
    *app.active.lock().unwrap() = Some(model_name.clone());

    let stream = async_stream::stream! {
        let mut tracker = StreamTracker::new();
        let mut finished = false;
        let mut error_message: Option<String> = None;

        let reusable = inference
            .runtime
            .as_mut()
            .is_some_and(|process| process.path == path && process.running());
        if !reusable {
            *app.loading.lock().unwrap() = Some(model_name.clone());
            let _load_guard = LoadingGuard { app: app.clone() };
            inference.runtime.take();
            *app.loaded.lock().unwrap() = None;
            *app.loaded_pid.lock().unwrap() = None;
            let py = app.python_path();
            let hf_py = app.hf_python_path();
            match Runtime::start(path.clone(), &py, &hf_py, &app.client).await {
                Ok(rt) => {
                    let pid = rt.pid();
                    *inference.runtime = Some(rt);
                    *app.loaded.lock().unwrap() = Some(model_name.clone());
                    *app.loaded_pid.lock().unwrap() = pid;
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        }

        if error_message.is_none() {
            let payload = json!({
                "model": path,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data.image}},
                        {"type": "text", "text": instruction}
                    ]
                }],
                "max_tokens": tokens,
                "temperature": temperature,
                "stream": true,
                "stream_options": {"include_usage": true}
            });
            let url = format!("{}/chat/completions", inference.runtime.as_ref().unwrap().base);
            match runtime::upstream(&app.client, url, &payload).await {
                Ok(response) => {
                    let events = response.bytes_stream().eventsource();
                    futures_util::pin_mut!(events);
                    while let Some(event) = events.next().await {
                        match event {
                            Ok(event) if event.data.trim() == "[DONE]" => {
                                finished = true;
                                break;
                            }
                            Ok(event) => {
                                let Ok(chunk) = serde_json::from_str::<Value>(&event.data) else {
                                    error_message = Some("Invalid inference stream event.".into());
                                    break;
                                };
                                if !chunk["error"].is_null() {
                                    error_message = Some(
                                        chunk["error"]["message"]
                                            .as_str()
                                            .or_else(|| chunk["error"].as_str())
                                            .unwrap_or("Inference failed.")
                                            .to_owned(),
                                    );
                                    break;
                                }
                                let delta_text = tracker.consume_delta(&chunk["choices"][0]["delta"]);
                                if !delta_text.is_empty() {
                                    yield line(json!({"text": delta_text}));
                                }
                                finished |= chunk["choices"][0]["finish_reason"].is_string();
                                tracker.record_usage(&chunk["usage"]);
                            }
                            Err(err) => {
                                error_message = Some(err.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(closing) = tracker.close_reasoning() {
                        yield line(json!({"text": closing}));
                    }
                }
                Err(err) => {
                    error_message = Some(err.to_string());
                }
            }
        }

        if let Some(err) = error_message {
            yield line(json!({"error": err}));
        } else if finished {
            inference.completed = true;
            yield line(tracker.stats_json());
        } else {
            yield line(json!({"error": "Document parsing ended before completion."}));
        }
        drop(inference);
    };

    Ok(ndjson(Body::from_stream(stream)))
}

async fn export_session(State(app): State<Arc<App>>) -> Response {
    let md = app.sessions.lock().unwrap().active().to_markdown();
    (
        [
            (header::CONTENT_TYPE, "text/markdown; charset=utf-8"),
            (header::CONTENT_DISPOSITION, "attachment; filename=\"local-mlx-chat.md\""),
        ],
        md,
    )
        .into_response()
}

async fn unload(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Unload the model on the model server."));
    }
    let mut runtime = app
        .runtime
        .try_lock()
        .map_err(|_| ApiError::conflict("The model is still processing a request."))?;
    runtime.take();
    let unloaded = app.loaded.lock().unwrap().take();
    *app.loaded_pid.lock().unwrap() = None;
    Ok(Json(json!({"unloaded": unloaded})))
}

fn project(app: &App) -> Result<&Project, ApiError> {
    app.project
        .as_ref()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "Launch with --project to enable the workspace.".into()))
}

async fn workspace(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    let project = project(&app)?;
    let (models, model_error) = match app.model_names().await {
        Ok(models) => (models, if app.remote.is_some() { String::new() } else { app.warning() }),
        Err(error) => (Vec::new(), error.1),
    };
    Ok(Json(json!({
        "name": project.root.file_name(),
        "files": project.files(),
        "models": models,
        "model_error": model_error
    })))
}

async fn read_file(
    State(app): State<Arc<App>>,
    Json(data): Json<FileRequest>,
) -> Result<Json<Value>, ApiError> {
    project(&app)?.read(&data.file).map(Json).map_err(ApiError::bad)
}

async fn save_file(
    State(app): State<Arc<App>>,
    Json(data): Json<SaveRequest>,
) -> Result<Json<Value>, ApiError> {
    project(&app)?.save(data).map(Json).map_err(ApiError::bad)
}

async fn assist(
    State(app): State<Arc<App>>,
    Json(data): Json<AssistRequest>,
) -> Result<Response, ApiError> {
    let (prompt, tokens) = project(&app)?.prompt(&data).map_err(ApiError::bad)?;
    generation_options(tokens, 0.7)?;
    open_stream(
        app,
        &data.model,
        json!({
            "model": data.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": tokens,
            "temperature": 0.7,
            "stream": true
        }),
    )
    .await
}

fn with_security_headers(mut response: Response, path: &str) -> Response {
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        header::HeaderValue::from_static(
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        ),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::X_FRAME_OPTIONS,
        header::HeaderValue::from_static("DENY"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        header::HeaderValue::from_static("strict-origin-when-cross-origin"),
    );
    headers.insert(
        header::HeaderName::from_static("permissions-policy"),
        header::HeaderValue::from_static("camera=(), geolocation=(), microphone=()"),
    );
    headers.insert(
        header::HeaderName::from_static("cross-origin-opener-policy"),
        header::HeaderValue::from_static("same-origin-allow-popups"),
    );
    headers.insert(
        header::HeaderName::from_static("cross-origin-resource-policy"),
        header::HeaderValue::from_static("same-origin"),
    );
    if !headers.contains_key(header::CACHE_CONTROL) {
        if path.starts_with("/assets/") {
            headers.insert(
                header::CACHE_CONTROL,
                header::HeaderValue::from_static("public, max-age=31536000, immutable"),
            );
        } else if path == "/"
            || path == "/index.html"
            || path == "/theme-init.js"
            || path.starts_with("/landing")
        {
            headers.insert(
                header::CACHE_CONTROL,
                header::HeaderValue::from_static("no-cache"),
            );
        }
    }
    response
}

async fn authorize(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let path = request.uri().path().to_owned();
    let expected = format!("{}:{}", app.host, app.port);
    let host = request.headers().get(header::HOST).and_then(|value| value.to_str().ok());
    let origin = request.headers().get(header::ORIGIN);
    let allowed = host.is_some_and(|host| {
        host == expected
            || (app.port == 80 && host == app.host.to_string())
            || (app.host.is_loopback() && host == format!("localhost:{}", app.port))
    });
    if !allowed
        || origin.is_some_and(|origin| {
            origin.to_str().ok() != host.map(|host| format!("http://{host}")).as_deref()
        })
    {
        return with_security_headers(
            ApiError(StatusCode::FORBIDDEN, format!("Open the app at http://{expected}."))
                .into_response(),
            &path,
        );
    }
    if let Some(auth) = &app.authorization {
        let provided = request
            .headers()
            .get(header::AUTHORIZATION)
            .map(|value| value.as_bytes())
            .unwrap_or_default();
        if !bool::from(auth.as_bytes().ct_eq(provided)) {
            return with_security_headers(
                (
                    StatusCode::UNAUTHORIZED,
                    [(header::WWW_AUTHENTICATE, "Basic realm=\"Local MLX Coding\"")],
                )
                    .into_response(),
                &path,
            );
        }
    }
    with_security_headers(next.run(request).await, &path)
}

fn wifi_ipv4() -> Result<Ipv4Addr> {
    let value = plist::Value::from_file("/Library/Preferences/SystemConfiguration/NetworkInterfaces.plist")
        .context("Read macOS Wi-Fi interfaces")?;
    let interfaces = value
        .as_dictionary()
        .and_then(|dictionary| dictionary.get("Interfaces"))
        .and_then(plist::Value::as_array)
        .context("No network interfaces found")?;
    for interface in interfaces.iter().filter_map(plist::Value::as_dictionary) {
        if interface.get("SCNetworkInterfaceType").and_then(plist::Value::as_string) != Some("IEEE80211") {
            continue;
        }
        let Some(name) = interface.get("BSD Name").and_then(plist::Value::as_string) else {
            continue;
        };
        let output = std::process::Command::new("/sbin/ifconfig").args([name, "inet"]).output()?;
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            let mut fields = line.split_whitespace();
            if fields.next() == Some("inet") {
                if let Some(address) = fields.next().and_then(|field| field.parse::<Ipv4Addr>().ok()) {
                    if !address.is_link_local() && !address.is_loopback() && !address.is_unspecified() {
                        return Ok(address);
                    }
                }
            }
        }
    }
    bail!("Wi-Fi has no IPv4 address.")
}

fn expand(path: PathBuf) -> PathBuf {
    config::expand_tilde(path)
}

fn default_sessions_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("local-mlx-a2ui").join("sessions.json"));
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|s| !s.is_empty())?;
    if cfg!(target_os = "macos") {
        Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("local-mlx-a2ui")
                .join("sessions.json"),
        )
    } else {
        Some(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("local-mlx-a2ui")
                .join("sessions.json"),
        )
    }
}

fn resolve_landing_dir(web: &std::path::Path) -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let bundled = exe_dir.join("../landing");
            if bundled.join("index.html").is_file() {
                return Some(bundled);
            }
        }
    }
    if let Some(relative) = web.parent().and_then(|p| p.parent()).map(|p| p.join("landing")) {
        if relative.join("index.html").is_file() {
            return Some(relative);
        }
    }
    let manifest_landing = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("landing");
    if manifest_landing.join("index.html").is_file() {
        return Some(manifest_landing);
    }
    None
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn openai_error(status: StatusCode, message: impl Into<String>) -> Response {
    let err_type = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": Value::Null
            }
        })),
    )
        .into_response()
}

#[derive(Deserialize, Default)]
struct UpdateConfigRequest {
    model_dir: Option<String>,
    existing_models_dir: Option<String>,
    python: Option<String>,
    hf_python: Option<String>,
    ollama_url: Option<String>,
    openai_api_enabled: Option<bool>,
    reset: Option<bool>,
}

fn config_payload(app: &App) -> Value {
    let cfg = app.config_snapshot();
    let existing_str = cfg
        .existing_models_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let existing_exists = cfg.existing_models_dir.as_ref().is_some_and(|p| p.is_dir());
    let base = format!("http://{}:{}", app.host, app.port);
    json!({
        "model_dir": cfg.model_dir.display().to_string(),
        "model_dir_exists": cfg.model_dir.is_dir(),
        "existing_models_dir": existing_str,
        "existing_models_dir_exists": existing_exists,
        "python": cfg.python,
        "hf_python": cfg.hf_python,
        "ollama_url": cfg.ollama_url,
        "openai_api_enabled": cfg.openai_api_enabled,
        "openai_base_url": format!("{base}/v1"),
        "api_base_url": base,
        "config_path": app.config_path.as_ref().map(|p| p.display().to_string()),
        "remote": app.remote.is_some(),
        "env": app.env_status.lock().unwrap().clone(),
        "loaded_model": app.loaded.lock().unwrap().clone(),
        "selected_model": app.sessions.lock().unwrap().selected_model(),
    })
}

async fn get_config(State(app): State<Arc<App>>) -> Json<Value> {
    Json(config_payload(&app))
}

async fn update_config(
    State(app): State<Arc<App>>,
    Json(req): Json<UpdateConfigRequest>,
) -> Result<Json<Value>, ApiError> {
    if app.remote.is_some() {
        return Err(ApiError::bad("Local configuration is managed on the remote model server."));
    }
    if app.active.lock().unwrap().is_some() || app.loading.lock().unwrap().is_some() {
        return Err(ApiError::conflict("Stop generation or wait for loading to finish before changing settings."));
    }
    if app.download.lock().unwrap()["status"] == "downloading" {
        return Err(ApiError::conflict("Wait for the active model download to finish before changing settings."));
    }

    let current = app.config_snapshot();
    let next = if req.reset == Some(true) {
        if let Some(path) = &app.config_path {
            SavedConfig::delete(path).map_err(ApiError::bad)?;
        }
        app.startup_defaults.clone()
    } else {
        let mut next = current.clone();
        if let Some(raw_dir) = req.model_dir {
            let trimmed = raw_dir.trim();
            if trimmed.is_empty() {
                return Err(ApiError::bad("Model directory cannot be empty."));
            }
            let dir = config::expand_tilde(PathBuf::from(trimmed));
            if !dir.is_dir() {
                return Err(ApiError::bad(format!("Model directory not found: {}", dir.display())));
            }
            next.model_dir = dir;
        }
        if let Some(raw_extra) = req.existing_models_dir {
            let trimmed = raw_extra.trim();
            if trimmed.is_empty() {
                next.existing_models_dir = None;
            } else {
                let dir = config::expand_tilde(PathBuf::from(trimmed));
                if !dir.is_dir() {
                    return Err(ApiError::bad(format!(
                        "Extra model directory not found: {}",
                        dir.display()
                    )));
                }
                next.existing_models_dir = Some(dir);
            }
        }
        if let Some(raw_py) = req.python {
            let trimmed = raw_py.trim();
            if trimmed.is_empty() {
                return Err(ApiError::bad("MLX Python interpreter cannot be empty."));
            }
            let expanded = if trimmed.starts_with('~') {
                config::expand_tilde(PathBuf::from(trimmed)).to_string_lossy().into_owned()
            } else {
                trimmed.to_owned()
            };
            next.python = runtime::resolve_python(&expanded);
        }
        if let Some(raw_hf_py) = req.hf_python {
            let trimmed = raw_hf_py.trim();
            if trimmed.is_empty() {
                next.hf_python = runtime::resolve_hf_python(None, &next.python);
            } else {
                let expanded = if trimmed.starts_with('~') {
                    config::expand_tilde(PathBuf::from(trimmed)).to_string_lossy().into_owned()
                } else {
                    trimmed.to_owned()
                };
                next.hf_python = expanded;
            }
        }
        if let Some(raw_ollama) = req.ollama_url {
            next.ollama_url = ollama::normalize_base_url(&raw_ollama).map_err(ApiError::bad)?;
        }
        if let Some(enabled) = req.openai_api_enabled {
            next.openai_api_enabled = enabled;
        }
        if let Some(path) = &app.config_path {
            SavedConfig::save(path, &next).map_err(ApiError::bad)?;
        }
        next
    };

    let runtime_changed = current.model_dir != next.model_dir
        || current.existing_models_dir != next.existing_models_dir
        || current.python != next.python
        || current.hf_python != next.hf_python;

    if runtime_changed {
        let mut slot = app
            .runtime
            .try_lock()
            .map_err(|_| ApiError::conflict("The model is still processing another request."))?;
        slot.take();
        *app.loaded.lock().unwrap() = None;
        *app.loaded_pid.lock().unwrap() = None;
    }

    let py = next.python.clone();
    let hf_py = next.hf_python.clone();
    *app.config.lock().unwrap() = next;
    if let Ok(fresh_env) = tokio::task::spawn_blocking(move || runtime::probe_env(&py, &hf_py)).await {
        *app.env_status.lock().unwrap() = fresh_env;
    }

    Ok(Json(config_payload(&app)))
}

async fn openai_models(State(app): State<Arc<App>>) -> Response {
    if !app.openai_api_enabled() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "OpenAI-compatible API is disabled in Settings → Local & API.",
        );
    }
    let loaded = app.loaded.lock().unwrap().clone();
    let mut data: Vec<Value> = Vec::new();
    if app.remote.is_none() {
        let cfg = app.config_snapshot();
        for info in models::installed_info(&cfg.model_dir, cfg.existing_models_dir.as_deref()) {
            let is_loaded = loaded.as_deref() == Some(info.name.as_str());
            data.push(json!({
                "id": info.name,
                "object": "model",
                "created": 0,
                "owned_by": "local-mlx",
                "loaded": is_loaded,
            }));
        }
        let (_, ollama_models) = ollama::probe(&app.client, &cfg.ollama_url, None).await;
        for om in ollama_models {
            data.push(json!({
                "id": om.info.name,
                "object": "model",
                "created": 0,
                "owned_by": "ollama",
                "loaded": om.is_loaded,
            }));
        }
    } else if let Ok(names) = app.model_names().await {
        for name in names {
            data.push(json!({
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "remote",
                "loaded": false,
            }));
        }
    }
    Json(json!({ "object": "list", "data": data })).into_response()
}

fn normalize_openai_json_harmony(body: &mut Value) {
    let Some(content) = body["choices"][0]["message"]["content"].as_str().map(ToOwned::to_owned) else {
        return;
    };
    if !content.contains("<|channel|>") || !content.contains("<|message|>") {
        return;
    }
    let mut tracker = StreamTracker::new();
    let mut normalized = tracker.consume_delta(&json!({"content": content}));
    if let Some(tail) = tracker.close_reasoning() {
        normalized.push_str(&tail);
    }
    if let Some(start) = normalized.find("<think>") {
        if let Some(end_rel) = normalized[start + "<think>".len()..].find("</think>") {
            let end = start + "<think>".len() + end_rel;
            let reasoning = normalized[start + "<think>".len()..end].trim().to_owned();
            let final_text = format!(
                "{}{}",
                &normalized[..start],
                &normalized[end + "</think>".len()..]
            )
            .trim()
            .to_owned();
            if body["choices"][0]["message"]["reasoning_content"].is_null() && !reasoning.is_empty() {
                body["choices"][0]["message"]["reasoning_content"] = json!(reasoning);
            }
            body["choices"][0]["message"]["content"] = json!(final_text);
            return;
        }
    }
    body["choices"][0]["message"]["content"] = json!(normalized.trim());
}

async fn openai_chat_completions(
    State(app): State<Arc<App>>,
    Json(mut payload): Json<Value>,
) -> Response {
    if !app.openai_api_enabled() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "OpenAI-compatible API is disabled in Settings → Local & API.",
        );
    }
    if app.remote.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "Call the remote model server directly for OpenAI-compatible completions.",
        );
    }
    let Some(obj) = payload.as_object_mut() else {
        return openai_error(StatusCode::BAD_REQUEST, "Request body must be a JSON object.");
    };
    if !obj.get("messages").is_some_and(|m| m.as_array().is_some_and(|a| !a.is_empty())) {
        return openai_error(StatusCode::BAD_REQUEST, "'messages' must be a non-empty array.");
    }

    let requested_model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default" && *s != "loaded")
        .map(ToOwned::to_owned);

    let model_name = requested_model
        .or_else(|| app.loaded.lock().unwrap().clone())
        .or_else(|| app.sessions.lock().unwrap().selected_model())
        .or_else(|| app.installed().into_keys().next());
    let Some(model_name) = model_name else {
        return openai_error(StatusCode::BAD_REQUEST, "No installed or loaded model available.");
    };

    let stream_requested = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if !obj.contains_key("max_tokens") {
        if let Some(mct) = obj.get("max_completion_tokens").cloned() {
            obj.insert("max_tokens".into(), mct);
        }
    }

    let active_guard = match try_acquire_active(&app, &model_name) {
        Ok(guard) => guard,
        Err(err) => return openai_error(err.0, err.1),
    };

    if let Some(tag) = ollama::is_ollama_model(&model_name).map(ToOwned::to_owned) {
        payload["model"] = json!(tag);
        let url = format!("{}/v1/chat/completions", app.ollama_url());
        let response = match app.client.post(&url).json(&payload).send().await {
            Ok(resp) => resp,
            Err(err) => return openai_error(StatusCode::BAD_GATEWAY, format!("Ollama request failed: {err}")),
        };
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return openai_error(
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                if text.is_empty() { format!("Ollama returned HTTP {status}") } else { text },
            );
        }
        if stream_requested {
            let mut upstream = response.bytes_stream();
            let stream = async_stream::stream! {
                let _active = active_guard;
                while let Some(chunk) = upstream.next().await {
                    yield chunk;
                }
            };
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header(header::CACHE_CONTROL, "no-store")
                .header("x-accel-buffering", "no")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| openai_error(StatusCode::INTERNAL_SERVER_ERROR, "Stream build failed."));
        }
        let bytes = match response.bytes().await {
            Ok(b) => b,
            Err(err) => return openai_error(StatusCode::BAD_GATEWAY, err.to_string()),
        };
        if let Ok(mut body) = serde_json::from_slice::<Value>(&bytes) {
            if body.is_object() {
                body["model"] = json!(model_name);
                normalize_openai_json_harmony(&mut body);
            }
            return (StatusCode::OK, Json(body)).into_response();
        }
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| openai_error(StatusCode::INTERNAL_SERVER_ERROR, "Response build failed."));
    }

    let (slot, path) = match ensure_loaded_runtime(&app, &model_name, false).await {
        Ok(pair) => pair,
        Err(err) => return openai_error(err.0, err.1),
    };
    let Some(base) = slot.as_ref().map(|r| r.base.clone()) else {
        return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "Runtime unavailable.");
    };
    let mut inference = Inference {
        app: app.clone(),
        runtime: slot,
        completed: false,
    };

    payload["model"] = json!(path.display().to_string());
    let url = format!("{base}/chat/completions");
    let response = match app.client.post(&url).json(&payload).send().await {
        Ok(resp) => resp,
        Err(err) => return openai_error(StatusCode::BAD_GATEWAY, err.to_string()),
    };
    let status = response.status();
    if !status.is_success() {
        inference.completed = true;
        let text = response.text().await.unwrap_or_default();
        return openai_error(
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            if text.is_empty() { format!("Runtime returned HTTP {status}") } else { text },
        );
    }

    if stream_requested {
        let mut upstream = response.bytes_stream();
        let stream = async_stream::stream! {
            let _active = active_guard;
            let mut inf = inference;
            while let Some(chunk) = upstream.next().await {
                match chunk {
                    Ok(bytes) => yield Ok::<Bytes, reqwest::Error>(bytes),
                    Err(err) => {
                        yield Err(err);
                        return;
                    }
                }
            }
            inf.completed = true;
        };
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-store")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| openai_error(StatusCode::INTERNAL_SERVER_ERROR, "Stream build failed."));
    }

    let bytes = match response.bytes().await {
        Ok(b) => b,
        Err(err) => return openai_error(StatusCode::BAD_GATEWAY, err.to_string()),
    };
    inference.completed = true;
    drop(inference);
    drop(active_guard);

    if let Ok(mut body) = serde_json::from_slice::<Value>(&bytes) {
        if body.is_object() {
            body["model"] = json!(model_name);
            normalize_openai_json_harmony(&mut body);
        }
        return (StatusCode::OK, Json(body)).into_response();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| openai_error(StatusCode::INTERNAL_SERVER_ERROR, "Response build failed."))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config_path = config::default_config_path();
    let saved = config_path
        .as_deref()
        .map(SavedConfig::load)
        .unwrap_or_default();

    let default_model_dir = expand(
        std::env::var_os("MLX_MODEL_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/Volumes/kioxia_1tb/Open_llm_models")),
    );
    let default_python_raw = std::env::var("MLX_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "python3".into());
    let default_hf_python_env = std::env::var("MLX_HF_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let default_ollama_raw = std::env::var("OLLAMA_HOST")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:11434".into());

    let startup_python = runtime::resolve_python(args.python.as_deref().unwrap_or(&default_python_raw));
    let startup_hf_python = runtime::resolve_hf_python(
        args.hf_python.as_deref().or(default_hf_python_env.as_deref()),
        &startup_python,
    );
    let startup_defaults = LocalConfig {
        model_dir: args.models.clone().map(expand).unwrap_or_else(|| default_model_dir.clone()),
        existing_models_dir: args.existing_models.clone().map(expand),
        python: startup_python,
        hf_python: startup_hf_python,
        ollama_url: ollama::normalize_base_url(
            args.ollama_url.as_deref().unwrap_or(&default_ollama_raw),
        )?,
        openai_api_enabled: true,
    };

    let resolved_model_dir = args
        .models
        .map(expand)
        .or(saved.model_dir)
        .map(expand)
        .unwrap_or_else(|| default_model_dir.clone());
    let resolved_existing = args
        .existing_models
        .map(expand)
        .or_else(|| saved.existing_models_dir.map(expand));
    let resolved_python_raw = args
        .python
        .or(saved.python)
        .unwrap_or(default_python_raw);
    let resolved_python = runtime::resolve_python(&resolved_python_raw);
    let resolved_hf_python = runtime::resolve_hf_python(
        args.hf_python
            .as_deref()
            .or(saved.hf_python.as_deref())
            .or(default_hf_python_env.as_deref()),
        &resolved_python,
    );
    let ollama_url = ollama::normalize_base_url(
        args.ollama_url
            .as_deref()
            .or(saved.ollama_url.as_deref())
            .unwrap_or(&default_ollama_raw),
    )?;
    let openai_api_enabled = saved.openai_api_enabled.unwrap_or(true);

    let root = resolved_model_dir;
    let existing = resolved_existing;
    let initial_config = LocalConfig {
        model_dir: root.clone(),
        existing_models_dir: existing.clone(),
        python: resolved_python.clone(),
        hf_python: resolved_hf_python.clone(),
        ollama_url: ollama_url.clone(),
        openai_api_enabled,
    };
    match args.command {
        Mode::List => {
            for info in models::installed_info(&root, existing.as_deref()) {
                println!(
                    "{}\t{}\t{}\t{}",
                    info.name,
                    info.kind,
                    models::format_bytes(info.size_bytes),
                    info.path.display()
                );
            }
        }
        Mode::Openai { model, host, port, backend } => {
            if host.is_unspecified() || port == 0 {
                bail!("Use a specific IPv4 address and nonzero port.");
            }
            let model = expand(model);
            let path = if model.is_dir() {
                model
            } else {
                let name = model.to_str().context("Invalid model name")?;
                models::installed(&root, existing.as_deref())
                    .remove(name)
                    .context("Model not found. Run list to see installed models.")?
            }
            .canonicalize()?;
            let detected = models::backend(&path)?;
            let module = match backend {
                Backend::Auto => detected,
                Backend::Lm => "mlx_lm.server",
                Backend::Vlm => "mlx_vlm.server",
                Backend::HfVlm => "hf_vlm_server",
            };
            println!("OpenAI base URL: http://{host}:{port}/v1\nModel ID: {}", path.display());
            let mut runtime = runtime::command(
                &resolved_python,
                &resolved_hf_python,
                module,
                &path,
                &host.to_string(),
                port,
            )
            .spawn()?;
            tokio::select! {
                result = runtime.wait() => {
                    let status = result?;
                    if !status.success() { bail!("MLX runtime exited with {status}."); }
                }
                _ = shutdown_signal() => { runtime.kill().await?; }
            }
        }
        Mode::Serve {
            host,
            port,
            wifi,
            api_only,
            project,
            model_server,
            workspace_password,
            web,
            hf,
            hf_token,
        } => {
            let host = if wifi { wifi_ipv4()? } else { host };
            if host.is_unspecified() {
                bail!("Use a specific IPv4 address.");
            }
            if !api_only && !web.join("index.html").is_file() {
                bail!("Build the browser client with npm run build, or supply its directory with --web.");
            }
            if project.is_some() && api_only {
                bail!("--project requires browser mode.");
            }
            if project.is_some() && !host.is_loopback() && workspace_password.as_deref().unwrap_or("").is_empty() {
                bail!("Set MLX_WORKSPACE_PASSWORD for a network-accessible coding workspace.");
            }
            let remote = model_server
                .map(|value| -> Result<String> {
                    let url = reqwest::Url::parse(&value)?;
                    if !matches!(url.scheme(), "http" | "https")
                        || url.host().is_none()
                        || url.query().is_some()
                        || url.fragment().is_some()
                        || !url.username().is_empty()
                        || url.password().is_some()
                    {
                        bail!("Supply an HTTP(S) model server URL without credentials, query, or fragment.");
                    }
                    Ok(value.trim_end_matches('/').to_owned())
                })
                .transpose()?;
            let port = port.unwrap_or(if project.is_some() { 8767 } else { 8765 });
            let listener = tokio::net::TcpListener::bind((host, port)).await?;
            let port = listener.local_addr()?.port();
            let default_model = if remote.is_none() {
                models::installed(&root, existing.as_deref()).into_keys().next()
            } else {
                None
            };
            let sessions = if project.is_none() && !api_only {
                match default_sessions_path() {
                    Some(path) => SessionStore::load_or_new(path, default_model),
                    None => SessionStore::new(default_model),
                }
            } else {
                SessionStore::new(default_model)
            };
            let raw_env_token = hf_token.or_else(|| {
                std::env::var("HUGGING_FACE_HUB_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            let env_hf_token = download::sanitize_token(raw_env_token.as_deref())?;
            let env_status = runtime::probe_env(&resolved_python, &resolved_hf_python);
            let app = Arc::new(App {
                config: Mutex::new(initial_config),
                startup_defaults,
                config_path: if remote.is_none() { config_path } else { None },
                project: project.map(|path| Project::new(&expand(path))).transpose()?,
                remote,
                client: reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(5))
                    .no_proxy()
                    .build()?,
                runtime: Default::default(),
                loaded: Default::default(),
                loaded_pid: Default::default(),
                loading: Default::default(),
                active: Default::default(),
                download: Mutex::new(download::status("idle", None, 0, None)),
                sessions: Mutex::new(sessions),
                chat_search: Mutex::new(String::new()),
                env_status: Mutex::new(env_status),
                hf,
                env_hf_token,
                session_hf_token: Mutex::new(None),
                hf_user: Mutex::new(None),
                host,
                port,
                authorization: workspace_password
                    .filter(|password| !password.is_empty())
                    .map(|password| format!("Basic {}", STANDARD.encode(format!("mlx:{password}")))),
            });
            if app.remote.is_none() {
                if let Some(tok) = app.effective_hf_token().or_else(download::read_cached_cli_token) {
                    let app_clone = app.clone();
                    tokio::spawn(async move {
                        if let Ok(identity) = download::verify_token(&tok).await {
                            *app_clone.hf_user.lock().unwrap() = Some(identity);
                        }
                    });
                }
            }
            let mut router = Router::new()
                .route("/api/models", get(model_list))
                .route("/api/models/inspect", get(inspect_models))
                .route("/api/models/check", post(check_model))
                .route("/api/status", get(status))
                .route("/api/config", get(get_config).post(update_config))
                .route("/api/chat", post(chat).layer(DefaultBodyLimit::max(12_000_000)))
                .route("/v1/models", get(openai_models))
                .route(
                    "/v1/chat/completions",
                    post(openai_chat_completions).layer(DefaultBodyLimit::max(12_000_000)),
                );
            let mut landing_dir: Option<PathBuf> = None;
            if !api_only {
                landing_dir = resolve_landing_dir(&web);
                router = router
                    .route("/api/download", post(start_download))
                    .route("/api/hf/login", post(hf_login_api))
                    .route("/api/hf/logout", post(hf_logout_api))
                    .route("/api/load", post(preload_model))
                    .route("/api/unload", post(unload))
                    .route("/api/ollama/unload", post(ollama_unload))
                    .route("/api/surface", get(a2ui::surface))
                    .route("/api/a2ui/action", post(a2ui_action).layer(DefaultBodyLimit::max(512_000)))
                    .route("/api/a2ui/chat", post(a2ui_chat).layer(DefaultBodyLimit::max(12_000_000)))
                    .route("/api/doc/parse", post(doc_parse).layer(DefaultBodyLimit::max(12_000_000)))
                    .route("/api/session/export", get(export_session));
                if let Some(ref dir) = landing_dir {
                    router = router
                        .route(
                            "/landing",
                            get(|| async { axum::response::Redirect::permanent("/landing/") }),
                        )
                        .nest_service("/landing/", ServeDir::new(dir));
                }
                router = router.fallback_service(ServeDir::new(web));
            }
            if app.project.is_some() {
                router = router
                    .route("/workspace", get(workspace))
                    .route("/file", post(read_file))
                    .route("/save", post(save_file).layer(DefaultBodyLimit::max(4_000_000)))
                    .route("/assist", post(assist).layer(DefaultBodyLimit::max(4_000_000)));
            }
            println!("Local MLX (Rust + Google A2UI 1.0) is available at http://{host}:{port}");
            if landing_dir.is_some() {
                println!("Landing page: http://{host}:{port}/landing/");
            }
            println!("OpenAI API:  http://{host}:{port}/v1");
            println!("MLX Python:  {resolved_python}");
            if resolved_hf_python != resolved_python {
                println!("HF VLM Python: {resolved_hf_python}");
            }
            let router = router
                .layer(middleware::from_fn_with_state(app.clone(), authorize))
                .with_state(app);
            // Dropping the server on interrupt/SIGTERM cancels streams and kills the managed MLX process.
            tokio::select! {
                result = axum::serve(listener, router) => result?,
                _ = shutdown_signal() => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
