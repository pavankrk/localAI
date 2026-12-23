use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};
use walkdir::WalkDir;

pub const CATALOG: &[(&str, &str, u64)] = &[
    ("Qwen2.5-1.5B-Instruct-4bit", "Qwen 2.5 · 1.5B · 4-bit (~2 GiB)", 2),
    ("Qwen2.5-3B-Instruct-4bit", "Qwen 2.5 · 3B · 4-bit (~3 GiB)", 3),
    ("Muse-Glimmer-30B-4bit", "Meta Muse Glimmer · 30B · 4-bit (~22 GiB)", 22),
    ("Llama-3.2-1B-Instruct-4bit", "Meta Llama 3.2 Instruct · 1B · 4-bit (~2 GiB)", 2),
    ("Llama-3.2-3B-Instruct-4bit", "Meta Llama 3.2 Instruct · 3B · 4-bit (~3 GiB)", 3),
];

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub path: PathBuf,
    pub backend: &'static str,
    pub kind: &'static str,
    pub supports_vision: bool,
    pub model_type: Option<String>,
    pub quantization_bits: Option<u64>,
    pub max_context_tokens: Option<u64>,
    pub size_bytes: u64,
}

impl ModelInfo {
    pub fn display_label(&self) -> String {
        let mut parts = vec![self.kind.to_string()];
        if self.backend == "hf_vlm_server" {
            parts.push("HF".to_string());
        }
        if let Some(bits) = self.quantization_bits {
            parts.push(format!("{bits}-bit"));
        }
        if self.size_bytes > 0 {
            parts.push(format_bytes(self.size_bytes));
        }
        format!("{}  ·  {}", self.name, parts.join(" · "))
    }
}

pub fn format_tokens_short(tokens: u64) -> String {
    if tokens >= 1024 && tokens % 1024 == 0 {
        format!("{}k", tokens / 1024)
    } else if tokens >= 1000 {
        let k = tokens as f64 / 1000.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{}k", k.round() as u64)
        } else {
            format!("{k:.1}k")
        }
    } else {
        tokens.to_string()
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.0} MiB", bytes as f64 / MIB)
    } else if bytes >= 1024 {
        format!("{:.0} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn valid(path: &Path) -> bool {
    path.join("config.json").is_file()
        && fs::read_dir(path)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok())
            .any(|entry| {
                entry.path().extension().is_some_and(|ext| ext == "safetensors")
                    && entry.path().is_file()
            })
}

pub fn installed(root: &Path, existing: Option<&Path>) -> BTreeMap<String, PathBuf> {
    existing
        .into_iter()
        .chain([root])
        .flat_map(|folder| fs::read_dir(folder).into_iter().flatten().filter_map(|entry| entry.ok()))
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let path = entry.path();
            (!name.starts_with('.') && valid(&path)).then_some((name, path))
        })
        .collect()
}

pub fn installed_info(root: &Path, existing: Option<&Path>) -> Vec<ModelInfo> {
    installed(root, existing)
        .into_iter()
        .map(|(name, path)| inspect(name, path))
        .collect()
}

pub fn inspect(name: String, path: PathBuf) -> ModelInfo {
    let config: Option<Value> = fs::read(path.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());

    let backend_name = config.as_ref().map_or("mlx_lm.server", backend_for_config);
    let supports_vision = config.as_ref().is_some_and(has_vision_config);
    let model_type = config
        .as_ref()
        .and_then(|cfg| cfg["model_type"].as_str())
        .map(ToOwned::to_owned);
    let quantization_bits = config.as_ref().and_then(|cfg| {
        cfg["quantization"]["bits"]
            .as_u64()
            .or_else(|| cfg["quantization_config"]["bits"].as_u64())
    });
    let max_context_tokens = config.as_ref().and_then(|cfg| {
        cfg["max_position_embeddings"]
            .as_u64()
            .or_else(|| cfg["text_config"]["max_position_embeddings"].as_u64())
            .or_else(|| cfg["n_positions"].as_u64())
            .or_else(|| cfg["max_seq_len"].as_u64())
    });

    // Shallow file size sum avoids recursive traversal overhead on large external drives.
    let size_bytes = fs::read_dir(&path)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.metadata().ok())
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .sum();

    ModelInfo {
        name,
        path,
        backend: backend_name,
        kind: if supports_vision { "VLM" } else { "LM" },
        supports_vision,
        model_type,
        quantization_bits,
        max_context_tokens,
        size_bytes,
    }
}

fn has_vision_config(config: &Value) -> bool {
    config["vision_config"].as_object().is_some_and(|vision| !vision.is_empty())
}

fn uses_hf_transformers_backend(config: &Value) -> bool {
    matches!(
        config["model_type"].as_str(),
        Some("patram15" | "parambharatgen")
    ) || (config["auto_map"].is_object()
        && config["quantization"].is_null()
        && config["quantization_config"].is_null())
}

fn uses_vlm_backend(config: &Value) -> bool {
    matches!(config["model_type"].as_str(), Some("gemma4_unified" | "muse_glimmer"))
        || has_vision_config(config)
}

fn backend_for_config(config: &Value) -> &'static str {
    if uses_hf_transformers_backend(config) {
        "hf_vlm_server"
    } else if uses_vlm_backend(config) {
        "mlx_vlm.server"
    } else {
        "mlx_lm.server"
    }
}

fn read_config(path: &Path) -> Result<Value> {
    if !valid(path) {
        bail!("{} must contain config.json and Safetensors weights", path.display());
    }
    let config: Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)
        .context("Invalid model configuration")?;
    if !config.is_object() {
        bail!("Model configuration must be a JSON object.");
    }
    Ok(config)
}

pub fn backend(path: &Path) -> Result<&'static str> {
    let config = read_config(path)?;
    Ok(backend_for_config(&config))
}

pub fn supports_vision(path: &Path) -> Result<bool> {
    let config = read_config(path)?;
    Ok(has_vision_config(&config))
}

pub fn directory_size(path: &Path) -> u64 {
    WalkDir::new(path)
        .into_iter()
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.file_type().is_file())
        .filter_map(|entry| entry.metadata().ok())
        .map(|metadata| metadata.len())
        .sum()
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelCheckInfo {
    pub name: String,
    pub path: String,
    pub backend: &'static str,
    pub kind: &'static str,
    pub supports_vision: bool,
    pub model_type: Option<String>,
    pub architecture: Option<String>,
    pub quantization_label: String,
    pub max_context_tokens: Option<u64>,
    pub size_bytes: u64,
    pub size_human: String,
    pub has_chat_template: bool,
    pub uses_custom_code: bool,
    pub missing_auto_map_files: Vec<String>,
    pub ram_fit: &'static str,
    pub ram_fit_label: String,
    pub readiness: &'static str,
    pub issues: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SkippedModelDir {
    pub name: String,
    pub reason: String,
}

pub fn host_total_memory_bytes() -> Option<u64> {
    static HOST_RAM: OnceLock<Option<u64>> = OnceLock::new();
    *HOST_RAM.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let out = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            return String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok();
        }
        #[cfg(target_os = "linux")]
        {
            let text = fs::read_to_string("/proc/meminfo").ok()?;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                    return Some(kb.saturating_mul(1024));
                }
            }
            return None;
        }
        #[allow(unreachable_code)]
        None
    })
}

pub fn missing_auto_map_files(path: &Path) -> Vec<String> {
    let mut missing = BTreeSet::new();
    for cfg_name in ["config.json", "processor_config.json"] {
        let Ok(bytes) = fs::read(path.join(cfg_name)) else {
            continue;
        };
        let Ok(data) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let Some(auto_map) = data["auto_map"].as_object() else {
            continue;
        };
        for entry in auto_map.values() {
            let Some(spec) = entry.as_str() else {
                continue;
            };
            let Some((raw_mod, _cls)) = spec.rsplit_once('.') else {
                continue;
            };
            let mod_part = raw_mod
                .split_once("--")
                .map_or(raw_mod, |(_, tail)| tail)
                .trim();
            if mod_part.is_empty() {
                continue;
            }
            let py_name = format!("{mod_part}.py");
            if !path.join(&py_name).is_file() {
                missing.insert(py_name);
            }
        }
    }
    missing.into_iter().collect()
}

fn check_has_chat_template(path: &Path) -> bool {
    if path.join("chat_template.jinja").is_file() {
        return true;
    }
    let Ok(bytes) = fs::read(path.join("tokenizer_config.json")) else {
        return false;
    };
    let Ok(data) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    data["chat_template"]
        .as_str()
        .is_some_and(|tpl| !tpl.trim().is_empty())
}

fn format_quantization_label(config: Option<&Value>, bits: Option<u64>) -> String {
    if let Some(b) = bits {
        return format!("{b}-bit");
    }
    let raw = config
        .and_then(|cfg| cfg["dtype"].as_str().or_else(|| cfg["torch_dtype"].as_str()))
        .unwrap_or("");
    match raw.to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => "bf16".into(),
        "float16" | "fp16" | "half" => "fp16".into(),
        "float32" | "fp32" => "fp32".into(),
        "" => "Unknown".into(),
        other => other.to_owned(),
    }
}

fn has_any_auto_map(path: &Path, config: Option<&Value>) -> bool {
    if config.is_some_and(|cfg| cfg["auto_map"].is_object()) {
        return true;
    }
    fs::read(path.join("processor_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .is_some_and(|v| v["auto_map"].is_object())
}

pub fn classify_ram_fit(size_bytes: u64, host_ram: Option<u64>) -> (&'static str, String) {
    match host_ram {
        Some(ram) if ram > 0 && size_bytes > 0 => {
            let ratio = size_bytes as f64 / ram as f64;
            if ratio <= 0.55 {
                ("comfortable", "Fits easily".into())
            } else if ratio <= 0.75 {
                ("tight", "Tight fit".into())
            } else {
                ("heavy", "May OOM".into())
            }
        }
        _ => ("unknown", "Unknown".into()),
    }
}

pub fn catalog_recommendations(installed_names: &[String], host_ram: Option<u64>) -> Vec<Value> {
    CATALOG
        .iter()
        .map(|&(name, label, gib)| {
            let (ram_fit, ram_fit_label) = classify_ram_fit(gib * 1024_u64.pow(3), host_ram);
            let installed = installed_names.iter().any(|item| item == name);
            json!({
                "name": name,
                "label": label,
                "repo_id": format!("mlx-community/{name}"),
                "size_gib": gib,
                "installed": installed,
                "ram_fit": ram_fit,
                "ram_fit_label": ram_fit_label,
            })
        })
        .collect()
}

pub fn inspect_for_check(
    name: String,
    path: PathBuf,
    host_ram: Option<u64>,
    env_ready: bool,
) -> ModelCheckInfo {
    let config: Option<Value> = fs::read(path.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let info = inspect(name, path.clone());
    let architecture = config
        .as_ref()
        .and_then(|cfg| cfg["architectures"].as_array())
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let quantization_label = format_quantization_label(config.as_ref(), info.quantization_bits);
    let has_chat_template = check_has_chat_template(&path);
    let uses_custom_code = has_any_auto_map(&path, config.as_ref());
    let missing_auto_map = missing_auto_map_files(&path);

    let (ram_fit, ram_fit_label) = classify_ram_fit(info.size_bytes, host_ram);

    let mut issues = Vec::new();
    if !env_ready {
        let missing_hint = match info.backend {
            "hf_vlm_server" => "HF Python environment lacks torch/transformers (configure ~/AI/MLX/.venv-hf or --hf-python).",
            "mlx_vlm.server" => "MLX Python environment lacks mlx_vlm.",
            _ => "MLX Python environment lacks mlx_lm.",
        };
        issues.push(missing_hint.into());
    }
    if !missing_auto_map.is_empty() {
        issues.push(format!(
            "Missing custom Python module(s): {}",
            missing_auto_map.join(", ")
        ));
    }
    if ram_fit == "heavy" {
        issues.push(format!(
            "Checkpoint weights ({}) exceed 75% of unified RAM; high OOM risk.",
            format_bytes(info.size_bytes)
        ));
    } else if ram_fit == "tight" {
        issues.push(format!(
            "Tight unified RAM headroom ({}); close heavy apps or keep prompts modest.",
            format_bytes(info.size_bytes)
        ));
    }
    if !has_chat_template {
        issues.push("No chat_template found; will fall back to simple role formatting.".into());
    }

    let readiness = if !env_ready || !missing_auto_map.is_empty() {
        "error"
    } else if ram_fit == "heavy" || ram_fit == "tight" || !has_chat_template {
        "warning"
    } else {
        "ready"
    };

    ModelCheckInfo {
        name: info.name,
        path: info.path.display().to_string(),
        backend: info.backend,
        kind: info.kind,
        supports_vision: info.supports_vision,
        model_type: info.model_type,
        architecture,
        quantization_label,
        max_context_tokens: info.max_context_tokens,
        size_bytes: info.size_bytes,
        size_human: format_bytes(info.size_bytes),
        has_chat_template,
        uses_custom_code,
        missing_auto_map_files: missing_auto_map,
        ram_fit,
        ram_fit_label,
        readiness,
        issues,
    }
}

pub fn skipped_directories(root: &Path, existing: Option<&Path>) -> Vec<SkippedModelDir> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for folder in existing.into_iter().chain([root]) {
        let Ok(entries) = fs::read_dir(folder) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            if !path.is_dir() || valid(&path) || !seen.insert(name.clone()) {
                continue;
            }
            let reason = if !path.join("config.json").is_file() {
                "Missing config.json".to_owned()
            } else {
                "No .safetensors weight files".to_owned()
            };
            out.push(SkippedModelDir { name, reason });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}
