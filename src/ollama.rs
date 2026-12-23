use crate::models;
use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, time::Duration};

pub const PREFIX: &str = "ollama:";

pub fn is_ollama_model(name: &str) -> Option<&str> {
    name.strip_prefix(PREFIX)
}

pub fn normalize_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let candidate = if trimmed.is_empty() {
        "http://127.0.0.1:11434".to_owned()
    } else if !trimmed.contains("://") {
        format!("http://{trimmed}")
    } else {
        trimmed.to_owned()
    };
    let mut url = reqwest::Url::parse(&candidate)?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        bail!("Ollama URL must be an HTTP(S) URL without credentials, query, or fragment.");
    }
    if matches!(url.host_str(), Some("0.0.0.0") | Some("[::]")) {
        let _ = url.set_host(Some("127.0.0.1"));
    }
    Ok(url.as_str().trim_end_matches('/').to_owned())
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaRunningModel {
    pub name: String,
    pub size_bytes: u64,
    pub size_vram_bytes: u64,
    pub size_human: String,
    pub vram_human: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaStatus {
    pub reachable: bool,
    pub url: String,
    pub version: Option<String>,
    pub error: Option<String>,
    pub installed_count: usize,
    pub running_count: usize,
    pub running_models: Vec<OllamaRunningModel>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaDiscoveredModel {
    pub info: models::ModelCheckInfo,
    pub ollama_name: String,
    pub is_loaded: bool,
    pub loaded_memory_bytes: Option<u64>,
    pub loaded_memory_human: Option<String>,
}

pub fn name_looks_vision(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("vision")
        || lower.contains("-vl")
        || lower.contains("llava")
        || lower.contains("minicpm-v")
        || lower.contains("docling")
        || lower.contains("bakllava")
        || lower.contains("moondream")
}

fn families_look_vision(details: &Value) -> bool {
    let family_match = |s: &str| {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "clip"
                | "mllama"
                | "vision"
                | "llava"
                | "gemma3"
                | "gemma4"
                | "qwen2vl"
                | "qwen25vl"
                | "qwen3vl"
                | "minicpmv"
                | "granite_docling"
        )
    };
    if let Some(f) = details["family"].as_str() {
        if family_match(f) {
            return true;
        }
    }
    details["families"]
        .as_array()
        .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(family_match))
}

fn format_ollama_quant(details: &Value) -> String {
    let param = details["parameter_size"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let quant = details["quantization_level"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (param, quant) {
        (Some(p), Some(q)) => format!("{p} · {q}"),
        (Some(p), None) => p.to_owned(),
        (None, Some(q)) => q.to_owned(),
        (None, None) => "GGUF".into(),
    }
}

pub fn parse_tags_and_ps(
    tags_json: &Value,
    ps_json: Option<&Value>,
    host_ram: Option<u64>,
) -> (Vec<OllamaRunningModel>, Vec<OllamaDiscoveredModel>) {
    let mut running_models = Vec::new();
    let mut running_map: BTreeMap<String, u64> = BTreeMap::new();
    if let Some(items) = ps_json.and_then(|v| v["models"].as_array()) {
        for item in items {
            let Some(name) = item["name"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let size_bytes = item["size"].as_u64().unwrap_or(0);
            let size_vram_bytes = item["size_vram"].as_u64().unwrap_or(0);
            let effective_mem = if size_vram_bytes > 0 {
                size_vram_bytes
            } else {
                size_bytes
            };
            running_map.insert(name.to_owned(), effective_mem);
            running_models.push(OllamaRunningModel {
                name: name.to_owned(),
                size_bytes,
                size_vram_bytes,
                size_human: models::format_bytes(size_bytes),
                vram_human: models::format_bytes(size_vram_bytes),
            });
        }
    }

    let mut raw_tags: Vec<&Value> = tags_json["models"]
        .as_array()
        .map(|arr| arr.iter().collect())
        .unwrap_or_default();
    raw_tags.sort_by(|a, b| {
        a["name"]
            .as_str()
            .unwrap_or("")
            .cmp(b["name"].as_str().unwrap_or(""))
    });

    let mut discovered = Vec::with_capacity(raw_tags.len());
    for item in raw_tags {
        let Some(tag) = item["name"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let size_bytes = item["size"].as_u64().unwrap_or(0);
        let details = &item["details"];
        let supports_vision = families_look_vision(details) || name_looks_vision(tag);
        let quantization_label = format_ollama_quant(details);
        let family = details["family"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let (ram_fit, ram_fit_label) = match host_ram {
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
        };

        let mut issues = Vec::new();
        if ram_fit == "heavy" {
            issues.push(format!(
                "Model weights ({}) exceed 75% of unified RAM; high OOM risk.",
                models::format_bytes(size_bytes)
            ));
        } else if ram_fit == "tight" {
            issues.push(format!(
                "Tight unified RAM headroom ({}); limit concurrent workloads.",
                models::format_bytes(size_bytes)
            ));
        }
        let readiness = if ram_fit == "tight" || ram_fit == "heavy" {
            "warning"
        } else {
            "ready"
        };

        let loaded_mem = running_map.get(tag).copied().filter(|&b| b > 0);
        let is_loaded = running_map.contains_key(tag);

        let info = models::ModelCheckInfo {
            name: format!("{PREFIX}{tag}"),
            path: format!("ollama://{tag}"),
            backend: "ollama",
            kind: if supports_vision { "VLM" } else { "LM" },
            supports_vision,
            model_type: family.clone(),
            architecture: family,
            quantization_label,
            max_context_tokens: None,
            size_bytes,
            size_human: models::format_bytes(size_bytes),
            has_chat_template: true,
            uses_custom_code: false,
            missing_auto_map_files: Vec::new(),
            ram_fit,
            ram_fit_label,
            readiness,
            issues,
        };

        discovered.push(OllamaDiscoveredModel {
            info,
            ollama_name: tag.to_owned(),
            is_loaded,
            loaded_memory_bytes: loaded_mem,
            loaded_memory_human: loaded_mem.map(models::format_bytes),
        });
    }

    (running_models, discovered)
}

pub async fn probe(
    client: &reqwest::Client,
    base_url: &str,
    host_ram: Option<u64>,
) -> (OllamaStatus, Vec<OllamaDiscoveredModel>) {
    let timeout = Duration::from_millis(1500);
    let tags_fut = client.get(format!("{base_url}/api/tags")).timeout(timeout).send();
    let ps_fut = client.get(format!("{base_url}/api/ps")).timeout(timeout).send();
    let ver_fut = client.get(format!("{base_url}/api/version")).timeout(timeout).send();
    let (tags_res, ps_res, ver_res) = tokio::join!(tags_fut, ps_fut, ver_fut);

    let tags_json = match tags_res {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(v) => v,
            Err(err) => {
                return (
                    OllamaStatus {
                        reachable: false,
                        url: base_url.to_owned(),
                        version: None,
                        error: Some(format!("Invalid Ollama /api/tags response: {err}")),
                        installed_count: 0,
                        running_count: 0,
                        running_models: Vec::new(),
                    },
                    Vec::new(),
                );
            }
        },
        Ok(resp) => {
            return (
                OllamaStatus {
                    reachable: false,
                    url: base_url.to_owned(),
                    version: None,
                    error: Some(format!("Ollama returned HTTP {} at {base_url}.", resp.status())),
                    installed_count: 0,
                    running_count: 0,
                    running_models: Vec::new(),
                },
                Vec::new(),
            );
        }
        Err(_) => {
            return (
                OllamaStatus {
                    reachable: false,
                    url: base_url.to_owned(),
                    version: None,
                    error: Some(format!(
                        "Ollama not running at {base_url} (start Ollama.app or run `ollama serve`)."
                    )),
                    installed_count: 0,
                    running_count: 0,
                    running_models: Vec::new(),
                },
                Vec::new(),
            );
        }
    };

    let ps_json = match ps_res {
        Ok(resp) if resp.status().is_success() => resp.json::<Value>().await.ok(),
        _ => None,
    };
    let version = match ver_res {
        Ok(resp) if resp.status().is_success() => resp
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v["version"].as_str().map(ToOwned::to_owned)),
        _ => None,
    };

    let (running_models, discovered) = parse_tags_and_ps(&tags_json, ps_json.as_ref(), host_ram);
    let status = OllamaStatus {
        reachable: true,
        url: base_url.to_owned(),
        version,
        error: None,
        installed_count: discovered.len(),
        running_count: running_models.len(),
        running_models,
    };
    (status, discovered)
}

pub async fn running_memory(client: &reqwest::Client, base_url: &str, tag: &str) -> Option<u64> {
    let resp = client
        .get(format!("{base_url}/api/ps"))
        .timeout(Duration::from_millis(1500))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let ps = resp.json::<Value>().await.ok()?;
    for item in ps["models"].as_array()? {
        if item["name"].as_str() == Some(tag) {
            let vram = item["size_vram"].as_u64().unwrap_or(0);
            let size = item["size"].as_u64().unwrap_or(0);
            let chosen = if vram > 0 { vram } else { size };
            return (chosen > 0).then_some(chosen);
        }
    }
    None
}

pub async fn unload_model(client: &reqwest::Client, base_url: &str, tag: &str) -> Result<()> {
    let response = client
        .post(format!("{base_url}/api/generate"))
        .timeout(Duration::from_secs(10))
        .json(&json!({
            "model": tag,
            "keep_alive": 0
        }))
        .send()
        .await?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        bail!("Ollama returned {status}: {body}");
    }
    Ok(())
}

fn strip_data_url_prefix(url: &str) -> Option<&str> {
    let rest = url.strip_prefix("data:image/")?;
    let (_, encoded) = rest.split_once(";base64,")?;
    (!encoded.is_empty()).then_some(encoded)
}

pub fn to_ollama_messages(openai_messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(openai_messages.len());
    for msg in openai_messages {
        let role = msg["role"].as_str().unwrap_or("user");
        match &msg["content"] {
            Value::String(text) => {
                out.push(json!({"role": role, "content": text}));
            }
            Value::Array(parts) => {
                let mut text_chunks = Vec::new();
                let mut images = Vec::new();
                for part in parts {
                    match part["type"].as_str() {
                        Some("text") => {
                            if let Some(txt) = part["text"].as_str().filter(|s| !s.is_empty()) {
                                text_chunks.push(txt);
                            }
                        }
                        Some("image_url") => {
                            let url = part["image_url"]["url"]
                                .as_str()
                                .or_else(|| part["image_url"].as_str());
                            if let Some(encoded) = url.and_then(strip_data_url_prefix) {
                                images.push(encoded.to_owned());
                            }
                        }
                        _ => {}
                    }
                }
                let mut obj = json!({
                    "role": role,
                    "content": text_chunks.join("\n"),
                });
                if !images.is_empty() {
                    obj["images"] = json!(images);
                }
                out.push(obj);
            }
            other => {
                out.push(json!({"role": role, "content": other.to_string()}));
            }
        }
    }
    out
}
