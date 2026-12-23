use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalConfig {
    pub model_dir: PathBuf,
    pub existing_models_dir: Option<PathBuf>,
    pub python: String,
    pub hf_python: String,
    pub ollama_url: String,
    pub openai_api_enabled: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SavedConfig {
    #[serde(default)]
    pub model_dir: Option<PathBuf>,
    #[serde(default)]
    pub existing_models_dir: Option<PathBuf>,
    #[serde(default)]
    pub python: Option<String>,
    #[serde(default)]
    pub hf_python: Option<String>,
    #[serde(default)]
    pub ollama_url: Option<String>,
    #[serde(default)]
    pub openai_api_enabled: Option<bool>,
}

impl SavedConfig {
    pub fn load(path: &Path) -> Self {
        let Ok(bytes) = fs::read(path) else {
            return Self::default();
        };
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    pub fn save(path: &Path, cfg: &LocalConfig) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Create config directory {}", parent.display()))?;
        }
        let saved = Self {
            model_dir: Some(cfg.model_dir.clone()),
            existing_models_dir: cfg.existing_models_dir.clone(),
            python: Some(cfg.python.clone()),
            hf_python: Some(cfg.hf_python.clone()),
            ollama_url: Some(cfg.ollama_url.clone()),
            openai_api_enabled: Some(cfg.openai_api_enabled),
        };
        let bytes = serde_json::to_vec_pretty(&saved).context("Serialize local configuration")?;
        let tmp = path.with_extension("json.tmp");
        {
            let mut file = fs::File::create(&tmp)
                .with_context(|| format!("Create temporary config file {}", tmp.display()))?;
            file.write_all(&bytes)
                .with_context(|| format!("Write temporary config file {}", tmp.display()))?;
            file.flush()?;
        }
        fs::rename(&tmp, path)
            .with_context(|| format!("Save local configuration to {}", path.display()))?;
        Ok(())
    }

    pub fn delete(path: &Path) -> Result<()> {
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err).with_context(|| format!("Remove config file {}", path.display())),
        }
    }
}

pub fn expand_tilde(path: PathBuf) -> PathBuf {
    if let (Ok(relative), Some(home)) = (
        path.strip_prefix("~"),
        std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }),
    ) {
        PathBuf::from(home).join(relative)
    } else {
        path
    }
}

pub fn default_config_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("local-mlx-a2ui").join("config.json"));
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|s| !s.is_empty())?;
    if cfg!(target_os = "macos") {
        Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("local-mlx-a2ui")
                .join("config.json"),
        )
    } else {
        Some(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("local-mlx-a2ui")
                .join("config.json"),
        )
    }
}
