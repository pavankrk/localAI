use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::PathBuf,
};

pub const PRESETS: &[(&str, &str, &str)] = &[
    ("default", "Balanced", ""),
    (
        "concise",
        "Concise",
        "Be direct and concise. Prefer short answers, bullet points, and runnable examples over filler.",
    ),
    (
        "coder",
        "Rust & Code",
        "You are an expert systems and application engineer. Write clean, idiomatic, bug-free code with clear explanations and fenced code blocks.",
    ),
    (
        "reviewer",
        "Reviewer",
        "Review carefully for correctness, edge cases, performance, and clarity. Prioritize concrete issues and actionable fixes.",
    ),
    (
        "tutor",
        "Explainer",
        "Explain concepts step-by-step from first principles using clear analogies and concrete examples.",
    ),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileAttachment {
    pub name: String,
    pub content: String,
}

fn format_file_size(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn fence_for_content(content: &str) -> String {
    let mut max_run = 0usize;
    let mut run = 0usize;
    for ch in content.chars() {
        if ch == '`' {
            run += 1;
            max_run = max_run.max(run);
        } else {
            run = 0;
        }
    }
    "`".repeat(max_run.max(2) + 1)
}

pub fn format_file_blocks(files: &[FileAttachment]) -> String {
    let mut blocks = Vec::with_capacity(files.len());
    for file in files {
        let ext = file
            .name
            .rsplit_once('.')
            .map(|(_, e)| e)
            .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or("text");
        let fence = fence_for_content(&file.content);
        let body = file.content.trim_end_matches('\n');
        blocks.push(format!("File: `{}`\n{fence}{ext}\n{body}\n{fence}", file.name));
    }
    blocks.join("\n\n")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub author: String,
    pub role_label: String,
    pub content: String,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub files: Vec<FileAttachment>,
    pub meta: String,
    pub index: usize,
}

impl ChatTurn {
    pub fn display_content(&self) -> String {
        if self.images.is_empty() && self.files.is_empty() {
            return self.content.clone();
        }
        let mut sections = Vec::new();
        for (idx, url) in self.images.iter().enumerate() {
            sections.push(format!("![Attached image {}]({url})", idx + 1));
        }
        if !self.files.is_empty() {
            let summary = self
                .files
                .iter()
                .map(|f| format!("`{}` ({})", f.name, format_file_size(f.content.len())))
                .collect::<Vec<_>>()
                .join(", ");
            sections.push(format!("**Attached files:** {summary}"));
        }
        if !self.content.is_empty() {
            sections.push(self.content.clone());
        }
        sections.join("\n\n")
    }
}

fn default_top_p() -> f64 {
    1.0
}

fn default_repetition_penalty() -> f64 {
    1.0
}

fn default_thinking_mode() -> String {
    "auto".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub model: Option<String>,
    pub preset: String,
    pub system: String,
    pub tokens: u32,
    pub temperature: f64,
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f64,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default = "default_thinking_mode")]
    pub thinking_mode: String,
    #[serde(default)]
    pub last_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub last_completion_tokens: Option<u64>,
    pub messages: Vec<ChatTurn>,
}

impl ChatSession {
    fn new(id: String, model: Option<String>) -> Self {
        Self {
            id,
            title: "New chat".into(),
            model,
            preset: "default".into(),
            system: String::new(),
            tokens: 1024,
            temperature: 0.7,
            top_p: default_top_p(),
            repetition_penalty: default_repetition_penalty(),
            seed: None,
            thinking_mode: default_thinking_mode(),
            last_prompt_tokens: None,
            last_completion_tokens: None,
            messages: Vec::new(),
        }
    }

    pub fn has_exact_usage(&self) -> bool {
        self.last_prompt_tokens.is_some() || self.last_completion_tokens.is_some()
    }

    pub fn estimated_context_tokens(&self) -> u64 {
        if self.has_exact_usage() {
            return self.last_prompt_tokens.unwrap_or(0) + self.last_completion_tokens.unwrap_or(0);
        }
        let mut chars = self.system.trim().chars().count();
        for turn in &self.messages {
            chars += turn.content.chars().count();
            chars += turn.images.len() * 1024;
            chars += turn.files.iter().map(|f| f.content.chars().count()).sum::<usize>();
        }
        if chars == 0 {
            0
        } else {
            ((chars + 3) / 4) as u64
        }
    }

    pub fn display_option(&self) -> Value {
        let count = self.messages.len();
        let suffix = match count {
            0 => "empty".to_string(),
            1 => "1 msg".to_string(),
            n => format!("{n} msgs"),
        };
        json!({
            "label": format!("{} · {suffix}", self.title),
            "value": self.id,
        })
    }

    pub fn summary_json(&self) -> Value {
        json!({
            "id": self.id,
            "title": self.title,
            "message_count": self.messages.len(),
            "model": self.model,
        })
    }

    pub fn messages_json(&self) -> Value {
        Value::Array(
            self.messages
                .iter()
                .enumerate()
                .map(|(index, turn)| {
                    json!({
                        "role": turn.role,
                        "is_user": turn.role == "user",
                        "author": turn.author,
                        "role_label": turn.role_label,
                        "content": turn.content,
                        "display_content": turn.display_content(),
                        "meta": turn.meta,
                        "index": index,
                    })
                })
                .collect(),
        )
    }

    #[cfg(test)]
    pub fn api_messages(&self) -> Vec<Value> {
        self.api_messages_for(true)
    }

    pub fn api_messages_for(&self, allow_images: bool) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::with_capacity(self.messages.len() + 1);
        if !self.system.trim().is_empty() {
            out.push(json!({"role": "system", "content": self.system.trim()}));
        }
        for turn in &self.messages {
            let cleaned = if turn.role == "assistant" {
                strip_thinking(&turn.content)
            } else {
                turn.content.trim().to_owned()
            };
            if cleaned.is_empty() && turn.images.is_empty() && turn.files.is_empty() {
                continue;
            }
            let mut combined_text = if turn.files.is_empty() {
                cleaned
            } else {
                let blocks = format_file_blocks(&turn.files);
                if cleaned.is_empty() {
                    blocks
                } else {
                    format!("{blocks}\n\n{cleaned}")
                }
            };
            if !turn.images.is_empty() {
                if allow_images {
                    let mut parts = Vec::with_capacity(turn.images.len() + 1);
                    if !combined_text.is_empty() {
                        parts.push(json!({"type": "text", "text": combined_text}));
                    }
                    for url in &turn.images {
                        parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                    }
                    out.push(json!({"role": turn.role, "content": parts}));
                    continue;
                }
                let note = format!(
                    "[{} attached image(s) omitted — current model is text-only]",
                    turn.images.len()
                );
                combined_text = if combined_text.is_empty() {
                    note
                } else {
                    format!("{note}\n\n{combined_text}")
                };
            }
            // Merge consecutive plain-text turns (including file attachments and omitted images)
            // so strict templates (e.g. Gemma 4) always receive alternating user/assistant messages.
            if let Some(last) = out.last_mut() {
                if last["role"].as_str() == Some(&turn.role) {
                    if let Some(existing) = last["content"].as_str() {
                        let merged = format!("{existing}\n\n{combined_text}");
                        last["content"] = json!(merged);
                        continue;
                    }
                }
            }
            out.push(json!({"role": turn.role, "content": combined_text}));
        }
        out
    }

    pub fn can_regenerate(&self) -> bool {
        self.messages.iter().any(|turn| turn.role == "user")
    }

    pub fn to_markdown(&self) -> String {
        let mut out = format!("# {}\n\n", self.title);
        if let Some(model) = &self.model {
            out.push_str(&format!("- **Model:** `{model}`\n"));
        }
        let mut meta_parts = vec![
            format!("**Temperature:** `{:.1}`", self.temperature),
            format!("**Max tokens:** `{}`", self.tokens),
        ];
        if self.top_p < 1.0 {
            meta_parts.push(format!("**Top-p:** `{:.2}`", self.top_p));
        }
        if self.repetition_penalty > 1.0 {
            meta_parts.push(format!("**Repetition penalty:** `{:.2}`", self.repetition_penalty));
        }
        if let Some(seed) = self.seed {
            meta_parts.push(format!("**Seed:** `{seed}`"));
        }
        if self.thinking_mode != "auto" {
            meta_parts.push(format!("**Thinking:** `{}`", self.thinking_mode));
        }
        out.push_str(&format!("- {}\n\n---\n\n", meta_parts.join(" · ")));
        for turn in &self.messages {
            out.push_str(&format!("### {}\n\n", turn.author));
            if !turn.images.is_empty() {
                out.push_str(&format!("*({} attached image(s))*\n\n", turn.images.len()));
            }
            if !turn.files.is_empty() {
                let names = turn
                    .files
                    .iter()
                    .map(|f| format!("`{}`", f.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                out.push_str(&format!("*(Attached files: {names})*\n\n"));
            }
            out.push_str(&format!("{}\n\n", turn.content.trim()));
        }
        out
    }
}

#[derive(Serialize, Deserialize)]
struct PersistedStore {
    active_id: String,
    counter: usize,
    sessions: Vec<ChatSession>,
}

pub struct SessionStore {
    sessions: Vec<ChatSession>,
    active_id: String,
    counter: usize,
    storage_path: Option<PathBuf>,
}

impl SessionStore {
    pub fn new(default_model: Option<String>) -> Self {
        let initial = ChatSession::new("chat-1".into(), default_model);
        Self {
            active_id: initial.id.clone(),
            sessions: vec![initial],
            counter: 1,
            storage_path: None,
        }
    }

    pub fn load_or_new(storage_path: PathBuf, default_model: Option<String>) -> Self {
        if let Ok(raw) = fs::read_to_string(&storage_path) {
            if let Ok(data) = serde_json::from_str::<PersistedStore>(&raw) {
                if !data.sessions.is_empty() {
                    let active_id = if data.sessions.iter().any(|s| s.id == data.active_id) {
                        data.active_id
                    } else {
                        data.sessions[0].id.clone()
                    };
                    let counter = data.counter.max(data.sessions.len());
                    return Self {
                        sessions: data.sessions,
                        active_id,
                        counter,
                        storage_path: Some(storage_path),
                    };
                }
            }
        }
        let mut store = Self::new(default_model);
        store.storage_path = Some(storage_path);
        store.persist();
        store
    }

    fn persist(&self) {
        let Some(path) = &self.storage_path else {
            return;
        };
        let Some(parent) = path.parent() else {
            return;
        };
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create session directory {}: {err}", parent.display());
            return;
        }
        let snapshot = PersistedStore {
            active_id: self.active_id.clone(),
            counter: self.counter,
            sessions: self.sessions.clone(),
        };
        let Ok(bytes) = serde_json::to_vec(&snapshot) else {
            return;
        };
        match tempfile::NamedTempFile::new_in(parent) {
            Ok(mut tmp) => {
                if tmp.write_all(&bytes).is_ok() {
                    if let Err(err) = tmp.persist(path) {
                        eprintln!("Failed to persist sessions to {}: {err}", path.display());
                    }
                }
            }
            Err(err) => {
                eprintln!("Failed to write temp session file in {}: {err}", parent.display());
            }
        }
    }

    pub fn active(&self) -> &ChatSession {
        self.sessions
            .iter()
            .find(|session| session.id == self.active_id)
            .unwrap_or(&self.sessions[0])
    }

    pub fn active_mut(&mut self) -> &mut ChatSession {
        let index = self
            .sessions
            .iter()
            .position(|session| session.id == self.active_id)
            .unwrap_or(0);
        &mut self.sessions[index]
    }

    pub fn session_options(&self) -> Vec<Value> {
        self.sessions.iter().map(ChatSession::display_option).collect()
    }

    pub fn session_options_filtered(&self, query: &str) -> Vec<Value> {
        let needle = query.trim().to_lowercase();
        if needle.is_empty() {
            return self.session_options();
        }
        self.sessions
            .iter()
            .filter(|session| {
                session.id == self.active_id
                    || session.title.to_lowercase().contains(&needle)
                    || session
                        .messages
                        .iter()
                        .any(|turn| turn.content.to_lowercase().contains(&needle))
            })
            .map(ChatSession::display_option)
            .collect()
    }

    pub fn session_summaries_filtered(&self, query: &str) -> Vec<Value> {
        let needle = query.trim().to_lowercase();
        self.sessions
            .iter()
            .filter(|session| {
                needle.is_empty()
                    || session.id == self.active_id
                    || session.title.to_lowercase().contains(&needle)
                    || session
                        .messages
                        .iter()
                        .any(|turn| turn.content.to_lowercase().contains(&needle))
            })
            .map(ChatSession::summary_json)
            .collect()
    }

    pub fn selected_model(&self) -> Option<String> {
        self.active().model.clone()
    }

    pub fn set_model(&mut self, model: Option<String>) {
        self.active_mut().model = model;
        self.persist();
    }

    pub fn ensure_valid_model(&mut self, available: &[String]) {
        let fallback = available.first().cloned();
        let mut changed = false;
        for session in &mut self.sessions {
            if session
                .model
                .as_ref()
                .is_none_or(|name| !name.starts_with("ollama:") && !available.iter().any(|item| item == name))
            {
                session.model = fallback.clone();
                changed = true;
            }
        }
        if changed {
            self.persist();
        }
    }

    pub fn create_session(&mut self) -> String {
        let model = self.active().model.clone();
        self.counter += 1;
        let id = format!("chat-{}", self.counter);
        let session = ChatSession::new(id.clone(), model);
        self.sessions.insert(0, session);
        self.active_id = id.clone();
        self.persist();
        id
    }

    pub fn switch_session(&mut self, id: &str) -> bool {
        if self.sessions.iter().any(|session| session.id == id) {
            self.active_id = id.to_owned();
            self.persist();
            true
        } else {
            false
        }
    }

    pub fn delete_active(&mut self) {
        if self.sessions.len() <= 1 {
            self.clear_active();
            return;
        }
        let active_id = self.active_id.clone();
        self.sessions.retain(|session| session.id != active_id);
        self.active_id = self.sessions[0].id.clone();
        self.persist();
    }

    pub fn delete_session(&mut self, id: &str) {
        if !self.sessions.iter().any(|session| session.id == id) {
            return;
        }
        if self.sessions.len() <= 1 {
            self.clear_active();
            return;
        }
        self.sessions.retain(|session| session.id != id);
        if self.active_id == id {
            self.active_id = self.sessions[0].id.clone();
        }
        self.persist();
    }

    pub fn clear_active(&mut self) {
        let session = self.active_mut();
        session.messages.clear();
        session.title = "New chat".into();
        session.last_prompt_tokens = None;
        session.last_completion_tokens = None;
        self.persist();
    }

    pub fn rename_active(&mut self, title: &str) -> Option<String> {
        let collapsed = title.split_whitespace().collect::<Vec<_>>().join(" ");
        let clean: String = collapsed.chars().take(64).collect();
        if clean.is_empty() {
            return None;
        }
        self.active_mut().title = clean.clone();
        self.persist();
        Some(clean)
    }

    pub fn rename_session(&mut self, id: &str, title: &str) -> Option<()> {
        let collapsed = title.split_whitespace().collect::<Vec<_>>().join(" ");
        let clean: String = collapsed.chars().take(64).collect();
        if clean.is_empty() {
            return None;
        }
        let session = self.sessions.iter_mut().find(|session| session.id == id)?;
        session.title = clean;
        self.persist();
        Some(())
    }

    pub fn delete_turn(&mut self, index: usize) -> bool {
        let session = self.active_mut();
        if index >= session.messages.len() {
            return false;
        }
        session.messages.remove(index);
        for (i, turn) in session.messages.iter_mut().enumerate() {
            turn.index = i;
        }
        if session.messages.is_empty() {
            session.title = "New chat".into();
        } else if index == 0 {
            if let Some(first_user) = session.messages.iter().find(|t| t.role == "user") {
                session.title = derive_title(&first_user.content);
            }
        }
        session.last_prompt_tokens = None;
        session.last_completion_tokens = None;
        self.persist();
        true
    }

    pub fn apply_preset(&mut self, preset_id: &str) -> Option<&'static str> {
        let (_, _, prompt) = PRESETS.iter().find(|item| item.0 == preset_id)?;
        let session = self.active_mut();
        session.preset = preset_id.to_owned();
        session.system = (*prompt).to_owned();
        self.persist();
        Some(*prompt)
    }

    pub fn reset_params(&mut self) {
        let session = self.active_mut();
        session.preset = "default".into();
        session.system.clear();
        session.tokens = 1024;
        session.temperature = 0.7;
        session.top_p = default_top_p();
        session.repetition_penalty = default_repetition_penalty();
        session.seed = None;
        session.thinking_mode = default_thinking_mode();
        self.persist();
    }

    pub fn update_params(&mut self, system: Option<String>, tokens: Option<u32>, temperature: Option<f64>) {
        let session = self.active_mut();
        if let Some(sys) = system {
            session.system = sys;
        }
        if let Some(tok) = tokens {
            session.tokens = tok;
        }
        if let Some(temp) = temperature {
            session.temperature = (temp * 10.0).round() / 10.0;
        }
        self.persist();
    }

    pub fn update_advanced_params(
        &mut self,
        top_p: Option<f64>,
        repetition_penalty: Option<f64>,
        seed: Option<Option<i64>>,
        thinking_mode: Option<String>,
    ) {
        let session = self.active_mut();
        if let Some(tp) = top_p {
            session.top_p = (tp * 100.0).round() / 100.0;
        }
        if let Some(rp) = repetition_penalty {
            session.repetition_penalty = (rp * 100.0).round() / 100.0;
        }
        if let Some(next_seed) = seed {
            session.seed = next_seed;
        }
        if let Some(mode) = thinking_mode {
            if matches!(mode.as_str(), "auto" | "on" | "off") {
                session.thinking_mode = mode;
            }
        }
        self.persist();
    }

    #[cfg(test)]
    pub fn push_turn(&mut self, prompt: &str, model_name: &str) -> (String, usize) {
        self.push_turn_with_attachments(prompt, model_name, Vec::new(), Vec::new())
    }

    #[cfg(test)]
    pub fn push_turn_with_images(
        &mut self,
        prompt: &str,
        model_name: &str,
        images: Vec<String>,
    ) -> (String, usize) {
        self.push_turn_with_attachments(prompt, model_name, images, Vec::new())
    }

    pub fn push_turn_with_attachments(
        &mut self,
        prompt: &str,
        model_name: &str,
        images: Vec<String>,
        files: Vec<FileAttachment>,
    ) -> (String, usize) {
        let session = self.active_mut();
        if session.messages.is_empty() {
            session.title = if prompt.trim().is_empty() && !images.is_empty() {
                "Image prompt".into()
            } else if prompt.trim().is_empty() && !files.is_empty() {
                format!("File: {}", files[0].name)
            } else {
                derive_title(prompt)
            };
        }
        let user_index = session.messages.len();
        session.messages.push(ChatTurn {
            role: "user".into(),
            author: "You".into(),
            role_label: "User message".into(),
            content: prompt.to_owned(),
            images,
            files,
            meta: "Prompt".into(),
            index: user_index,
        });
        let assistant_index = session.messages.len();
        session.messages.push(ChatTurn {
            role: "assistant".into(),
            author: model_name.to_owned(),
            role_label: "Assistant message".into(),
            content: String::new(),
            images: Vec::new(),
            files: Vec::new(),
            meta: "Generating…".into(),
            index: assistant_index,
        });
        let id = session.id.clone();
        self.persist();
        (id, assistant_index)
    }

    pub fn edit_user_turn_for_resend(
        &mut self,
        index: usize,
        new_prompt: &str,
        model_name: &str,
        images: Vec<String>,
    ) -> Option<(String, usize)> {
        let session = self.active_mut();
        if index >= session.messages.len() || session.messages[index].role != "user" {
            return None;
        }
        let kept_images = if images.is_empty() {
            session.messages[index].images.clone()
        } else {
            images
        };
        let kept_files = session.messages[index].files.clone();
        session.messages.truncate(index);
        session.last_prompt_tokens = None;
        session.last_completion_tokens = None;
        if index == 0 {
            session.title = if new_prompt.trim().is_empty() && !kept_images.is_empty() {
                "Image prompt".into()
            } else if new_prompt.trim().is_empty() && !kept_files.is_empty() {
                format!("File: {}", kept_files[0].name)
            } else {
                derive_title(new_prompt)
            };
        }
        let user_index = session.messages.len();
        session.messages.push(ChatTurn {
            role: "user".into(),
            author: "You".into(),
            role_label: "User message".into(),
            content: new_prompt.to_owned(),
            images: kept_images,
            files: kept_files,
            meta: "Edited".into(),
            index: user_index,
        });
        let assistant_index = session.messages.len();
        session.messages.push(ChatTurn {
            role: "assistant".into(),
            author: model_name.to_owned(),
            role_label: "Assistant message".into(),
            content: String::new(),
            images: Vec::new(),
            files: Vec::new(),
            meta: "Generating…".into(),
            index: assistant_index,
        });
        let id = session.id.clone();
        self.persist();
        Some((id, assistant_index))
    }

    pub fn prepare_regenerate(&mut self, model_name: &str) -> Option<(String, usize)> {
        let session = self.active_mut();
        if session.messages.last().is_some_and(|turn| turn.role == "assistant") {
            session.messages.pop();
        }
        if !session.messages.last().is_some_and(|turn| turn.role == "user") {
            return None;
        }
        let assistant_index = session.messages.len();
        session.messages.push(ChatTurn {
            role: "assistant".into(),
            author: model_name.to_owned(),
            role_label: "Assistant message".into(),
            content: String::new(),
            images: Vec::new(),
            files: Vec::new(),
            meta: "Regenerating…".into(),
            index: assistant_index,
        });
        let id = session.id.clone();
        self.persist();
        Some((id, assistant_index))
    }

    pub fn record_turn_usage(
        &mut self,
        session_id: &str,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
    ) {
        if let Some(session) = self.sessions.iter_mut().find(|item| item.id == session_id) {
            if prompt_tokens.is_some() {
                session.last_prompt_tokens = prompt_tokens;
            }
            if completion_tokens.is_some() {
                session.last_completion_tokens = completion_tokens;
            }
        }
        self.persist();
    }

    pub fn finish_turn(&mut self, session_id: &str, assistant_index: usize, content: String, meta: String) {
        if let Some(session) = self.sessions.iter_mut().find(|item| item.id == session_id) {
            if let Some(turn) = session.messages.get_mut(assistant_index) {
                turn.content = content;
                turn.meta = meta;
            }
        }
        self.persist();
    }

    pub fn abort_empty_turn(&mut self, session_id: &str, assistant_index: usize, partial: String, meta: String) {
        if let Some(session) = self.sessions.iter_mut().find(|item| item.id == session_id) {
            if assistant_index < session.messages.len() {
                if partial.trim().is_empty() {
                    session.messages.remove(assistant_index);
                } else if let Some(turn) = session.messages.get_mut(assistant_index) {
                    turn.content = partial;
                    turn.meta = meta;
                }
            }
        }
        self.persist();
    }
}

pub fn derive_title(prompt: &str) -> String {
    let single_line = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars();
    let short: String = chars.by_ref().take(38).collect();
    if chars.next().is_some() {
        format!("{short}…")
    } else if short.is_empty() {
        "New chat".into()
    } else {
        short
    }
}

fn normalize_harmony(text: &str) -> String {
    if !text.contains("<|") {
        return text.to_owned();
    }
    let mut rest = text;
    let mut out = String::new();
    let mut in_reasoning = false;
    while let Some(idx) = rest.find("<|") {
        let before = &rest[..idx];
        if !in_reasoning {
            out.push_str(before);
        }
        let after_open = &rest[idx..];
        let Some(end) = after_open.find("|>") else {
            if !in_reasoning {
                out.push_str(after_open);
            }
            rest = "";
            break;
        };
        let tag = &after_open[..end + 2];
        rest = &after_open[end + 2..];
        match tag {
            "<|channel|>" => {
                if let Some(msg_pos) = rest.find("<|message|>") {
                    let chan_raw = &rest[..msg_pos];
                    let chan_end = chan_raw.find('<').unwrap_or(chan_raw.len());
                    let channel = chan_raw[..chan_end].trim().to_ascii_lowercase();
                    rest = &rest[msg_pos + "<|message|>".len()..];
                    in_reasoning = channel == "analysis" || channel == "commentary";
                } else {
                    rest = "";
                    break;
                }
            }
            "<|start|>" => {
                if let Some(next_tag) = rest.find("<|") {
                    rest = &rest[next_tag..];
                } else {
                    rest = "";
                    break;
                }
            }
            "<|constrain|>" => {
                if let Some(next_tag) = rest.find("<|") {
                    rest = &rest[next_tag..];
                } else {
                    rest = "";
                    break;
                }
            }
            "<|end|>" | "<|return|>" | "<|call|>" => {
                in_reasoning = false;
            }
            "<|message|>" => {}
            _ => {
                if !in_reasoning {
                    out.push_str(tag);
                }
            }
        }
    }
    if !in_reasoning {
        out.push_str(rest);
    }
    out
}

pub fn strip_thinking(text: &str) -> String {
    let normalized = normalize_harmony(text);
    let mut rest = normalized.as_str();
    let mut out = String::new();
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}
