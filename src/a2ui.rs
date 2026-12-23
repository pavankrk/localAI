use crate::{
    models::{self, ModelInfo},
    sessions::{ChatSession, PRESETS},
    ApiError, App,
};
use axum::{extract::State, Json};
use serde_json::{json, Map, Value};
use std::sync::Arc;

pub const CATALOG_ID: &str = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json";
pub const LOCAL_AI_CATALOG_ID: &str = "https://localai.dev/a2ui/v1/catalog.json";
const VERSION: &str = "1.0";

// Clean 24x24 Material SVG path data so A2UI Icon components work 100% offline.
const ICON_ADD: &str = "M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z";
const ICON_REFRESH: &str = "M17.65 6.35A7.958 7.958 0 0012 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0112 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z";
const ICON_THEME: &str = "M12 3a9 9 0 109 9c0-.46-.04-.92-.1-1.36a5.389 5.389 0 01-4.4 2.26 5.403 5.403 0 01-3.14-9.8c-.44-.06-.9-.1-1.36-.1z";

pub fn path(pointer: &str) -> Value {
    json!({"@path": pointer})
}

pub fn not_check(pointer: &str) -> Value {
    json!([{
        "condition": {
            "@call": "not",
            "args": { "value": path(pointer) }
        }
    }])
}

pub fn truthy_check(pointer: &str) -> Value {
    json!([{ "condition": path(pointer) }])
}

pub fn update_data(surface_id: &str, pointer: &str, value: Value) -> Value {
    json!({
        "version": VERSION,
        "updateDataModel": {
            "surfaceId": surface_id,
            "path": pointer,
            "value": value
        }
    })
}

pub fn update_components(surface_id: &str, components: Vec<Value>) -> Value {
    json!({
        "version": VERSION,
        "updateComponents": {
            "surfaceId": surface_id,
            "components": components
        }
    })
}

fn create_surface_with_catalog(
    surface_id: &str,
    catalog_id: &str,
    components: Vec<Value>,
    data_model: Value,
) -> Value {
    json!({
        "version": VERSION,
        "createSurface": {
            "surfaceId": surface_id,
            "catalogId": catalog_id,
            "components": components,
            "dataModel": data_model
        }
    })
}

fn create_surface(surface_id: &str, components: Vec<Value>, data_model: Value) -> Value {
    create_surface_with_catalog(surface_id, CATALOG_ID, components, data_model)
}

pub fn model_picker_items(infos: &[ModelInfo]) -> Vec<Value> {
    infos
        .iter()
        .map(|info| {
            let mut item = json!({
                "name": info.name,
                "backend": info.backend,
                "kind": info.kind,
                "quantization_label": info.quantization_bits.map(|b| format!("{b}-bit")).unwrap_or_default(),
            });
            if info.backend == "ollama" {
                item["ollama_name"] = json!(info.name.strip_prefix("ollama:").unwrap_or(&info.name));
            }
            item
        })
        .collect()
}

pub fn selected_model_empty_meta(
    selected: Option<&str>,
    infos: &[ModelInfo],
    host_ram: Option<u64>,
) -> (String, String, String) {
    let Some(name) = selected else {
        return (String::new(), String::new(), String::new());
    };
    let info = infos.iter().find(|i| i.name == name);
    let display = if let Some(tag) = name.strip_prefix("ollama:") {
        tag.to_owned()
    } else {
        name.to_owned()
    };
    let Some(info) = info else {
        return (display, String::new(), String::new());
    };
    let provider = match info.backend {
        "ollama" => "Ollama",
        "hf_vlm_server" => "HF",
        _ => "MLX",
    };
    let label = format!("{display} · {provider}");
    let fit = if info.size_bytes > 0 {
        let (ram_fit, ram_fit_label) = models::classify_ram_fit(info.size_bytes, host_ram);
        if ram_fit == "unknown" {
            String::new()
        } else {
            ram_fit_label
        }
    } else {
        String::new()
    };
    (label, fit, info.kind.to_owned())
}

fn text(id: &str, value: Value, variant: &str) -> Value {
    json!({"id": id, "component": "Text", "text": value, "variant": variant})
}

fn text_field(id: &str, label: &str, placeholder: &str, variant: &str) -> Value {
    json!({
        "id": id,
        "component": "TextField",
        "label": label,
        "placeholder": placeholder,
        "variant": variant,
        "value": path(&format!("/{id}"))
    })
}

fn choice_picker(
    id: &str,
    label: &str,
    options: Vec<Value>,
    display_style: &str,
    filterable: bool,
) -> Value {
    json!({
        "id": id,
        "component": "ChoicePicker",
        "label": label,
        "options": options,
        "value": path(&format!("/{id}")),
        "displayStyle": display_style,
        "filterable": filterable
    })
}

fn slider(id: &str, label: &str, min: f64, max: f64, steps: u32) -> Value {
    json!({
        "id": id,
        "component": "Slider",
        "label": label,
        "min": min,
        "max": max,
        "steps": steps,
        "value": path(&format!("/{id}"))
    })
}

fn divider(id: &str) -> Value {
    json!({"id": id, "component": "Divider", "axis": "horizontal"})
}

fn icon_svg(id: &str, svg_path: &str) -> Value {
    json!({"id": id, "component": "Icon", "name": {"svgPath": svg_path}})
}

fn row(id: &str, children: &[&str], justify: &str, align: &str) -> Value {
    json!({
        "id": id,
        "component": "Row",
        "children": children,
        "justify": justify,
        "align": align
    })
}

fn column(id: &str, children: &[&str]) -> Value {
    json!({"id": id, "component": "Column", "children": children})
}

fn card(id: &str, child: &str, a11y_label: Option<Value>) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(id));
    obj.insert("component".into(), json!("Card"));
    obj.insert("child".into(), json!(child));
    if let Some(label) = a11y_label {
        obj.insert("@accessibility".into(), json!({"label": label}));
    }
    Value::Object(obj)
}

fn push_button(
    components: &mut Vec<Value>,
    id: &str,
    label: &str,
    variant: &str,
    action_name: &str,
    context: Map<String, Value>,
    checks: Option<Value>,
) {
    let label_id = format!("{id}_label");
    components.push(text(&label_id, json!(label), "body"));
    let mut btn = Map::new();
    btn.insert("id".into(), json!(id));
    btn.insert("component".into(), json!("Button"));
    btn.insert("child".into(), json!(label_id));
    btn.insert("variant".into(), json!(variant));
    btn.insert("action".into(), json!({"event": {"name": action_name, "context": context}}));
    if let Some(rules) = checks {
        btn.insert("@checks".into(), rules);
    }
    components.push(Value::Object(btn));
}

fn push_icon_button(
    components: &mut Vec<Value>,
    id: &str,
    icon_path: &str,
    label: &str,
    variant: &str,
    action_name: &str,
    context: Map<String, Value>,
    checks: Option<Value>,
) {
    let icon_id = format!("{id}_icon");
    let text_id = format!("{id}_text");
    let inner_id = format!("{id}_inner");
    components.push(icon_svg(&icon_id, icon_path));
    components.push(text(&text_id, json!(label), "body"));
    components.push(row(&inner_id, &[&icon_id, &text_id], "center", "center"));
    let mut btn = Map::new();
    btn.insert("id".into(), json!(id));
    btn.insert("component".into(), json!("Button"));
    btn.insert("child".into(), json!(inner_id));
    btn.insert("variant".into(), json!(variant));
    btn.insert("action".into(), json!({"event": {"name": action_name, "context": context}}));
    if let Some(rules) = checks {
        btn.insert("@checks".into(), rules);
    }
    components.push(Value::Object(btn));
}

fn ctx_paths(keys: &[&str]) -> Map<String, Value> {
    keys.iter()
        .map(|&key| (key.to_owned(), path(&format!("/{key}"))))
        .collect()
}

pub fn format_runtime_status(
    selected: Option<&str>,
    loaded: Option<&str>,
    loading: Option<&str>,
    active: Option<&str>,
    memory_bytes: Option<u64>,
    warning: &str,
) -> String {
    let mut lines = Vec::new();
    let ram = memory_bytes.map(|b| format!(" · RAM {}", models::format_bytes(b))).unwrap_or_default();
    if let Some(loading_name) = loading {
        lines.push(format!("Loading into memory · {loading_name}…"));
    } else if let Some(active_name) = active {
        lines.push(format!("Generating · {active_name}{ram}"));
    } else if let Some(loaded_name) = loaded {
        lines.push(format!("Loaded in memory · {loaded_name}{ram}"));
    } else if let Some(selected_name) = selected {
        lines.push(format!("Selected (not loaded yet) · {selected_name}"));
    } else {
        lines.push("No model selected. Pick or download an MLX checkpoint.".into());
    }
    if !warning.is_empty() {
        lines.push(warning.to_owned());
    }
    lines.join("\n")
}

pub fn format_header_pill(
    selected: Option<&str>,
    loaded: Option<&str>,
    loading: Option<&str>,
    active: Option<&str>,
    memory_bytes: Option<u64>,
) -> String {
    let ram = memory_bytes.map(|b| format!(" · {}", models::format_bytes(b))).unwrap_or_default();
    if let Some(name) = loading {
        format!("Loading · {name}…")
    } else if let Some(name) = active {
        format!("Streaming · {name}{ram}")
    } else if let Some(name) = loaded {
        format!("Loaded · {name}{ram}")
    } else if let Some(name) = selected {
        format!("Selected · {name}")
    } else {
        "No model selected".into()
    }
}

pub fn format_context_meter(
    session: &ChatSession,
    max_context_tokens: Option<u64>,
    memory_bytes: Option<u64>,
) -> String {
    let used = session.estimated_context_tokens();
    let prefix = if used > 0 && !session.has_exact_usage() { "~" } else { "" };
    let mut parts = Vec::new();
    match max_context_tokens {
        Some(max_ctx) if max_ctx > 0 => {
            let pct = ((used as f64 / max_ctx as f64) * 100.0).round().clamp(0.0, 999.0) as u64;
            parts.push(format!(
                "Context: {prefix}{used} / {} tok ({pct}%)",
                models::format_tokens_short(max_ctx)
            ));
        }
        _ => {
            parts.push(format!("Context: {prefix}{used} tok"));
        }
    }
    if let Some(bytes) = memory_bytes {
        parts.push(format!("MLX RAM: {}", models::format_bytes(bytes)));
    }
    parts.join(" · ")
}

pub fn format_download_status(download: &Value) -> String {
    match download["status"].as_str() {
        Some("downloading") => {
            let model = download["model"].as_str().unwrap_or("model");
            let bytes = download["downloaded_bytes"].as_u64().unwrap_or(0);
            format!("Downloading {model} · {}", models::format_bytes(bytes))
        }
        Some("completed") => {
            let model = download["model"].as_str().unwrap_or("model");
            format!("Installed {model}.")
        }
        Some("error") => download["error"]
            .as_str()
            .unwrap_or("Download failed.")
            .to_owned(),
        _ => String::new(),
    }
}

pub fn session_header_text(session: &ChatSession) -> String {
    match &session.model {
        Some(model) => format!("**{}** · `{model}`", session.title),
        None => format!("**{}** · Select a model in the sidebar", session.title),
    }
}

pub fn build_header_surface(
    mode_label: &str,
    pill: String,
    banner: String,
) -> Value {
    let mut components = vec![
        text("brand_sub", json!(mode_label), "caption"),
        text("status_pill", path("/status_pill"), "caption"),
        text("banner_note", path("/banner"), "caption"),
        column("status_col", &["status_pill", "banner_note"]),
    ];
    push_icon_button(
        &mut components,
        "toggle_theme",
        ICON_THEME,
        "Theme",
        "default",
        "toggle_theme",
        Map::new(),
        None,
    );
    components.push(row("header_right", &["status_col", "toggle_theme"], "end", "center"));
    components.push(row("root", &["brand_sub", "header_right"], "spaceBetween", "center"));

    create_surface(
        "header",
        components,
        json!({
            "status_pill": pill,
            "banner": banner
        }),
    )
}

pub fn build_models_components(
    infos: &[ModelInfo],
    remote: bool,
    is_workspace: bool,
    session_options: Vec<Value>,
) -> Vec<Value> {
    let installed_options: Vec<Value> = infos
        .iter()
        .map(|info| json!({"label": info.display_label(), "value": info.name}))
        .collect();

    let mut components = vec![
        choice_picker("model", "Installed models", installed_options, "checkbox", true),
        text("models_hint", path("/models_hint"), "caption"),
    ];

    if remote {
        push_button(
            &mut components,
            "select",
            "Use model",
            "primary",
            "select",
            ctx_paths(&["model"]),
            None,
        );
    } else {
        push_button(
            &mut components,
            "load",
            "Load model",
            "primary",
            "load",
            ctx_paths(&["model"]),
            Some(not_check("/generating")),
        );
    }
    push_icon_button(
        &mut components,
        "refresh",
        ICON_REFRESH,
        "Refresh",
        "default",
        "refresh",
        Map::new(),
        None,
    );
    if !remote {
        push_button(
            &mut components,
            "unload",
            "Unload",
            "default",
            "unload",
            Map::new(),
            Some(truthy_check("/has_loaded_model")),
        );
    }

    let action_row_children: Vec<&str> = if remote {
        vec!["select", "refresh"]
    } else {
        vec!["load", "refresh", "unload"]
    };
    components.push(row("selection_actions", &action_row_children, "start", "center"));

    components.push(text("runtime_title", json!("**Runtime Status**"), "body"));
    components.push(text("runtime_status", path("/runtime_status"), "caption"));
    components.push(text("model_action", path("/model_action"), "caption"));
    components.push(column("runtime_card_body", &["runtime_title", "runtime_status", "model_action"]));
    components.push(card("runtime_card", "runtime_card_body", Some(json!("Runtime status"))));

    let mut models_tab_children = vec!["model", "models_hint", "selection_actions", "runtime_card"];

    if !remote {
        let catalog: Vec<Value> = models::CATALOG
            .iter()
            .filter(|item| !infos.iter().any(|info| info.name == item.0))
            .map(|&(name, label, _)| json!({"label": label, "value": name}))
            .collect();
        components.push(divider("download_divider"));
        components.push(choice_picker("download_model", "Download catalog", catalog, "checkbox", false));
        components.push(text_field(
            "custom_download_repo",
            "Custom HF repo (optional)",
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "shortText",
        ));
        components.push(text_field(
            "hf_token",
            "Hugging Face login token",
            "Paste hf_… token",
            "obscured",
        ));
        components.push(text("hf_token_status", path("/hf_token_status"), "caption"));
        push_button(
            &mut components,
            "hf_login",
            "Verify & Sign in",
            "default",
            "hf_login",
            ctx_paths(&["hf_token"]),
            None,
        );
        push_button(
            &mut components,
            "clear_hf_token",
            "Sign out",
            "default",
            "clear_hf_token",
            Map::new(),
            Some(truthy_check("/has_hf_token")),
        );
        components.push(row("hf_auth_actions", &["hf_login", "clear_hf_token"], "start", "center"));
        push_button(
            &mut components,
            "download",
            "Download checkpoint",
            "primary",
            "download",
            ctx_paths(&["download_model", "custom_download_repo", "hf_token"]),
            None,
        );
        components.push(text("download_status", path("/download_status"), "caption"));
        models_tab_children.extend([
            "download_divider",
            "download_model",
            "custom_download_repo",
            "hf_token",
            "hf_token_status",
            "hf_auth_actions",
            "download",
            "download_status",
        ]);
    }

    components.push(column("models_tab_col", &models_tab_children));

    if is_workspace {
        components.push(column("root", &["models_tab_col"]));
        return components;
    }

    // Chats tab
    push_icon_button(
        &mut components,
        "new_chat",
        ICON_ADD,
        "New chat",
        "primary",
        "new_chat",
        Map::new(),
        Some(not_check("/generating")),
    );
    push_button(
        &mut components,
        "delete_chat",
        "Delete",
        "default",
        "delete_chat",
        Map::new(),
        Some(not_check("/generating")),
    );
    components.push(row("chat_list_actions", &["new_chat", "delete_chat"], "start", "center"));
    components.push(text_field(
        "chat_search",
        "Search chats",
        "Filter by title or message…",
        "shortText",
    ));
    components.push(choice_picker(
        "session_id",
        "Conversations",
        session_options,
        "checkbox",
        false,
    ));
    components.push(text_field(
        "chat_title_input",
        "Rename active chat",
        "Conversation title…",
        "shortText",
    ));
    push_button(
        &mut components,
        "rename_chat",
        "Rename",
        "default",
        "rename_chat",
        ctx_paths(&["chat_title_input"]),
        Some(not_check("/generating")),
    );
    components.push(row("rename_chat_row", &["chat_title_input", "rename_chat"], "start", "end"));
    components.push(column(
        "chats_tab_col",
        &["chat_list_actions", "chat_search", "session_id", "rename_chat_row"],
    ));

    // Tune / Parameters tab
    let preset_options: Vec<Value> = PRESETS
        .iter()
        .map(|&(id, label, _)| json!({"label": label, "value": id}))
        .collect();
    components.push(choice_picker(
        "preset",
        "Assistant style",
        preset_options,
        "chips",
        false,
    ));
    components.push(text_field(
        "system",
        "System prompt",
        "Optional instructions for how the model should respond…",
        "longText",
    ));
    components.push(slider("temperature", "Temperature", 0.0, 2.0, 20));
    components.push(slider("tokens", "Max tokens", 128.0, 8192.0, 63));
    components.push(slider("top_p", "Top-p (nucleus sampling)", 0.1, 1.0, 18));
    components.push(slider("repetition_penalty", "Repetition penalty", 1.0, 1.5, 10));
    components.push(text_field(
        "seed",
        "Seed (optional)",
        "Blank for random, or e.g. 42",
        "shortText",
    ));
    components.push(choice_picker(
        "thinking_mode",
        "Reasoning / thinking mode",
        vec![
            json!({"label": "Auto", "value": "auto"}),
            json!({"label": "On", "value": "on"}),
            json!({"label": "Off", "value": "off"}),
        ],
        "chips",
        false,
    ));
    push_button(
        &mut components,
        "apply_params",
        "Save tuning",
        "primary",
        "update_params",
        ctx_paths(&[
            "system",
            "tokens",
            "temperature",
            "top_p",
            "repetition_penalty",
            "seed",
            "thinking_mode",
        ]),
        None,
    );
    push_button(
        &mut components,
        "reset_params",
        "Reset defaults",
        "default",
        "reset_params",
        Map::new(),
        None,
    );
    components.push(row("tune_actions", &["apply_params", "reset_params"], "start", "center"));
    components.push(text("tune_note", path("/tune_note"), "caption"));
    components.push(column(
        "tune_tab_col",
        &[
            "preset",
            "system",
            "temperature",
            "tokens",
            "top_p",
            "repetition_penalty",
            "seed",
            "thinking_mode",
            "tune_actions",
            "tune_note",
        ],
    ));

    components.push(json!({
        "id": "sidebar_tabs",
        "component": "Tabs",
        "tabs": [
            {"title": "Models", "child": "models_tab_col"},
            {"title": "Chats", "child": "chats_tab_col"},
            {"title": "Tune", "child": "tune_tab_col"}
        ]
    }));
    components.push(column("root", &["sidebar_tabs"]));
    components
}

pub fn build_chat_header_surface(data_model: Value) -> Value {
    let components = vec![json!({
        "id": "root",
        "component": "LocalTopbar",
        "selectedModel": path("/selected_model"),
        "loadedModel": path("/loaded_model"),
        "loadingModel": path("/loading_model"),
        "activeModel": path("/active_model"),
        "memoryBytes": path("/memory_bytes"),
        "models": path("/models"),
        "remote": path("/remote"),
        "generating": path("/generating"),
        "hasMessages": path("/has_messages"),
        "contextMeter": path("/context_meter"),
        "modelDir": path("/model_dir"),
        "activeTab": path("/active_tab"),
        "sidebarCollapsed": path("/sidebar_collapsed")
    })];
    create_surface_with_catalog("header", LOCAL_AI_CATALOG_ID, components, data_model)
}

pub fn build_chat_models_components() -> Vec<Value> {
    vec![
        json!({
            "id": "chat_history",
            "component": "LocalChatHistory",
            "sessions": path("/sessions"),
            "activeSessionId": path("/session_id"),
            "searchQuery": path("/chat_search"),
            "generating": path("/generating")
        }),
        json!({
            "id": "sidebar_footer",
            "component": "LocalSidebarFooter",
            "hostMemoryBytes": path("/host_memory_bytes"),
            "loadedModel": path("/loaded_model"),
            "loadingModel": path("/loading_model"),
            "activeModel": path("/active_model"),
            "memoryBytes": path("/memory_bytes")
        }),
        column("root", &["chat_history", "sidebar_footer"]),
    ]
}

pub fn build_chat_surface(
    session: &ChatSession,
    max_context_tokens: Option<u64>,
    memory_bytes: Option<u64>,
    selected_model_label: &str,
    selected_model_fit: &str,
    selected_model_kind: &str,
) -> Value {
    let mut components = vec![
        // Empty state (hidden when messages exist)
        json!({
            "id": "chat_empty",
            "component": "LocalChatEmpty",
            "messages": path("/messages"),
            "modelLabel": path("/selected_model_label"),
            "modelFit": path("/selected_model_fit")
        }),
        // Conversation transcript rendered natively via A2UI List + Card template
        text("msg_author", path("author"), "caption"),
        text("msg_meta", path("meta"), "caption"),
    ];
    let mut copy_ctx = Map::new();
    copy_ctx.insert("content".into(), path("content"));
    push_button(
        &mut components,
        "msg_copy",
        "Copy",
        "borderless",
        "copy_message",
        copy_ctx,
        None,
    );
    let mut edit_ctx = Map::new();
    edit_ctx.insert("index".into(), path("index"));
    edit_ctx.insert("content".into(), path("content"));
    let edit_checks = json!([
        { "condition": path("is_user") },
        { "condition": { "@call": "not", "args": { "value": path("/generating") } } }
    ]);
    push_button(
        &mut components,
        "msg_edit",
        "Edit",
        "borderless",
        "edit_message",
        edit_ctx,
        Some(edit_checks),
    );
    let mut delete_ctx = Map::new();
    delete_ctx.insert("index".into(), path("index"));
    push_button(
        &mut components,
        "msg_delete",
        "Delete",
        "borderless",
        "delete_message",
        delete_ctx,
        Some(not_check("/generating")),
    );
    components.push(row(
        "msg_meta_row",
        &["msg_meta", "msg_copy", "msg_edit", "msg_delete"],
        "end",
        "center",
    ));
    components.push(row(
        "msg_header",
        &["msg_author", "msg_meta_row"],
        "spaceBetween",
        "center",
    ));
    components.push(text("msg_body", path("display_content"), "body"));
    components.push(column("msg_col", &["msg_header", "msg_body"]));
    components.push(card("msg_card", "msg_col", Some(path("role_label"))));
    components.push(json!({
        "id": "message_list",
        "component": "List",
        "direction": "vertical",
        "children": {
            "path": "/messages",
            "componentId": "msg_card"
        },
        "@accessibility": {
            "label": "Conversation messages"
        }
    }));

    // Custom A2UI pill composer
    components.push(json!({
        "id": "chat_composer",
        "component": "LocalChatComposer",
        "generating": path("/generating"),
        "canRegenerate": path("/can_regenerate"),
        "activity": path("/activity"),
        "thinkingMode": path("/thinking_mode"),
        "selectedModelKind": path("/selected_model_kind"),
        "attachments": path("/attachments"),
        "voiceSupported": path("/voice_supported"),
        "voiceActive": path("/voice_active")
    }));

    components.push(column(
        "root",
        &["chat_empty", "message_list", "chat_composer"],
    ));

    create_surface_with_catalog(
        "chat",
        LOCAL_AI_CATALOG_ID,
        components,
        json!({
            "session_header": session_header_text(session),
            "context_meter": format_context_meter(session, max_context_tokens, memory_bytes),
            "messages": session.messages_json(),
            "prompt": "",
            "generating": false,
            "can_regenerate": session.can_regenerate(),
            "activity": "Ready · Enter to send · Shift+Enter for newline",
            "thinking_mode": session.thinking_mode,
            "selected_model_label": selected_model_label,
            "selected_model_fit": selected_model_fit,
            "selected_model_kind": selected_model_kind,
            "attachments": {
                "images": [],
                "files": [],
                "error": ""
            },
            "voice_supported": false,
            "voice_active": false
        }),
    )
}

pub fn build_workspace_surface() -> Value {
    let mut components = vec![
        text_field("source", "File contents", "Open a file to edit…", "longText"),
        text_field("instruction", "Request", "Describe the analysis or edit you want…", "longText"),
        text_field("edit_tokens", "Max tokens (optional)", "Default 2048 / 4096", "number"),
    ];
    push_button(&mut components, "save", "Save file", "primary", "save", ctx_paths(&["source"]), None);
    push_button(
        &mut components,
        "analyze",
        "Analyze",
        "default",
        "analyze",
        ctx_paths(&["source", "instruction", "edit_tokens"]),
        Some(not_check("/generating")),
    );
    push_button(
        &mut components,
        "propose",
        "Propose edit",
        "default",
        "propose",
        ctx_paths(&["source", "instruction", "edit_tokens"]),
        Some(not_check("/generating")),
    );
    push_button(&mut components, "apply", "Use proposal", "default", "apply", ctx_paths(&["source"]), None);
    push_button(
        &mut components,
        "stop",
        "Stop",
        "default",
        "stop",
        Map::new(),
        Some(truthy_check("/generating")),
    );
    components.push(row("workspace_actions", &["save", "analyze", "propose", "apply", "stop"], "start", "center"));
    components.push(text("activity", path("/activity"), "caption"));
    components.push(column(
        "root",
        &["source", "instruction", "edit_tokens", "workspace_actions", "activity"],
    ));

    create_surface(
        "workspace",
        components,
        json!({
            "source": "",
            "instruction": "",
            "edit_tokens": "",
            "generating": false,
            "activity": ""
        }),
    )
}

pub async fn surface(State(app): State<Arc<App>>) -> Result<Json<Vec<Value>>, ApiError> {
    let (infos, warning) = app.model_infos().await;
    let names: Vec<String> = infos.iter().map(|info| info.name.clone()).collect();

    let chat_search = app.chat_search.lock().unwrap().clone();
    let (selected, session_options, session_summaries, session_snapshot) = {
        let mut sessions = app.sessions.lock().unwrap();
        sessions.ensure_valid_model(&names);
        (
            sessions.selected_model(),
            sessions.session_options(),
            sessions.session_summaries_filtered(&chat_search),
            sessions.active().clone(),
        )
    };

    let loaded = app.loaded.lock().unwrap().clone();
    let loading = app.loading.lock().unwrap().clone();
    let active = app.active.lock().unwrap().clone();
    let download = app.download.lock().unwrap().clone();
    let memory_bytes = app.runtime_memory_bytes();
    let host_ram = models::host_total_memory_bytes();
    let selected_max_ctx = selected
        .as_deref()
        .and_then(|name| infos.iter().find(|info| info.name == name))
        .and_then(|info| info.max_context_tokens);
    let is_workspace = app.project.is_some();
    let model_dir_str = if app.remote.is_some() {
        String::new()
    } else {
        app.model_dir().display().to_string()
    };

    let mode_label = if is_workspace {
        "Rust Backend · Google A2UI 1.0 Workspace"
    } else if app.remote.is_some() {
        "Rust Backend · Remote MLX · Google A2UI 1.0"
    } else {
        "Rust Backend · Apple Silicon MLX · Google A2UI 1.0"
    };

    let status_pill = format_header_pill(
        selected.as_deref(),
        loaded.as_deref(),
        loading.as_deref(),
        active.as_deref(),
        memory_bytes,
    );
    let banner = if warning.is_empty() {
        format!("{} model(s) discovered", infos.len())
    } else {
        warning.clone()
    };

    let header = if is_workspace {
        build_header_surface(mode_label, status_pill, banner)
    } else {
        build_chat_header_surface(json!({
            "status_pill": status_pill,
            "banner": banner,
            "selected_model": selected.as_deref().unwrap_or(""),
            "loaded_model": loaded.as_deref().unwrap_or(""),
            "loading_model": loading.as_deref().unwrap_or(""),
            "active_model": active.as_deref().unwrap_or(""),
            "memory_bytes": memory_bytes.unwrap_or(0),
            "models": model_picker_items(&infos),
            "remote": app.remote.is_some(),
            "generating": active.is_some() || loading.is_some(),
            "has_messages": !session_snapshot.messages.is_empty(),
            "context_meter": format_context_meter(&session_snapshot, selected_max_ctx, memory_bytes),
            "model_dir": model_dir_str,
            "active_tab": "chat",
            "sidebar_collapsed": false
        }))
    };

    let (models_catalog_id, models_components) = if is_workspace {
        (
            CATALOG_ID,
            build_models_components(&infos, app.remote.is_some(), true, session_options),
        )
    } else {
        (LOCAL_AI_CATALOG_ID, build_chat_models_components())
    };

    let models_hint = if infos.is_empty() {
        "No Safetensors checkpoints found yet. Download one below or click Refresh.".to_owned()
    } else {
        format!("{} installed in {}", infos.len(), app.model_dir().display())
    };

    let models_surface = create_surface_with_catalog(
        "models",
        models_catalog_id,
        models_components,
        json!({
            "model": selected.iter().collect::<Vec<_>>(),
            "models_hint": models_hint,
            "download_model": [],
            "custom_download_repo": "",
            "hf_token": "",
            "has_hf_token": app.has_saved_hf_auth(),
            "hf_token_status": app.hf_token_status_text(),
            "download_status": format_download_status(&download),
            "runtime_status": format_runtime_status(
                selected.as_deref(),
                loaded.as_deref(),
                loading.as_deref(),
                active.as_deref(),
                memory_bytes,
                &warning,
            ),
            "model_action": "",
            "has_loaded_model": loaded.is_some(),
            "loaded_model": loaded.as_deref().unwrap_or(""),
            "loading_model": loading.as_deref().unwrap_or(""),
            "active_model": active.as_deref().unwrap_or(""),
            "memory_bytes": memory_bytes.unwrap_or(0),
            "host_memory_bytes": host_ram.unwrap_or(0),
            "generating": active.is_some() || loading.is_some(),
            "warning": warning,
            "chat_search": chat_search,
            "chat_title_input": session_snapshot.title,
            "session_id": [session_snapshot.id],
            "sessions": session_summaries,
            "preset": [session_snapshot.preset],
            "system": session_snapshot.system,
            "tokens": session_snapshot.tokens,
            "temperature": session_snapshot.temperature,
            "top_p": session_snapshot.top_p,
            "repetition_penalty": session_snapshot.repetition_penalty,
            "seed": session_snapshot.seed.map(|s| s.to_string()).unwrap_or_default(),
            "thinking_mode": [session_snapshot.thinking_mode],
            "tune_note": "Settings apply to the active conversation."
        }),
    );

    let work_surface = if is_workspace {
        build_workspace_surface()
    } else {
        let (sel_label, sel_fit, sel_kind) =
            selected_model_empty_meta(selected.as_deref(), &infos, host_ram);
        build_chat_surface(
            &session_snapshot,
            selected_max_ctx,
            memory_bytes,
            &sel_label,
            &sel_fit,
            &sel_kind,
        )
    };

    Ok(Json(vec![header, models_surface, work_surface]))
}
