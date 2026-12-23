use super::*;
use std::fs;

#[test]
fn discovers_models_and_selects_vision_backend() -> Result<()> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("Gemma");
    let staging = root.path().join(".downloads");
    for path in [&model, &staging] {
        fs::create_dir(path)?;
        fs::write(
            path.join("config.json"),
            r#"{"model_type":"gemma4_unified","quantization":{"bits":4}}"#,
        )?;
        fs::write(path.join("model.safetensors"), b"fixture")?;
    }
    fs::create_dir(root.path().join("incomplete"))?;
    let discovered = models::installed(root.path(), None);
    assert_eq!(discovered.keys().map(String::as_str).collect::<Vec<_>>(), vec!["Gemma"]);
    assert_eq!(models::backend(&model)?, "mlx_vlm.server");
    assert!(!models::supports_vision(&model)?);

    let infos = models::installed_info(root.path(), None);
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].kind, "LM");
    assert!(!infos[0].supports_vision);
    assert_eq!(infos[0].quantization_bits, Some(4));
    assert!(infos[0].display_label().contains("LM · 4-bit"));

    fs::write(
        model.join("config.json"),
        r#"{"model_type":"gemma4_unified","vision_config":null,"quantization":{"bits":4}}"#,
    )?;
    assert_eq!(models::backend(&model)?, "mlx_vlm.server");
    assert!(!models::supports_vision(&model)?);
    let infos = models::installed_info(root.path(), None);
    assert_eq!(infos[0].kind, "LM");
    assert!(!infos[0].supports_vision);

    fs::write(
        model.join("config.json"),
        r#"{"model_type":"gemma4_unified","vision_config":{"model_type":"siglip"},"quantization":{"bits":4}}"#,
    )?;
    assert_eq!(models::backend(&model)?, "mlx_vlm.server");
    assert!(models::supports_vision(&model)?);
    let infos = models::installed_info(root.path(), None);
    assert_eq!(infos[0].kind, "VLM");
    assert!(infos[0].supports_vision);
    assert!(infos[0].display_label().contains("VLM · 4-bit"));

    fs::write(model.join("config.json"), r#"{"model_type":"llama"}"#)?;
    assert_eq!(models::backend(&model)?, "mlx_lm.server");
    assert!(!models::supports_vision(&model)?);
    let infos = models::installed_info(root.path(), None);
    assert_eq!(infos[0].kind, "LM");
    assert!(!infos[0].supports_vision);
    Ok(())
}

#[test]
fn save_preserves_external_changes_on_revision_conflict() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("main.rs");
    fs::write(&path, "original")?;
    let project = Project::new(root.path())?;
    let data = project.read("main.rs")?;
    let revision = data["revision"].as_str().unwrap().to_owned();
    fs::write(&path, "changed externally")?;
    let result = project.save(SaveRequest { file: "main.rs".into(), text: "proposed".into(), revision });
    assert!(result.is_err());
    assert_eq!(fs::read_to_string(&path)?, "changed externally");
    let revision = project.read("main.rs")?["revision"].as_str().unwrap().to_owned();
    let saved = project.save(SaveRequest { file: "main.rs".into(), text: "accepted".into(), revision })?;
    assert_eq!(saved["text"], "accepted");
    Ok(())
}

#[test]
fn project_rejects_hidden_files_and_parent_traversal() -> Result<()> {
    let root = tempfile::tempdir()?;
    fs::write(root.path().join(".env"), "private")?;
    let project = Project::new(root.path())?;
    assert!(project.files().is_empty());
    assert!(project.read(".env").is_err());
    assert!(project.read("../outside").is_err());
    Ok(())
}

#[test]
fn validates_generation_limits() {
    assert!(generation_options(1, 0.0).is_ok());
    assert!(generation_options(16_384, 2.0).is_ok());
    assert!(generation_options(0, 0.7).is_err());
    assert!(generation_options(16_385, 0.7).is_err());
    assert!(generation_options(1024, f64::NAN).is_err());
}

#[test]
fn session_store_manages_chats_presets_and_regeneration() {
    let mut store = SessionStore::new(Some("Qwen2.5-3B".into()));
    assert_eq!(store.active().title, "New chat");
    assert!(!store.active().can_regenerate());

    let (sid, idx) = store.push_turn("Explain Rust ownership cleanly", "Qwen2.5-3B");
    assert_eq!(idx, 1);
    assert_eq!(store.active().title, "Explain Rust ownership cleanly");
    store.finish_turn(&sid, idx, "Ownership prevents data races.".into(), "12 tokens".into());
    assert!(store.active().can_regenerate());
    assert!(store.active().to_markdown().contains("Ownership prevents data races."));

    let regen = store.prepare_regenerate("Qwen2.5-3B").expect("can regenerate");
    assert_eq!(regen.1, 1);
    assert_eq!(store.active().messages.len(), 2);

    let second = store.create_session();
    assert_eq!(store.active().id, second);
    assert_eq!(store.session_options().len(), 2);
    assert!(store.apply_preset("coder").is_some());
    assert!(store.active().system.contains("idiomatic"));

    store.delete_active();
    assert_eq!(store.session_options().len(), 1);
}

#[test]
fn stream_tracker_wraps_reasoning_and_computes_stats() {
    let mut tracker = StreamTracker::new();
    let first = tracker.consume_delta(&json!({"reasoning_content": "step 1"}));
    assert_eq!(first, "<think>\nstep 1");
    let second = tracker.consume_delta(&json!({"reasoning": " -> step 2"}));
    assert_eq!(second, " -> step 2");
    let third = tracker.consume_delta(&json!({"content": "Final answer"}));
    assert_eq!(third, "\n</think>\n\nFinal answer");
    tracker.record_usage(&json!({"prompt_tokens": 18, "completion_tokens": 24}));
    let stats = tracker.stats_json();
    assert_eq!(stats["done"], true);
    assert_eq!(stats["prompt_tokens"], 18);
    assert_eq!(stats["generation_tokens"], 24);
}

#[test]
fn api_messages_strips_thinking_and_merges_consecutive_roles() {
    let mut store = SessionStore::new(Some("gemma4".into()));
    let (sid, idx1) = store.push_turn("first prompt", "gemma4");
    store.finish_turn(
        &sid,
        idx1,
        "<think>\ninternal\n</think>\n\nVisible reply".into(),
        "ok".into(),
    );
    let (_sid2, idx2) = store.push_turn("second prompt", "gemma4");
    store.finish_turn(&sid, idx2, "<think>only thought</think>".into(), "ok".into());
    store.push_turn("third prompt", "gemma4");

    let api = store.active().api_messages();
    assert_eq!(api.len(), 3);
    assert_eq!(api[0]["role"], "user");
    assert_eq!(api[1]["role"], "assistant");
    assert_eq!(api[1]["content"], "Visible reply");
    assert_eq!(api[2]["role"], "user");
    assert_eq!(api[2]["content"], "second prompt\n\nthird prompt");
}

#[tokio::test]
async fn a2ui_surface_builds_header_models_and_chat_surfaces() -> Result<()> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("Llama-3.2-3B");
    fs::create_dir(&model)?;
    fs::write(model.join("config.json"), r#"{"model_type":"llama","quantization":{"bits":4}}"#)?;
    fs::write(model.join("model.safetensors"), b"weights")?;

    let initial_cfg = LocalConfig {
        model_dir: root.path().to_path_buf(),
        existing_models_dir: None,
        python: "python3".into(),
        hf_python: "python3".into(),
        ollama_url: "http://127.0.0.1:11434".into(),
        openai_api_enabled: true,
    };
    let app = Arc::new(App {
        config: Mutex::new(initial_cfg.clone()),
        startup_defaults: initial_cfg,
        config_path: None,
        project: None,
        remote: None,
        client: reqwest::Client::new(),
        runtime: Default::default(),
        loaded: Default::default(),
        loaded_pid: Default::default(),
        loading: Default::default(),
        active: Default::default(),
        download: Mutex::new(download::status("idle", None, 0, None)),
        sessions: Mutex::new(SessionStore::new(Some("Llama-3.2-3B".into()))),
        chat_search: Mutex::new(String::new()),
        env_status: Mutex::new(runtime::RuntimeEnvStatus {
            mlx_python: "python3".into(),
            hf_python: "python3".into(),
            has_mlx_lm: true,
            has_mlx_vlm: true,
            mlx_vlm_version: Some("0.8.4".into()),
            has_hf_transformers: true,
        }),
        hf: "hf".into(),
        env_hf_token: None,
        session_hf_token: Mutex::new(None),
        hf_user: Mutex::new(None),
        host: Ipv4Addr::LOCALHOST,
        port: 8765,
        authorization: None,
    });

    let Json(surfaces) = a2ui::surface(State(app.clone())).await.map_err(|e| anyhow::anyhow!(e.1))?;
    assert_eq!(surfaces.len(), 3);
    assert_eq!(surfaces[0]["createSurface"]["surfaceId"], "header");
    assert_eq!(surfaces[1]["createSurface"]["surfaceId"], "models");
    assert_eq!(surfaces[2]["createSurface"]["surfaceId"], "chat");
    for surface in &surfaces {
        assert_eq!(surface["version"], "1.0");
        assert_eq!(surface["createSurface"]["catalogId"], a2ui::LOCAL_AI_CATALOG_ID);
        let components = surface["createSurface"]["components"].as_array().unwrap();
        for comp in components {
            if comp["component"] == "Text" {
                let variant = comp["variant"].as_str().unwrap();
                assert!(
                    variant == "body" || variant == "caption",
                    "invalid A2UI v1.0 Text variant {variant} on {}",
                    comp["id"]
                );
            }
        }
    }

    // Header uses custom LocalTopbar
    let header_components = surfaces[0]["createSurface"]["components"].as_array().unwrap();
    assert_eq!(header_components.len(), 1);
    assert_eq!(header_components[0]["component"], "LocalTopbar");

    // Sidebar models surface uses custom LocalChatHistory + LocalSidebarFooter (no hidden Tabs)
    let models_components = surfaces[1]["createSurface"]["components"].as_array().unwrap();
    assert!(models_components.iter().any(|c| c["component"] == "LocalChatHistory"));
    assert!(models_components.iter().any(|c| c["component"] == "LocalSidebarFooter"));
    assert!(!models_components.iter().any(|c| c["component"] == "Tabs"));
    assert_eq!(surfaces[1]["createSurface"]["dataModel"]["hf_token"], "");

    // Chat surface uses LocalChatEmpty + native List/Card transcript + LocalChatComposer (no hidden header/composer cards)
    let chat_components = surfaces[2]["createSurface"]["components"].as_array().unwrap();
    assert!(chat_components.iter().any(|c| c["component"] == "LocalChatEmpty"));
    assert!(chat_components.iter().any(|c| c["component"] == "LocalChatComposer"));
    assert!(!chat_components.iter().any(|c| c["id"] == "chat_header"));
    assert!(!chat_components.iter().any(|c| c["id"] == "composer_card"));
    let msg_list = chat_components.iter().find(|c| c["id"] == "message_list").unwrap();
    assert_eq!(msg_list["component"], "List");
    assert_eq!(msg_list["children"]["path"], "/messages");
    assert_eq!(msg_list["children"]["componentId"], "msg_card");
    let msg_body = chat_components.iter().find(|c| c["id"] == "msg_body").unwrap();
    assert_eq!(msg_body["text"]["@path"], "display_content");

    // Exercise A2UI action dispatch in Rust
    let Json(new_chat_updates) = a2ui_action(
        State(app.clone()),
        Json(ActionEnvelope::Flat(ActionBody {
            name: "new_chat".into(),
            surface_id: "models".into(),
            context: json!({}),
        })),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.1))?;
    assert!(!new_chat_updates.iter().any(|m| m.get("updateComponents").is_some()));
    assert!(new_chat_updates.iter().any(|m| {
        m["updateDataModel"]["surfaceId"] == "models"
            && m["updateDataModel"]["path"] == "/sessions"
    }));
    assert!(new_chat_updates.iter().any(|m| {
        m["updateDataModel"]["surfaceId"] == "models"
            && m["updateDataModel"]["path"] == "/session_id"
    }));

    let Json(preset_updates) = a2ui_action(
        State(app.clone()),
        Json(ActionEnvelope::Flat(ActionBody {
            name: "apply_preset".into(),
            surface_id: "models".into(),
            context: json!({"preset": ["coder"]}),
        })),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.1))?;
    assert!(preset_updates
        .iter()
        .any(|m| m["updateDataModel"]["path"] == "/system"));

    // Selecting a different model must emit /model updateDataModel so client stays in sync
    let Json(select_updates) = a2ui_action(
        State(app.clone()),
        Json(ActionEnvelope::Flat(ActionBody {
            name: "select".into(),
            surface_id: "models".into(),
            context: json!({"model": ["ornith"]}),
        })),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.1))?;
    assert!(select_updates.iter().any(|m| {
        m["updateDataModel"]["surfaceId"] == "models"
            && m["updateDataModel"]["path"] == "/model"
            && m["updateDataModel"]["value"] == json!(["ornith"])
    }));
    assert!(select_updates.iter().any(|m| {
        m["updateDataModel"]["surfaceId"] == "header"
            && m["updateDataModel"]["path"] == "/selected_model"
            && m["updateDataModel"]["value"] == json!("ornith")
    }));
    let status_updates = app.status_patches("");
    assert!(status_updates.iter().any(|m| {
        m["updateDataModel"]["surfaceId"] == "models"
            && m["updateDataModel"]["path"] == "/model"
            && m["updateDataModel"]["value"] == json!(["ornith"])
    }));

    if std::env::var_os("DUMP_A2UI_JSON").is_some() {
        let mut all = surfaces;
        all.extend(new_chat_updates);
        all.extend(preset_updates);
        all.extend(select_updates);
        println!("A2UI_DUMP={}", serde_json::to_string(&all)?);
    }
    Ok(())
}

#[tokio::test]
async fn a2ui_workspace_mode_uses_basic_catalog_surfaces() -> Result<()> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("Llama-3.2-3B");
    fs::create_dir(&model)?;
    fs::write(model.join("config.json"), r#"{"model_type":"llama","quantization":{"bits":4}}"#)?;
    fs::write(model.join("model.safetensors"), b"weights")?;
    let ws = tempfile::tempdir()?;
    fs::write(ws.path().join("main.rs"), "fn main() {}")?;

    let initial_cfg = LocalConfig {
        model_dir: root.path().to_path_buf(),
        existing_models_dir: None,
        python: "python3".into(),
        hf_python: "python3".into(),
        ollama_url: "http://127.0.0.1:11434".into(),
        openai_api_enabled: true,
    };
    let app = Arc::new(App {
        config: Mutex::new(initial_cfg.clone()),
        startup_defaults: initial_cfg,
        config_path: None,
        project: Some(Project::new(ws.path())?),
        remote: None,
        client: reqwest::Client::new(),
        runtime: Default::default(),
        loaded: Default::default(),
        loaded_pid: Default::default(),
        loading: Default::default(),
        active: Default::default(),
        download: Mutex::new(download::status("idle", None, 0, None)),
        sessions: Mutex::new(SessionStore::new(Some("Llama-3.2-3B".into()))),
        chat_search: Mutex::new(String::new()),
        env_status: Mutex::new(runtime::RuntimeEnvStatus {
            mlx_python: "python3".into(),
            hf_python: "python3".into(),
            has_mlx_lm: true,
            has_mlx_vlm: true,
            mlx_vlm_version: Some("0.8.4".into()),
            has_hf_transformers: true,
        }),
        hf: "hf".into(),
        env_hf_token: None,
        session_hf_token: Mutex::new(None),
        hf_user: Mutex::new(None),
        host: Ipv4Addr::LOCALHOST,
        port: 8765,
        authorization: None,
    });

    let Json(surfaces) = a2ui::surface(State(app)).await.map_err(|e| anyhow::anyhow!(e.1))?;
    assert_eq!(surfaces.len(), 3);
    assert_eq!(surfaces[0]["createSurface"]["surfaceId"], "header");
    assert_eq!(surfaces[1]["createSurface"]["surfaceId"], "models");
    assert_eq!(surfaces[2]["createSurface"]["surfaceId"], "workspace");
    for surface in &surfaces {
        assert_eq!(surface["version"], "1.0");
        assert_eq!(surface["createSurface"]["catalogId"], a2ui::CATALOG_ID);
    }
    let models_components = surfaces[1]["createSurface"]["components"].as_array().unwrap();
    let hf_token_field = models_components.iter().find(|c| c["id"] == "hf_token").unwrap();
    assert_eq!(hf_token_field["variant"], "obscured");
    assert!(models_components.iter().any(|c| c["id"] == "hf_login"));
    Ok(())
}

#[test]
fn session_store_persists_and_reloads_from_disk() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("sessions.json");

    {
        let mut store = SessionStore::load_or_new(path.clone(), Some("Llama-3.2-3B".into()));
        let (sid, idx) = store.push_turn("Hello disk persistence", "Llama-3.2-3B");
        store.finish_turn(&sid, idx, "Persisted reply.".into(), "4 tokens".into());
        let second = store.create_session();
        store.switch_session(&sid);
        assert_ne!(second, sid);
    }

    let reloaded = SessionStore::load_or_new(path, Some("Fallback".into()));
    assert_eq!(reloaded.session_options().len(), 2);
    assert_eq!(reloaded.active().title, "Hello disk persistence");
    assert_eq!(reloaded.active().messages.len(), 2);
    assert_eq!(reloaded.active().messages[1].content, "Persisted reply.");
    Ok(())
}

#[test]
fn security_and_cache_headers_match_route_policy() {
    let html = with_security_headers(Response::new(Body::empty()), "/");
    let headers = html.headers();
    let csp = headers
        .get(header::CONTENT_SECURITY_POLICY)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(csp.contains("worker-src 'self' blob:"));
    assert_eq!(headers.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(), "nosniff");
    assert_eq!(headers.get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
    assert_eq!(
        headers.get(header::REFERRER_POLICY).unwrap(),
        "strict-origin-when-cross-origin"
    );
    assert_eq!(headers.get(header::CACHE_CONTROL).unwrap(), "no-cache");

    let asset = with_security_headers(Response::new(Body::empty()), "/assets/index-abc.js");
    assert_eq!(
        asset.headers().get(header::CACHE_CONTROL).unwrap(),
        "public, max-age=31536000, immutable"
    );
}

#[test]
fn inspects_context_window_from_top_level_and_nested_configs() -> Result<()> {
    let root = tempfile::tempdir()?;
    let m1 = root.path().join("Llama");
    fs::create_dir(&m1)?;
    fs::write(
        m1.join("config.json"),
        r#"{"model_type":"llama","max_position_embeddings":32768}"#,
    )?;
    fs::write(m1.join("model.safetensors"), b"w")?;
    let info1 = models::inspect("Llama".into(), m1);
    assert_eq!(info1.max_context_tokens, Some(32768));

    let m2 = root.path().join("GemmaVLM");
    fs::create_dir(&m2)?;
    fs::write(
        m2.join("config.json"),
        r#"{"model_type":"gemma4_unified","text_config":{"max_position_embeddings":131072}}"#,
    )?;
    fs::write(m2.join("model.safetensors"), b"w")?;
    let info2 = models::inspect("GemmaVLM".into(), m2);
    assert_eq!(info2.max_context_tokens, Some(131072));
    assert_eq!(models::format_tokens_short(131072), "128k");
    Ok(())
}

#[test]
fn download_repo_spec_validates_custom_and_catalog_repos() -> Result<()> {
    let (repo, local, gib) = download::parse_repo_spec("Qwen2.5-1.5B-Instruct-4bit")?;
    assert_eq!(repo, "mlx-community/Qwen2.5-1.5B-Instruct-4bit");
    assert_eq!(local, "Qwen2.5-1.5B-Instruct-4bit");
    assert_eq!(gib, 2);

    let (repo2, local2, _) = download::parse_repo_spec("Qwen2.5-7B-Instruct-4bit")?;
    assert_eq!(repo2, "mlx-community/Qwen2.5-7B-Instruct-4bit");
    assert_eq!(local2, "Qwen2.5-7B-Instruct-4bit");

    let (repo3, local3, _) = download::parse_repo_spec("lmstudio-community/Qwen3-8B-4bit")?;
    assert_eq!(repo3, "lmstudio-community/Qwen3-8B-4bit");
    assert_eq!(local3, "lmstudio-community--Qwen3-8B-4bit");

    assert!(download::parse_repo_spec("../evil").is_err());
    assert!(download::parse_repo_spec("--flag").is_err());
    assert!(download::parse_repo_spec("a/b/c").is_err());
    assert!(download::parse_repo_spec("owner/bad repo").is_err());
    Ok(())
}

#[test]
fn download_token_sanitization_and_auth_error_detection() -> Result<()> {
    assert_eq!(download::sanitize_token(None)?, None);
    assert_eq!(download::sanitize_token(Some("   "))?, None);
    assert_eq!(
        download::sanitize_token(Some("  hf_abc123  "))?,
        Some("hf_abc123".into())
    );
    assert!(download::sanitize_token(Some("hf_bad\ntoken")).is_err());
    assert!(download::sanitize_token(Some("hf_bad token")).is_err());

    let auth_401 = download::format_failure("HfHubHTTPError: 401 Client Error: Unauthorized", None);
    assert!(auth_401.contains("HF access token"));
    assert!(auth_401.contains("license"));

    let gated_403 = download::format_failure(
        "GatedRepoError: 403 Forbidden: Access to model is restricted",
        Some("meta-llama/Llama-3.2-3B-Instruct"),
    );
    assert!(gated_403.contains("authorization required"));
    assert!(gated_403.contains("[huggingface.co/meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)"));

    let net_err = download::format_failure("Connection reset by peer", None);
    assert!(net_err.contains("Connection reset by peer"));
    Ok(())
}

#[test]
fn hf_whoami_parsing_and_persistent_token_file() -> Result<()> {
    let full = json!({
        "name": "pavan",
        "fullname": "Pavan Kumar",
        "auth": { "accessToken": { "displayName": "local-mlx" } }
    });
    let parsed = download::parse_whoami_response(&full)?;
    assert_eq!(parsed.username, "pavan");
    assert_eq!(parsed.fullname.as_deref(), Some("Pavan Kumar"));
    assert_eq!(parsed.token_name.as_deref(), Some("local-mlx"));

    let minimal = download::parse_whoami_response(&json!({"name": "alice"}))?;
    assert_eq!(minimal.username, "alice");
    assert_eq!(minimal.fullname, None);
    assert_eq!(minimal.token_name, None);

    assert!(download::parse_whoami_response(&json!({"name": "   "})).is_err());

    let dir = tempfile::tempdir()?;
    let token_path = dir.path().join("hf").join("token");
    download::save_cli_token_at(&token_path, "hf_test_secret_123")?;
    assert_eq!(fs::read_to_string(&token_path)?, "hf_test_secret_123");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&token_path)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    assert!(download::delete_cli_token_at(&token_path)?);
    assert!(!download::delete_cli_token_at(&token_path)?);
    Ok(())
}

#[test]
fn detects_patram15_hf_vlm_backend_and_builds_doc_prompts() -> Result<()> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("bharatgenai--Patram1.5-7B");
    fs::create_dir(&model)?;
    fs::write(
        model.join("config.json"),
        r#"{
            "model_type": "patram15",
            "auto_map": { "AutoModelForImageTextToText": "modeling_patram15.Patram15ForConditionalGeneration" },
            "vision_config": { "hidden_size": 1152 },
            "text_config": { "max_position_embeddings": 65536 }
        }"#,
    )?;
    fs::write(model.join("model.safetensors"), b"fixture")?;

    assert_eq!(models::backend(&model)?, "hf_vlm_server");
    assert!(models::supports_vision(&model)?);
    let info = models::inspect("bharatgenai--Patram1.5-7B".into(), model);
    assert_eq!(info.backend, "hf_vlm_server");
    assert_eq!(info.kind, "VLM");
    assert!(info.display_label().contains("VLM · HF"));
    assert_eq!(info.max_context_tokens, Some(65536));

    assert_eq!(doc_parse_prompt("markdown", "").unwrap(), "Parse this document to Markdown.");
    assert_eq!(doc_parse_prompt("ocr", "").unwrap(), "Extract all text from this page.");
    assert!(doc_parse_prompt("json", "extract total").unwrap().contains("extract total"));
    assert_eq!(doc_parse_prompt("html", "").unwrap(), "Parse this document page to HTML code.");
    assert_eq!(
        doc_parse_prompt("tables", "").unwrap(),
        "Extract all tables from this document as Markdown."
    );
    assert_eq!(
        doc_parse_prompt("kv", "").unwrap(),
        "Extract all key-value fields from this document as JSON."
    );
    assert!(doc_parse_prompt("custom", "").is_err());
    assert_eq!(doc_parse_prompt("custom", "Only dates").unwrap(), "Only dates");
    Ok(())
}

#[test]
fn inspects_parambharatgen_ram_fit_missing_auto_map_and_skipped_dirs() -> Result<()> {
    let root = tempfile::tempdir()?;

    // 1. AgriParam-style custom HF causal LM
    let agri = root.path().join("bharatgenai--AgriParam");
    fs::create_dir(&agri)?;
    fs::write(
        agri.join("config.json"),
        r#"{
            "architectures": ["ParamBharatGenForCausalLM"],
            "model_type": "parambharatgen",
            "auto_map": {
                "AutoConfig": "config_parambharatgen.ParamBharatGenConfig",
                "AutoModelForCausalLM": "modeling_parambharatgen.ParamBharatGenForCausalLM"
            },
            "max_position_embeddings": 2048,
            "torch_dtype": "float32"
        }"#,
    )?;
    fs::write(agri.join("config_parambharatgen.py"), b"# cfg")?;
    fs::write(agri.join("modeling_parambharatgen.py"), b"# model")?;
    fs::write(
        agri.join("tokenizer_config.json"),
        r#"{"chat_template": "{% for m in messages %}<user> {{ m['content'] }}{% endfor %}"}"#,
    )?;
    fs::write(agri.join("model.safetensors"), b"weights")?;

    assert_eq!(models::backend(&agri)?, "hf_vlm_server");
    assert!(!models::supports_vision(&agri)?);
    let agri_check = models::inspect_for_check(
        "bharatgenai--AgriParam".into(),
        agri.clone(),
        Some(24 * 1024 * 1024 * 1024),
        true,
    );
    assert_eq!(agri_check.backend, "hf_vlm_server");
    assert_eq!(agri_check.kind, "LM");
    assert_eq!(agri_check.architecture.as_deref(), Some("ParamBharatGenForCausalLM"));
    assert_eq!(agri_check.max_context_tokens, Some(2048));
    assert!(agri_check.has_chat_template);
    assert!(agri_check.uses_custom_code);
    assert!(agri_check.missing_auto_map_files.is_empty());
    assert_eq!(agri_check.ram_fit, "comfortable");
    assert_eq!(agri_check.readiness, "ready");

    // 2. Quantized MLX model with auto_map still stays on mlx_lm.server
    let mlx_quant = root.path().join("Quantized-Custom");
    fs::create_dir(&mlx_quant)?;
    fs::write(
        mlx_quant.join("config.json"),
        r#"{
            "model_type": "qwen2",
            "auto_map": { "AutoModelForCausalLM": "custom_mod.CustomLM" },
            "quantization": { "bits": 4 }
        }"#,
    )?;
    fs::write(mlx_quant.join("model.safetensors"), b"weights")?;
    assert_eq!(models::backend(&mlx_quant)?, "mlx_lm.server");
    let quant_check = models::inspect_for_check(
        "Quantized-Custom".into(),
        mlx_quant,
        Some(10), // tiny host RAM to trigger heavy warning
        false,    // missing env triggers error
    );
    assert_eq!(quant_check.readiness, "error");
    assert!(!quant_check.missing_auto_map_files.is_empty());
    assert!(quant_check
        .missing_auto_map_files
        .contains(&"custom_mod.py".to_owned()));

    // 3. Non-checkpoint folders are reported cleanly as skipped
    let no_cfg = root.path().join("IndicF5");
    fs::create_dir(&no_cfg)?;
    let no_weights = root.path().join("DraftModel");
    fs::create_dir(&no_weights)?;
    fs::write(no_weights.join("config.json"), r#"{"model_type": "llama"}"#)?;

    let skipped = models::skipped_directories(root.path(), None);
    assert_eq!(skipped.len(), 2);
    assert_eq!(skipped[0].name, "DraftModel");
    assert_eq!(skipped[0].reason, "No .safetensors weight files");
    // 4. Granite Docling V2 MLX inspection & DocLang task prompts
    let docling = root.path().join("ibm-granite--granite-docling-v2-2b-mlx");
    fs::create_dir(&docling)?;
    fs::write(
        docling.join("config.json"),
        r#"{
            "architectures": ["GraniteDoclingForConditionalGeneration"],
            "model_type": "granite_docling",
            "quantization": { "bits": 8, "group_size": 64 },
            "text_config": { "max_position_embeddings": 131072 },
            "vision_config": { "hidden_size": 1152 }
        }"#,
    )?;
    fs::write(docling.join("model.safetensors"), b"weights")?;
    let docling_info = models::inspect("ibm-granite--granite-docling-v2-2b-mlx".into(), docling);
    assert_eq!(docling_info.backend, "mlx_vlm.server");
    assert_eq!(docling_info.kind, "VLM");
    assert!(docling_info.supports_vision);
    assert_eq!(docling_info.quantization_bits, Some(8));

    assert_eq!(
        doc_parse_prompt_for_model(Some("granite_docling"), "markdown", "").unwrap(),
        "<doclang>"
    );
    assert_eq!(
        doc_parse_prompt_for_model(Some("granite_docling"), "ocr", "").unwrap(),
        "<doclang> [<ocr>]"
    );
    assert_eq!(
        doc_parse_prompt_for_model(Some("granite_docling"), "tables", "").unwrap(),
        "<doclang> [<table>]"
    );
    assert_eq!(
        doc_parse_prompt_for_model(Some("granite_docling"), "kv", "").unwrap(),
        "<doclang> [<detailed>]"
    );
    assert_eq!(
        doc_parse_prompt_for_model(Some("granite_docling"), "custom", "<table>, <formula>").unwrap(),
        "<doclang> [<table>, <formula>]"
    );
    assert!(runtime::version_at_least("0.8.4", (0, 8, 1)));
    assert!(!runtime::version_at_least("0.7.9", (0, 8, 1)));
    Ok(())
}

#[test]
fn session_store_supports_rename_search_edit_delete_and_images() {
    let mut store = SessionStore::new(Some("Gemma-VLM".into()));
    let (sid, idx) = store.push_turn_with_images(
        "What is in this screenshot?",
        "Gemma-VLM",
        vec!["data:image/png;base64,AAAA".into()],
    );
    store.finish_turn(&sid, idx, "A terminal window.".into(), "10 tokens".into());
    assert_eq!(store.active().messages[1].display_content(), "A terminal window.");
    store.record_turn_usage(&sid, Some(120), Some(10));
    assert_eq!(store.active().estimated_context_tokens(), 130);

    let api = store.active().api_messages();
    assert_eq!(api[0]["role"], "user");
    assert_eq!(api[0]["content"][0]["type"], "text");
    assert_eq!(api[0]["content"][1]["type"], "image_url");

    assert_eq!(store.rename_active("  Debug   Session  ").as_deref(), Some("Debug Session"));
    let second = store.create_session();
    assert_eq!(store.session_options_filtered("terminal").len(), 2);
    assert_eq!(store.session_options_filtered("nonexistent").len(), 1); // active session stays selectable

    store.switch_session(&sid);
    let edited = store
        .edit_user_turn_for_resend(0, "Updated prompt", "Gemma-VLM", Vec::new())
        .expect("edit user turn");
    assert_eq!(edited.1, 1);
    assert_eq!(store.active().messages[0].images.len(), 1);
    assert!(store.delete_turn(1));
    assert_eq!(store.active().messages.len(), 1);
    let _ = second;
}

#[test]
fn validate_images_accepts_raster_and_rejects_svg_or_excess() {
    assert!(validate_images(&["data:image/png;base64,iVBORw0KGgo=".into()]).is_ok());
    assert!(validate_images(&["data:image/jpeg;base64,/9j/4AAQ".into()]).is_ok());
    assert!(validate_images(&["data:image/svg+xml;base64,PHN2Zz4=".into()]).is_err());
    assert!(validate_images(&["data:image/png;base64,bad space!".into()]).is_err());
    assert!(validate_images(&vec!["data:image/png;base64,AA==".into(); 5]).is_err());
}

#[test]
fn sampling_validation_seed_parsing_and_payload_injection() -> Result<()> {
    assert!(validate_advanced_options(1.0, 1.0, "auto").is_ok());
    assert!(validate_advanced_options(0.9, 1.15, "off").is_ok());
    assert!(validate_advanced_options(0.01, 1.0, "auto").is_err());
    assert!(validate_advanced_options(1.0, 1.6, "auto").is_err());
    assert!(validate_advanced_options(1.0, 1.0, "invalid").is_err());

    assert_eq!(parse_optional_seed(&Value::Null).ok(), Some(None));
    assert_eq!(parse_optional_seed(&json!("  ")).ok(), Some(Some(None)));
    assert_eq!(parse_optional_seed(&json!("42")).ok(), Some(Some(Some(42))));
    assert_eq!(parse_optional_seed(&json!(99)).ok(), Some(Some(Some(99))));
    assert!(parse_optional_seed(&json!("abc")).is_err());

    let mut default_payload = json!({"model": "m"});
    apply_sampling_to_payload(&mut default_payload, 1.0, 1.0, None, "auto");
    assert!(default_payload.get("top_p").is_none());
    assert!(default_payload.get("repetition_penalty").is_none());
    assert!(default_payload.get("seed").is_none());
    assert!(default_payload.get("chat_template_kwargs").is_none());

    let mut tuned_payload = json!({"model": "m"});
    apply_sampling_to_payload(&mut tuned_payload, 0.9, 1.1, Some(7), "off");
    assert_eq!(tuned_payload["top_p"], 0.9);
    assert_eq!(tuned_payload["repetition_penalty"], 1.1);
    assert_eq!(tuned_payload["seed"], 7);
    assert_eq!(tuned_payload["chat_template_kwargs"]["enable_thinking"], false);

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("sessions.json");
    {
        let mut store = SessionStore::load_or_new(path.clone(), Some("Qwen3".into()));
        store.update_advanced_params(Some(0.85), Some(1.12), Some(Some(123)), Some("on".into()));
    }
    let reloaded = SessionStore::load_or_new(path, None);
    assert_eq!(reloaded.active().top_p, 0.85);
    assert_eq!(reloaded.active().repetition_penalty, 1.12);
    assert_eq!(reloaded.active().seed, Some(123));
    assert_eq!(reloaded.active().thinking_mode, "on");
    Ok(())
}

#[test]
fn validate_files_enforces_limits_and_rejects_binary_or_paths() {
    use sessions::FileAttachment;

    let ok = validate_files(&[FileAttachment {
        name: " main.rs ".into(),
        content: "fn main() {}".into(),
    }])
    .expect("valid file");
    assert_eq!(ok[0].name, "main.rs");

    assert!(validate_files(&[FileAttachment {
        name: "../secret.txt".into(),
        content: "hi".into(),
    }])
    .is_err());

    assert!(validate_files(&[FileAttachment {
        name: "image.bin".into(),
        content: "abc\0def".into(),
    }])
    .is_err());

    assert!(validate_files(&[FileAttachment {
        name: "huge.txt".into(),
        content: "x".repeat(256_001),
    }])
    .is_err());

    let too_many: Vec<_> = (0..7)
        .map(|i| FileAttachment {
            name: format!("f{i}.txt"),
            content: "ok".into(),
        })
        .collect();
    assert!(validate_files(&too_many).is_err());

    let too_large_total: Vec<_> = (0..3)
        .map(|i| FileAttachment {
            name: format!("big{i}.txt"),
            content: "x".repeat(200_000),
        })
        .collect();
    assert!(validate_files(&too_large_total).is_err());
}

#[test]
fn session_store_handles_file_attachments_and_fence_escaping() {
    use sessions::FileAttachment;

    let mut store = SessionStore::new(Some("Llama-3.2-3B".into()));
    let (sid, idx) = store.push_turn_with_attachments(
        "Review this snippet",
        "Llama-3.2-3B",
        Vec::new(),
        vec![FileAttachment {
            name: "notes.md".into(),
            content: "Example:\n```rust\nfn x() {}\n```".into(),
        }],
    );
    let display = store.active().messages[0].display_content();
    assert!(display.contains("**Attached files:** `notes.md`"));
    assert!(display.contains("Review this snippet"));
    assert!(store.active().estimated_context_tokens() > 0);

    let api = store.active().api_messages();
    let sent_text = api[0]["content"].as_str().unwrap();
    assert!(sent_text.contains("File: `notes.md`\n````md\nExample:"));
    assert!(sent_text.contains("\n````\n\nReview this snippet"));

    store.finish_turn(&sid, idx, "Looks clean.".into(), "4 tokens".into());
    store
        .edit_user_turn_for_resend(0, "Check edge cases", "Llama-3.2-3B", Vec::new())
        .expect("edit preserves attached files");
    assert_eq!(store.active().messages[0].files.len(), 1);
    assert_eq!(store.active().messages[0].files[0].name, "notes.md");
}

#[test]
fn api_messages_merges_file_turns_and_omits_images_for_text_only_models() {
    use sessions::FileAttachment;

    let mut store = SessionStore::new(Some("gemma-text".into()));
    let (_sid1, idx1) = store.push_turn("First user turn", "gemma-text");
    // Simulate failed turn where empty assistant placeholder was aborted
    store.abort_empty_turn("chat-1", idx1, String::new(), "Error".into());

    // Next user turn includes a file attachment and must merge with previous user turn
    let (sid2, idx2) = store.push_turn_with_attachments(
        "Now inspect main.rs",
        "gemma-text",
        Vec::new(),
        vec![FileAttachment {
            name: "main.rs".into(),
            content: "fn main() {}".into(),
        }],
    );
    store.finish_turn(&sid2, idx2, "Done.".into(), "4 tokens".into());

    let api = store.active().api_messages_for(false);
    assert_eq!(api.len(), 2);
    assert_eq!(api[0]["role"], "user");
    let merged = api[0]["content"].as_str().expect("string content");
    assert!(merged.contains("First user turn"));
    assert!(merged.contains("File: `main.rs`"));
    assert!(merged.contains("Now inspect main.rs"));
    assert_eq!(api[1]["role"], "assistant");

    // Prior image turn should emit image_url when allow_images=true and omit it when false
    let mut vision_store = SessionStore::new(Some("gemma-vlm".into()));
    let (vsid, vidx) = vision_store.push_turn_with_images(
        "What is this?",
        "gemma-vlm",
        vec!["data:image/png;base64,AAAA".into()],
    );
    vision_store.finish_turn(&vsid, vidx, "A diagram.".into(), "3 tokens".into());
    vision_store.push_turn("Follow up in text", "gemma-text");

    let with_vision = vision_store.active().api_messages_for(true);
    assert_eq!(with_vision[0]["content"][1]["type"], "image_url");

    let text_only = vision_store.active().api_messages_for(false);
    let first_text = text_only[0]["content"].as_str().expect("string when image omitted");
    assert!(first_text.contains("[1 attached image(s) omitted — current model is text-only]"));
    assert!(first_text.contains("What is this?"));
    assert_eq!(text_only[2]["role"], "user");
    assert_eq!(text_only[2]["content"], "Follow up in text");
}

#[test]
fn ollama_url_normalization_tags_ps_and_message_conversion() -> Result<()> {
    assert_eq!(ollama::normalize_base_url("")?, "http://127.0.0.1:11434");
    assert_eq!(
        ollama::normalize_base_url("0.0.0.0:11434/")?,
        "http://127.0.0.1:11434"
    );
    assert_eq!(
        ollama::normalize_base_url("localhost:11434")?,
        "http://localhost:11434"
    );
    assert!(ollama::normalize_base_url("ftp://127.0.0.1:11434").is_err());

    let tags = json!({
        "models": [
            {
                "name": "llama3.2:3b",
                "size": 2_000_000_000u64,
                "details": {
                    "family": "llama",
                    "families": ["llama"],
                    "parameter_size": "3.2B",
                    "quantization_level": "Q4_K_M"
                }
            },
            {
                "name": "qwen2.5vl:7b",
                "size": 6_000_000_000u64,
                "details": {
                    "family": "qwen25vl",
                    "families": ["qwen25vl", "clip"],
                    "parameter_size": "7B",
                    "quantization_level": "Q4_K_M"
                }
            }
        ]
    });
    let ps = json!({
        "models": [
            { "name": "qwen2.5vl:7b", "size": 6_200_000_000u64, "size_vram": 5_900_000_000u64 }
        ]
    });
    let (running, discovered) =
        ollama::parse_tags_and_ps(&tags, Some(&ps), Some(24 * 1024 * 1024 * 1024));
    assert_eq!(running.len(), 1);
    assert_eq!(running[0].name, "qwen2.5vl:7b");
    assert_eq!(discovered.len(), 2);

    assert_eq!(discovered[0].info.name, "ollama:llama3.2:3b");
    assert_eq!(discovered[0].info.backend, "ollama");
    assert_eq!(discovered[0].info.kind, "LM");
    assert!(!discovered[0].info.supports_vision);
    assert_eq!(discovered[0].info.quantization_label, "3.2B · Q4_K_M");
    assert!(!discovered[0].is_loaded);

    assert_eq!(discovered[1].info.name, "ollama:qwen2.5vl:7b");
    assert_eq!(discovered[1].info.kind, "VLM");
    assert!(discovered[1].info.supports_vision);
    assert!(discovered[1].is_loaded);
    assert_eq!(discovered[1].loaded_memory_bytes, Some(5_900_000_000));

    let converted = ollama::to_ollama_messages(&[
        json!({"role": "system", "content": "Be concise."}),
        json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Read page"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
            ]
        }),
    ]);
    assert_eq!(converted[0]["role"], "system");
    assert_eq!(converted[0]["content"], "Be concise.");
    assert_eq!(converted[1]["content"], "Read page");
    assert_eq!(converted[1]["images"], json!(["QUJD"]));

    // Ensure SessionStore preserves ollama: model selection on ensure_valid_model
    let mut store = SessionStore::new(Some("ollama:llama3.2:3b".into()));
    store.ensure_valid_model(&["Llama-3.2-3B".into()]);
    assert_eq!(store.selected_model().as_deref(), Some("ollama:llama3.2:3b"));
    Ok(())
}

#[tokio::test]
async fn ollama_probe_handles_live_mock_and_offline_endpoints() -> Result<()> {
    let unloaded_flag = Arc::new(Mutex::new(false));
    let unloaded_ref = unloaded_flag.clone();

    let mock_router = Router::new()
        .route("/api/version", get(|| async { Json(json!({"version": "0.9.5"})) }))
        .route(
            "/api/tags",
            get(|| async {
                Json(json!({
                    "models": [{
                        "name": "gemma3:4b",
                        "size": 3_300_000_000u64,
                        "details": {"family": "gemma3", "parameter_size": "4B", "quantization_level": "Q4_K_M"}
                    }]
                }))
            }),
        )
        .route(
            "/api/ps",
            get(|| async {
                Json(json!({
                    "models": [{"name": "gemma3:4b", "size": 3_800_000_000u64, "size_vram": 3_500_000_000u64}]
                }))
            }),
        )
        .route(
            "/api/generate",
            post(move |Json(body): Json<Value>| {
                let flag = unloaded_ref.clone();
                async move {
                    if body["keep_alive"] == json!(0) {
                        *flag.lock().unwrap() = true;
                    }
                    Json(json!({"done": true}))
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_router).await;
    });

    let client = reqwest::Client::builder().no_proxy().build()?;
    let base = format!("http://{addr}");
    let (status, models) =
        ollama::probe(&client, &base, Some(24 * 1024 * 1024 * 1024)).await;
    assert!(status.reachable);
    assert_eq!(status.version.as_deref(), Some("0.9.5"));
    assert_eq!(status.installed_count, 1);
    assert_eq!(status.running_count, 1);
    assert_eq!(models[0].ollama_name, "gemma3:4b");
    assert!(models[0].info.supports_vision);
    assert_eq!(
        ollama::running_memory(&client, &base, "gemma3:4b").await,
        Some(3_500_000_000)
    );

    ollama::unload_model(&client, &base, "gemma3:4b").await?;
    assert!(*unloaded_flag.lock().unwrap());
    server_task.abort();

    // Unbound port fails gracefully with reachable=false
    let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let dead_addr = dead_listener.local_addr()?;
    drop(dead_listener);
    let (offline_status, offline_models) =
        ollama::probe(&client, &format!("http://{dead_addr}"), None).await;
    assert!(!offline_status.reachable);
    assert!(offline_models.is_empty());
    assert!(offline_status
        .error
        .as_deref()
        .is_some_and(|e| e.contains("Ollama not running")));
    Ok(())
}

#[test]
fn session_summaries_rename_and_delete_by_id() {
    let mut store = SessionStore::new(Some("Qwen2.5-3B".into()));
    let first = store.active().id.clone();
    let (sid1, idx1) = store.push_turn("Rust lifetimes guide", "Qwen2.5-3B");
    store.finish_turn(&sid1, idx1, "Lifetimes ensure valid refs.".into(), "ok".into());

    let second = store.create_session();
    store.push_turn("Python async tips", "Qwen2.5-3B");

    let all = store.session_summaries_filtered("");
    assert_eq!(all.len(), 2);
    assert_eq!(all[0]["id"], second);
    assert_eq!(all[1]["id"], first);
    assert_eq!(all[1]["message_count"], 2);

    let filtered = store.session_summaries_filtered("lifetimes");
    assert_eq!(filtered.len(), 2); // active session + matching session

    assert!(store.rename_session(&first, "  Renamed   Rust  ").is_some());
    let renamed = store
        .session_summaries_filtered("")
        .into_iter()
        .find(|s| s["id"] == first)
        .unwrap();
    assert_eq!(renamed["title"], "Renamed Rust");
    assert!(store.rename_session("missing", "Nope").is_none());

    // Delete non-active session
    store.delete_session(&first);
    assert_eq!(store.session_summaries_filtered("").len(), 1);
    assert_eq!(store.active().id, second);

    // Delete last remaining session resets it cleanly
    store.delete_session(&second);
    assert_eq!(store.session_summaries_filtered("").len(), 1);
    assert_eq!(store.active().title, "New chat");
    assert!(store.active().messages.is_empty());
}

#[test]
fn classifies_ram_fit_and_builds_catalog_recommendations() {
    let gib = 1024_u64.pow(3);
    assert_eq!(models::classify_ram_fit(4 * gib, Some(16 * gib)), ("comfortable", "Fits easily".into()));
    assert_eq!(models::classify_ram_fit(10 * gib, Some(16 * gib)), ("tight", "Tight fit".into()));
    assert_eq!(models::classify_ram_fit(14 * gib, Some(16 * gib)), ("heavy", "May OOM".into()));
    assert_eq!(models::classify_ram_fit(4 * gib, None), ("unknown", "Unknown".into()));

    let installed = vec!["Qwen2.5-1.5B-Instruct-4bit".to_owned()];
    let recs_16 = models::catalog_recommendations(&installed, Some(16 * gib));
    let qwen_small = recs_16.iter().find(|r| r["name"] == "Qwen2.5-1.5B-Instruct-4bit").unwrap();
    assert_eq!(qwen_small["installed"], true);
    assert_eq!(qwen_small["ram_fit"], "comfortable");
    assert_eq!(qwen_small["repo_id"], "mlx-community/Qwen2.5-1.5B-Instruct-4bit");

    let muse_16 = recs_16.iter().find(|r| r["name"] == "Muse-Glimmer-30B-4bit").unwrap();
    assert_eq!(muse_16["installed"], false);
    assert_eq!(muse_16["ram_fit"], "heavy");

    let recs_64 = models::catalog_recommendations(&installed, Some(64 * gib));
    let muse_64 = recs_64.iter().find(|r| r["name"] == "Muse-Glimmer-30B-4bit").unwrap();
    assert_eq!(muse_64["ram_fit"], "comfortable");
}

#[test]
fn stream_tracker_and_strip_thinking_parse_harmony_channels() {
    let raw = r#"<|channel|>analysis<|message|>User says "hi". Simple greeting. Should respond politely.<|end|><|start|>assistant<|channel|>final<|message|>Hello! How can I help you today?<|return|>"#;

    // Single chunk
    let mut single = StreamTracker::new();
    let mut out = single.consume_delta(&json!({"content": raw}));
    if let Some(tail) = single.close_reasoning() {
        out.push_str(&tail);
    }
    assert_eq!(
        out,
        "<think>\nUser says \"hi\". Simple greeting. Should respond politely.\n</think>\n\nHello! How can I help you today?"
    );

    // Split across awkward Harmony token boundaries
    let chunks = [
        "<|",
        "channel|>analy",
        "sis<|mess",
        "age|>User says \"hi\".",
        " Simple greeting. Should respond politely.<",
        "|end|><|start|>assistant<|channel|>",
        "final<|message|>Hello! ",
        "How can I help you today?<|ret",
        "urn|>",
    ];
    let mut chunked = StreamTracker::new();
    let mut streamed = String::new();
    for piece in chunks {
        streamed.push_str(&chunked.consume_delta(&json!({"content": piece})));
    }
    if let Some(tail) = chunked.close_reasoning() {
        streamed.push_str(&tail);
    }
    assert_eq!(streamed, out);

    // Both raw Harmony and normalized <think> reduce cleanly for multi-turn history
    assert_eq!(sessions::strip_thinking(raw), "Hello! How can I help you today?");
    assert_eq!(sessions::strip_thinking(&out), "Hello! How can I help you today?");

    // Unrelated <|...|> tokens pass through untouched
    let mut unrelated = StreamTracker::new();
    assert_eq!(
        unrelated.consume_delta(&json!({"content": "Keep <|custom|> token"})),
        "Keep <|custom|> token"
    );
}

#[test]
fn local_config_saves_reloads_and_deletes_cleanly() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("nested").join("config.json");
    assert!(SavedConfig::load(&path).model_dir.is_none());

    let cfg = LocalConfig {
        model_dir: dir.path().to_path_buf(),
        existing_models_dir: None,
        python: "/custom/venv/bin/python".into(),
        hf_python: "/custom/hf/bin/python".into(),
        ollama_url: "http://127.0.0.1:11434".into(),
        openai_api_enabled: false,
    };
    SavedConfig::save(&path, &cfg)?;
    let loaded = SavedConfig::load(&path);
    assert_eq!(loaded.model_dir.as_deref(), Some(dir.path()));
    assert_eq!(loaded.python.as_deref(), Some("/custom/venv/bin/python"));
    assert_eq!(loaded.hf_python.as_deref(), Some("/custom/hf/bin/python"));
    assert_eq!(loaded.openai_api_enabled, Some(false));

    SavedConfig::delete(&path)?;
    assert!(!path.exists());
    SavedConfig::delete(&path)?; // idempotent
    Ok(())
}

fn make_test_app(root: &std::path::Path, ollama_url: &str, config_path: Option<PathBuf>) -> Arc<App> {
    let initial_cfg = LocalConfig {
        model_dir: root.to_path_buf(),
        existing_models_dir: None,
        python: "python3".into(),
        hf_python: "python3".into(),
        ollama_url: ollama_url.into(),
        openai_api_enabled: true,
    };
    Arc::new(App {
        config: Mutex::new(initial_cfg.clone()),
        startup_defaults: initial_cfg,
        config_path,
        project: None,
        remote: None,
        client: reqwest::Client::builder().no_proxy().build().unwrap(),
        runtime: Default::default(),
        loaded: Default::default(),
        loaded_pid: Default::default(),
        loading: Default::default(),
        active: Default::default(),
        download: Mutex::new(download::status("idle", None, 0, None)),
        sessions: Mutex::new(SessionStore::new(Some("ornith".into()))),
        chat_search: Mutex::new(String::new()),
        env_status: Mutex::new(runtime::RuntimeEnvStatus {
            mlx_python: "python3".into(),
            hf_python: "python3".into(),
            has_mlx_lm: true,
            has_mlx_vlm: true,
            mlx_vlm_version: Some("0.8.4".into()),
            has_hf_transformers: true,
        }),
        hf: "hf".into(),
        env_hf_token: None,
        session_hf_token: Mutex::new(None),
        hf_user: Mutex::new(None),
        host: Ipv4Addr::LOCALHOST,
        port: 8765,
        authorization: None,
    })
}

#[tokio::test]
async fn config_api_validates_and_updates_local_settings() -> Result<()> {
    let root = tempfile::tempdir()?;
    let other_dir = tempfile::tempdir()?;
    let cfg_file = root.path().join("saved-config.json");
    let app = make_test_app(root.path(), "http://127.0.0.1:11434", Some(cfg_file.clone()));

    let Json(initial) = get_config(State(app.clone())).await;
    assert_eq!(initial["openai_api_enabled"], true);
    assert_eq!(initial["openai_base_url"], "http://127.0.0.1:8765/v1");
    assert_eq!(initial["model_dir_exists"], true);

    // Invalid directory rejected
    let err = update_config(
        State(app.clone()),
        Json(UpdateConfigRequest {
            model_dir: Some("/definitely/missing/dir/xyz".into()),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert_eq!(err.0, StatusCode::BAD_REQUEST);

    // Valid update persists to disk and updates live config
    let Json(updated) = update_config(
        State(app.clone()),
        Json(UpdateConfigRequest {
            model_dir: Some(other_dir.path().display().to_string()),
            ollama_url: Some("http://localhost:11435/".into()),
            openai_api_enabled: Some(false),
            ..Default::default()
        }),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.1))?;
    assert_eq!(updated["model_dir"], other_dir.path().display().to_string());
    assert_eq!(updated["ollama_url"], "http://localhost:11435");
    assert_eq!(updated["openai_api_enabled"], false);
    assert!(cfg_file.is_file());

    // Reset restores startup defaults and deletes saved file
    let Json(reset) = update_config(
        State(app.clone()),
        Json(UpdateConfigRequest {
            reset: Some(true),
            ..Default::default()
        }),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.1))?;
    assert_eq!(reset["model_dir"], root.path().display().to_string());
    assert_eq!(reset["openai_api_enabled"], true);
    assert!(!cfg_file.exists());
    Ok(())
}

#[tokio::test]
async fn openai_v1_models_and_disabled_gate() -> Result<()> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("ornith");
    fs::create_dir(&model)?;
    fs::write(model.join("config.json"), r#"{"model_type":"llama","quantization":{"bits":4}}"#)?;
    fs::write(model.join("model.safetensors"), b"weights")?;

    // Unbound port so Ollama probe returns offline cleanly
    let dead = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let dead_addr = dead.local_addr()?;
    drop(dead);
    let app = make_test_app(root.path(), &format!("http://{dead_addr}"), None);
    *app.loaded.lock().unwrap() = Some("ornith".into());

    let resp = openai_models(State(app.clone())).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await?;
    let body: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(body["object"], "list");
    let item = body["data"].as_array().unwrap().iter().find(|m| m["id"] == "ornith").unwrap();
    assert_eq!(item["object"], "model");
    assert_eq!(item["owned_by"], "local-mlx");
    assert_eq!(item["loaded"], true);

    // Gate blocks when disabled
    app.config.lock().unwrap().openai_api_enabled = false;
    let blocked = openai_models(State(app.clone())).await;
    assert_eq!(blocked.status(), StatusCode::FORBIDDEN);
    let blocked_chat = openai_chat_completions(
        State(app),
        Json(json!({"model": "ornith", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(blocked_chat.status(), StatusCode::FORBIDDEN);
    Ok(())
}

#[tokio::test]
async fn openai_v1_chat_completions_proxies_ollama_stream_and_json() -> Result<()> {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            if body["stream"].as_bool() == Some(true) {
                let sse = "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n";
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap();
            }
            let harmony = r#"<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>Hello via API!<|return|>"#;
            Json(json!({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": harmony },
                    "finish_reason": "stop"
                }]
            }))
            .into_response()
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_router).await;
    });

    let root = tempfile::tempdir()?;
    let app = make_test_app(root.path(), &format!("http://{addr}"), None);

    // Non-streaming JSON rewrites model and strips Harmony channels into reasoning_content
    let resp = openai_chat_completions(
        State(app.clone()),
        Json(json!({
            "model": "ollama:gemma3:4b",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await?;
    let parsed: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(parsed["model"], "ollama:gemma3:4b");
    assert_eq!(parsed["choices"][0]["message"]["content"], "Hello via API!");
    assert_eq!(parsed["choices"][0]["message"]["reasoning_content"], "plan");

    // Streaming SSE forwards bytes cleanly
    let stream_resp = openai_chat_completions(
        State(app),
        Json(json!({
            "model": "ollama:gemma3:4b",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(stream_resp.status(), StatusCode::OK);
    assert_eq!(
        stream_resp.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    let sse_bytes = axum::body::to_bytes(stream_resp.into_body(), 1024 * 1024).await?;
    let sse_text = String::from_utf8(sse_bytes.to_vec())?;
    assert!(sse_text.contains("\"content\":\"Hi\""));
    assert!(sse_text.contains("[DONE]"));

    server.abort();
    Ok(())
}

#[test]
fn resolves_relocatable_hf_vlm_server_script() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let env_script = dir.path().join("override.py");
    fs::write(&env_script, "# override")?;
    assert_eq!(
        runtime::resolve_hf_vlm_server_script(env_script.to_str(), None),
        env_script
    );

    let bin_dir = dir.path().join("Contents/Resources/bin");
    let scripts_dir = dir.path().join("Contents/Resources/scripts");
    fs::create_dir_all(&bin_dir)?;
    fs::create_dir_all(&scripts_dir)?;
    let bundled = scripts_dir.join("hf_vlm_server.py");
    fs::write(&bundled, "# bundled")?;
    let exe = bin_dir.join("local-mlx-a2ui");
    let resolved = runtime::resolve_hf_vlm_server_script(None, Some(&exe));
    assert_eq!(resolved, bin_dir.join("../scripts/hf_vlm_server.py"));
    assert!(resolved.is_file());

    let fallback = runtime::hf_vlm_server_script();
    assert!(fallback.ends_with("scripts/hf_vlm_server.py"));
    Ok(())
}

#[tokio::test]
async fn landing_route_redirects_and_serves_assets() -> Result<()> {
    let dir = resolve_landing_dir(std::path::Path::new("/nonexistent/web/dist"))
        .context("resolve_landing_dir should locate repo landing/ directory")?;
    assert!(dir.join("index.html").is_file());

    let app_router = Router::new()
        .route(
            "/landing",
            get(|| async { axum::response::Redirect::permanent("/landing/") }),
        )
        .nest_service("/landing/", ServeDir::new(&dir));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app_router).await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;

    let redir = client.get(format!("http://{addr}/landing")).send().await?;
    assert_eq!(redir.status(), reqwest::StatusCode::PERMANENT_REDIRECT);
    assert_eq!(
        redir.headers().get(header::LOCATION).and_then(|v| v.to_str().ok()),
        Some("/landing/")
    );

    let html_resp = client.get(format!("http://{addr}/landing/")).send().await?;
    assert_eq!(html_resp.status(), reqwest::StatusCode::OK);
    let html = html_resp.text().await?;
    assert!(html.to_ascii_lowercase().contains("<!doctype html>"));

    let css_resp = client.get(format!("http://{addr}/landing/style.css")).send().await?;
    assert_eq!(css_resp.status(), reqwest::StatusCode::OK);

    server.abort();
    Ok(())
}
