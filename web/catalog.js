import { z } from "zod";
import { html, nothing } from "lit";
import { basicCatalog, WeightSchema } from "@a2ui/web_core/catalogs/basic/v1";
import { A2uiLitElement } from "@a2ui/web_core/universal";
import {
  DynamicBooleanSchema,
  DynamicNumberSchema,
  DynamicStringSchema,
  DynamicValueSchema,
} from "@a2ui/web_core/v1_0";

export const BASIC_CATALOG_ID = basicCatalog.id;
export const LOCAL_AI_CATALOG_ID = "https://localai.dev/a2ui/v1/catalog.json";

function toWebComponentImpl(element, api) {
  return { ...api, tagName: element.tagName, element };
}

function dispatchSurfaceAction(el, name, context = {}) {
  const surface = el.context?.dataContext?.surface;
  if (!surface) return;
  const sourceId = el.context?.componentModel?.id ?? name;
  void surface.dispatchAction({ event: { name, context } }, sourceId);
}

function formatSize(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

// ---------------------------------------------------------------------------
// 1. LocalTopbar
// ---------------------------------------------------------------------------
const LocalTopbarApi = {
  name: "LocalTopbar",
  schema: z
    .object({
      selectedModel: DynamicStringSchema,
      loadedModel: DynamicStringSchema,
      loadingModel: DynamicStringSchema,
      activeModel: DynamicStringSchema,
      memoryBytes: DynamicNumberSchema,
      models: DynamicValueSchema,
      remote: DynamicBooleanSchema,
      generating: DynamicBooleanSchema,
      hasMessages: DynamicBooleanSchema,
      contextMeter: DynamicStringSchema,
      modelDir: DynamicStringSchema,
      activeTab: DynamicStringSchema,
      sidebarCollapsed: DynamicBooleanSchema,
      weight: WeightSchema.optional(),
    })
    .strict(),
};

export class LocalTopbarElement extends A2uiLitElement {
  updated(changed) {
    super.updated(changed);
    const select = this.querySelector("#quick-model-select");
    const sel = String(this.controller?.props?.selectedModel ?? "");
    if (select && sel && Array.from(select.options).some(o => o.value === sel)) {
      if (select.value !== sel) select.value = sel;
    }
  }

  render() {
    const props = this.controller?.props;
    if (!props) return nothing;

    const models = Array.isArray(props.models) ? props.models : [];
    const currentSel = String(props.selectedModel ?? "");
    const loadedModel = String(props.loadedModel ?? "");
    const loadingModel = String(props.loadingModel ?? "");
    const activeModel = String(props.activeModel ?? "");
    const memBytes = Number(props.memoryBytes ?? 0);
    const ram = memBytes > 0 ? ` · ${formatSize(memBytes)}` : "";
    const isRemote = Boolean(props.remote);
    const generating = Boolean(props.generating);
    const hasMessages = Boolean(props.hasMessages);
    const activeTab = String(props.activeTab || "chat");
    const sidebarCollapsed = Boolean(props.sidebarCollapsed);
    const modelDir = String(props.modelDir ?? "");

    const selectedEntry = models.find(m => m && m.name === currentSel) ?? null;
    const isOllama =
      selectedEntry?.backend === "ollama" || currentSel.startsWith("ollama:");

    let stateText = isOllama ? "Ollama" : "Ready";
    let stateClass = "quick-model-state";
    let showLoad = !isRemote && !isOllama && Boolean(currentSel);
    let showUnload = false;

    if (loadingModel) {
      stateText = `Loading · ${loadingModel}…`;
      stateClass = "quick-model-state is-loading";
      showLoad = false;
      showUnload = false;
    } else if (activeModel) {
      stateText = `Generating${ram}`;
      stateClass = "quick-model-state is-loading";
      showLoad = false;
      showUnload = false;
    } else if (loadedModel && (!currentSel || loadedModel === currentSel)) {
      stateText = `Loaded${ram}`;
      stateClass = "quick-model-state is-loaded";
      showLoad = false;
      showUnload = !isRemote;
    } else if (loadedModel) {
      stateText = `${loadedModel} in RAM`;
      stateClass = "quick-model-state is-loaded";
      showLoad = !isRemote && !isOllama && Boolean(currentSel);
      showUnload = !isRemote;
    }

    const compactCtx = String(props.contextMeter ?? "")
      .replace(/^Context:\s*/i, "")
      .replace(/\s*·\s*MLX RAM:.*$/i, "")
      .trim();

    const formatOptionLabel = m => {
      const labelName =
        m.backend === "ollama"
          ? m.ollama_name || String(m.name || "").replace(/^ollama:/, "")
          : String(m.name || "");
      const providerTag =
        m.backend === "ollama"
          ? `${m.kind || "LM"} · Ollama`
          : m.backend === "hf_vlm_server"
            ? `${m.kind || "LM"} · HF`
            : String(m.kind || "LM");
      return `${labelName} (${providerTag}${m.quantization_label ? ` · ${m.quantization_label}` : ""})`;
    };

    const busy = generating || Boolean(loadingModel);

    return html`
      <div class="topbar-left">
        <button
          type="button"
          id="sidebar-expand-btn"
          class="icon-btn sidebar-expand-btn"
          aria-label="Show sidebar"
          title="Toggle sidebar (⌘\\)"
          aria-expanded=${String(!sidebarCollapsed)}
          ?hidden=${!sidebarCollapsed}
          @click=${() => dispatchSurfaceAction(this, "toggle_sidebar", {})}
        >
          <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="3" y="4" width="18" height="16" rx="2.5"></rect>
            <path d="M9 4v16"></path>
          </svg>
        </button>

        <div id="quick-model-bar" class="model-picker-group">
          <label class="visually-hidden" for="quick-model-select">Active model</label>
          <select
            id="quick-model-select"
            class="quick-model-select"
            aria-label="Active model"
            ?disabled=${busy || (!models.length && !currentSel)}
            @change=${event => {
              const val = event.target.value;
              if (!val || busy) return;
              dispatchSurfaceAction(this, "select", { model: [val] });
            }}
          >
            ${models.length
              ? models.map(
                  m => html`
                    <option value=${m.name} ?selected=${m.name === currentSel}>
                      ${formatOptionLabel(m)}
                    </option>
                  `,
                )
              : currentSel
                ? html`<option value=${currentSel} selected>${currentSel}</option>`
                : html`<option value="" selected>No model installed</option>`}
          </select>

          <span id="quick-model-state" class=${stateClass}>
            <span class="status-dot" aria-hidden="true"></span>
            <span id="quick-model-state-text">${stateText}</span>
          </span>

          <button
            type="button"
            id="quick-load-btn"
            class="pill-btn"
            ?hidden=${!showLoad}
            ?disabled=${busy}
            @click=${() => {
              if (!currentSel || busy) return;
              dispatchSurfaceAction(this, "load", { model: [currentSel] });
            }}
          >
            Load
          </button>

          <button
            type="button"
            id="quick-unload-btn"
            class="pill-btn"
            ?hidden=${!showUnload}
            ?disabled=${busy}
            @click=${() => {
              if (busy) return;
              dispatchSurfaceAction(this, "unload", {});
            }}
          >
            Unload
          </button>
        </div>
      </div>

      <div class="topbar-right">
        <div id="topbar-chat-actions" class="topbar-actions" ?hidden=${activeTab !== "chat"}>
          <span id="topbar-context-meter" class="context-pill" ?hidden=${!hasMessages || !compactCtx}>
            ${compactCtx}
          </span>
          <button
            type="button"
            id="topbar-settings-btn"
            class="topbar-btn"
            title="Generation settings (⌘,)"
            @click=${() => dispatchSurfaceAction(this, "open_settings", { tab: "generation" })}
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"></path>
            </svg>
            <span>Tune</span>
          </button>
          <button
            type="button"
            id="topbar-export-btn"
            class="topbar-btn"
            title="Export conversation as Markdown"
            @click=${() => dispatchSurfaceAction(this, "export_chat", {})}
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"></path>
            </svg>
            <span>Export .md</span>
          </button>
          <button
            type="button"
            id="topbar-clear-btn"
            class="topbar-btn"
            title="Clear conversation"
            ?disabled=${generating || !hasMessages}
            @click=${() => dispatchSurfaceAction(this, "clear", {})}
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"></path>
            </svg>
            <span>Clear</span>
          </button>
        </div>

        <div id="topbar-models-actions" class="topbar-actions" ?hidden=${activeTab !== "model-check"}>
          <button
            type="button"
            id="models-dir-badge"
            class="context-pill context-pill-btn"
            title=${modelDir ? `Model download folder: ${modelDir}` : "Open Local Configuration settings"}
            ?hidden=${!modelDir}
            @click=${() => dispatchSurfaceAction(this, "open_settings", { tab: "local" })}
          >
            ${modelDir}
          </button>
          <button
            type="button"
            id="mc-refresh-btn"
            class="topbar-btn"
            @click=${() => dispatchSurfaceAction(this, "refresh_models_hub", {})}
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M21 12a9 9 0 1 1-2.64-6.36L21 8"></path>
              <path d="M21 3v5h-5"></path>
            </svg>
            <span>Refresh</span>
          </button>
        </div>
      </div>
    `;
  }
}
LocalTopbarElement.tagName = "local-a2ui-topbar";
const LocalTopbarImpl = toWebComponentImpl(LocalTopbarElement, LocalTopbarApi);

// ---------------------------------------------------------------------------
// 2. LocalChatHistory
// ---------------------------------------------------------------------------
const LocalChatHistoryApi = {
  name: "LocalChatHistory",
  schema: z
    .object({
      sessions: DynamicValueSchema,
      activeSessionId: DynamicValueSchema,
      searchQuery: DynamicStringSchema,
      generating: DynamicBooleanSchema,
      weight: WeightSchema.optional(),
    })
    .strict(),
};

export class LocalChatHistoryElement extends A2uiLitElement {
  constructor() {
    super();
    this._searchTimer = undefined;
  }

  disconnectedCallback() {
    clearTimeout(this._searchTimer);
    super.disconnectedCallback();
  }

  updated(changed) {
    super.updated(changed);
    const input = this.querySelector("#sidebar-chat-search");
    if (input && document.activeElement !== input) {
      const next = String(this.controller?.props?.searchQuery ?? "");
      if (input.value !== next) input.value = next;
    }
  }

  render() {
    const props = this.controller?.props;
    if (!props) return nothing;

    const sessions = Array.isArray(props.sessions) ? props.sessions : [];
    const activeRaw = props.activeSessionId;
    const activeId = Array.isArray(activeRaw) ? activeRaw[0] : activeRaw;
    const busy = Boolean(props.generating);

    return html`
      <section id="sidebar-chats-section" class="sidebar-chats-section" aria-label="Conversations">
        <div class="sidebar-section-head">
          <span class="sidebar-section-label">Chats</span>
        </div>
        <div class="sidebar-search-wrap">
          <svg class="sidebar-search-icon" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
            <circle cx="11" cy="11" r="7"></circle>
            <path d="M20 20l-3.5-3.5"></path>
          </svg>
          <input
            type="search"
            id="sidebar-chat-search"
            class="sidebar-search-input"
            placeholder="Search chats…"
            aria-label="Search chats"
            @input=${event => {
              const query = event.target.value ?? "";
              clearTimeout(this._searchTimer);
              this._searchTimer = setTimeout(() => {
                dispatchSurfaceAction(this, "filter_chats", { chat_search: query });
              }, 180);
            }}
          />
        </div>
        <ul id="sidebar-chat-list" class="chat-history-list" aria-label="Saved conversations">
          ${sessions.length === 0
            ? html`<li class="chat-history-empty">No matching conversations.</li>`
            : sessions.map(item => {
                const isActive = item.id === activeId;
                const title = item.title || "New chat";
                return html`
                  <li class=${isActive ? "chat-history-item is-active" : "chat-history-item"}>
                    <button
                      type="button"
                      class="chat-history-select"
                      aria-current=${isActive ? "true" : nothing}
                      ?disabled=${busy && !isActive}
                      @click=${() => {
                        if (busy) return;
                        dispatchSurfaceAction(this, "switch_chat", {
                          session_id: [item.id],
                        });
                      }}
                    >
                      <span class="chat-history-title">${title}</span>
                      ${item.message_count > 0
                        ? html`<span class="chat-history-count">${String(item.message_count)}</span>`
                        : nothing}
                    </button>
                    <div class="chat-history-actions">
                      <button
                        type="button"
                        class="chat-row-btn"
                        title="Rename chat"
                        aria-label=${`Rename ${title}`}
                        ?disabled=${busy}
                        @click=${event => {
                          event.stopPropagation();
                          if (busy) return;
                          dispatchSurfaceAction(this, "rename_chat_prompt", {
                            session_id: item.id,
                            title,
                          });
                        }}
                      >
                        <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                          <path d="M12 20h9"></path>
                          <path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"></path>
                        </svg>
                      </button>
                      <button
                        type="button"
                        class="chat-row-btn is-danger"
                        title="Delete chat"
                        aria-label=${`Delete ${title}`}
                        ?disabled=${busy}
                        @click=${event => {
                          event.stopPropagation();
                          if (busy) return;
                          dispatchSurfaceAction(this, "delete_chat_prompt", {
                            session_id: item.id,
                            title,
                          });
                        }}
                      >
                        <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                          <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"></path>
                        </svg>
                      </button>
                    </div>
                  </li>
                `;
              })}
        </ul>
      </section>
    `;
  }
}
LocalChatHistoryElement.tagName = "local-a2ui-chat-history";
const LocalChatHistoryImpl = toWebComponentImpl(LocalChatHistoryElement, LocalChatHistoryApi);

// ---------------------------------------------------------------------------
// 3. LocalSidebarFooter
// ---------------------------------------------------------------------------
const LocalSidebarFooterApi = {
  name: "LocalSidebarFooter",
  schema: z
    .object({
      hostMemoryBytes: DynamicNumberSchema,
      loadedModel: DynamicStringSchema,
      loadingModel: DynamicStringSchema,
      activeModel: DynamicStringSchema,
      memoryBytes: DynamicNumberSchema,
      weight: WeightSchema.optional(),
    })
    .strict(),
};

export class LocalSidebarFooterElement extends A2uiLitElement {
  render() {
    const props = this.controller?.props;
    if (!props) return nothing;

    const hostRam = Number(props.hostMemoryBytes ?? 0);
    const loadedModel = String(props.loadedModel ?? "");
    const loadingModel = String(props.loadingModel ?? "");
    const activeModel = String(props.activeModel ?? "");
    const memBytes = Number(props.memoryBytes ?? 0);
    const ram = memBytes > 0 ? ` · ${formatSize(memBytes)}` : "";

    const ramLabel = hostRam > 0 ? `${Math.round(hostRam / 1024 ** 3)} GB Unified` : "Apple Silicon";
    let ramSub = "Idle · Local only";
    let dotClass = "status-dot";
    if (loadingModel) {
      ramSub = `Loading ${loadingModel}…`;
      dotClass = "status-dot is-loading";
    } else if (activeModel) {
      ramSub = `${activeModel}${ram}`;
      dotClass = "status-dot is-loading";
    } else if (loadedModel) {
      ramSub = `${loadedModel}${ram}`;
      dotClass = "status-dot is-loaded";
    }

    return html`
      <footer class="sidebar-footer">
        <button
          type="button"
          id="sidebar-ram-btn"
          class="sidebar-ram-btn"
          title="Open Models & hardware fit"
          @click=${() => dispatchSurfaceAction(this, "open_models", {})}
        >
          <span id="sidebar-ram-dot" class=${dotClass} aria-hidden="true"></span>
          <span class="sidebar-ram-text">
            <span id="sidebar-ram-label" class="sidebar-ram-label">${ramLabel}</span>
            <span id="sidebar-ram-sub" class="sidebar-ram-sub">${ramSub}</span>
          </span>
        </button>
        <div class="sidebar-footer-actions">
          <button
            type="button"
            id="sidebar-settings-btn"
            class="icon-btn"
            aria-label="Generation settings"
            title="Generation settings (⌘,)"
            @click=${() => dispatchSurfaceAction(this, "open_settings", { tab: "generation" })}
          >
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"></path>
            </svg>
          </button>
          <button
            type="button"
            id="theme-toggle-btn"
            class="icon-btn"
            aria-label="Switch appearance"
            title="Switch light / dark theme"
            @click=${() => dispatchSurfaceAction(this, "toggle_theme", {})}
          >
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
            </svg>
          </button>
        </div>
      </footer>
    `;
  }
}
LocalSidebarFooterElement.tagName = "local-a2ui-sidebar-footer";
const LocalSidebarFooterImpl = toWebComponentImpl(
  LocalSidebarFooterElement,
  LocalSidebarFooterApi,
);

// ---------------------------------------------------------------------------
// 4. LocalChatEmpty
// ---------------------------------------------------------------------------
const LocalChatEmptyApi = {
  name: "LocalChatEmpty",
  schema: z
    .object({
      messages: DynamicValueSchema,
      modelLabel: DynamicStringSchema,
      modelFit: DynamicStringSchema,
      weight: WeightSchema.optional(),
    })
    .strict(),
};

export class LocalChatEmptyElement extends A2uiLitElement {
  willUpdate(changed) {
    super.willUpdate(changed);
    const msgs = this.controller?.props?.messages;
    this.hidden = Array.isArray(msgs) && msgs.length > 0;
  }

  render() {
    const props = this.controller?.props;
    if (!props) return nothing;

    const msgs = props.messages;
    if (Array.isArray(msgs) && msgs.length > 0) {
      this.hidden = true;
      return nothing;
    }
    this.hidden = false;

    const modelLabel = String(props.modelLabel ?? "");
    const modelFit = String(props.modelFit ?? "");
    const pillText = modelLabel
      ? modelFit
        ? `${modelLabel} · ${modelFit}`
        : modelLabel
      : "Open Models to get started";

    return html`
      <div id="chat-empty-state" class="chat-empty-state">
        <div class="empty-emblem" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
            <path d="M9 12l2 2 4-4"></path>
          </svg>
        </div>
        <h2>Private AI on your Mac</h2>
        <p>Runs open-weight models locally on Apple Silicon. Nothing leaves your Mac.</p>
        <button
          type="button"
          id="empty-model-pill"
          class="empty-model-pill"
          @click=${() => dispatchSurfaceAction(this, "open_models", {})}
        >
          <span class="status-dot" aria-hidden="true"></span>
          <span id="empty-model-pill-text">${pillText}</span>
        </button>
      </div>
    `;
  }
}
LocalChatEmptyElement.tagName = "local-a2ui-chat-empty";
const LocalChatEmptyImpl = toWebComponentImpl(LocalChatEmptyElement, LocalChatEmptyApi);

// ---------------------------------------------------------------------------
// 5. LocalChatComposer
// ---------------------------------------------------------------------------
const LocalChatComposerApi = {
  name: "LocalChatComposer",
  schema: z
    .object({
      generating: DynamicBooleanSchema,
      canRegenerate: DynamicBooleanSchema,
      activity: DynamicStringSchema,
      thinkingMode: DynamicStringSchema,
      selectedModelKind: DynamicStringSchema,
      attachments: DynamicValueSchema,
      voiceSupported: DynamicBooleanSchema,
      voiceActive: DynamicBooleanSchema,
      weight: WeightSchema.optional(),
    })
    .strict(),
};

export class LocalChatComposerElement extends A2uiLitElement {
  render() {
    const props = this.controller?.props;
    if (!props) return nothing;

    const generating = Boolean(props.generating);
    const canRegenerate = Boolean(props.canRegenerate);
    const rawActivity = String(props.activity ?? "");
    const activity = !rawActivity || rawActivity.startsWith("Ready") ? "" : rawActivity;
    const thinkRaw = String(props.thinkingMode || "auto");
    const thinkLabel =
      thinkRaw === "on" ? "Think: On" : thinkRaw === "off" ? "Think: Off" : "Think: Auto";
    const kind = String(props.selectedModelKind ?? "");
    const att = props.attachments && typeof props.attachments === "object" ? props.attachments : {};
    const images = Array.isArray(att.images) ? att.images : [];
    const files = Array.isArray(att.files) ? att.files : [];
    const attError = String(att.error ?? "");
    const voiceSupported = Boolean(props.voiceSupported);
    const voiceActive = Boolean(props.voiceActive);

    const hint =
      kind === "VLM"
        ? "Drop/attach files · VLM ready: paste (⌘V) or drop up to 4 images"
        : kind === "LM"
          ? "Drop/attach text/code files · Switch to a VLM checkpoint for images"
          : "Drop or attach text/code files · Paste (⌘V) images for VLM";

    return html`
      <div id="chat-composer" class="chat-composer">
        <input
          type="file"
          id="image-input"
          accept="image/png,image/jpeg,image/webp,image/gif"
          multiple
          hidden
          @change=${event => {
            const input = event.target;
            const list = Array.from(input.files ?? []);
            input.value = "";
            if (list.length) {
              this.dispatchEvent(
                new CustomEvent("local-attach-images", {
                  bubbles: true,
                  composed: true,
                  detail: { files: list },
                }),
              );
            }
          }}
        />
        <input
          type="file"
          id="file-input"
          accept=".txt,.md,.rs,.py,.js,.ts,.tsx,.jsx,.json,.toml,.yaml,.yml,.css,.html,.xml,.sql,.sh,.csv,.log,.c,.h,.cpp,.hpp,.go,.java,.kt,.swift,.rb,.php,text/*"
          multiple
          hidden
          @change=${event => {
            const input = event.target;
            const list = Array.from(input.files ?? []);
            input.value = "";
            if (list.length) {
              this.dispatchEvent(
                new CustomEvent("local-attach-files", {
                  bubbles: true,
                  composed: true,
                  detail: { files: list },
                }),
              );
            }
          }}
        />

        <div id="attachment-previews" class="attachment-previews" aria-live="polite">
          ${images.map(
            (item, idx) => html`
              <div class="attachment-chip">
                <img class="attachment-thumb" src=${item.dataUrl} alt=${item.name || "Image attachment"} />
                <button
                  type="button"
                  class="attachment-remove"
                  aria-label=${`Remove ${item.name || "image"}`}
                  @click=${() => dispatchSurfaceAction(this, "remove_attachment", { kind: "image", index: idx })}
                >
                  ×
                </button>
              </div>
            `,
          )}
          ${files.map(
            (item, idx) => html`
              <div class="attachment-chip">
                <span class="attachment-file-name">${item.name}</span>
                <span class="attachment-file-size">${formatSize(item.size)}</span>
                <button
                  type="button"
                  class="attachment-remove"
                  aria-label=${`Remove ${item.name || "file"}`}
                  @click=${() => dispatchSurfaceAction(this, "remove_attachment", { kind: "file", index: idx })}
                >
                  ×
                </button>
              </div>
            `,
          )}
        </div>

        <p id="attachment-error" class="attachment-error" role="alert" ?hidden=${!attError}>
          ${attError}
        </p>

        <label class="visually-hidden" for="composer-input">Message</label>
        <textarea
          id="composer-input"
          class="composer-input"
          rows="1"
          placeholder="Message your local AI…"
        ></textarea>

        <div class="composer-bar">
          <div class="composer-tools">
            <button
              type="button"
              id="attach-file-btn"
              class="composer-chip"
              title="Attach text or code files"
              @click=${() => this.querySelector("#file-input")?.click()}
            >
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path>
              </svg>
              <span>File</span>
            </button>

            <button
              type="button"
              id="attach-image-btn"
              class="composer-chip"
              ?disabled=${kind === "LM"}
              title=${
                kind === "LM"
                  ? "Selected model is text-only (LM). Switch to a vision-enabled VLM checkpoint to attach images."
                  : "Attach PNG, JPEG, WebP, or GIF images"
              }
              @click=${() => this.querySelector("#image-input")?.click()}
            >
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <rect x="3" y="3" width="18" height="18" rx="3"></rect>
                <circle cx="8.5" cy="8.5" r="1.5"></circle>
                <path d="M21 15l-5-5L5 21"></path>
              </svg>
              <span>Image</span>
            </button>

            <button
              type="button"
              id="voice-dictate-btn"
              class="composer-chip"
              aria-pressed=${String(voiceActive)}
              title="Dictate message"
              ?hidden=${!voiceSupported}
              @click=${() => dispatchSurfaceAction(this, "toggle_voice", {})}
            >
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <rect x="9" y="2" width="6" height="12" rx="3"></rect>
                <path d="M5 10a7 7 0 0 0 14 0M12 19v3M8 22h8"></path>
              </svg>
              <span>Voice</span>
            </button>

            <button
              type="button"
              id="composer-think-btn"
              class="composer-chip"
              title="Cycle reasoning mode (Auto / On / Off)"
              @click=${() => dispatchSurfaceAction(this, "cycle_thinking", {})}
            >
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M12 3a6 6 0 0 0-3.5 10.9c.7.5 1.1 1.3 1.2 2.1h4.6c.1-.8.5-1.6 1.2-2.1A6 6 0 0 0 12 3z"></path>
                <path d="M9.5 19h5M10.5 22h3"></path>
              </svg>
              <span id="composer-think-label">${thinkLabel}</span>
            </button>
          </div>

          <div class="composer-submit">
            <span id="composer-activity" class="composer-activity" aria-live="polite">${activity}</span>
            <button
              type="button"
              id="composer-regen-btn"
              class="icon-btn"
              aria-label="Regenerate last response"
              title="Regenerate"
              ?hidden=${generating || !canRegenerate}
              @click=${() => {
                if (generating) return;
                dispatchSurfaceAction(this, "regenerate", {});
              }}
            >
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M21 12a9 9 0 1 1-2.64-6.36L21 8"></path>
                <path d="M21 3v5h-5"></path>
              </svg>
            </button>
            <button
              type="button"
              id="composer-stop-btn"
              class="stop-btn"
              aria-label="Stop generation"
              title="Stop (Esc)"
              ?hidden=${!generating}
              @click=${() => dispatchSurfaceAction(this, "stop", {})}
            >
              <svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true">
                <rect x="5" y="5" width="14" height="14" rx="2.5"></rect>
              </svg>
              <span>Stop</span>
            </button>
            <button
              type="button"
              id="composer-send-btn"
              class="send-btn"
              aria-label="Send message"
              title="Send (Enter)"
              ?hidden=${generating}
              ?disabled=${generating}
              @click=${() => {
                if (generating) return;
                const textarea = this.querySelector("#composer-input");
                const promptText = textarea?.value ?? "";
                if (textarea) textarea.value = "";
                dispatchSurfaceAction(this, "send", { prompt: promptText });
              }}
            >
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M12 19V5M5 12l7-7 7 7"></path>
              </svg>
            </button>
          </div>
        </div>
        <span id="attachment-hint" class="visually-hidden">${hint}</span>
      </div>
    `;
  }
}
LocalChatComposerElement.tagName = "local-a2ui-chat-composer";
const LocalChatComposerImpl = toWebComponentImpl(
  LocalChatComposerElement,
  LocalChatComposerApi,
);

export const LOCAL_AI_COMPONENTS = [
  LocalTopbarImpl,
  LocalChatHistoryImpl,
  LocalSidebarFooterImpl,
  LocalChatEmptyImpl,
  LocalChatComposerImpl,
];

export const localAiCatalog = basicCatalog.derive({
  catalogId: LOCAL_AI_CATALOG_ID,
  components: [
    ...basicCatalog.components.keys(),
    ...LOCAL_AI_COMPONENTS,
  ],
});
