import "@a2ui/lit";
import {
  MessageProcessor,
  basicCatalog,
  injectBasicCatalogStyles,
  setMarkdownRenderer,
} from "@a2ui/web_core/v1_0";
import { receiveEvents, receiveNdjson, request } from "./transport.js";
import { doclangToMarkdown, renderMarkdownToHtml, unwrapMarkdownFence } from "./markdown.js";
import "./style.css";

injectBasicCatalogStyles();
setMarkdownRenderer(renderMarkdownToHtml);

const el = id => document.getElementById(id);
const json = async (path, data, signal, extra) => (await request(path, data, signal, extra)).json();
const version = "1.0";

const processor = new MessageProcessor([basicCatalog], action => void onAction(action));

let workSurfaceId = "chat";
let generation;
let currentFile;
let revision;
let proposal;
let fileBusy = false;
let wasDownloading = false;
let isLoadingModel = false;
let applyingServer = false;
let processQueue = Promise.resolve();
let userScrolledUp = false;
let scrollerBound = false;
let pollTimer;
let searchTimer;
let lastAnnouncement = "";
let lastCopyMessage = "";
let pendingImages = [];
let pendingFiles = [];
let selectedModelKind = null;
let selectedModelName = null;
let activeModeTab = "chat";
let modeTabController = null;
let lastStatusState = null;
let modelInspectData = null;
let modelCheckFilter = "all";
let modelCheckSearch = "";
let modelCheckRunning = false;
let modelsSubtab = "installed";
let modelsSubtabController = null;
let speechRecognition = null;
let speechActive = false;
let settingsPreset = "default";
let settingsThinking = "auto";
let settingsTabController = null;
const modelCheckResults = new Map();
const MC_PRESETS = {
  sanity: "Reply with a single short sentence confirming you are ready.",
  reasoning:
    "If a farmer harvests 240 kg of wheat per acre across 3.5 acres, what is the total yield in quintals (1 quintal = 100 kg)? Show the steps concisely.",
  coding: "Write a short Python function `is_prime(n: int) -> bool` with type hints and handle n <= 1.",
  agri: "उत्तर प्रदेश में जैविक गेहूं की खेती के लिए बुवाई का सही समय और मुख्य सावधानियां संक्षेप में बताएं।",
};
let docImage = null;
let docPdf = null;
let docPage = 1;
let docRawOutput = "";
let docRunning = false;
const copyTimers = new WeakMap();
const subscriptions = [];

function getStoredColorScheme() {
  try {
    const saved = localStorage.getItem("color-scheme");
    return saved === "light" || saved === "dark" ? saved : null;
  } catch {
    return null;
  }
}

function getSystemColorScheme() {
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(scheme) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute("content", scheme);
  const root = document.documentElement;
  root.classList.remove("a2ui-light", "a2ui-dark");
  if (scheme === "light") root.classList.add("a2ui-light");
  if (scheme === "dark") root.classList.add("a2ui-dark");
}

function initTheme() {
  const saved = getStoredColorScheme();
  applyTheme(saved ?? "light dark");
  window.addEventListener("storage", event => {
    if (event.key !== "color-scheme") return;
    applyTheme(event.newValue === "dark" || event.newValue === "light" ? event.newValue : "light dark");
  });
}

function toggleTheme() {
  const system = getSystemColorScheme();
  const rendered = getStoredColorScheme() ?? system;
  const target = rendered === "dark" ? "light" : "dark";
  let nextMeta = target;
  try {
    if (target === system) {
      localStorage.removeItem("color-scheme");
      nextMeta = "light dark";
    } else {
      localStorage.setItem("color-scheme", target);
    }
  } catch {
    // Storage blocked; still apply theme to current document
  }
  applyTheme(nextMeta);
  announceStatus(
    nextMeta === "light dark"
      ? `Theme reset to system (${target}).`
      : `Switched to ${target} theme.`,
  );
}

function announceStatus(message) {
  const region = el("sr-status");
  if (!region || !message) return;
  let text = String(message);
  if (text === lastAnnouncement) text += "\u00A0";
  lastAnnouncement = text;
  region.textContent = "";
  requestAnimationFrame(() => {
    region.textContent = text;
  });
}

function syncDocumentTitle() {
  if (workSurfaceId !== "chat") return;
  const header = String(getData("chat", "/session_header") ?? "");
  const match = header.match(/^\*\*(.+?)\*\*/);
  const title = match?.[1]?.trim();
  document.title = title ? `${title} · Local AI` : "Local AI · Apple Silicon";
}

function applyMessages(messages) {
  if (!Array.isArray(messages) || !messages.length) return processQueue;
  processQueue = processQueue.then(async () => {
    applyingServer = true;
    try {
      await processor.processMessagesAsync(messages);
      if (messages.some(m => m.updateDataModel?.path === "/session_header")) {
        syncDocumentTitle();
      }
    } finally {
      applyingServer = false;
    }
  });
  return processQueue;
}

function updateData(surfaceId, path, value) {
  return applyMessages([{ version, updateDataModel: { surfaceId, path, value } }]);
}

function mountSurface(id) {
  const surface = processor.getSurfaces().get(id);
  if (!surface) throw new Error(`A2UI did not create the ${id} surface.`);
  const host = document.createElement("a2ui-surface");
  host.surface = surface;
  el(id).replaceChildren(host);
  return surface;
}

function getData(surfaceId, path) {
  const surface = processor.getSurfaces().get(surfaceId);
  return surface?.dataModel?.get(path);
}

function getTranscriptScroller() {
  return (
    document.querySelector("#chat a2ui-list:has(> .a2ui-list-vertical)") ||
    document.querySelector('#chat [aria-label="Conversation messages"]')
  );
}

function isNearBottom(list) {
  return list.scrollHeight - list.scrollTop - list.clientHeight < 120;
}

function updateJumpButton(list = getTranscriptScroller()) {
  const rawMessages = getData("chat", "/messages");
  const hasMessages = Array.isArray(rawMessages) && rawMessages.length > 0;
  const emptyState = el("chat-empty-state");
  const chatSlot = el("chat");
  if (emptyState) emptyState.hidden = hasMessages;
  if (chatSlot) chatSlot.classList.toggle("is-empty", !hasMessages);
  const jumpBtn = el("jump-bottom");
  if (!jumpBtn) return;
  if (!list || workSurfaceId !== "chat" || !hasMessages || list.scrollHeight <= list.clientHeight + 24) {
    jumpBtn.hidden = true;
    return;
  }
  const near = isNearBottom(list);
  jumpBtn.hidden = near;
}

function bindTranscriptScroller() {
  const list = getTranscriptScroller();
  if (!list) return;
  if (list.getAttribute("role") !== "log") {
    list.setAttribute("role", "log");
  }
  if (!list.hasAttribute("tabindex")) {
    list.setAttribute("tabindex", "-1");
  }
  if (scrollerBound && list.dataset.scrollBound === "true") {
    updateJumpButton(list);
    return;
  }
  list.dataset.scrollBound = "true";
  scrollerBound = true;
  list.addEventListener(
    "scroll",
    () => {
      const near = isNearBottom(list);
      userScrolledUp = !near;
      updateJumpButton(list);
    },
    { passive: true },
  );
  updateJumpButton(list);
}

function scrollChatToBottom(force = false) {
  const list = getTranscriptScroller();
  if (!list) return;
  bindTranscriptScroller();
  if (force) userScrolledUp = false;
  if (force || (!userScrolledUp && isNearBottom(list))) {
    requestAnimationFrame(() => {
      list.scrollTop = list.scrollHeight;
      requestAnimationFrame(() => {
        list.scrollTop = list.scrollHeight;
        updateJumpButton(list);
      });
    });
  } else {
    updateJumpButton(list);
  }
}

function actionEnvelope(name, surfaceId, sourceComponentId, context = {}) {
  return {
    version,
    action: {
      name,
      surfaceId: surfaceId || workSurfaceId,
      sourceComponentId: sourceComponentId || name,
      timestamp: new Date().toISOString(),
      context,
    },
  };
}

async function dispatchServerAction(name, surfaceId, sourceComponentId, context = {}, extra) {
  const updates = await json("/api/a2ui/action", actionEnvelope(name, surfaceId, sourceComponentId, context), undefined, extra);
  await applyMessages(updates);
  if (name === "switch_chat" || name === "new_chat" || name === "clear") {
    scrollChatToBottom(true);
  }
}

async function streamA2uiChat({ prompt = "", regenerate = false, editIndex = null }) {
  if (generation) throw new Error("Wait for the current response or click Stop.");
  const controller = new AbortController();
  generation = controller;

  let model;
  try {
    model = selectedModel();
  } catch {
    model = undefined;
  }
  const system = getData("models", "/system");
  const tokens = Number(getData("models", "/tokens") || 1024);
  const rawTemp = getData("models", "/temperature");
  const temperature = rawTemp === undefined || rawTemp === "" ? 0.7 : Number(rawTemp);
  const rawTopP = getData("models", "/top_p");
  const top_p = rawTopP === undefined || rawTopP === "" ? 1.0 : Number(rawTopP);
  const rawRepPen = getData("models", "/repetition_penalty");
  const repetition_penalty = rawRepPen === undefined || rawRepPen === "" ? 1.0 : Number(rawRepPen);
  const seed = String(getData("models", "/seed") ?? "");
  const rawThinking = getData("models", "/thinking_mode");
  const thinking_mode = Array.isArray(rawThinking) ? rawThinking[0] : rawThinking;
  const sendAttachments = !regenerate && editIndex === null;
  const previousImages = sendAttachments ? [...pendingImages] : [];
  const previousFiles = sendAttachments ? [...pendingFiles] : [];
  const images = sendAttachments ? previousImages.map(item => item.dataUrl) : [];
  const files = sendAttachments ? previousFiles.map(({ name, content }) => ({ name, content })) : [];
  clearAttachmentError();
  if (sendAttachments && (previousImages.length || previousFiles.length)) {
    pendingImages = [];
    pendingFiles = [];
    renderAttachments();
  }

  let waitTimer;
  try {
    const response = await request(
      "/api/a2ui/chat",
      {
        prompt,
        regenerate,
        ...(editIndex !== null ? { edit_index: editIndex } : {}),
        ...(images.length ? { images } : {}),
        ...(files.length ? { files } : {}),
        model,
        system,
        tokens,
        temperature,
        top_p,
        repetition_penalty,
        seed,
        ...(thinking_mode ? { thinking_mode } : {}),
      },
      controller.signal,
    );
    const waitStarted = Date.now();
    let sawToken = false;
    waitTimer = setInterval(() => {
      if (sawToken || controller.signal.aborted) return;
      const secs = Math.max(1, Math.round((Date.now() - waitStarted) / 1000));
      void updateData("chat", "/activity", `Loading / preparing ${model || "model"}… (${secs}s)`).catch(() => {});
    }, 1000);
    let sawMessages = false;
    await receiveNdjson(response.body, async message => {
      const upd = message.updateDataModel;
      if (
        upd &&
        ((upd.path === "/activity" && typeof upd.value === "string" && upd.value.startsWith("Streaming")) ||
          (upd.path?.endsWith("/content") && typeof upd.value === "string" && upd.value.length > 0))
      ) {
        sawToken = true;
        clearInterval(waitTimer);
      }
      await applyMessages([message]);
      const isNewTurn = !sawMessages && upd?.path === "/messages";
      if (isNewTurn) {
        sawMessages = true;
        userScrolledUp = false;
      }
      scrollChatToBottom(isNewTurn);
    });
    if (!userScrolledUp) {
      scrollChatToBottom(true);
    } else {
      updateJumpButton();
    }
    const activity = getData("chat", "/activity");
    if (activity) announceStatus(`Response complete. ${activity}`);
  } catch (error) {
    if (controller.signal.aborted) {
      await applyMessages([
        { version, updateDataModel: { surfaceId: "chat", path: "/generating", value: false } },
        { version, updateDataModel: { surfaceId: "chat", path: "/activity", value: "Generation stopped." } },
      ]);
      announceStatus("Generation stopped.");
      await dispatchServerAction("poll_status", "models", "stop", {}).catch(() => {});
      return;
    }
    const imageUnsupported = String(error?.message ?? "").includes("vision encoder");
    if (sendAttachments && !imageUnsupported && previousImages.length && !pendingImages.length) {
      pendingImages = previousImages;
      renderAttachments();
    }
    if (sendAttachments && previousFiles.length && !pendingFiles.length) {
      pendingFiles = previousFiles;
      renderAttachments();
    }
    if (sendAttachments && (previousImages.length || previousFiles.length)) {
      showAttachmentError(error.message);
    }
    throw error;
  } finally {
    clearInterval(waitTimer);
    generation = undefined;
    void refreshStatusAndSync();
  }
}

function bindReactiveSelections() {
  for (const sub of subscriptions.splice(0)) sub.unsubscribe();
  const modelsSurface = processor.getSurfaces().get("models");
  if (!modelsSurface) return;

  const subscribePicker = (path, actionName, key) => {
    const sub = modelsSurface.dataModel.subscribe(path, value => {
      if (applyingServer || generation) return;
      const picked = Array.isArray(value) ? value[0] : value;
      if (!picked) return;
      void dispatchServerAction(actionName, "models", key, { [key]: [picked] }).catch(error => {
        void updateData("models", "/model_action", error.message);
      });
    });
    subscriptions.push(sub);
  };

  subscribePicker("/model", "select", "model");
  subscriptions.push(
    modelsSurface.dataModel.subscribe("/model", () => {
      syncQuickModelBar();
    }),
  );
  if (workSurfaceId === "chat") {
    subscribePicker("/session_id", "switch_chat", "session_id");
    subscribePicker("/preset", "apply_preset", "preset");
    const sessionsSub = modelsSurface.dataModel.subscribe("/sessions", () => renderSidebarChats());
    const activeSidSub = modelsSurface.dataModel.subscribe("/session_id", () => renderSidebarChats());
    const thinkSub = modelsSurface.dataModel.subscribe("/thinking_mode", () => syncComposerThinkingLabel());
    const dlSub = modelsSurface.dataModel.subscribe("/download_status", () => renderDownloadStatus());
    const hfSub = modelsSurface.dataModel.subscribe("/hf_token_status", () => renderDownloadStatus());
    const hasHfSub = modelsSurface.dataModel.subscribe("/has_hf_token", () => renderDownloadStatus());
    const searchSub = modelsSurface.dataModel.subscribe("/chat_search", value => {
      if (applyingServer || generation) return;
      const query = String(value ?? "");
      const input = el("sidebar-chat-search");
      if (input && input.value !== query) input.value = query;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        void dispatchServerAction("filter_chats", "models", "chat_search", { chat_search: query }).catch(
          () => {},
        );
      }, 180);
    });
    subscriptions.push(sessionsSub, activeSidSub, thinkSub, dlSub, hfSub, hasHfSub, searchSub);

    const chatSurface = processor.getSurfaces().get("chat");
    if (chatSurface) {
      subscriptions.push(
        chatSurface.dataModel.subscribe("/messages", () => syncChatShellState()),
        chatSurface.dataModel.subscribe("/generating", () => syncChatShellState()),
        chatSurface.dataModel.subscribe("/can_regenerate", () => syncChatShellState()),
        chatSurface.dataModel.subscribe("/activity", () => syncChatShellState()),
        chatSurface.dataModel.subscribe("/context_meter", () => syncChatShellState()),
      );
    }
    renderSidebarChats();
    syncComposerThinkingLabel();
    syncChatShellState();
    renderDownloadStatus();
  }
}

function schedulePoll(delayMs) {
  clearTimeout(pollTimer);
  if (document.hidden) return;
  pollTimer = setTimeout(() => void poll(), delayMs);
}

async function poll() {
  if (document.hidden) return;
  let nextDelay = 10000;
  try {
    const state = await json("/api/status", undefined, undefined, { priority: "low" });
    lastStatusState = state;
    updateAttachmentHint(state.selected_model_kind, state.selected_model);
    syncQuickModelBar(state);
    renderDownloadStatus();
    const info = state.download;
    const downloading = info?.status === "downloading";
    const loading = Boolean(state.loading_model);
    if (downloading || loading) nextDelay = 2500;
    if (wasDownloading && !downloading && info?.status === "completed") {
      await dispatchServerAction("refresh", "models", "poll", {}, { priority: "low" });
      await updateData("models", "/model_action", `Installed ${info.model}.`);
      announceStatus(`Installed ${info.model}.`);
      void fetchModelInspect(false);
    } else if (!generation && !isLoadingModel) {
      await dispatchServerAction("poll_status", "models", "poll", {}, { priority: "low" });
      if (wasDownloading && !downloading && info?.status === "error") {
        announceStatus(info.error || "Download failed.");
      }
      if (activeModeTab === "model-check") {
        renderModelCheckView();
      }
    }
    wasDownloading = downloading;
  } catch (error) {
    await updateData("models", "/runtime_status", error.message).catch(() => {});
  } finally {
    schedulePoll(nextDelay);
  }
}

async function refreshStatusAndSync() {
  try {
    const state = await json("/api/status", undefined, undefined, { priority: "low" });
    lastStatusState = state;
    updateAttachmentHint(state.selected_model_kind, state.selected_model);
    syncQuickModelBar(state);
    renderDownloadStatus();
    if (activeModeTab === "model-check") {
      renderModelCheckView();
      renderDownloadHub();
    }
  } catch {
    // Best-effort status sync
  }
}

function selectedModel() {
  const picked = getData("models", "/model");
  const fromSurface = Array.isArray(picked) ? picked[0] : picked;
  const name =
    fromSurface ||
    lastStatusState?.selected_model ||
    el("quick-model-select")?.value ||
    "";
  if (!name) throw new Error("Select an installed model first.");
  return name;
}

function setupConfirmDialogFallback() {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  const outside = (event, target) => {
    const rect = target.getBoundingClientRect();
    return event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", event => {
      pressedOutside = outside(event, dialog);
    });
    dialog.addEventListener("pointerup", event => {
      if (pressedOutside && outside(event, dialog)) {
        dialog.close();
      }
    });
  }
}

function openEditModal(initialText, options = {}) {
  const dialog = el("edit-dialog");
  const textarea = el("edit-textarea");
  const titleEl = el("edit-title");
  const labelEl = el("edit-label");
  const okBtn = dialog?.querySelector(".confirm-ok");
  if (!dialog || !textarea || typeof dialog.showModal !== "function") {
    const next = window.prompt(options.title || "Edit message:", initialText);
    return Promise.resolve(next === null ? null : next.trim());
  }
  if (titleEl) titleEl.textContent = options.title || "Edit message";
  if (labelEl) labelEl.textContent = options.label || "Update prompt and resend from this turn";
  if (okBtn) okBtn.textContent = options.confirmLabel || "Save & resend";
  textarea.value = initialText ?? "";
  return new Promise(resolve => {
    dialog.addEventListener(
      "close",
      () => {
        const confirmed = dialog.returnValue === "confirm";
        dialog.returnValue = "";
        resolve(confirmed ? textarea.value.trim() : null);
      },
      { once: true },
    );
    dialog.showModal();
    requestAnimationFrame(() => {
      textarea.focus();
      textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    });
  });
}

function showAttachmentError(message) {
  const errEl = el("attachment-error");
  if (errEl) {
    errEl.textContent = message;
    errEl.hidden = false;
  }
  void updateData("chat", "/activity", `Error: ${message}`).catch(() => {});
  announceStatus(`Error: ${message}`);
}

function clearAttachmentError() {
  const errEl = el("attachment-error");
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
}

function clearPendingAttachments() {
  pendingImages = [];
  pendingFiles = [];
  renderAttachments();
  clearAttachmentError();
}

function updateAttachmentHint(kind, modelName) {
  selectedModelKind = kind ?? null;
  if (modelName !== undefined) {
    selectedModelName = modelName ?? null;
  }
  const attachImgBtn = el("attach-image-btn");
  if (attachImgBtn) {
    attachImgBtn.disabled = kind === "LM";
    attachImgBtn.title =
      kind === "LM"
        ? "Selected model is text-only (LM). Switch to a vision-enabled VLM checkpoint to attach images."
        : "Attach PNG, JPEG, WebP, or GIF images";
  }
  const hint = el("attachment-hint");
  if (hint) {
    if (kind === "VLM") {
      hint.textContent = "Drop/attach files · VLM ready: paste (⌘V) or drop up to 4 images";
    } else if (kind === "LM") {
      hint.textContent = "Drop/attach text/code files · Switch to a VLM checkpoint for images";
    } else {
      hint.textContent = "Drop or attach text/code files · Paste (⌘V) images for VLM";
    }
  }
  updateDocModelBadge(kind, selectedModelName);
}

function updateDocModelBadge(kind, modelName) {
  const badge = el("doc-model-badge");
  if (!badge) return;
  let name = modelName;
  if (!name) {
    try {
      name = selectedModel();
    } catch {
      name = null;
    }
  }
  if (!name) {
    badge.textContent = "Select a vision checkpoint (e.g. bharatgenai--Patram1.5-7B)";
    return;
  }
  const lower = String(name).toLowerCase();
  const suffix =
    kind === "VLM"
      ? lower.includes("docling")
        ? "VLM ready · DocLang mode"
        : "VLM ready"
      : kind === "LM"
        ? "Text-only LM (select a VLM for pages)"
        : "Model selected";
  badge.textContent = `${name} · ${suffix}`;
}

function formatFileSizeClient(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function renderAttachments() {
  const container = el("attachment-previews");
  if (!container) return;
  const imageNodes = pendingImages.map((item, idx) => {
    const chip = document.createElement("div");
    chip.className = "attachment-chip";
    const img = document.createElement("img");
    img.className = "attachment-thumb";
    img.src = item.dataUrl;
    img.alt = item.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "attachment-remove";
    remove.setAttribute("aria-label", `Remove ${item.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      pendingImages.splice(idx, 1);
      renderAttachments();
      announceStatus(`Removed ${item.name}.`);
    });
    chip.append(img, remove);
    return chip;
  });
  const fileNodes = pendingFiles.map((item, idx) => {
    const chip = document.createElement("div");
    chip.className = "attachment-chip";
    const nameSpan = document.createElement("span");
    nameSpan.className = "attachment-file-name";
    nameSpan.textContent = item.name;
    const sizeSpan = document.createElement("span");
    sizeSpan.className = "attachment-file-size";
    sizeSpan.textContent = formatFileSizeClient(item.size);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "attachment-remove";
    remove.setAttribute("aria-label", `Remove ${item.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      pendingFiles.splice(idx, 1);
      renderAttachments();
      announceStatus(`Removed ${item.name}.`);
    });
    chip.append(nameSpan, sizeSpan, remove);
    return chip;
  });
  container.replaceChildren(...imageNodes, ...fileNodes);
}

async function readTextFile(file) {
  const name = (file.name || "attachment.txt").split(/[\\/]/).pop()?.trim() || "attachment.txt";
  if (file.size > 256_000) {
    throw new Error(`'${name}' exceeds the 256 KB per-file limit.`);
  }
  const content = await file.text();
  if (content.includes("\0")) {
    throw new Error(
      `'${name}' is a binary file. Attach plain text or source code files (e.g. .txt, .md, .py, .rs, .js, .json, .csv, .log).`,
    );
  }
  const byteSize = new TextEncoder().encode(content).length;
  if (byteSize > 256_000) {
    throw new Error(`'${name}' exceeds the 256 KB per-file limit.`);
  }
  return { name, content, size: byteSize };
}

async function addTextFiles(fileList) {
  const all = Array.from(fileList ?? []);
  const imageFiles = all.filter(file => file.type?.startsWith("image/"));
  const files = all.filter(file => !file.type?.startsWith("image/"));
  if (imageFiles.length && !files.length) {
    await addImageFiles(imageFiles);
    return;
  }
  if (!files.length) return;
  clearAttachmentError();
  let totalBytes = pendingFiles.reduce((sum, item) => sum + item.size, 0);
  for (const file of files) {
    if (pendingFiles.length >= 6) {
      showAttachmentError("Up to 6 text/code files can be attached per message.");
      break;
    }
    const parsed = await readTextFile(file);
    if (totalBytes + parsed.size > 512_000) {
      throw new Error("Total attached file size must be under 512 KB.");
    }
    totalBytes += parsed.size;
    pendingFiles.push(parsed);
  }
  renderAttachments();
  if (pendingFiles.length) {
    announceStatus(`${pendingFiles.length} file(s) attached.`);
  }
}

async function fileToDataUrl(file, maxDim = 1600) {
  const allowed = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
  if (!allowed.has(file.type)) {
    throw new Error("Only PNG, JPEG, WebP, and GIF images are supported.");
  }
  const readRaw = () =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Failed to read image file."));
      reader.readAsDataURL(file);
    });

  if (file.type === "image/gif" || (file.size <= 1_400_000 && !("createImageBitmap" in window))) {
    return readRaw();
  }
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size <= 1_400_000) {
      bitmap.close();
      return readRaw();
    }
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    const outType = file.type === "image/png" ? "image/png" : "image/jpeg";
    let dataUrl = canvas.toDataURL(outType, 0.9);
    if (outType === "image/png" && dataUrl.length > 3_000_000) {
      dataUrl = canvas.toDataURL("image/jpeg", 0.92);
    }
    return dataUrl;
  } catch {
    return readRaw();
  }
}

async function addImageFiles(fileList) {
  const files = Array.from(fileList ?? []).filter(file => file.type?.startsWith("image/"));
  if (!files.length) return;
  if (selectedModelKind === "LM") {
    showAttachmentError("Selected model is text-only (LM). Switch to a vision-enabled VLM checkpoint to attach images.");
    return;
  }
  clearAttachmentError();
  for (const file of files) {
    if (pendingImages.length >= 4) {
      showAttachmentError("Up to 4 images can be attached per message.");
      break;
    }
    const dataUrl = await fileToDataUrl(file);
    pendingImages.push({ name: file.name || `image-${pendingImages.length + 1}`, dataUrl });
  }
  renderAttachments();
  if (pendingImages.length) {
    announceStatus(`${pendingImages.length} image(s) attached.`);
  }
}

function confirmModal({ title, message, confirmLabel = "Confirm", destructive = false }) {
  const dialog = el("confirm-dialog");
  if (!dialog || typeof dialog.showModal !== "function") {
    return Promise.resolve(window.confirm(message));
  }
  el("confirm-title").textContent = title;
  el("confirm-message").textContent = message;
  const okButton = dialog.querySelector(".confirm-ok");
  okButton.textContent = confirmLabel;
  if (destructive) {
    okButton.setAttribute("data-destructive", "true");
  } else {
    okButton.removeAttribute("data-destructive");
  }
  return new Promise(resolve => {
    dialog.addEventListener(
      "close",
      () => {
        const confirmed = dialog.returnValue === "confirm";
        dialog.returnValue = "";
        resolve(confirmed);
      },
      { once: true },
    );
    dialog.showModal();
  });
}

async function openFile() {
  const file = el("file").value;
  if (!file || generation || fileBusy) return;
  if (
    currentFile &&
    currentFile !== file &&
    !(await confirmModal({
      title: "Open another file?",
      message: `Open ${file}? Unsaved changes in ${currentFile} will be discarded.`,
      confirmLabel: "Open file",
      destructive: true,
    }))
  ) {
    return;
  }
  if (
    currentFile === file &&
    !(await confirmModal({
      title: "Reopen file from disk?",
      message: `Reopen ${file} from disk? Unsaved changes will be discarded.`,
      confirmLabel: "Reopen",
      destructive: true,
    }))
  ) {
    return;
  }
  fileBusy = true;
  try {
    const result = await json("/file", { file });
    await updateData("workspace", "/source", result.text);
    currentFile = file;
    revision = result.revision;
    proposal = undefined;
    el("proposal").hidden = true;
    el("open-file").textContent = file;
    await updateData("workspace", "/activity", `Opened ${file}.`);
  } finally {
    fileBusy = false;
  }
}

async function assist(mode, context) {
  const model = selectedModel();
  if (!currentFile) throw new Error("Open a project file first.");
  if (generation || fileBusy) return;
  const instruction = context.instruction?.trim();
  if (!instruction) throw new Error("Enter a request.");
  const contextFiles = Array.from(el("context").selectedOptions, option => option.value);
  if (contextFiles.length > 12) throw new Error("Select up to 12 context files.");
  const output = el("proposal");
  output.hidden = false;
  output.textContent = "";
  proposal = undefined;

  const controller = new AbortController();
  generation = controller;
  await updateData("workspace", "/generating", true);
  await updateData("workspace", "/activity", "Generating…");
  let answer = "";
  try {
    const response = await request(
      "/assist",
      {
        file: currentFile,
        text: context.source ?? "",
        context: contextFiles,
        instruction,
        mode,
        model,
        max_tokens: context.edit_tokens ? Number(context.edit_tokens) : undefined,
      },
      controller.signal,
    );
    const stats = await receiveEvents(response.body, text => {
      answer += text;
      output.textContent = answer;
    });
    const summary = [];
    if (typeof stats.generation_tokens === "number") summary.push(`${stats.generation_tokens} tokens`);
    if (typeof stats.generation_tps === "number") summary.push(`${stats.generation_tps.toFixed(1)} tok/s`);
    if (mode === "edit" && answer.length) {
      proposal = { file: currentFile, source: context.source, text: answer };
      await updateData(
        "workspace",
        "/activity",
        `${summary.join(" · ") || "Done"} — Review the proposal, then click Use proposal.`,
      );
    } else {
      await updateData("workspace", "/activity", summary.join(" · ") || "Analysis complete.");
    }
  } catch (error) {
    if (controller.signal.aborted) {
      await updateData("workspace", "/activity", "Generation stopped.");
      return;
    }
    throw error;
  } finally {
    generation = undefined;
    await updateData("workspace", "/generating", false);
  }
}

async function save(context) {
  if (!currentFile) throw new Error("Open a project file first.");
  if (fileBusy || generation) return;
  fileBusy = true;
  try {
    const result = await json("/save", { file: currentFile, text: context.source ?? "", revision });
    revision = result.revision;
    await updateData("workspace", "/activity", `Saved ${currentFile}.`);
  } finally {
    fileBusy = false;
  }
}

async function onAction(action) {
  const { name, surfaceId, sourceComponentId, context = {} } = action;
  const errorSurface = surfaceId === "models" ? "models" : workSurfaceId;
  const errorPath = errorSurface === "models" ? "/model_action" : "/activity";

  try {
    switch (name) {
      case "toggle_theme":
        toggleTheme();
        break;
      case "copy_message": {
        const text = String(context.content ?? "");
        if (text) {
          await navigator.clipboard.writeText(text);
          await updateData("chat", "/activity", "Copied message to clipboard.");
          announceStatus("Copied message to clipboard.");
        }
        break;
      }
      case "export_chat": {
        const response = await request("/api/session/export");
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "local-mlx-chat.md";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        await updateData("chat", "/activity", "Exported conversation as Markdown.");
        announceStatus("Exported conversation as Markdown.");
        break;
      }
      case "send": {
        const composerEl = el("composer-input");
        const promptText = String(context.prompt ?? composerEl?.value ?? getData("chat", "/prompt") ?? "");
        if (composerEl) composerEl.value = "";
        await streamA2uiChat({ prompt: promptText });
        requestAnimationFrame(() => el("composer-input")?.focus({ preventScroll: true }));
        break;
      }
      case "edit_message": {
        const index = Number(context.index);
        if (!Number.isInteger(index)) break;
        const edited = await openEditModal(String(context.content ?? ""));
        if (edited === null || !edited) break;
        await streamA2uiChat({ prompt: edited, editIndex: index });
        requestAnimationFrame(() => el("composer-input")?.focus({ preventScroll: true }));
        break;
      }
      case "delete_message": {
        const index = Number(context.index);
        if (!Number.isInteger(index)) break;
        const ok = await confirmModal({
          title: "Delete message?",
          message: "Remove this message from the conversation?",
          confirmLabel: "Delete",
          destructive: true,
        });
        if (!ok) break;
        await dispatchServerAction("delete_message", surfaceId, sourceComponentId, { index });
        announceStatus("Deleted message.");
        break;
      }
      case "regenerate":
        await streamA2uiChat({ regenerate: true });
        break;
      case "stop":
        generation?.abort();
        break;
      case "select":
      case "load":
      case "refresh":
      case "unload":
      case "download":
      case "hf_login":
      case "clear_hf_token":
      case "new_chat":
      case "switch_chat":
      case "delete_chat":
      case "clear":
      case "rename_chat":
      case "filter_chats":
      case "apply_preset":
      case "update_params":
      case "reset_params":
        if (name === "delete_chat") {
          const ok = await confirmModal({
            title: "Delete conversation?",
            message: "This removes the active conversation and its messages from this session list.",
            confirmLabel: "Delete",
            destructive: true,
          });
          if (!ok) break;
        }
        if (name === "clear") {
          const existing = getData("chat", "/messages");
          if (Array.isArray(existing) && existing.length > 0) {
            const ok = await confirmModal({
              title: "Clear conversation?",
              message: "All messages in the current conversation will be cleared.",
              confirmLabel: "Clear",
              destructive: true,
            });
            if (!ok) break;
          }
        }
        if (name === "load") {
          const picked = Array.isArray(context.model) ? context.model[0] : selectedModel();
          isLoadingModel = true;
          await applyMessages([
            { version, updateDataModel: { surfaceId: "models", path: "/model", value: [picked] } },
            { version, updateDataModel: { surfaceId: "models", path: "/generating", value: true } },
            { version, updateDataModel: { surfaceId: "models", path: "/model_action", value: `Loading ${picked} into unified memory…` } },
            { version, updateDataModel: { surfaceId: "models", path: "/runtime_status", value: `Loading into memory · ${picked}…` } },
            { version, updateDataModel: { surfaceId: "header", path: "/status_pill", value: `Loading · ${picked}…` } },
          ]);
        }
        try {
          await dispatchServerAction(name, surfaceId, sourceComponentId, context);
        } finally {
          if (name === "load") {
            isLoadingModel = false;
            await dispatchServerAction("poll_status", "models", "load_done", {}).catch(() => {});
          }
        }
        if (name === "new_chat" || name === "clear" || name === "switch_chat") {
          clearPendingAttachments();
        }
        if (name === "download") {
          wasDownloading = true;
          schedulePoll(2500);
        }
        if (name === "rename_chat") {
          announceStatus("Renamed conversation.");
        }
        if (name === "hf_login" || name === "clear_hf_token") {
          const note = getData("models", "/model_action");
          if (note) announceStatus(note);
        }
        if (name === "select" || name === "load" || name === "unload" || name === "refresh" || name === "switch_chat" || name === "new_chat") {
          void refreshStatusAndSync();
          if (name === "refresh" || name === "load" || name === "unload") {
            void fetchModelInspect(name === "refresh");
          }
        }
        break;
      case "save":
        await save(context);
        break;
      case "analyze":
        await assist("analyze", context);
        break;
      case "propose":
        await assist("edit", context);
        break;
      case "apply":
        if (generation || fileBusy) break;
        if (!proposal || proposal.file !== currentFile) throw new Error("Generate a proposal for this file first.");
        if (
          context.source !== proposal.source &&
          !(await confirmModal({
            title: "Replace editor contents?",
            message: "Replace the current editor contents with the generated proposal?",
            confirmLabel: "Replace",
            destructive: true,
          }))
        ) {
          break;
        }
        await updateData("workspace", "/source", proposal.text);
        proposal = undefined;
        await updateData("workspace", "/activity", "Proposal copied into the editor. Click Save file to write to disk.");
        break;
    }
  } catch (error) {
    await updateData(errorSurface, errorPath, `Error: ${error.message}`).catch(() => {});
    if (errorSurface === "models" && workSurfaceId === "chat") {
      await updateData("chat", "/activity", `Error: ${error.message}`).catch(() => {});
    }
    announceStatus(`Error: ${error.message}`);
  }
}

function reportCopy(button, ok) {
  const tip = button.nextElementSibling;
  clearTimeout(copyTimers.get(button));
  button.removeAttribute("data-copied");
  button.removeAttribute("data-failed");
  let message = ok ? "Copied" : "Copy failed";
  if (message === lastCopyMessage) message += "\u00A0";
  lastCopyMessage = message;
  if (tip) tip.textContent = "";
  button.setAttribute(ok ? "data-copied" : "data-failed", "");
  requestAnimationFrame(() => {
    if (tip) tip.textContent = message;
  });
  copyTimers.set(
    button,
    setTimeout(() => {
      button.removeAttribute("data-copied");
      button.removeAttribute("data-failed");
      if (tip) tip.textContent = "";
    }, 2000),
  );
}

async function copyFromTarget(button, target) {
  const text = (target?.innerText ?? target?.textContent ?? "").trimEnd();
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    reportCopy(button, true);
  } catch {
    reportCopy(button, false);
  }
}

function setSidebarOpen(open) {
  const shell = el("app-body");
  const collapseBtn = el("sidebar-collapse-btn");
  const expandBtn = el("sidebar-expand-btn");
  const backdrop = el("sidebar-backdrop");
  if (!shell) return;
  shell.classList.toggle("sidebar-collapsed", !open);
  if (collapseBtn) collapseBtn.setAttribute("aria-expanded", String(open));
  if (expandBtn) {
    expandBtn.hidden = open;
    expandBtn.setAttribute("aria-expanded", String(open));
  }
  if (backdrop) {
    const mobile = window.matchMedia?.("(max-width: 54em)").matches;
    backdrop.hidden = !(open && mobile);
  }
}

function attachGlobalHandlers() {
  setupConfirmDialogFallback();

  // Collapsible macOS sidebar controls
  const collapseBtn = el("sidebar-collapse-btn");
  const expandBtn = el("sidebar-expand-btn");
  const backdrop = el("sidebar-backdrop");
  if (window.matchMedia?.("(max-width: 54em)").matches) {
    setSidebarOpen(false);
  }
  collapseBtn?.addEventListener("click", () => setSidebarOpen(false));
  expandBtn?.addEventListener("click", () => setSidebarOpen(true));
  backdrop?.addEventListener("click", () => setSidebarOpen(false));
  window.matchMedia?.("(max-width: 54em)").addEventListener?.("change", event => {
    if (!event.matches && backdrop) backdrop.hidden = true;
  });

  // Jump-to-latest button and focus-loss guard when hiding
  const jumpBottom = el("jump-bottom");
  if (jumpBottom) {
    jumpBottom.addEventListener("click", () => {
      const list = getTranscriptScroller();
      if (!list) return;
      userScrolledUp = false;
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      list.scrollTo({ top: list.scrollHeight, behavior: reduced ? "auto" : "smooth" });
      jumpBottom.hidden = true;
    });
    jumpBottom.addEventListener("focusout", event => {
      if (jumpBottom.hidden && !event.relatedTarget) {
        getTranscriptScroller()?.focus({ preventScroll: true });
      }
    });
  }

  // Invoker Command copy handler for Markdown code blocks (+ fallback when CommandEvent is missing)
  document.addEventListener(
    "command",
    event => {
      if (event.command === "--copy" && event.source && event.target) {
        void copyFromTarget(event.source, event.target);
      }
    },
    true,
  );
  if (!("CommandEvent" in window)) {
    document.addEventListener("click", event => {
      if (event.defaultPrevented) return;
      const button = event.target.closest?.('button[command="--copy"]');
      if (!button) return;
      const target = document.getElementById(button.getAttribute("commandfor") ?? "");
      if (target) void copyFromTarget(button, target);
    });
  }

  // Keyboard shortcuts: IME-safe Enter sends; Escape stops; ⌘\ toggles sidebar; ⌘, opens Settings; ⌘⇧O new chat
  document.addEventListener("keydown", event => {
    const dialogOpen = Boolean(document.querySelector("dialog[open]"));
    if (event.key === "Escape" && generation && !dialogOpen) {
      generation.abort();
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key === "\\") {
      event.preventDefault();
      const collapsed = el("app-body")?.classList.contains("sidebar-collapsed");
      setSidebarOpen(Boolean(collapsed));
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key === "," && workSurfaceId === "chat" && !dialogOpen) {
      event.preventDefault();
      openSettingsDialog();
      return;
    }
    if (
      workSurfaceId === "chat" &&
      !dialogOpen &&
      !generation &&
      (((event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "o") ||
        (event.altKey && event.key.toLowerCase() === "n"))
    ) {
      event.preventDefault();
      void startNewChatFromShell();
      return;
    }
    if (workSurfaceId !== "chat") return;
    const target = event.target;
    if (target?.id !== "composer-input" && !(target?.tagName === "TEXTAREA" && target.closest("#chat"))) {
      return;
    }

    const plainEnter =
      event.key === "Enter" && !event.shiftKey && !event.metaKey && !event.ctrlKey && !event.altKey;
    const modEnter = (event.metaKey || event.ctrlKey) && event.key === "Enter";

    if (plainEnter) {
      // Do not intercept or submit while confirming an IME composition (macOS/Safari keyCode 229 included)
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      event.preventDefault();
      if (!generation) {
        stopVoiceDictation();
        void onAction({
          name: "send",
          surfaceId: "chat",
          sourceComponentId: "prompt",
          context: { prompt: target.value },
        });
      }
      return;
    }

    if (modEnter) {
      event.preventDefault();
      if (!generation) {
        stopVoiceDictation();
        void onAction({
          name: "send",
          surfaceId: "chat",
          sourceComponentId: "prompt",
          context: { prompt: target.value },
        });
      }
    }
  });

  // File & image attachments (file picker, paste, drag-and-drop)
  const attachBtn = el("attach-image-btn");
  const imageInput = el("image-input");
  const attachFileBtn = el("attach-file-btn");
  const fileInput = el("file-input");
  const chatStage = el("chat-stage");
  if (attachBtn && imageInput) {
    attachBtn.addEventListener("click", () => imageInput.click());
    imageInput.addEventListener("change", () => {
      void addImageFiles(imageInput.files)
        .catch(err => showAttachmentError(err.message))
        .finally(() => {
          imageInput.value = "";
        });
    });
  }
  if (attachFileBtn && fileInput) {
    attachFileBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      void addTextFiles(fileInput.files)
        .catch(err => showAttachmentError(err.message))
        .finally(() => {
          fileInput.value = "";
        });
    });
  }
  if (chatStage) {
    chatStage.addEventListener("paste", event => {
      if (workSurfaceId !== "chat") return;
      const files = Array.from(event.clipboardData?.items ?? [])
        .filter(item => item.kind === "file" && item.type.startsWith("image/"))
        .map(item => item.getAsFile())
        .filter(Boolean);
      if (files.length) {
        event.preventDefault();
        void addImageFiles(files).catch(err => showAttachmentError(err.message));
      }
    });
    chatStage.addEventListener("dragover", event => {
      if (workSurfaceId !== "chat") return;
      if (Array.from(event.dataTransfer?.types ?? []).includes("Files")) {
        event.preventDefault();
        chatStage.classList.add("is-dragover");
      }
    });
    chatStage.addEventListener("dragleave", event => {
      if (event.relatedTarget && chatStage.contains(event.relatedTarget)) return;
      chatStage.classList.remove("is-dragover");
    });
    chatStage.addEventListener("drop", event => {
      chatStage.classList.remove("is-dragover");
      if (workSurfaceId !== "chat") return;
      const all = Array.from(event.dataTransfer?.files ?? []);
      const imgs = all.filter(f => f.type.startsWith("image/"));
      const docs = all.filter(f => !f.type.startsWith("image/"));
      if (imgs.length || docs.length) {
        event.preventDefault();
        if (imgs.length) {
          void addImageFiles(imgs).catch(err => showAttachmentError(err.message));
        }
        if (docs.length) {
          void addTextFiles(docs).catch(err => showAttachmentError(err.message));
        }
      }
    });
  }

  // Pause polling in background tabs and refresh when returning to foreground
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(pollTimer);
    } else {
      void poll();
    }
  });

  setupDocumentParser();
  setupModelCheck();
  setupShellControls();
  setupSettingsDialog();
  setupDownloadHub();
  setupVoiceDictation();
}

function setupTablist(tablist, onSelect) {
  if (!tablist) return null;
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const activate = (tab, focusTab = false) => {
    if (!tab) return;
    for (const item of tabs) {
      const selected = item === tab;
      item.setAttribute("aria-selected", String(selected));
      item.setAttribute("tabindex", selected ? "0" : "-1");
    }
    if (focusTab) tab.focus();
    onSelect(tab.id);
  };
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", event => {
      let next = null;
      if (event.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
      else if (event.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (event.key === "Home") next = tabs[0];
      else if (event.key === "End") next = tabs[tabs.length - 1];
      if (!next) return;
      event.preventDefault();
      activate(next, true);
    });
  });
  return {
    activateById(id, focusTab = false) {
      activate(tabs.find(t => t.id === id), focusTab);
    },
  };
}

function showDocError(message) {
  const errEl = el("doc-error");
  if (errEl) {
    errEl.textContent = message;
    errEl.hidden = false;
  }
  announceStatus(`Error: ${message}`);
}

function clearDocError() {
  const errEl = el("doc-error");
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
}

function formatDocMarkdownForRender(text) {
  const cleanSection = body => doclangToMarkdown(unwrapMarkdownFence(body));
  const sections = String(text).split(/(?=^## Page \d+ of \d+\n\n)/m);
  if (sections.length === 1 && !/^## Page \d+ of \d+\n\n/.test(sections[0])) {
    return cleanSection(text);
  }
  return sections
    .map(sec => {
      const m = sec.match(/^(## Page \d+ of \d+\n\n)([\s\S]*)$/);
      if (!m) return cleanSection(sec);
      const [, header, rest] = m;
      const sepMatch = rest.match(/([\s\S]*?)(\n\n---\n\n)$/);
      if (sepMatch) {
        return `${header}${cleanSection(sepMatch[1])}${sepMatch[2]}`;
      }
      return `${header}${cleanSection(rest)}`;
    })
    .join("");
}

function renderDocOutput(text) {
  docRawOutput = text;
  const rawCode = el("doc-output-raw-code");
  const rendered = el("doc-output-rendered");
  if (rawCode) rawCode.textContent = text;
  if (rendered) {
    if (!text) {
      rendered.innerHTML = '<p class="muted">Parsed document output will stream here.</p>';
    } else {
      const task = el("doc-task")?.value ?? "markdown";
      const trimmed = text.trim();
      const looksDoclang = /<(?:doclang|doctag|otsl)\b/i.test(trimmed);
      let toRender = text;
      if (task === "markdown" || task === "tables" || looksDoclang) {
        toRender = formatDocMarkdownForRender(text);
      } else if ((task === "json" || task === "kv") && !trimmed.startsWith("```")) {
        toRender = `\`\`\`json\n${text}\n\`\`\``;
      } else if (task === "html" && !trimmed.startsWith("```")) {
        toRender = `\`\`\`html\n${text}\n\`\`\``;
      }
      rendered.innerHTML = renderMarkdownToHtml(toRender);
    }
  }
  const hasOutput = Boolean(text);
  const copyBtn = el("doc-copy-btn");
  const exportBtn = el("doc-export-btn");
  if (copyBtn) copyBtn.disabled = !hasOutput;
  if (exportBtn) exportBtn.disabled = !hasOutput;
}

function updatePdfPagerUi() {
  const bar = el("doc-pdf-bar");
  const indicator = el("doc-page-indicator");
  const prevBtn = el("doc-prev-page");
  const nextBtn = el("doc-next-page");
  const parseAllEl = el("doc-parse-all");
  if (!docPdf) {
    if (bar) bar.hidden = true;
    return;
  }
  if (bar) bar.hidden = false;
  if (indicator) indicator.textContent = `Page ${docPage} / ${docPdf.numPages}`;
  if (prevBtn) prevBtn.disabled = docRunning || docPage <= 1;
  if (nextBtn) nextBtn.disabled = docRunning || docPage >= docPdf.numPages;
  if (parseAllEl) {
    parseAllEl.disabled = docRunning || docPdf.numPages <= 1;
  }
}

async function showPdfPage(pageNum) {
  if (!docPdf) return;
  const target = Math.max(1, Math.min(pageNum, docPdf.numPages));
  docPage = target;
  updatePdfPagerUi();
  const meta = el("doc-file-meta");
  if (meta) {
    meta.textContent = `Rendering ${docPdf.name} · Page ${target}/${docPdf.numPages}…`;
  }
  const dataUrl = await docPdf.renderPage(target, 1600);
  docImage = { name: `${docPdf.name} (p.${target})`, dataUrl };
  const preview = el("doc-preview-img");
  const emptyHint = el("doc-empty-hint");
  const clearBtn = el("doc-clear-btn");
  if (preview) {
    preview.src = dataUrl;
    preview.hidden = false;
  }
  if (emptyHint) emptyHint.hidden = true;
  if (meta) {
    meta.textContent = `${docPdf.name} · Page ${target}/${docPdf.numPages} (${formatFileSizeClient(docPdf.size)})`;
  }
  if (clearBtn) clearBtn.disabled = false;
  updatePdfPagerUi();
}

async function setDocFile(file) {
  if (!file) return;
  const isPdf = file.type === "application/pdf" || file.name?.toLowerCase().endsWith(".pdf");
  if (isPdf) {
    clearDocError();
    if (docPdf) {
      await docPdf.destroy();
      docPdf = null;
    }
    const meta = el("doc-file-meta");
    if (meta) meta.textContent = `Loading ${file.name || "PDF"}…`;
    const { openPdfDocument } = await import("./pdf.js");
    docPdf = await openPdfDocument(file);
    docPage = 1;
    const parseAllEl = el("doc-parse-all");
    if (parseAllEl) parseAllEl.checked = false;
    await showPdfPage(1);
    announceStatus(`Loaded PDF ${docPdf.name} (${docPdf.numPages} pages).`);
    return;
  }
  if (docPdf) {
    await docPdf.destroy();
    docPdf = null;
    docPage = 1;
    updatePdfPagerUi();
  }
  await setDocImageFile(file);
}

async function setDocImageFile(file) {
  if (!file || !file.type?.startsWith("image/")) {
    throw new Error("Select a PDF or PNG, JPEG, WebP, or GIF image of a document page.");
  }
  clearDocError();
  const dataUrl = await fileToDataUrl(file, 1600);
  docImage = { name: file.name || "document-page.png", dataUrl };
  const preview = el("doc-preview-img");
  const emptyHint = el("doc-empty-hint");
  const meta = el("doc-file-meta");
  const clearBtn = el("doc-clear-btn");
  if (preview) {
    preview.src = dataUrl;
    preview.hidden = false;
  }
  if (emptyHint) emptyHint.hidden = true;
  if (meta) meta.textContent = `${docImage.name} (${formatFileSizeClient(file.size)})`;
  if (clearBtn) clearBtn.disabled = false;
  announceStatus(`Loaded document image ${docImage.name}.`);
}

function clearDocImage() {
  if (docPdf) {
    void docPdf.destroy();
    docPdf = null;
    docPage = 1;
    updatePdfPagerUi();
  }
  docImage = null;
  const preview = el("doc-preview-img");
  const emptyHint = el("doc-empty-hint");
  const meta = el("doc-file-meta");
  const clearBtn = el("doc-clear-btn");
  if (preview) {
    preview.removeAttribute("src");
    preview.hidden = true;
  }
  if (emptyHint) emptyHint.hidden = false;
  if (meta) meta.textContent = "No page loaded";
  if (clearBtn) clearBtn.disabled = true;
  clearDocError();
}

async function runDocParse() {
  if (generation || docRunning) {
    showDocError("Wait for the current generation or click Stop.");
    return;
  }
  if (!docImage) {
    showDocError("Upload, drop, or paste a PDF or document image first.");
    return;
  }
  let model;
  try {
    model = selectedModel();
  } catch (err) {
    showDocError(err.message);
    return;
  }

  clearDocError();
  const task = el("doc-task")?.value || "markdown";
  const prompt = el("doc-prompt")?.value ?? "";
  const tokens = Number(el("doc-tokens")?.value || 2048);
  const temperature = Number(el("doc-temp")?.value ?? 0);
  const parseAll = Boolean(docPdf && el("doc-parse-all")?.checked && docPdf.numPages > 1);
  const pages = parseAll ? Array.from({ length: docPdf.numPages }, (_, i) => i + 1) : [docPage];

  const controller = new AbortController();
  generation = controller;
  docRunning = true;
  updatePdfPagerUi();
  const parseBtn = el("doc-parse-btn");
  const stopBtn = el("doc-stop-btn");
  const statsEl = el("doc-stats");
  if (parseBtn) parseBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = false;
  renderDocOutput("");

  let combinedOutput = "";
  let totalTokens = 0;
  let lastStats = {};
  try {
    for (let idx = 0; idx < pages.length; idx += 1) {
      if (controller.signal.aborted) break;
      const pageNum = pages[idx];
      if (parseAll) {
        await showPdfPage(pageNum);
        if (statsEl) statsEl.textContent = `Parsing page ${pageNum}/${pages.length} with ${model}…`;
      } else if (statsEl) {
        statsEl.textContent = `Parsing with ${model}…`;
      }

      const prefix = parseAll
        ? `${idx > 0 ? "\n\n---\n\n" : ""}## Page ${pageNum} of ${pages.length}\n\n`
        : "";
      let pageAnswer = "";
      const response = await request(
        "/api/doc/parse",
        { model, image: docImage.dataUrl, task, prompt, tokens, temperature },
        controller.signal,
      );
      lastStats = await receiveEvents(response.body, chunk => {
        pageAnswer += chunk;
        renderDocOutput(combinedOutput + prefix + pageAnswer);
      });
      combinedOutput += prefix + pageAnswer;
      if (typeof lastStats.generation_tokens === "number") {
        totalTokens += lastStats.generation_tokens;
      }
    }

    const parts = [];
    if (parseAll) parts.push(`${pages.length} pages`);
    if (totalTokens > 0) parts.push(`${totalTokens} tokens`);
    if (!parseAll && typeof lastStats.generation_tps === "number") {
      parts.push(`${lastStats.generation_tps.toFixed(1)} tok/s`);
    }
    if (!parseAll && typeof lastStats.ttft_ms === "number") {
      parts.push(
        lastStats.ttft_ms >= 1000
          ? `${(lastStats.ttft_ms / 1000).toFixed(2)}s TTFT`
          : `${lastStats.ttft_ms} ms TTFT`,
      );
    }
    if (statsEl) statsEl.textContent = parts.join(" · ") || "Completed";
    announceStatus(`Document parsing completed. ${statsEl?.textContent ?? ""}`);
  } catch (error) {
    if (controller.signal.aborted) {
      if (statsEl) statsEl.textContent = "Stopped";
      announceStatus("Document parsing stopped.");
    } else {
      showDocError(error.message);
      if (statsEl) statsEl.textContent = "Error";
    }
  } finally {
    generation = undefined;
    docRunning = false;
    updatePdfPagerUi();
    if (parseBtn) parseBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = true;
  }
}

function syncQuickModelBar(state = lastStatusState) {
  const select = el("quick-model-select");
  const badge = el("quick-model-state");
  const badgeText = el("quick-model-state-text");
  const loadBtn = el("quick-load-btn");
  const unloadBtn = el("quick-unload-btn");
  if (!select || !badge || !unloadBtn) return;

  const models = modelInspectData?.models ?? [];
  const currentSel =
    state?.selected_model ??
    (() => {
      try {
        return selectedModel();
      } catch {
        return "";
      }
    })();

  if (models.length) {
    const existingValues = Array.from(select.options, opt => opt.value);
    const nextValues = models.map(m => m.name);
    if (
      existingValues.length !== nextValues.length ||
      existingValues.some((v, i) => v !== nextValues[i])
    ) {
      select.replaceChildren(
        ...models.map(m => {
          const opt = document.createElement("option");
          opt.value = m.name;
          const labelName = m.backend === "ollama" ? m.ollama_name || m.name.replace(/^ollama:/, "") : m.name;
          const providerTag =
            m.backend === "ollama" ? `${m.kind} · Ollama` : m.backend === "hf_vlm_server" ? `${m.kind} · HF` : m.kind;
          opt.textContent = `${labelName} (${providerTag}${m.quantization_label ? ` · ${m.quantization_label}` : ""})`;
          return opt;
        }),
      );
    }
    if (currentSel && nextValues.includes(currentSel)) {
      select.value = currentSel;
    }
    select.disabled = Boolean(generation) || isLoadingModel;
  } else if (currentSel) {
    select.replaceChildren(new Option(currentSel, currentSel, true, true));
    select.disabled = Boolean(generation) || isLoadingModel;
  } else {
    select.replaceChildren(new Option("No model installed", "", true, true));
    select.disabled = true;
  }

  const selectedEntry = models.find(m => m.name === currentSel) ?? null;
  const isRemote = Boolean(modelInspectData?.remote);
  const isOllama = selectedEntry?.backend === "ollama" || String(currentSel).startsWith("ollama:");
  const memBytes = state?.loaded_memory_bytes ?? state?.runtime_memory_bytes;
  const ram = typeof memBytes === "number" && memBytes > 0 ? ` · ${formatFileSizeClient(memBytes)}` : "";
  const setBadge = (text, cls) => {
    if (badgeText) badgeText.textContent = text;
    else badge.textContent = text;
    badge.className = cls ? `quick-model-state ${cls}` : "quick-model-state";
  };

  if (state?.loading_model) {
    setBadge(`Loading · ${state.loading_model}…`, "is-loading");
    if (loadBtn) loadBtn.hidden = true;
    unloadBtn.hidden = true;
  } else if (state?.active_model) {
    setBadge(`Generating${ram}`, "is-loading");
    if (loadBtn) loadBtn.hidden = true;
    unloadBtn.hidden = true;
  } else if (state?.loaded_model && (!currentSel || state.loaded_model === currentSel)) {
    setBadge(`Loaded${ram}`, "is-loaded");
    if (loadBtn) loadBtn.hidden = true;
    unloadBtn.hidden = isRemote;
    unloadBtn.disabled = Boolean(generation) || isLoadingModel;
  } else if (state?.loaded_model) {
    setBadge(`${state.loaded_model} in RAM`, "is-loaded");
    if (loadBtn) {
      loadBtn.hidden = isRemote || isOllama || !currentSel;
      loadBtn.disabled = Boolean(generation) || isLoadingModel;
    }
    unloadBtn.hidden = isRemote;
    unloadBtn.disabled = Boolean(generation) || isLoadingModel;
  } else {
    setBadge(isOllama ? "Ollama" : "Ready", "");
    if (loadBtn) {
      loadBtn.hidden = isRemote || isOllama || !currentSel;
      loadBtn.disabled = Boolean(generation) || isLoadingModel;
    }
    unloadBtn.hidden = true;
  }

  // Sync Sidebar RAM button
  const totalRamBytes = state?.host_memory_bytes ?? modelInspectData?.host?.total_memory_bytes ?? null;
  const ramLabel = el("sidebar-ram-label");
  const ramSub = el("sidebar-ram-sub");
  const ramDot = el("sidebar-ram-dot");
  if (ramLabel) {
    ramLabel.textContent = totalRamBytes
      ? `${Math.round(totalRamBytes / 1024 ** 3)} GB Unified`
      : "Apple Silicon";
  }
  if (ramSub) {
    if (state?.loading_model) ramSub.textContent = `Loading ${state.loading_model}…`;
    else if (state?.loaded_model) ramSub.textContent = `${state.loaded_model}${ram}`;
    else ramSub.textContent = "Idle · Local only";
  }
  if (ramDot) {
    ramDot.className = state?.loading_model || state?.active_model
      ? "status-dot is-loading"
      : state?.loaded_model
        ? "status-dot is-loaded"
        : "status-dot";
  }

  // Sync Empty-State model pill
  const emptyPillText = el("empty-model-pill-text");
  if (emptyPillText) {
    if (currentSel) {
      const displayName = selectedEntry?.ollama_name || currentSel.replace(/^ollama:/, "");
      const parts = [displayName];
      if (selectedEntry?.backend === "ollama") parts.push("Ollama");
      else if (selectedEntry?.backend === "hf_vlm_server") parts.push("HF");
      else if (selectedEntry) parts.push("MLX");
      if (selectedEntry?.ram_fit_label && selectedEntry.ram_fit !== "unknown") {
        parts.push(selectedEntry.ram_fit_label);
      }
      emptyPillText.textContent = parts.join(" · ");
    } else {
      emptyPillText.textContent = "Open Models to get started";
    }
  }

  // Sync Models directory badges
  const dir = state?.model_dir || modelInspectData?.host?.model_dir || "";
  const dirBadge = el("models-dir-badge");
  if (dirBadge) {
    if (dir) {
      dirBadge.textContent = dir;
      dirBadge.title = `Model download folder: ${dir}`;
      dirBadge.hidden = false;
    } else {
      dirBadge.hidden = true;
    }
  }
  const dlFolder = el("dl-folder-path");
  if (dlFolder) {
    dlFolder.textContent = dir ? `Downloads save to: ${dir}` : "";
  }
}

function makeBadge(label, variant = "") {
  const span = document.createElement("span");
  span.className = variant ? `mc-badge mc-badge-${variant}` : "mc-badge";
  span.textContent = label;
  return span;
}

function showMcError(message) {
  const errEl = el("mc-error");
  if (errEl) {
    errEl.textContent = message;
    errEl.hidden = false;
  }
  announceStatus(`Error: ${message}`);
}

function clearMcError() {
  const errEl = el("mc-error");
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
}

function formatDurationMs(ms) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)} ms`;
}

function renderModelCheckView() {
  const tbody = el("mc-table-body");
  if (!tbody) return;
  const data = modelInspectData;
  if (!data) {
    tbody.replaceChildren();
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "muted";
    td.textContent = "Loading model inventory…";
    tr.append(td);
    tbody.append(tr);
    return;
  }

  const host = data.host ?? {};
  const env = host.env ?? {};
  const loadedName = lastStatusState?.loaded_model ?? host.loaded_model ?? null;
  const selectedName =
    lastStatusState?.selected_model ??
    (() => {
      try {
        return selectedModel();
      } catch {
        return null;
      }
    })();

  if (el("mc-stat-ram")) {
    el("mc-stat-ram").textContent = host.total_memory_human || "Unknown";
  }
  const loadedMemBytes = lastStatusState?.loaded_memory_bytes ?? host.loaded_memory_bytes ?? 0;
  const totalRamBytes = lastStatusState?.host_memory_bytes ?? host.total_memory_bytes ?? 0;
  const ramFill = el("mc-ram-bar-fill");
  if (ramFill) {
    const pct = totalRamBytes > 0 && loadedMemBytes > 0
      ? Math.min(100, Math.round((loadedMemBytes / totalRamBytes) * 100))
      : 0;
    ramFill.style.width = `${pct}%`;
  }
  if (el("mc-stat-ram-sub")) {
    const loadedMem = lastStatusState?.loaded_memory_bytes
      ? formatFileSizeClient(lastStatusState.loaded_memory_bytes)
      : host.loaded_memory_human;
    el("mc-stat-ram-sub").textContent = loadedName
      ? `${loadedName}${loadedMem ? ` (${loadedMem})` : ""}`
      : "No model resident";
  }
  if (el("mc-stat-models")) {
    el("mc-stat-models").textContent = `${(data.models ?? []).length} ready/listed`;
  }
  if (el("mc-stat-models-sub")) {
    el("mc-stat-models-sub").textContent = host.total_models_human
      ? `${host.total_models_human} total on disk`
      : data.remote
        ? "Remote model server"
        : "Local drive";
  }
  if (el("mc-stat-mlx")) {
    el("mc-stat-mlx").textContent = data.remote
      ? "Remote"
      : `${env.has_mlx_lm ? "LM ✓" : "LM ✗"} · ${env.has_mlx_vlm ? "VLM ✓" : "VLM ✗"}`;
  }
  if (el("mc-stat-mlx-sub")) {
    el("mc-stat-mlx-sub").textContent = env.mlx_python || "python3";
  }
  if (el("mc-stat-hf")) {
    el("mc-stat-hf").textContent = data.remote
      ? "Remote"
      : env.has_hf_transformers
        ? "PyTorch + HF ✓"
        : "Missing torch/HF";
  }
  if (el("mc-stat-hf-sub")) {
    el("mc-stat-hf-sub").textContent = env.hf_python || "Not configured";
  }
  const ollama = host.ollama ?? null;
  if (el("mc-stat-ollama")) {
    if (data.remote) {
      el("mc-stat-ollama").textContent = "Remote";
    } else if (ollama?.reachable) {
      el("mc-stat-ollama").textContent = ollama.version ? `Running · v${ollama.version}` : "Running ✓";
    } else {
      el("mc-stat-ollama").textContent = "Offline";
    }
  }
  if (el("mc-stat-ollama-sub")) {
    if (data.remote) {
      el("mc-stat-ollama-sub").textContent = "Not used in remote mode";
    } else if (ollama?.reachable) {
      el("mc-stat-ollama-sub").textContent = `${ollama.installed_count ?? 0} models · ${ollama.running_count ?? 0} loaded`;
    } else {
      el("mc-stat-ollama-sub").textContent = ollama?.error || "Start Ollama.app or run ollama serve";
    }
  }

  const query = modelCheckSearch.trim().toLowerCase();
  const rows = (data.models ?? []).filter(m => {
    if (modelCheckFilter === "ready" && m.readiness !== "ready") return false;
    if (modelCheckFilter === "vlm" && !m.supports_vision) return false;
    if (modelCheckFilter === "mlx" && (m.backend === "hf_vlm_server" || m.backend === "ollama")) return false;
    if (modelCheckFilter === "hf" && m.backend !== "hf_vlm_server") return false;
    if (modelCheckFilter === "ollama" && m.backend !== "ollama") return false;
    if (query) {
      const haystack = [
        m.name,
        m.ollama_name,
        m.backend,
        m.kind,
        m.architecture,
        m.model_type,
        m.quantization_label,
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });

  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "muted";
    if (modelCheckFilter === "ollama" && !ollama?.reachable) {
      td.textContent = ollama?.error || "Ollama is offline. Start Ollama.app or run `ollama serve`, then click Refresh scan.";
    } else {
      td.textContent = (data.models ?? []).length
        ? "No checkpoints match the current search/filter."
        : "No valid checkpoints found in the model directory.";
    }
    tr.append(td);
    tbody.replaceChildren(tr);
  } else {
    const busy = Boolean(generation) || docRunning || modelCheckRunning || isLoadingModel;
    const frag = document.createDocumentFragment();
    for (const m of rows) {
      const isOllama = m.backend === "ollama";
      const rowLoaded = isOllama ? Boolean(m.is_loaded) : loadedName === m.name;
      const tr = document.createElement("tr");
      if (m.name === selectedName) tr.classList.add("is-selected-row");

      // Col 1: Model (<th scope="row"> for sticky & mobile card header)
      const th = document.createElement("th");
      th.scope = "row";
      const nameSpan = document.createElement("span");
      nameSpan.className = "mc-model-name";
      nameSpan.textContent = isOllama ? m.ollama_name || m.name.replace(/^ollama:/, "") : m.name;
      th.append(nameSpan);
      const flags = [];
      if (isOllama && rowLoaded) {
        flags.push(
          m.loaded_memory_human ? `Running in Ollama (${m.loaded_memory_human})` : "Running in Ollama",
        );
      } else if (rowLoaded) {
        flags.push("Loaded in RAM");
      }
      if (selectedName === m.name) flags.push("Selected");
      if (m.uses_custom_code) flags.push("Custom HF code");
      const subSpan = document.createElement("span");
      subSpan.className = "mc-cell-sub";
      subSpan.textContent = flags.length ? flags.join(" · ") : m.model_type || "Checkpoint";
      th.append(subSpan);

      // Col 2: Backend & Spec
      const tdSpec = document.createElement("td");
      const specBadges = document.createElement("div");
      specBadges.className = "mc-badges";
      specBadges.append(makeBadge(m.kind || "LM"));
      if (isOllama) {
        specBadges.append(makeBadge("Ollama", "ollama"));
      } else {
        specBadges.append(makeBadge(m.backend === "hf_vlm_server" ? "HF PyTorch" : m.backend || "MLX"));
      }
      if (m.quantization_label) specBadges.append(makeBadge(m.quantization_label));
      tdSpec.append(specBadges);
      const specMeta = document.createElement("span");
      specMeta.className = "mc-cell-sub";
      const specParts = [];
      if (m.max_context_tokens) specParts.push(`${m.max_context_tokens.toLocaleString()} ctx`);
      if (m.architecture) specParts.push(m.architecture);
      specMeta.textContent = specParts.join(" · ") || "Default config";
      tdSpec.append(specMeta);

      // Col 3: Memory Fit
      const tdRam = document.createElement("td");
      const ramBadges = document.createElement("div");
      ramBadges.className = "mc-badges";
      ramBadges.append(makeBadge(m.ram_fit_label || "Unknown", m.ram_fit || "unknown"));
      tdRam.append(ramBadges);
      const sizeSub = document.createElement("span");
      sizeSub.className = "mc-cell-sub";
      sizeSub.textContent = m.size_human ? `${m.size_human} on disk` : "Size unknown";
      tdRam.append(sizeSub);

      // Col 4: Health
      const tdHealth = document.createElement("td");
      const healthLabel =
        m.readiness === "ready" ? "Ready" : m.readiness === "error" ? "Needs fix" : "Warning";
      tdHealth.append(makeBadge(healthLabel, m.readiness || "warning"));
      if (Array.isArray(m.issues) && m.issues.length) {
        const ul = document.createElement("ul");
        ul.className = "mc-issues";
        for (const issue of m.issues) {
          const li = document.createElement("li");
          li.textContent = issue;
          ul.append(li);
        }
        tdHealth.append(ul);
      }

      // Col 5: Last Check
      const tdCheck = document.createElement("td");
      const result = modelCheckResults.get(m.name);
      if (!result) {
        const none = document.createElement("span");
        none.className = "muted";
        none.textContent = "Not checked";
        tdCheck.append(none);
      } else if (result.ok) {
        tdCheck.append(makeBadge("PASS", "pass"));
        const metricsSub = document.createElement("span");
        metricsSub.className = "mc-cell-sub";
        const parts = [];
        if (result.reused) parts.push("Warm");
        else if (typeof result.load_ms === "number") parts.push(`Load ${formatDurationMs(result.load_ms)}`);
        if (typeof result.ttft_ms === "number") parts.push(`TTFT ${formatDurationMs(result.ttft_ms)}`);
        if (typeof result.generation_tps === "number") parts.push(`${result.generation_tps.toFixed(1)} tok/s`);
        if (result.memory_human) parts.push(result.memory_human);
        metricsSub.textContent = parts.join(" · ");
        tdCheck.append(metricsSub);
      } else {
        tdCheck.append(makeBadge("FAIL", "fail"));
        const errSub = document.createElement("span");
        errSub.className = "mc-cell-sub";
        errSub.textContent = result.error || "Check failed";
        tdCheck.append(errSub);
      }

      // Col 6: Actions
      const tdActions = document.createElement("td");
      const actWrap = document.createElement("div");
      actWrap.className = "mc-row-actions";

      if (!data.remote) {
        const checkBtn = document.createElement("button");
        checkBtn.type = "button";
        checkBtn.className = "pill-btn";
        checkBtn.textContent = "Check";
        checkBtn.disabled = busy || m.readiness === "error";
        checkBtn.addEventListener("click", () => {
          const disc = el("mc-test-disclosure");
          if (disc) disc.open = true;
          void runLiveModelCheck(m.name);
        });
        actWrap.append(checkBtn);
      }

      const chatBtn = document.createElement("button");
      chatBtn.type = "button";
      chatBtn.className = "pill-btn";
      chatBtn.textContent = "Chat";
      chatBtn.disabled = busy;
      chatBtn.addEventListener("click", () => {
        void useModelInTab(m.name, "tab-chat");
      });
      actWrap.append(chatBtn);

      if (m.supports_vision) {
        const docBtn = document.createElement("button");
        docBtn.type = "button";
        docBtn.className = "pill-btn";
        docBtn.textContent = "Doc Parse";
        docBtn.disabled = busy;
        docBtn.addEventListener("click", () => {
          void useModelInTab(m.name, "tab-doc-parser");
        });
        actWrap.append(docBtn);
      }

      if (isOllama && rowLoaded) {
        const unloadRowBtn = document.createElement("button");
        unloadRowBtn.type = "button";
        unloadRowBtn.className = "pill-btn";
        unloadRowBtn.textContent = "Unload";
        unloadRowBtn.disabled = busy;
        unloadRowBtn.addEventListener("click", () => void unloadOllamaModel(m.name));
        actWrap.append(unloadRowBtn);
      } else if (!isOllama && !data.remote && rowLoaded) {
        const unloadRowBtn = document.createElement("button");
        unloadRowBtn.type = "button";
        unloadRowBtn.className = "pill-btn";
        unloadRowBtn.textContent = "Unload";
        unloadRowBtn.disabled = busy;
        unloadRowBtn.addEventListener("click", () =>
          void onAction({ name: "unload", surfaceId: "models", sourceComponentId: "mc_unload", context: {} }),
        );
        actWrap.append(unloadRowBtn);
      } else if (!isOllama && !data.remote && m.readiness !== "error") {
        const loadRowBtn = document.createElement("button");
        loadRowBtn.type = "button";
        loadRowBtn.className = "pill-btn";
        loadRowBtn.textContent = "Load";
        loadRowBtn.disabled = busy;
        loadRowBtn.addEventListener("click", () =>
          void onAction({ name: "load", surfaceId: "models", sourceComponentId: "mc_load", context: { model: [m.name] } }),
        );
        actWrap.append(loadRowBtn);
      }

      tdActions.append(actWrap);
      tr.append(th, tdSpec, tdRam, tdHealth, tdCheck, tdActions);
      frag.append(tr);
    }
    tbody.replaceChildren(frag);
  }

  const skippedDetails = el("mc-skipped-details");
  const skippedSummary = el("mc-skipped-summary");
  const skippedList = el("mc-skipped-list");
  const skipped = data.skipped ?? [];
  if (skippedDetails && skippedSummary && skippedList) {
    if (!skipped.length) {
      skippedDetails.hidden = true;
    } else {
      skippedDetails.hidden = false;
      skippedSummary.textContent = `Skipped folders in model directory (${skipped.length})`;
      skippedList.replaceChildren(
        ...skipped.map(item => {
          const li = document.createElement("li");
          li.textContent = `${item.name} — ${item.reason}`;
          return li;
        }),
      );
    }
  }
}

async function unloadOllamaModel(modelName) {
  if (generation || docRunning || modelCheckRunning || isLoadingModel) return;
  clearMcError();
  try {
    await json("/api/ollama/unload", { model: modelName });
    await fetchModelInspect(false);
    await refreshStatusAndSync();
    announceStatus(`Unloaded Ollama model ${modelName.replace(/^ollama:/, "")}.`);
  } catch (error) {
    showMcError(error.message);
  }
}

async function fetchModelInspect(forceRefresh = false) {
  if (workSurfaceId !== "chat") return;
  try {
    const path = forceRefresh ? "/api/models/inspect?refresh=1" : "/api/models/inspect";
    const data = await json(path, undefined, undefined, {
      priority: forceRefresh ? "high" : "low",
    });
    modelInspectData = data;
    syncQuickModelBar();
    renderModelCheckView();
    renderDownloadHub();
  } catch (error) {
    if (activeModeTab === "model-check") {
      showMcError(error.message);
    }
  }
}

async function useModelInTab(modelName, tabId) {
  if (generation || isLoadingModel) return;
  try {
    await dispatchServerAction("select", "models", "mc_select", { model: [modelName] });
    await refreshStatusAndSync();
    modeTabController?.activateById(tabId, true);
    if (tabId === "tab-chat") {
      requestAnimationFrame(() => el("composer-input")?.focus({ preventScroll: true }));
    }
  } catch (error) {
    showMcError(error.message);
  }
}

async function runLiveModelCheck(explicitModel) {
  if (generation || docRunning || modelCheckRunning) {
    showMcError("Wait for the current generation or click Stop.");
    return;
  }
  let targetModel = explicitModel;
  if (!targetModel) {
    try {
      targetModel = el("quick-model-select")?.value || selectedModel();
    } catch (err) {
      showMcError(err.message);
      return;
    }
  }
  if (!targetModel) {
    showMcError("Select an installed model first.");
    return;
  }

  clearMcError();
  const prompt = (el("mc-prompt")?.value ?? "").trim() || MC_PRESETS.sanity;
  const maxTokens = Math.max(16, Math.min(512, Number(el("mc-tokens")?.value || 96)));
  const statusEl = el("mc-live-status");
  const metricsEl = el("mc-live-metrics");
  const outputEl = el("mc-live-output");
  const runSelectedBtn = el("mc-run-selected");
  const stopBtn = el("mc-stop-btn");

  const controller = new AbortController();
  generation = controller;
  modelCheckRunning = true;
  if (runSelectedBtn) runSelectedBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = false;
  if (metricsEl) metricsEl.replaceChildren();
  if (outputEl) outputEl.textContent = "";
  renderModelCheckView();
  syncQuickModelBar();

  const startedAt = Date.now();
  let currentPhase = `Preparing ${targetModel}…`;
  const renderPhase = () => {
    const secs = Math.max(0, Math.round((Date.now() - startedAt) / 1000));
    if (statusEl) statusEl.textContent = `${currentPhase} (${secs}s)`;
  };
  renderPhase();
  const timer = setInterval(renderPhase, 1000);

  let streamedText = "";
  let finalRecord = null;
  try {
    const response = await request(
      "/api/models/check",
      { model: targetModel, prompt, max_tokens: maxTokens, temperature: 0.0 },
      controller.signal,
    );
    await receiveNdjson(response.body, record => {
      if (record.phase === "loading") {
        currentPhase = record.reused
          ? `Using loaded ${targetModel} (${record.backend})…`
          : `Loading ${targetModel} via ${record.backend}…`;
        renderPhase();
      } else if (record.phase === "generating") {
        currentPhase = `Generating smoke test · ${targetModel}…`;
        renderPhase();
      }
      if (typeof record.text === "string" && record.text.length) {
        streamedText += record.text;
        if (outputEl) outputEl.textContent = streamedText;
      }
      if (record.done === true) {
        finalRecord = record;
      }
    });

    if (finalRecord && finalRecord.ok) {
      modelCheckResults.set(targetModel, finalRecord);
      if (statusEl) {
        statusEl.textContent = `PASS · ${targetModel} responded cleanly.`;
      }
      if (metricsEl) {
        const pills = [makeBadge("PASS", "pass")];
        pills.push(
          makeBadge(
            finalRecord.reused ? "Warm load" : `Load ${formatDurationMs(finalRecord.load_ms)}`,
          ),
        );
        if (typeof finalRecord.ttft_ms === "number") {
          pills.push(makeBadge(`TTFT ${formatDurationMs(finalRecord.ttft_ms)}`));
        }
        if (typeof finalRecord.generation_tps === "number") {
          pills.push(makeBadge(`${finalRecord.generation_tps.toFixed(1)} tok/s`));
        }
        if (typeof finalRecord.generation_tokens === "number") {
          pills.push(makeBadge(`${finalRecord.generation_tokens} tok`));
        }
        if (finalRecord.memory_human) {
          pills.push(makeBadge(`RAM ${finalRecord.memory_human}`));
        }
        metricsEl.replaceChildren(...pills);
      }
      if (outputEl && !streamedText) {
        outputEl.textContent = "(Completed with empty output)";
      }
      announceStatus(`Model check passed for ${targetModel}.`);
    }
  } catch (error) {
    if (controller.signal.aborted) {
      if (statusEl) statusEl.textContent = `Stopped · ${targetModel}`;
      if (metricsEl) metricsEl.replaceChildren(makeBadge("STOPPED", "warning"));
      announceStatus("Model check stopped.");
    } else {
      modelCheckResults.set(targetModel, { ok: false, error: error.message });
      showMcError(error.message);
      if (statusEl) statusEl.textContent = `FAIL · ${targetModel}`;
      if (metricsEl) metricsEl.replaceChildren(makeBadge("FAIL", "fail"));
    }
  } finally {
    clearInterval(timer);
    generation = undefined;
    modelCheckRunning = false;
    if (runSelectedBtn) runSelectedBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = true;
    await dispatchServerAction("poll_status", "models", "check_done", {}).catch(() => {});
    await refreshStatusAndSync();
    await fetchModelInspect(false);
    renderModelCheckView();
  }
}

function setupModelCheck() {
  const quickSelect = el("quick-model-select");
  const quickLoad = el("quick-load-btn");
  const quickUnload = el("quick-unload-btn");
  quickSelect?.addEventListener("change", () => {
    const val = quickSelect.value;
    if (!val || generation || isLoadingModel) {
      syncQuickModelBar();
      return;
    }
    void onAction({
      name: "select",
      surfaceId: "models",
      sourceComponentId: "quick_model",
      context: { model: [val] },
    }).catch(err => showMcError(err.message));
  });
  quickLoad?.addEventListener("click", () => {
    const val = quickSelect?.value;
    if (!val || generation || isLoadingModel) return;
    void onAction({
      name: "load",
      surfaceId: "models",
      sourceComponentId: "quick_load",
      context: { model: [val] },
    });
  });
  quickUnload?.addEventListener("click", () => {
    if (generation || isLoadingModel) return;
    void onAction({
      name: "unload",
      surfaceId: "models",
      sourceComponentId: "quick_unload",
      context: {},
    });
  });

  el("mc-refresh-btn")?.addEventListener("click", () => {
    clearMcError();
    void fetchModelInspect(true);
    void dispatchServerAction("refresh", "models", "mc_refresh", {}).catch(() => {});
  });

  const presetEl = el("mc-preset");
  const promptEl = el("mc-prompt");
  presetEl?.addEventListener("change", () => {
    const next = MC_PRESETS[presetEl.value];
    if (next && promptEl) promptEl.value = next;
  });
  promptEl?.addEventListener("input", () => {
    if (presetEl && presetEl.value !== "custom") {
      presetEl.value = "custom";
    }
  });

  el("mc-run-selected")?.addEventListener("click", () => void runLiveModelCheck());
  el("mc-stop-btn")?.addEventListener("click", () => generation?.abort());

  el("mc-search")?.addEventListener("input", event => {
    modelCheckSearch = event.target.value ?? "";
    renderModelCheckView();
  });

  const chipsWrap = el("mc-filter-chips");
  chipsWrap?.addEventListener("click", event => {
    const btn = event.target.closest?.("button[data-filter]");
    if (!btn) return;
    modelCheckFilter = btn.dataset.filter || "all";
    for (const chip of chipsWrap.querySelectorAll("button[data-filter]")) {
      chip.setAttribute("aria-pressed", String(chip === btn));
    }
    renderModelCheckView();
  });
}

function setupDocumentParser() {
  modeTabController = setupTablist(el("mode-tabs"), selectedId => {
    if (workSurfaceId !== "chat") return;
    activeModeTab =
      selectedId === "tab-doc-parser"
        ? "doc-parser"
        : selectedId === "tab-model-check"
          ? "model-check"
          : "chat";
    el("chat-stage").hidden = activeModeTab !== "chat";
    el("doc-parser-stage").hidden = activeModeTab !== "doc-parser";
    el("model-check-stage").hidden = activeModeTab !== "model-check";
    const chatActions = el("topbar-chat-actions");
    const modelsActions = el("topbar-models-actions");
    if (chatActions) chatActions.hidden = activeModeTab !== "chat";
    if (modelsActions) modelsActions.hidden = activeModeTab !== "model-check";
    if (window.matchMedia?.("(max-width: 54em)").matches) {
      setSidebarOpen(false);
    }
    if (activeModeTab === "doc-parser") {
      updateDocModelBadge(selectedModelKind, selectedModelName);
    } else if (activeModeTab === "model-check") {
      void fetchModelInspect(false);
    }
  });

  setupTablist(el("doc-output-tabs"), selectedId => {
    const showRaw = selectedId === "doc-out-raw-tab";
    el("doc-output-rendered").hidden = showRaw;
    el("doc-output-raw").hidden = !showRaw;
  });

  const chooseBtn = el("doc-choose-btn");
  const fileInput = el("doc-image-input");
  const clearBtn = el("doc-clear-btn");
  const dropzone = el("doc-dropzone");
  const docStage = el("doc-parser-stage");
  const parseBtn = el("doc-parse-btn");
  const stopBtn = el("doc-stop-btn");
  const copyBtn = el("doc-copy-btn");
  const exportBtn = el("doc-export-btn");

  if (chooseBtn && fileInput) {
    chooseBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file) {
        void setDocFile(file).catch(err => showDocError(err.message));
      }
      fileInput.value = "";
    });
  }
  el("doc-prev-page")?.addEventListener("click", () => {
    if (!docRunning && docPdf && docPage > 1) {
      void showPdfPage(docPage - 1).catch(err => showDocError(err.message));
    }
  });
  el("doc-next-page")?.addEventListener("click", () => {
    if (!docRunning && docPdf && docPage < docPdf.numPages) {
      void showPdfPage(docPage + 1).catch(err => showDocError(err.message));
    }
  });
  clearBtn?.addEventListener("click", () => clearDocImage());
  parseBtn?.addEventListener("click", () => void runDocParse());
  stopBtn?.addEventListener("click", () => generation?.abort());
  copyBtn?.addEventListener("click", async () => {
    if (!docRawOutput) return;
    await navigator.clipboard.writeText(docRawOutput);
    announceStatus("Copied parsed output.");
  });
  exportBtn?.addEventListener("click", () => {
    if (!docRawOutput) return;
    const task = el("doc-task")?.value || "markdown";
    const isDoclang = docRawOutput.trimStart().startsWith("<doclang");
    const ext =
      isDoclang && task !== "ocr"
        ? "xml"
        : task === "json" || task === "kv"
          ? "json"
          : task === "html"
            ? "html"
            : task === "ocr"
              ? "txt"
              : "md";
    const blob = new Blob([docRawOutput], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `parsed-document.${ext}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  if (dropzone) {
    dropzone.addEventListener("dragover", event => {
      if (Array.from(event.dataTransfer?.types ?? []).includes("Files")) {
        event.preventDefault();
        dropzone.classList.add("is-dragover");
      }
    });
    dropzone.addEventListener("dragleave", event => {
      if (event.relatedTarget && dropzone.contains(event.relatedTarget)) return;
      dropzone.classList.remove("is-dragover");
    });
    dropzone.addEventListener("drop", event => {
      dropzone.classList.remove("is-dragover");
      const file = event.dataTransfer?.files?.[0];
      if (file) {
        event.preventDefault();
        void setDocFile(file).catch(err => showDocError(err.message));
      }
    });
  }

  if (docStage) {
    docStage.addEventListener("paste", event => {
      if (activeModeTab !== "doc-parser") return;
      const file = Array.from(event.clipboardData?.items ?? [])
        .filter(item => item.kind === "file" && item.type.startsWith("image/"))
        .map(item => item.getAsFile())
        .find(Boolean);
      if (file) {
        event.preventDefault();
        void setDocImageFile(file).catch(err => showDocError(err.message));
      }
    });
  }
}

function renderSidebarChats() {
  const list = el("sidebar-chat-list");
  if (!list || workSurfaceId !== "chat") return;
  const sessions = getData("models", "/sessions");
  const activeRaw = getData("models", "/session_id");
  const activeId = Array.isArray(activeRaw) ? activeRaw[0] : activeRaw;
  const items = Array.isArray(sessions) ? sessions : [];
  if (!items.length) {
    const empty = document.createElement("li");
    empty.className = "chat-history-empty";
    empty.textContent = "No matching conversations.";
    list.replaceChildren(empty);
    return;
  }

  const busy = Boolean(generation);
  const frag = document.createDocumentFragment();
  for (const item of items) {
    const li = document.createElement("li");
    const isActive = item.id === activeId;
    li.className = isActive ? "chat-history-item is-active" : "chat-history-item";

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "chat-history-select";
    if (isActive) selectBtn.setAttribute("aria-current", "true");
    selectBtn.disabled = busy && !isActive;

    const titleSpan = document.createElement("span");
    titleSpan.className = "chat-history-title";
    titleSpan.textContent = item.title || "New chat";
    selectBtn.append(titleSpan);

    if (item.message_count > 0) {
      const countSpan = document.createElement("span");
      countSpan.className = "chat-history-count";
      countSpan.textContent = String(item.message_count);
      selectBtn.append(countSpan);
    }

    selectBtn.addEventListener("click", () => {
      if (generation) return;
      if (activeModeTab !== "chat") {
        modeTabController?.activateById("tab-chat", false);
      }
      if (!isActive) {
        void onAction({
          name: "switch_chat",
          surfaceId: "models",
          sourceComponentId: "sidebar_chat",
          context: { session_id: [item.id] },
        });
      }
      if (window.matchMedia?.("(max-width: 54em)").matches) {
        setSidebarOpen(false);
      }
    });

    const actions = document.createElement("div");
    actions.className = "chat-history-actions";

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "chat-row-btn";
    renameBtn.title = "Rename chat";
    renameBtn.setAttribute("aria-label", `Rename ${item.title || "chat"}`);
    renameBtn.disabled = busy;
    renameBtn.innerHTML =
      '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"></path><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"></path></svg>';
    renameBtn.addEventListener("click", async event => {
      event.stopPropagation();
      if (generation) return;
      const next = await openEditModal(item.title || "", {
        title: "Rename conversation",
        label: "Conversation title",
        confirmLabel: "Save",
      });
      if (!next) return;
      await dispatchServerAction("rename_chat", "models", "sidebar_rename", {
        session_id: item.id,
        chat_title_input: next,
      }).catch(err => announceStatus(`Error: ${err.message}`));
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "chat-row-btn is-danger";
    deleteBtn.title = "Delete chat";
    deleteBtn.setAttribute("aria-label", `Delete ${item.title || "chat"}`);
    deleteBtn.disabled = busy;
    deleteBtn.innerHTML =
      '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"></path></svg>';
    deleteBtn.addEventListener("click", async event => {
      event.stopPropagation();
      if (generation) return;
      const ok = await confirmModal({
        title: "Delete conversation?",
        message: `Delete "${item.title || "New chat"}" and all of its messages?`,
        confirmLabel: "Delete",
        destructive: true,
      });
      if (!ok) return;
      await dispatchServerAction("delete_chat", "models", "sidebar_delete", {
        session_id: item.id,
      }).catch(err => announceStatus(`Error: ${err.message}`));
    });

    actions.append(renameBtn, deleteBtn);
    li.append(selectBtn, actions);
    frag.append(li);
  }
  list.replaceChildren(frag);
}

function syncChatShellState() {
  if (workSurfaceId !== "chat") return;
  const rawMessages = getData("chat", "/messages");
  const hasMessages = Array.isArray(rawMessages) && rawMessages.length > 0;
  const generating = Boolean(getData("chat", "/generating"));
  const canRegen = Boolean(getData("chat", "/can_regenerate"));
  const activity = String(getData("chat", "/activity") ?? "");
  const contextMeter = String(getData("chat", "/context_meter") ?? "");

  const emptyState = el("chat-empty-state");
  const chatSlot = el("chat");
  if (emptyState) emptyState.hidden = hasMessages;
  if (chatSlot) chatSlot.classList.toggle("is-empty", !hasMessages);

  const sendBtn = el("composer-send-btn");
  const stopBtn = el("composer-stop-btn");
  const regenBtn = el("composer-regen-btn");
  const newChatBtn = el("new-chat-btn");
  const clearBtn = el("topbar-clear-btn");
  if (sendBtn) {
    sendBtn.hidden = generating;
    sendBtn.disabled = generating;
  }
  if (stopBtn) stopBtn.hidden = !generating;
  if (regenBtn) regenBtn.hidden = generating || !canRegen;
  if (newChatBtn) newChatBtn.disabled = generating;
  if (clearBtn) clearBtn.disabled = generating || !hasMessages;

  const actEl = el("composer-activity");
  if (actEl) {
    const isCalmIdle = !activity || activity.startsWith("Ready");
    actEl.textContent = isCalmIdle ? "" : activity;
  }

  const ctxEl = el("topbar-context-meter");
  if (ctxEl) {
    const compact = contextMeter
      .replace(/^Context:\s*/i, "")
      .replace(/\s*·\s*MLX RAM:.*$/i, "")
      .trim();
    ctxEl.textContent = compact;
    ctxEl.hidden = !hasMessages || !compact;
  }

  renderSidebarChats();
}

function syncComposerThinkingLabel() {
  const raw = getData("models", "/thinking_mode");
  const mode = Array.isArray(raw) ? raw[0] : raw || "auto";
  const label = el("composer-think-label");
  if (label) {
    label.textContent = mode === "on" ? "Think: On" : mode === "off" ? "Think: Off" : "Think: Auto";
  }
}

async function startNewChatFromShell() {
  if (generation) return;
  if (activeModeTab !== "chat") {
    modeTabController?.activateById("tab-chat", false);
  }
  await onAction({
    name: "new_chat",
    surfaceId: "models",
    sourceComponentId: "new_chat_btn",
    context: {},
  });
  if (window.matchMedia?.("(max-width: 54em)").matches) {
    setSidebarOpen(false);
  }
  requestAnimationFrame(() => el("composer-input")?.focus({ preventScroll: true }));
}

function setupShellControls() {
  el("new-chat-btn")?.addEventListener("click", () => void startNewChatFromShell());
  el("theme-toggle-btn")?.addEventListener("click", () => toggleTheme());
  el("sidebar-settings-btn")?.addEventListener("click", () => openSettingsDialog("generation"));
  el("topbar-settings-btn")?.addEventListener("click", () => openSettingsDialog("generation"));
  el("models-dir-badge")?.addEventListener("click", () => openSettingsDialog("local"));
  el("sidebar-ram-btn")?.addEventListener("click", () => {
    modeTabController?.activateById("tab-model-check", false);
    if (window.matchMedia?.("(max-width: 54em)").matches) setSidebarOpen(false);
  });
  el("empty-model-pill")?.addEventListener("click", () => {
    modeTabController?.activateById("tab-model-check", false);
  });

  el("topbar-export-btn")?.addEventListener("click", () => {
    void onAction({ name: "export_chat", surfaceId: "chat", sourceComponentId: "topbar_export", context: {} });
  });
  el("topbar-clear-btn")?.addEventListener("click", () => {
    void onAction({ name: "clear", surfaceId: "chat", sourceComponentId: "topbar_clear", context: {} });
  });

  const searchInput = el("sidebar-chat-search");
  searchInput?.addEventListener("input", event => {
    const query = event.target.value ?? "";
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      void dispatchServerAction("filter_chats", "models", "sidebar_chat_search", { chat_search: query }).catch(
        () => {},
      );
    }, 180);
  });

  el("composer-send-btn")?.addEventListener("click", () => {
    if (generation) return;
    stopVoiceDictation();
    const input = el("composer-input");
    void onAction({
      name: "send",
      surfaceId: "chat",
      sourceComponentId: "composer_send",
      context: { prompt: input?.value ?? "" },
    });
  });
  el("composer-stop-btn")?.addEventListener("click", () => generation?.abort());
  el("composer-regen-btn")?.addEventListener("click", () => {
    if (generation) return;
    void onAction({
      name: "regenerate",
      surfaceId: "chat",
      sourceComponentId: "composer_regen",
      context: {},
    });
  });
  el("composer-think-btn")?.addEventListener("click", () => {
    const raw = getData("models", "/thinking_mode");
    const current = Array.isArray(raw) ? raw[0] : raw || "auto";
    const next = current === "auto" ? "on" : current === "on" ? "off" : "auto";
    void dispatchServerAction("update_params", "models", "composer_think", {
      thinking_mode: [next],
    })
      .then(() => {
        syncComposerThinkingLabel();
        announceStatus(`Reasoning mode: ${next}`);
      })
      .catch(err => announceStatus(`Error: ${err.message}`));
  });
}

function stopVoiceDictation() {
  if (speechRecognition && speechActive) {
    try {
      speechRecognition.stop();
    } catch {
      // Ignore stop errors
    }
  }
  speechActive = false;
  const btn = el("voice-dictate-btn");
  if (btn) btn.setAttribute("aria-pressed", "false");
}

function setupVoiceDictation() {
  const btn = el("voice-dictate-btn");
  const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!btn || !Ctor) return;
  btn.hidden = false;
  btn.addEventListener("click", () => {
    if (speechActive) {
      stopVoiceDictation();
      return;
    }
    try {
      const rec = new Ctor();
      rec.continuous = true;
      rec.interimResults = false;
      rec.lang = navigator.language || "en-US";
      rec.onresult = event => {
        const input = el("composer-input");
        if (!input) return;
        let transcript = "";
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          if (event.results[i].isFinal) {
            transcript += event.results[i][0].transcript;
          }
        }
        if (transcript.trim()) {
          input.value = input.value ? `${input.value.trimEnd()} ${transcript.trim()}` : transcript.trim();
          input.focus();
        }
      };
      rec.onend = () => {
        speechActive = false;
        btn.setAttribute("aria-pressed", "false");
      };
      rec.onerror = () => {
        speechActive = false;
        btn.setAttribute("aria-pressed", "false");
      };
      speechRecognition = rec;
      speechActive = true;
      btn.setAttribute("aria-pressed", "true");
      rec.start();
    } catch {
      speechActive = false;
      btn.setAttribute("aria-pressed", "false");
    }
  });
}

function syncSettingsControlsFromModel() {
  const rawPreset = getData("models", "/preset");
  settingsPreset = (Array.isArray(rawPreset) ? rawPreset[0] : rawPreset) || "default";
  const rawThinking = getData("models", "/thinking_mode");
  settingsThinking = (Array.isArray(rawThinking) ? rawThinking[0] : rawThinking) || "auto";

  const sysEl = el("settings-system");
  if (sysEl) sysEl.value = String(getData("models", "/system") ?? "");

  const setRange = (id, outId, raw, fallback, fmt) => {
    const val = raw === undefined || raw === "" || raw === null ? fallback : Number(raw);
    const input = el(id);
    const out = el(outId);
    if (input) input.value = String(val);
    if (out) out.textContent = fmt(val);
  };
  setRange("settings-temp", "settings-temp-val", getData("models", "/temperature"), 0.7, v => v.toFixed(1));
  setRange("settings-tokens", "settings-tokens-val", getData("models", "/tokens"), 1024, v => String(Math.round(v)));
  setRange("settings-top-p", "settings-top-p-val", getData("models", "/top_p"), 1.0, v => v.toFixed(2));
  setRange("settings-rep-pen", "settings-rep-pen-val", getData("models", "/repetition_penalty"), 1.0, v => v.toFixed(2));

  const seedEl = el("settings-seed");
  if (seedEl) seedEl.value = String(getData("models", "/seed") ?? "");

  for (const chip of document.querySelectorAll("#settings-presets button[data-preset]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.preset === settingsPreset));
  }
  for (const seg of document.querySelectorAll("#settings-thinking button[data-thinking]")) {
    seg.setAttribute("aria-pressed", String(seg.dataset.thinking === settingsThinking));
  }

  const note = el("settings-privacy-note");
  const dir = lastStatusState?.model_dir || modelInspectData?.host?.model_dir || "";
  if (note) {
    note.textContent = dir
      ? `100% local · Nothing leaves your Mac. Models stored in ${dir}`
      : "100% local · Prompts and files never leave your Mac.";
  }
}

function setCfgStatus(message, isError = false) {
  const banner = el("cfg-status-msg");
  if (!banner) return;
  if (!message) {
    banner.textContent = "";
    banner.hidden = true;
    banner.className = "cfg-status-msg";
    return;
  }
  banner.textContent = message;
  banner.className = isError ? "cfg-status-msg is-error" : "cfg-status-msg";
  banner.hidden = false;
}

function populateLocalConfigForm(cfg) {
  if (!cfg) return;
  if (el("cfg-model-dir")) el("cfg-model-dir").value = cfg.model_dir || "";
  if (el("cfg-existing-dir")) el("cfg-existing-dir").value = cfg.existing_models_dir || "";
  if (el("cfg-python")) el("cfg-python").value = cfg.python || "";
  if (el("cfg-hf-python")) el("cfg-hf-python").value = cfg.hf_python || "";
  if (el("cfg-ollama-url")) el("cfg-ollama-url").value = cfg.ollama_url || "";
  if (el("cfg-openai-enabled")) el("cfg-openai-enabled").checked = Boolean(cfg.openai_api_enabled);

  const dirState = el("cfg-model-dir-state");
  if (dirState) {
    dirState.textContent = cfg.model_dir_exists ? "Found" : "Missing";
    dirState.className = cfg.model_dir_exists ? "mc-badge mc-badge-ready" : "mc-badge mc-badge-error";
  }
  const extraState = el("cfg-existing-dir-state");
  if (extraState) {
    if (!cfg.existing_models_dir) {
      extraState.textContent = "Optional";
      extraState.className = "mc-badge";
    } else {
      extraState.textContent = cfg.existing_models_dir_exists ? "Found" : "Missing";
      extraState.className = cfg.existing_models_dir_exists
        ? "mc-badge mc-badge-ready"
        : "mc-badge mc-badge-error";
    }
  }

  const baseUrl = cfg.openai_base_url || `${window.location.origin}/v1`;
  if (el("cfg-openai-url")) el("cfg-openai-url").textContent = baseUrl;

  const modelName = cfg.loaded_model || cfg.selected_model || "ornith";
  const curlBox = el("cfg-curl-example");
  if (curlBox) {
    curlBox.textContent =
      `curl ${baseUrl}/chat/completions \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"model":"${modelName}","messages":[{"role":"user","content":"Hello!"}]}'`;
  }

  const pathNote = el("cfg-file-path");
  if (pathNote) {
    pathNote.textContent = cfg.config_path ? `Config file: ${cfg.config_path}` : "";
  }

  const disableEdits = Boolean(cfg.remote);
  for (const id of [
    "cfg-model-dir",
    "cfg-existing-dir",
    "cfg-python",
    "cfg-hf-python",
    "cfg-ollama-url",
    "cfg-openai-enabled",
    "cfg-save-btn",
    "cfg-reset-btn",
  ]) {
    const node = el(id);
    if (node) node.disabled = disableEdits;
  }
}

async function loadLocalConfigIntoSettings() {
  try {
    const cfg = await json("/api/config");
    populateLocalConfigForm(cfg);
  } catch (err) {
    setCfgStatus(err.message, true);
  }
}

function openSettingsDialog(initialTab = "generation") {
  const dialog = el("settings-dialog");
  if (!dialog || typeof dialog.showModal !== "function") return;
  syncSettingsControlsFromModel();
  setCfgStatus("");
  const targetTabId = initialTab === "local" ? "settings-tab-local" : "settings-tab-generation";
  settingsTabController?.activateById(targetTabId, false);
  if (initialTab === "local") {
    void loadLocalConfigIntoSettings();
  }
  if (!dialog.open) dialog.showModal();
}

function setupSettingsDialog() {
  const dialog = el("settings-dialog");
  if (!dialog) return;

  settingsTabController = setupTablist(el("settings-tabs"), selectedId => {
    const showLocal = selectedId === "settings-tab-local";
    const genPanel = el("settings-panel-generation");
    const localPanel = el("settings-panel-local");
    if (genPanel) genPanel.hidden = showLocal;
    if (localPanel) localPanel.hidden = !showLocal;
    const activePanel = showLocal ? localPanel : genPanel;
    const scroller = activePanel?.querySelector(".settings-body");
    if (scroller) scroller.scrollTop = 0;
    if (showLocal) {
      setCfgStatus("");
      void loadLocalConfigIntoSettings();
    }
  });

  el("settings-close-btn")?.addEventListener("click", () => dialog.close());
  el("settings-cancel-btn")?.addEventListener("click", () => dialog.close());
  el("cfg-cancel-btn")?.addEventListener("click", () => dialog.close());

  el("cfg-copy-url-btn")?.addEventListener("click", async () => {
    const url = el("cfg-openai-url")?.textContent?.trim();
    if (!url) return;
    await navigator.clipboard.writeText(url);
    announceStatus("Copied OpenAI API base URL.");
    setCfgStatus("Copied OpenAI API base URL.");
  });
  el("cfg-copy-curl-btn")?.addEventListener("click", async () => {
    const cmd = el("cfg-curl-example")?.textContent?.trim();
    if (!cmd) return;
    await navigator.clipboard.writeText(cmd);
    announceStatus("Copied curl example.");
    setCfgStatus("Copied curl example.");
  });

  el("cfg-save-btn")?.addEventListener("click", async () => {
    setCfgStatus("");
    const saveBtn = el("cfg-save-btn");
    if (saveBtn) saveBtn.disabled = true;
    try {
      const updated = await json("/api/config", {
        model_dir: el("cfg-model-dir")?.value ?? "",
        existing_models_dir: el("cfg-existing-dir")?.value ?? "",
        python: el("cfg-python")?.value ?? "",
        hf_python: el("cfg-hf-python")?.value ?? "",
        ollama_url: el("cfg-ollama-url")?.value ?? "",
        openai_api_enabled: Boolean(el("cfg-openai-enabled")?.checked),
      });
      populateLocalConfigForm(updated);
      setCfgStatus("Saved local configuration.");
      announceStatus("Saved local configuration.");
      await dispatchServerAction("refresh", "models", "cfg_save", {}).catch(() => {});
      await refreshStatusAndSync();
      await fetchModelInspect(true);
    } catch (err) {
      setCfgStatus(err.message, true);
      announceStatus(`Error: ${err.message}`);
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  });

  el("cfg-reset-btn")?.addEventListener("click", async () => {
    const ok = await confirmModal({
      title: "Reset local configuration?",
      message: "Remove saved paths and restore startup CLI/environment defaults?",
      confirmLabel: "Reset",
      destructive: true,
    });
    if (!ok) return;
    setCfgStatus("");
    try {
      const updated = await json("/api/config", { reset: true });
      populateLocalConfigForm(updated);
      setCfgStatus("Restored default local configuration.");
      announceStatus("Restored default local configuration.");
      await dispatchServerAction("refresh", "models", "cfg_reset", {}).catch(() => {});
      await refreshStatusAndSync();
      await fetchModelInspect(true);
    } catch (err) {
      setCfgStatus(err.message, true);
      announceStatus(`Error: ${err.message}`);
    }
  });

  const bindRangeOut = (id, outId, fmt) => {
    const input = el(id);
    const out = el(outId);
    input?.addEventListener("input", () => {
      if (out) out.textContent = fmt(Number(input.value));
    });
  };
  bindRangeOut("settings-temp", "settings-temp-val", v => v.toFixed(1));
  bindRangeOut("settings-tokens", "settings-tokens-val", v => String(Math.round(v)));
  bindRangeOut("settings-top-p", "settings-top-p-val", v => v.toFixed(2));
  bindRangeOut("settings-rep-pen", "settings-rep-pen-val", v => v.toFixed(2));

  el("settings-presets")?.addEventListener("click", event => {
    const btn = event.target.closest?.("button[data-preset]");
    if (!btn) return;
    settingsPreset = btn.dataset.preset || "default";
    for (const chip of document.querySelectorAll("#settings-presets button[data-preset]")) {
      chip.setAttribute("aria-pressed", String(chip === btn));
    }
    void dispatchServerAction("apply_preset", "models", "settings_preset", { preset: [settingsPreset] })
      .then(() => {
        const sysEl = el("settings-system");
        if (sysEl) sysEl.value = String(getData("models", "/system") ?? "");
      })
      .catch(err => announceStatus(`Error: ${err.message}`));
  });

  el("settings-thinking")?.addEventListener("click", event => {
    const btn = event.target.closest?.("button[data-thinking]");
    if (!btn) return;
    settingsThinking = btn.dataset.thinking || "auto";
    for (const seg of document.querySelectorAll("#settings-thinking button[data-thinking]")) {
      seg.setAttribute("aria-pressed", String(seg === btn));
    }
  });

  el("settings-reset-btn")?.addEventListener("click", () => {
    void dispatchServerAction("reset_params", "models", "settings_reset", {})
      .then(() => {
        syncSettingsControlsFromModel();
        syncComposerThinkingLabel();
        announceStatus("Reset conversation settings to defaults.");
      })
      .catch(err => announceStatus(`Error: ${err.message}`));
  });

  el("settings-save-btn")?.addEventListener("click", () => {
    const context = {
      system: el("settings-system")?.value ?? "",
      temperature: Number(el("settings-temp")?.value ?? 0.7),
      tokens: Number(el("settings-tokens")?.value ?? 1024),
      top_p: Number(el("settings-top-p")?.value ?? 1.0),
      repetition_penalty: Number(el("settings-rep-pen")?.value ?? 1.0),
      seed: el("settings-seed")?.value ?? "",
      thinking_mode: [settingsThinking],
    };
    void dispatchServerAction("update_params", "models", "settings_save", context)
      .then(() => {
        syncComposerThinkingLabel();
        dialog.close();
        announceStatus("Saved conversation settings.");
      })
      .catch(err => announceStatus(`Error: ${err.message}`));
  });
}

function renderDownloadStatus() {
  const banner = el("dl-status-banner");
  const dlInfo = lastStatusState?.download;
  const modelDlStatus = String(getData("models", "/download_status") ?? "");
  if (banner) {
    let text = modelDlStatus;
    let cls = "dl-status-banner";
    if (dlInfo?.status === "downloading") {
      const size = typeof dlInfo.downloaded_bytes === "number" ? ` · ${formatFileSizeClient(dlInfo.downloaded_bytes)}` : "";
      text = `Downloading ${dlInfo.model || "model"}${size}…`;
    } else if (dlInfo?.status === "completed") {
      text = `Installed ${dlInfo.model || "model"}. Ready in Installed & Check.`;
      cls += " is-ok";
    } else if (dlInfo?.status === "error") {
      text = dlInfo.error || "Download failed.";
      cls += " is-error";
    }
    banner.textContent = text;
    banner.className = cls;
    banner.hidden = !text;
  }

  const hfStatusText = el("hf-status-text");
  const hfLogoutBtn = el("hf-logout-btn");
  const statusText =
    lastStatusState?.hf_token_status ||
    String(getData("models", "/hf_token_status") ?? "") ||
    "Optional · Required only for gated repositories like Llama or Gemma.";
  const hasToken =
    typeof lastStatusState?.has_hf_token === "boolean"
      ? lastStatusState.has_hf_token
      : Boolean(getData("models", "/has_hf_token"));
  if (hfStatusText) hfStatusText.textContent = statusText;
  if (hfLogoutBtn) hfLogoutBtn.hidden = !hasToken;
}

function renderDownloadHub() {
  const grid = el("dl-catalog-grid");
  const downloadTab = el("models-tab-download");
  const isRemote = Boolean(modelInspectData?.remote);
  if (downloadTab) downloadTab.hidden = isRemote;
  if (isRemote && modelsSubtab === "download") {
    modelsSubtabController?.activateById("models-tab-installed", false);
  }
  renderDownloadStatus();
  if (!grid || isRemote) return;

  const catalog = modelInspectData?.catalog ?? [];
  if (!catalog.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = modelInspectData ? "No catalog recommendations available." : "Loading recommendations…";
    grid.replaceChildren(p);
    return;
  }

  const busy = lastStatusState?.download?.status === "downloading";
  const frag = document.createDocumentFragment();
  for (const item of catalog) {
    const card = document.createElement("article");
    card.className = "dl-model-card";

    const top = document.createElement("div");
    top.className = "dl-model-card-top";
    const title = document.createElement("span");
    title.className = "dl-model-card-title";
    title.textContent = item.name;
    const sub = document.createElement("span");
    sub.className = "dl-model-card-sub";
    sub.textContent = item.label || item.repo_id;
    top.append(title, sub);

    const foot = document.createElement("div");
    foot.className = "dl-model-card-foot";
    const badges = document.createElement("div");
    badges.className = "mc-badges";
    badges.append(makeBadge(item.ram_fit_label || "Unknown", item.ram_fit || "unknown"));
    badges.append(makeBadge(`~${item.size_gib} GiB`));

    const btn = document.createElement("button");
    btn.type = "button";
    if (item.installed) {
      btn.className = "pill-btn";
      btn.textContent = "Installed ✓";
      btn.disabled = true;
    } else {
      btn.className = "primary-btn";
      btn.textContent = busy ? "Busy…" : "Download";
      btn.disabled = busy;
      btn.addEventListener("click", () => {
        void onAction({
          name: "download",
          surfaceId: "models",
          sourceComponentId: "dl_catalog",
          context: { download_model: [item.name] },
        }).then(() => renderDownloadStatus());
      });
    }
    foot.append(badges, btn);
    card.append(top, foot);
    frag.append(card);
  }
  grid.replaceChildren(frag);
}

function setupDownloadHub() {
  modelsSubtabController = setupTablist(el("models-subtabs"), selectedId => {
    modelsSubtab = selectedId === "models-tab-download" ? "download" : "installed";
    const inst = el("models-panel-installed");
    const dl = el("models-panel-download");
    if (inst) inst.hidden = modelsSubtab !== "installed";
    if (dl) dl.hidden = modelsSubtab !== "download";
    if (modelsSubtab === "download") renderDownloadHub();
  });

  el("dl-custom-btn")?.addEventListener("click", () => {
    const input = el("dl-custom-repo");
    const repo = (input?.value ?? "").trim();
    if (!repo) {
      announceStatus("Enter a Hugging Face repository ID first.");
      return;
    }
    const token = (el("hf-token-input")?.value ?? "").trim();
    void onAction({
      name: "download",
      surfaceId: "models",
      sourceComponentId: "dl_custom",
      context: { custom_download_repo: repo, ...(token ? { hf_token: token } : {}) },
    }).then(() => {
      if (input) input.value = "";
      renderDownloadStatus();
    });
  });

  el("hf-login-btn")?.addEventListener("click", () => {
    const input = el("hf-token-input");
    const tok = (input?.value ?? "").trim();
    if (!tok) {
      announceStatus("Paste a Hugging Face read token (hf_…) first.");
      return;
    }
    void onAction({
      name: "hf_login",
      surfaceId: "models",
      sourceComponentId: "hf_login_hub",
      context: { hf_token: tok },
    }).then(() => {
      if (input) input.value = "";
      void refreshStatusAndSync();
      renderDownloadStatus();
    });
  });

  el("hf-logout-btn")?.addEventListener("click", () => {
    void onAction({
      name: "clear_hf_token",
      surfaceId: "models",
      sourceComponentId: "hf_logout_hub",
      context: {},
    }).then(() => {
      void refreshStatusAndSync();
      renderDownloadStatus();
    });
  });
}

async function initialize() {
  initTheme();
  attachGlobalHandlers();

  const surfaces = await json("/api/surface");
  await applyMessages(surfaces);

  for (const msg of surfaces) {
    const id = msg.createSurface?.surfaceId;
    if (!id) continue;
    mountSurface(id);
    if (id === "chat" || id === "workspace") {
      workSurfaceId = id;
    }
  }

  const isChat = workSurfaceId === "chat";
  el("workspace-topbar").hidden = !isChat;
  el("mode-tabs").hidden = !isChat;
  el("sidebar-chats-section").hidden = !isChat;
  el("new-chat-btn").hidden = !isChat;
  el("sidebar-settings-btn").hidden = !isChat;
  el("models").hidden = isChat;
  el("chat-stage").hidden = !isChat || activeModeTab !== "chat";
  el("doc-parser-stage").hidden = !isChat || activeModeTab !== "doc-parser";
  el("model-check-stage").hidden = !isChat || activeModeTab !== "model-check";
  el("chat").hidden = !isChat;
  el("workspace").hidden = isChat;

  bindReactiveSelections();
  if (isChat) {
    requestAnimationFrame(() => bindTranscriptScroller());
    syncDocumentTitle();
    void fetchModelInspect(false);
  }

  if (workSurfaceId === "workspace") {
    const ws = await json("/workspace");
    el("work-heading").textContent = ws.name ? `Workspace · ${ws.name}` : "Workspace";
    for (const name of ws.files) {
      el("file").add(new Option(name, name));
      el("context").add(new Option(name, name));
    }
    if (!ws.files.length) el("open-file").textContent = "This project has no visible files.";
    el("files").hidden = false;
    el("open").addEventListener("click", () =>
      void openFile().catch(error => void updateData("workspace", "/activity", error.message)),
    );
  }

  void poll();
}

initialize().catch(error => {
  const banner = el("boot-error");
  banner.hidden = false;
  banner.textContent = `Unable to connect to Local MLX backend: ${error.message}`;
});
