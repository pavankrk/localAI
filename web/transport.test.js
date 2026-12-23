import { test } from "node:test";
import assert from "node:assert/strict";
import { receiveEvents, receiveNdjson, request } from "./transport.js";
import {
  doclangToMarkdown,
  normalizeHarmonyChannels,
  renderMarkdownToHtml,
  unwrapMarkdownFence,
} from "./markdown.js";
import { MessageProcessor, STRICT_VALIDATION } from "@a2ui/web_core";
import { basicCatalog } from "@a2ui/web_core/catalogs/basic/v1";
import { AgentToRendererMessageSchema } from "@a2ui/web_core/v1_0";
import { LOCAL_AI_CATALOG_ID, localAiCatalog } from "./catalog.js";

function stream(chunks) {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
}

const encode = value => new TextEncoder().encode(value);

test("joins JSON records and UTF-8 characters split across chunks", async () => {
  const data = encode('{"text":"é"}\n{"text":"!"}\n{"done":true,"generation_tokens":2}');
  const fragments = Array.from(data, byte => Uint8Array.of(byte));
  let result = "";
  const event = await receiveEvents(stream(fragments), text => { result += text; });
  assert.equal(result, "é!");
  assert.equal(event.generation_tokens, 2);
});

test("reports a stream error after delivering partial text", async () => {
  let result = "";
  const response = stream([encode('{"text":"partial"}\n{"error":"Generation failed"}\n')]);
  await assert.rejects(receiveEvents(response, text => { result += text; }), /Generation failed/);
  assert.equal(result, "partial");
});

test("rejects a disconnected stream without completion", async () => {
  const response = stream([encode('{"text":"partial"}\n')]);
  await assert.rejects(receiveEvents(response, () => {}), /before a completion event/);
});

test("streams A2UI 1.0 updateDataModel messages over NDJSON into MessageProcessor", async () => {
  const processor = new MessageProcessor([basicCatalog], () => {});
  await processor.processMessagesAsync([{
    version: "1.0",
    createSurface: {
      surfaceId: "chat",
      catalogId: "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json",
      components: [
        { id: "msg_body", component: "Text", text: { "@path": "content" }, variant: "body" },
        { id: "msg_list", component: "List", children: { path: "/messages", componentId: "msg_body" } },
        { id: "root", component: "Column", children: ["msg_list"] },
      ],
      dataModel: { messages: [{ content: "" }] },
    },
  }]);

  const ndjson = [
    JSON.stringify({ version: "1.0", updateDataModel: { surfaceId: "chat", path: "/messages/0/content", value: "Hello" } }),
    JSON.stringify({ version: "1.0", updateDataModel: { surfaceId: "chat", path: "/messages/0/content", value: "Hello A2UI!" } }),
  ].join("\n") + "\n";

  const count = await receiveNdjson(stream([encode(ndjson)]), async msg => {
    await processor.processMessagesAsync([msg]);
  });
  assert.equal(count, 2);
  assert.equal(processor.getSurfaces().get("chat").dataModel.get("/messages/0/content"), "Hello A2UI!");
});

test("renders safe markdown with thinking blocks, tables, code blocks, and XSS escaping", () => {
  const md = [
    "<think>checking edge cases</think>",
    "# Overview",
    "## Summary",
    "Use ~~old~~ `<script>alert(1)</script>` safely and [bad](javascript:alert(1)) or [docs](https://a2ui.org).",
    "",
    "| Col | Val |",
    "| --- | --- |",
    "| A | 1 |",
    "",
    "```rust",
    "fn main() {}",
    "```",
  ].join("\n");

  const html = renderMarkdownToHtml(md);
  assert.match(html, /<details class="thinking-block">/);
  assert.match(html, /<h3>Overview<\/h3>/);
  assert.match(html, /<h4>Summary<\/h4>/);
  assert.match(html, /<del>old<\/del>/);
  assert.doesNotMatch(html, /<script>/);
  assert.doesNotMatch(html, /href="javascript:/);
  assert.match(html, /href="https:\/\/a2ui\.org\/"/);
  assert.match(html, /<table><thead><tr><th scope="col">Col<\/th><th scope="col">Val<\/th><\/tr><\/thead>/);
  assert.match(
    html,
    /<button type="button" class="copy-code" command="--copy" commandfor="code-block-\d+" aria-label="Copy rust code">Copy<\/button><span class="copy-tip" role="status"><\/span>/,
  );
  assert.match(html, /<pre tabindex="0"><code id="code-block-\d+">fn main\(\) \{\}<\/code><\/pre>/);
});

test("supports multi-backtick fences containing triple backticks", () => {
  const md = [
    "````markdown",
    "```js",
    "console.log(1);",
    "```",
    "````",
  ].join("\n");
  const html = renderMarkdownToHtml(md);
  assert.match(html, /<span class="code-lang">markdown<\/span>/);
  assert.match(html, /```js\nconsole\.log\(1\);\n```/);
});

test("forwards fetch priority option in request()", async () => {
  const originalFetch = globalThis.fetch;
  let capturedOptions;
  globalThis.fetch = async (_url, options) => {
    capturedOptions = options;
    return new Response("{}", { status: 200 });
  };
  try {
    await request("/api/status", undefined, undefined, { priority: "low" });
    assert.equal(capturedOptions.priority, "low");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("renders safe base64 raster images and blocks SVG or javascript image URLs", () => {
  const safeMd = "![Screenshot](data:image/png;base64,iVBORw0KGgo=)\n\nLook at this";
  const safeHtml = renderMarkdownToHtml(safeMd);
  assert.match(safeHtml, /<img class="chat-img" src="data:image\/png;base64,iVBORw0KGgo=" alt="Screenshot"/);

  const unsafeMd = "![XSS](data:image/svg+xml;base64,PHN2Zz4=) ![Bad](javascript:alert(1))";
  const unsafeHtml = renderMarkdownToHtml(unsafeMd);
  assert.doesNotMatch(unsafeHtml, /<img/);
});

test("unwraps outer markdown fences while preserving nested and non-markdown blocks", () => {
  assert.equal(
    unwrapMarkdownFence("```markdown\n# Title\n\nLine 1\nLine 2\n```"),
    "# Title\n\nLine 1\nLine 2",
  );
  assert.equal(
    unwrapMarkdownFence("```MD\nStreaming line 1\nStreaming line 2"),
    "Streaming line 1\nStreaming line 2",
  );
  assert.equal(
    unwrapMarkdownFence("```markdown\n# Example\n```js\nconsole.log(1);\n```\n```"),
    "# Example\n```js\nconsole.log(1);\n```",
  );
  const jsonBlock = '```json\n{"a": 1}\n```';
  assert.equal(unwrapMarkdownFence(jsonBlock), jsonBlock);
});

test("streams phase, text, and completion records from /api/models/check NDJSON", async () => {
  const ndjson = [
    JSON.stringify({ phase: "loading", model: "bharatgenai--AgriParam", backend: "hf_vlm_server", kind: "LM", reused: false }),
    JSON.stringify({ phase: "generating", load_ms: 1420, reused: false }),
    JSON.stringify({ text: "Ready " }),
    JSON.stringify({ text: "to assist." }),
    JSON.stringify({ done: true, ok: true, model: "bharatgenai--AgriParam", generation_tokens: 4, generation_tps: 18.2, ttft_ms: 310 }),
  ].join("\n") + "\n";

  const phases = [];
  let text = "";
  let doneEvent = null;
  const count = await receiveNdjson(stream([encode(ndjson)]), rec => {
    if (rec.phase) phases.push(rec.phase);
    if (typeof rec.text === "string") text += rec.text;
    if (rec.done === true) doneEvent = rec;
  });
  assert.equal(count, 5);
  assert.deepEqual(phases, ["loading", "generating"]);
  assert.equal(text, "Ready to assist.");
  assert.equal(doneEvent.ok, true);
  assert.equal(doneEvent.generation_tps, 18.2);
});

test("converts DocLang XML and OTSL tables to Markdown while leaving plain Markdown untouched", () => {
  const doclang =
    '<doclang><heading level="2"><location value="23"/><location value="29"/><location value="254"/><location value="56"/>Quarterly Revenue Summary</heading>' +
    '<text><location value="23"/><location value="102"/>Total sales increased this quarter.</text>' +
    '<table><location value="23"/><location value="148"/><ched/>Item<ched/>Q3<ched/>Q4<nl/><fcel/>Widget A<fcel/>$50<fcel/>$75<nl/><fcel/>Widget B<fcel/>$30<fcel/>$45<nl/></table></doclang>';
  const md = doclangToMarkdown(doclang);
  assert.match(md, /^## Quarterly Revenue Summary/m);
  assert.match(md, /^Total sales increased this quarter\.$/m);
  assert.match(md, /\| Item \| Q3 \| Q4 \|/);
  assert.match(md, /\| Widget A \| \$50 \| \$75 \|/);
  assert.doesNotMatch(md, /<location|<ched|<fcel|<doclang/);

  // Partial streaming DocLang
  const partial = '<doclang><heading level="1"><location value="10"/>Invoice';
  assert.equal(doclangToMarkdown(partial), "# Invoice");

  // Regular Markdown unchanged
  const normal = "# Heading\n\nNormal paragraph.";
  assert.equal(doclangToMarkdown(normal), normal);
});

test("normalizes OpenAI Harmony channel output into collapsible Reasoning + clean answer", () => {
  const raw =
    '<|channel|>analysis<|message|>User says "hi". Simple greeting. Should respond politely.<|end|><|start|>assistant<|channel|>final<|message|>Hello! How can I help you today?<|return|>';
  const normalized = normalizeHarmonyChannels(raw);
  assert.equal(
    normalized,
    '<think>\nUser says "hi". Simple greeting. Should respond politely.\n</think>\n\nHello! How can I help you today?',
  );
  const html = renderMarkdownToHtml(raw);
  assert.match(html, /<details class="thinking-block"><summary>Reasoning<\/summary>/);
  assert.match(html, /<p>Hello! How can I help you today\?<\/p>/);
  assert.doesNotMatch(html, /<\|channel\|>|<\|message\|>|<\|start\|>|<\|end\|>|<\|return\|>/);

  // Streaming partial analysis channel stays inside an open thinking block
  const partial = '<|channel|>analysis<|message|>Thinking about the greeting';
  const partialHtml = renderMarkdownToHtml(partial);
  assert.match(partialHtml, /<details class="thinking-block" open><summary>Reasoning…<\/summary>/);
  assert.match(partialHtml, /Thinking about the greeting/);

  // Regular text and non-Harmony tags remain untouched
  assert.equal(normalizeHarmonyChannels("Keep <|custom|> token"), "Keep <|custom|> token");
  assert.equal(normalizeHarmonyChannels("Plain reply"), "Plain reply");
});

test("localAiCatalog registers custom v1.0 components and advertises capabilities", () => {
  assert.equal(localAiCatalog.protocolVersion, "1.0");
  for (const name of [
    "LocalTopbar",
    "LocalChatHistory",
    "LocalSidebarFooter",
    "LocalChatEmpty",
    "LocalChatComposer",
    "List",
    "Card",
    "Text",
    "Button",
  ]) {
    assert.equal(localAiCatalog.components.has(name), true, `missing component ${name}`);
  }
  const processor = new MessageProcessor([basicCatalog, localAiCatalog], () => {}, {
    version: "1.0",
    validationConfig: STRICT_VALIDATION,
  });
  const caps = processor.getRendererCapabilities({ versions: ["1.0"] });
  assert.deepEqual(caps["1.0"].supportedCatalogIds, [basicCatalog.id, LOCAL_AI_CATALOG_ID]);
});

test("processes custom catalog chat surfaces with STRICT_VALIDATION and lifecycle hooks", async () => {
  const created = [];
  const deleted = [];
  const warnings = [];
  const errors = [];

  const processor = new MessageProcessor([basicCatalog, localAiCatalog], () => {}, {
    version: "1.0",
    validationConfig: STRICT_VALIDATION,
    errorHandler: err => errors.push(err),
  });
  processor.onSurfaceCreated(surface => {
    created.push(surface.id);
    surface.onWarning.subscribe(w => warnings.push(w));
  });
  processor.onSurfaceDeleted(id => deleted.push(id));

  const messages = [
    {
      version: "1.0",
      createSurface: {
        surfaceId: "header",
        catalogId: LOCAL_AI_CATALOG_ID,
        components: [
          {
            id: "root",
            component: "LocalTopbar",
            selectedModel: { "@path": "/selected_model" },
            loadedModel: { "@path": "/loaded_model" },
            loadingModel: { "@path": "/loading_model" },
            activeModel: { "@path": "/active_model" },
            memoryBytes: { "@path": "/memory_bytes" },
            models: { "@path": "/models" },
            remote: { "@path": "/remote" },
            generating: { "@path": "/generating" },
            hasMessages: { "@path": "/has_messages" },
            contextMeter: { "@path": "/context_meter" },
            modelDir: { "@path": "/model_dir" },
            activeTab: { "@path": "/active_tab" },
            sidebarCollapsed: { "@path": "/sidebar_collapsed" },
          },
        ],
        dataModel: {
          selected_model: "Llama-3.2-3B",
          loaded_model: "",
          loading_model: "",
          active_model: "",
          memory_bytes: 0,
          models: [{ name: "Llama-3.2-3B", backend: "mlx_lm.server", kind: "LM", quantization_label: "4-bit" }],
          remote: false,
          generating: false,
          has_messages: false,
          context_meter: "Context: 0 tok",
          model_dir: "/tmp/models",
          active_tab: "chat",
          sidebar_collapsed: false,
        },
      },
    },
    {
      version: "1.0",
      createSurface: {
        surfaceId: "models",
        catalogId: LOCAL_AI_CATALOG_ID,
        components: [
          {
            id: "chat_history",
            component: "LocalChatHistory",
            sessions: { "@path": "/sessions" },
            activeSessionId: { "@path": "/session_id" },
            searchQuery: { "@path": "/chat_search" },
            generating: { "@path": "/generating" },
          },
          {
            id: "sidebar_footer",
            component: "LocalSidebarFooter",
            hostMemoryBytes: { "@path": "/host_memory_bytes" },
            loadedModel: { "@path": "/loaded_model" },
            loadingModel: { "@path": "/loading_model" },
            activeModel: { "@path": "/active_model" },
            memoryBytes: { "@path": "/memory_bytes" },
          },
          { id: "root", component: "Column", children: ["chat_history", "sidebar_footer"] },
        ],
        dataModel: {
          sessions: [{ id: "s1", title: "New chat", message_count: 0 }],
          session_id: ["s1"],
          chat_search: "",
          generating: false,
          host_memory_bytes: 24 * 1024 ** 3,
          loaded_model: "",
          loading_model: "",
          active_model: "",
          memory_bytes: 0,
        },
      },
    },
    {
      version: "1.0",
      createSurface: {
        surfaceId: "chat",
        catalogId: LOCAL_AI_CATALOG_ID,
        components: [
          {
            id: "chat_empty",
            component: "LocalChatEmpty",
            messages: { "@path": "/messages" },
            modelLabel: { "@path": "/selected_model_label" },
            modelFit: { "@path": "/selected_model_fit" },
          },
          { id: "msg_body", component: "Text", text: { "@path": "display_content" }, variant: "body" },
          { id: "msg_card", component: "Card", child: "msg_body" },
          { id: "message_list", component: "List", children: { path: "/messages", componentId: "msg_card" } },
          {
            id: "chat_composer",
            component: "LocalChatComposer",
            generating: { "@path": "/generating" },
            canRegenerate: { "@path": "/can_regenerate" },
            activity: { "@path": "/activity" },
            thinkingMode: { "@path": "/thinking_mode" },
            selectedModelKind: { "@path": "/selected_model_kind" },
            attachments: { "@path": "/attachments" },
            voiceSupported: { "@path": "/voice_supported" },
            voiceActive: { "@path": "/voice_active" },
          },
          { id: "root", component: "Column", children: ["chat_empty", "message_list", "chat_composer"] },
        ],
        dataModel: {
          messages: [],
          selected_model_label: "Llama-3.2-3B · MLX",
          selected_model_fit: "Fits easily",
          generating: false,
          can_regenerate: false,
          activity: "Ready",
          thinking_mode: "auto",
          selected_model_kind: "LM",
          attachments: { images: [], files: [], error: "" },
          voice_supported: false,
          voice_active: false,
        },
      },
    },
  ];

  for (const msg of messages) {
    const parsed = AgentToRendererMessageSchema.safeParse(msg);
    assert.equal(parsed.success, true, parsed.error?.message);
  }

  await processor.processMessagesAsync(messages);
  assert.deepEqual(created, ["header", "models", "chat"]);
  assert.equal(errors.length, 0);
  assert.equal(warnings.length, 0);

  await processor.processMessagesAsync([{ version: "1.0", deleteSurface: { surfaceId: "header" } }]);
  assert.deepEqual(deleted, ["header"]);
});
