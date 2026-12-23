function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeUrl(raw) {
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    // Reject relative or invalid URLs
  }
  return null;
}

function safeImageUrl(raw) {
  return /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/.test(raw) ? raw : null;
}

let codeBlockCounter = 0;

function renderInlineHtml(text) {
  const pattern = /(!\[([^\]\n]*)\]\((data:image\/[^)\s]+)\)|`[^`\n]+`|\*\*\*[^*\n]+\*\*\*|\*\*[^*\n]+\*\*|\*[^*\n]+\*|~~[^~\n]+~~|\[([^\]\n]+)\]\(([^)\s]+)\))/g;
  let lastIndex = 0;
  let out = "";
  for (const match of text.matchAll(pattern)) {
    if (match.index > lastIndex) {
      out += escapeHtml(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("![")) {
      const alt = escapeHtml(match[2] || "Attached image");
      const src = safeImageUrl(match[3]);
      out += src
        ? `<figure class="chat-img-wrap"><img class="chat-img" src="${src}" alt="${alt}" loading="lazy"></figure>`
        : escapeHtml(token);
    } else if (token.startsWith("`")) {
      out += `<code>${escapeHtml(token.slice(1, -1))}</code>`;
    } else if (token.startsWith("***")) {
      out += `<strong><em>${escapeHtml(token.slice(3, -3))}</em></strong>`;
    } else if (token.startsWith("**")) {
      out += `<strong>${escapeHtml(token.slice(2, -2))}</strong>`;
    } else if (token.startsWith("*")) {
      out += `<em>${escapeHtml(token.slice(1, -1))}</em>`;
    } else if (token.startsWith("~~")) {
      out += `<del>${escapeHtml(token.slice(2, -2))}</del>`;
    } else {
      const label = escapeHtml(match[4]);
      const href = safeUrl(match[5]);
      out += href
        ? `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`
        : escapeHtml(token);
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) {
    out += escapeHtml(text.slice(lastIndex));
  }
  return out;
}

function renderTableBlock(lines, startIndex) {
  const headerLine = lines[startIndex];
  const sepLine = lines[startIndex + 1];
  if (!sepLine || !/^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(sepLine)) {
    return null;
  }
  const splitRow = row =>
    row
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map(cell => cell.trim());

  const headers = splitRow(headerLine);
  let idx = startIndex + 2;
  const rows = [];
  while (idx < lines.length && lines[idx].includes("|") && lines[idx].trim()) {
    rows.push(splitRow(lines[idx]));
    idx += 1;
  }
  const thead = `<thead><tr>${headers.map(h => `<th scope="col">${renderInlineHtml(h)}</th>`).join("")}</tr></thead>`;
  const tbody = rows.length
    ? `<tbody>${rows
        .map(r => `<tr>${headers.map((_, i) => `<td>${renderInlineHtml(r[i] ?? "")}</td>`).join("")}</tr>`)
        .join("")}</tbody>`
    : "";
  return { html: `<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`, nextIndex: idx };
}

function renderTextBlocksHtml(text) {
  const lines = text.split("\n");
  let index = 0;
  const blocks = [];

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      blocks.push("<hr>");
      index += 1;
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = Math.min(heading[1].length + 2, 6);
      blocks.push(`<h${level}>${renderInlineHtml(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    if (line.includes("|") && index + 1 < lines.length) {
      const table = renderTableBlock(lines, index);
      if (table) {
        blocks.push(table.html);
        index = table.nextIndex;
        continue;
      }
    }

    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
        quoteLines.push(lines[index].replace(/^\s*>\s?/, ""));
        index += 1;
      }
      blocks.push(`<blockquote>${renderTextBlocksHtml(quoteLines.join("\n"))}</blockquote>`);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        items.push(`<li>${renderInlineHtml(lines[index].replace(/^\s*[-*]\s+/, ""))}</li>`);
        index += 1;
      }
      blocks.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*\d+\.\s+/.test(lines[index])) {
        items.push(`<li>${renderInlineHtml(lines[index].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        index += 1;
      }
      blocks.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paragraphLines = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(#{1,6})\s+/.test(lines[index]) &&
      !/^\s*[-*]\s+/.test(lines[index]) &&
      !/^\s*\d+\.\s+/.test(lines[index]) &&
      !/^\s*>\s?/.test(lines[index]) &&
      !/^\s*([-*_])\1{2,}\s*$/.test(lines[index])
    ) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    blocks.push(`<p>${paragraphLines.map(renderInlineHtml).join("<br>")}</p>`);
  }

  return blocks.join("");
}

function renderCodeBlockHtml(language, codeText) {
  codeBlockCounter += 1;
  const codeId = `code-block-${codeBlockCounter}`;
  const lang = escapeHtml(language || "code");
  const escapedCode = escapeHtml(codeText);
  return `<div class="code-block"><div class="code-header"><span class="code-lang">${lang}</span><span class="copy-wrap"><button type="button" class="copy-code" command="--copy" commandfor="${codeId}" aria-label="Copy ${lang} code">Copy</button><span class="copy-tip" role="status"></span></span></div><pre tabindex="0"><code id="${codeId}">${escapedCode}</code></pre></div>`;
}

function renderMarkdownSegment(text) {
  const lines = text.split("\n");
  let textBuffer = [];
  let inCode = false;
  let fenceLen = 0;
  let codeLang = "";
  let codeLines = [];
  const parts = [];

  const flushText = () => {
    if (textBuffer.length) {
      parts.push(renderTextBlocksHtml(textBuffer.join("\n")));
      textBuffer = [];
    }
  };

  for (const line of lines) {
    if (!inCode) {
      const openFence = line.match(/^(`{3,})([\w.+-]*)\s*$/);
      if (openFence) {
        flushText();
        inCode = true;
        fenceLen = openFence[1].length;
        codeLang = openFence[2] || "";
        codeLines = [];
        continue;
      }
      textBuffer.push(line);
    } else {
      const closeFence = line.match(/^(`{3,})\s*$/);
      if (closeFence && closeFence[1].length >= fenceLen) {
        parts.push(renderCodeBlockHtml(codeLang, codeLines.join("\n")));
        inCode = false;
        fenceLen = 0;
        codeLang = "";
        codeLines = [];
      } else {
        codeLines.push(line);
      }
    }
  }
  if (inCode) {
    parts.push(renderCodeBlockHtml(codeLang, codeLines.join("\n")));
  } else {
    flushText();
  }
  return parts.join("");
}

/**
 * Unwraps an outer ```` ```markdown ```` or ```` ```md ```` fence around model output
 * so Markdown documents render directly instead of as a literal code block.
 */
export function unwrapMarkdownFence(rawText) {
  const source = String(rawText ?? "");
  const trimmed = source.trim();
  const openMatch = trimmed.match(/^```(?:markdown|md)[ \t]*\r?\n?/i);
  if (!openMatch) {
    return source;
  }
  const inner = trimmed.slice(openMatch[0].length);
  const lines = inner.split(/\r?\n/);
  let inCode = false;
  let unmatchedCloseLine = -1;
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (!inCode) {
      if (/^```[ \t]*$/.test(line) && i === lines.length - 1) {
        unmatchedCloseLine = i;
      } else if (/^```[\w.+-]*[ \t]*$/.test(line)) {
        inCode = true;
      }
    } else if (/^```[ \t]*$/.test(line)) {
      inCode = false;
    }
  }
  if (unmatchedCloseLine === lines.length - 1) {
    lines.pop();
  }
  return lines.join("\n");
}

function otslTableToMarkdown(inner) {
  const cleaned = String(inner ?? "")
    .replace(/<location\b[^>]*\/?>/gi, "")
    .replace(/<loc_\d+>/gi, "");
  const rawRows = cleaned.split(/<nl\s*\/?>/i);
  const rows = [];
  let hasExplicitHeader = false;
  for (const rawRow of rawRows) {
    const tokenRe = /<(ched|rhed|srow|fcel|ecel|lcel|ucel|xcel)\s*\/?>/gi;
    const matches = Array.from(rawRow.matchAll(tokenRe));
    if (!matches.length) continue;
    const cells = [];
    for (let i = 0; i < matches.length; i += 1) {
      const tag = matches[i][1].toLowerCase();
      if (tag === "ched") hasExplicitHeader = true;
      const start = matches[i].index + matches[i][0].length;
      const end = i + 1 < matches.length ? matches[i + 1].index : rawRow.length;
      const cell = rawRow
        .slice(start, end)
        .replace(/<[^>]+>/g, "")
        .replace(/\s+/g, " ")
        .trim()
        .replaceAll("|", "\\|");
      cells.push(cell);
    }
    if (cells.length) rows.push(cells);
  }
  if (!rows.length) return "";
  const cols = Math.max(1, ...rows.map(r => r.length));
  const pad = row => Array.from({ length: cols }, (_, i) => row[i] ?? "");
  const header = pad(rows[0]);
  const body = (hasExplicitHeader || rows.length > 1 ? rows.slice(1) : []).map(pad);
  const lines = [
    `| ${header.join(" | ")} |`,
    `| ${Array(cols).fill("---").join(" | ")} |`,
    ...body.map(r => `| ${r.join(" | ")} |`),
  ];
  return `\n\n${lines.join("\n")}\n\n`;
}

function stripDoclangInline(text) {
  return String(text ?? "")
    .replace(/<location\b[^>]*\/?>/gi, "")
    .replace(/<loc_\d+>/gi, "")
    .replace(/<[^>]+>/g, " ")
    .replace(/[ \t]+/g, " ")
    .trim();
}

/**
 * Converts Granite Docling DocLang XML (including location tokens and OTSL tables)
 * into clean Markdown for display, returning non-DocLang text untouched.
 */
export function doclangToMarkdown(rawText) {
  const source = String(rawText ?? "");
  if (!/<(?:doclang|doctag|otsl|heading\b|section_header_level_\d)/i.test(source)) {
    return source;
  }

  let out = source
    .replace(/<location\b[^>]*\/?>/gi, "")
    .replace(/<loc_\d+>/gi, "");

  // Convert OTSL tables first (inside <otsl>...</otsl> or <table>...</table> with OTSL cell tags)
  out = out.replace(/<otsl\b[^>]*>([\s\S]*?)(?:<\/otsl>|$)/gi, (_, inner) =>
    otslTableToMarkdown(inner),
  );
  out = out.replace(/<table\b[^>]*>([\s\S]*?)(?:<\/table>|$)/gi, (full, inner) => {
    if (/<(?:ched|rhed|srow|fcel|ecel|lcel|ucel|xcel|nl)\s*\/?>/i.test(inner)) {
      return otslTableToMarkdown(inner);
    }
    return `\n\n${stripDoclangInline(full)}\n\n`;
  });

  // Preserve code blocks before stripping block tags
  const codePlaceholders = [];
  out = out.replace(/<code\b[^>]*>([\s\S]*?)(?:<\/code>|$)/gi, (_, inner) => {
    const codeText = String(inner).replace(/<\/?(?:location|loc_\d+)[^>]*>/gi, "").trim();
    const token = `__DOCLANG_CODE_${codePlaceholders.length}__`;
    codePlaceholders.push(codeText ? `\n\n\`\`\`\n${codeText}\n\`\`\`\n\n` : "");
    return token;
  });

  out = out
    .replace(/<title\b[^>]*>([\s\S]*?)(?:<\/title>|$)/gi, (_, inner) => {
      const t = stripDoclangInline(inner);
      return t ? `\n\n# ${t}\n\n` : "\n\n";
    })
    .replace(
      /<heading\b[^>]*level=["']?(\d+)["']?[^>]*>([\s\S]*?)(?:<\/heading>|$)/gi,
      (_, lvl, inner) => {
        const depth = Math.min(6, Math.max(1, Number(lvl) || 2));
        const t = stripDoclangInline(inner);
        return t ? `\n\n${"#".repeat(depth)} ${t}\n\n` : "\n\n";
      },
    )
    .replace(/<heading\b[^>]*>([\s\S]*?)(?:<\/heading>|$)/gi, (_, inner) => {
      const t = stripDoclangInline(inner);
      return t ? `\n\n## ${t}\n\n` : "\n\n";
    })
    .replace(
      /<section_header_level_(\d+)\b[^>]*>([\s\S]*?)(?:<\/section_header_level_\1>|$)/gi,
      (_, lvl, inner) => {
        const depth = Math.min(6, (Number(lvl) || 1) + 1);
        const t = stripDoclangInline(inner);
        return t ? `\n\n${"#".repeat(depth)} ${t}\n\n` : "\n\n";
      },
    )
    .replace(/<list_item\b[^>]*>([\s\S]*?)(?:<\/list_item>|$)/gi, (_, inner) => {
      const t = stripDoclangInline(inner);
      return t ? `\n- ${t}\n` : "";
    })
    .replace(/<picture\b[^>]*>([\s\S]*?)(?:<\/picture>|$)/gi, (_, inner) => {
      const t = stripDoclangInline(inner);
      return t ? `\n\n> **Picture:** ${t}\n\n` : "\n\n";
    })
    .replace(
      /<(?:page_header|page_footer|footnote|caption|formula|text|paragraph)\b[^>]*>([\s\S]*?)(?:<\/(?:page_header|page_footer|footnote|caption|formula|text|paragraph)>|$)/gi,
      (_, inner) => {
        const t = stripDoclangInline(inner);
        return t ? `\n\n${t}\n\n` : "\n\n";
      },
    )
    .replace(
      /<\/?(?:doclang|doctag|otsl|table|floating_group|list|unordered_list|ordered_list|table_caption|key_value_region|document)\b[^>]*>/gi,
      "\n\n",
    );

  for (let i = 0; i < codePlaceholders.length; i += 1) {
    out = out.replace(`__DOCLANG_CODE_${i}__`, () => codePlaceholders[i]);
  }

  return out.replace(/\n{3,}/g, "\n\n").trim();
}

/**
 * Converts OpenAI Harmony channel control tokens (e.g. from `gpt-oss-20b-mlx`)
 * into standard `<think>...</think>` blocks plus the clean final answer text.
 */
export function normalizeHarmonyChannels(rawText) {
  const source = String(rawText ?? "");
  if (!source.includes("<|")) {
    return source;
  }

  const tokenRe = /<\|(start|channel|constrain|message|end|return|call)\|>/g;
  if (!tokenRe.test(source)) {
    return source;
  }

  let out = "";
  let inReasoning = false;
  let inHeader = false;
  let headerBuf = "";
  let cursor = 0;
  tokenRe.lastIndex = 0;

  for (const match of source.matchAll(tokenRe)) {
    const chunk = source.slice(cursor, match.index);
    const kind = match[1];
    cursor = match.index + match[0].length;

    if (inHeader) {
      headerBuf += chunk;
      if (kind === "message") {
        const chanMatch = headerBuf.match(/<\|channel\|>([^<]*)/);
        const channel = (chanMatch ? chanMatch[1] : "").trim().toLowerCase();
        inHeader = false;
        headerBuf = "";
        if (channel === "analysis" || channel === "commentary") {
          if (!inReasoning) {
            out += "<think>\n";
            inReasoning = true;
          }
        } else if (inReasoning) {
          out += "\n</think>\n\n";
          inReasoning = false;
        }
      } else {
        headerBuf += match[0];
      }
      continue;
    }

    out += chunk;
    if (kind === "start" || kind === "channel") {
      inHeader = true;
      headerBuf = match[0];
    } else if (kind === "end" || kind === "return" || kind === "call") {
      if (inReasoning) {
        out += "\n</think>\n\n";
        inReasoning = false;
      }
    }
    // stray `message` / `constrain` tokens are dropped cleanly
  }

  if (!inHeader) {
    out += source.slice(cursor);
  }
  return out.replace(/^\n+/, "");
}

/**
 * Renders sanitized Markdown (including `<think>` reasoning blocks, Harmony channels,
 * tables, lists, inline code, links, and fenced code blocks) into safe HTML for
 * Google A2UI's `setMarkdownRenderer`.
 */
export function renderMarkdownToHtml(rawText) {
  const text = normalizeHarmonyChannels(rawText);
  if (!text) return "";

  const thinkPattern = /<think>([\s\S]*?)(<\/think>|$)/g;
  let lastIndex = 0;
  let html = "";

  for (const match of text.matchAll(thinkPattern)) {
    if (match.index > lastIndex) {
      html += renderMarkdownSegment(text.slice(lastIndex, match.index));
    }
    const closed = match[2] === "</think>";
    const thought = match[1].trim();
    const label = closed ? "Reasoning" : "Reasoning…";
    const openAttr = closed ? "" : " open";
    html += `<details class="thinking-block"${openAttr}><summary>${label}</summary><div class="thinking-body">${renderMarkdownSegment(thought)}</div></details>`;
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < text.length) {
    html += renderMarkdownSegment(text.slice(lastIndex));
  }
  return html;
}

export function renderMarkdown(container, text) {
  container.innerHTML = renderMarkdownToHtml(text);
}
