export async function request(path, payload, signal, extra = {}) {
  const options = payload === undefined ? { signal } : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  };
  if (extra.headers) {
    options.headers = { ...(options.headers ?? {}), ...extra.headers };
  }
  if (extra.priority) {
    options.priority = extra.priority;
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const message = await response.text();
    let detail;
    try { detail = JSON.parse(message).error; } catch { detail = message; }
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  return response;
}

export async function receiveEvents(body, onText) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  function process(line) {
    if (!line.trim()) return null;
    const event = JSON.parse(line);
    if (event.error) throw new Error(event.error);
    if (typeof event.text === "string") onText(event.text);
    return event.done === true ? event : null;
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = process(line);
        if (event) return event;
      }
    }
    const event = process(buffer);
    if (event) return event;
    throw new Error("Generation ended before a completion event.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function receiveNdjson(body, onRecord) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let count = 0;
  async function process(line) {
    if (!line.trim()) return;
    const record = JSON.parse(line);
    if (record.error) throw new Error(record.error);
    count += 1;
    await onRecord(record);
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        await process(line);
      }
    }
    await process(buffer);
    return count;
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
