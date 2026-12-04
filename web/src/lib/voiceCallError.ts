/**
 * The voice card's error line. Provider failures can carry the raw response
 * body (`xAI token mint failed: HTTP 400: {"code": …, "error": "Incorrect API
 * key provided…"}`); show the body's own message in place of the JSON.
 */
export function voiceCallErrorText(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error);
  const start = text.indexOf("{");
  if (start < 0) {
    return text;
  }
  let body: unknown;
  try {
    body = JSON.parse(text.slice(start));
  } catch {
    return text;
  }
  const message = bodyMessage(body);
  return message ? text.slice(0, start) + message : text;
}

function bodyMessage(value: unknown): string | null {
  if (typeof value === "string") {
    return value.trim() || null;
  }
  if (!value || typeof value !== "object") {
    return null;
  }
  const record = value as Record<string, unknown>;
  for (const key of ["error", "message", "detail"]) {
    const message = bodyMessage(record[key]);
    if (message) {
      return message;
    }
  }
  return null;
}
