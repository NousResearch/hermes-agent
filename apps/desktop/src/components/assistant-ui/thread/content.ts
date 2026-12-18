const EMPTY_ATTACHMENT_REFS: string[] = []

export const PROCESS_NOTIFICATION_RE = /^\[IMPORTANT: Background process [\s\S]*\]$/

// A gateway-folded batch of completions: one `[IMPORTANT: N background process
// results arrived while this session was busy. …]` header line (gateway/
// session_automation.py::_FOLD_HEADER) before the individual `[IMPORTANT:
// Background process …]` bodies and the internal-notification footer. Anchored
// on that exact header so an ordinary human prompt is never claimed.
export const BACKGROUND_BATCH_RE =
  /^\[IMPORTANT: \d+ background process results arrived while this session was busy\.[^\]]*\]/

/** True for a machine-injected background-process notice: a single completion
 *  or a folded batch. */
export function isBackgroundProcessNotification(text: string): boolean {
  return PROCESS_NOTIFICATION_RE.test(text) || BACKGROUND_BATCH_RE.test(text)
}

export function partText(part: unknown): string {
  if (typeof part === 'string') {
    return part
  }

  if (!part || typeof part !== 'object') {
    return ''
  }

  const row = part as { text?: unknown; type?: unknown }

  return (!row.type || row.type === 'text') && typeof row.text === 'string' ? row.text : ''
}

export function messageContentText(content: unknown): string {
  if (typeof content === 'string') {
    return content.trim()
  }

  return Array.isArray(content) ? content.map(partText).join('').trim() : ''
}

// Cheap streaming-stable "does this message have visible text" check: returns
// on the first non-whitespace text part without concatenating the whole
// message. Used as a useAuiState selector so its boolean output stays stable
// across token flushes (flips false→true once per turn).
export function contentHasVisibleText(content: unknown): boolean {
  if (typeof content === 'string') {
    return content.trim().length > 0
  }

  if (!Array.isArray(content)) {
    return false
  }

  for (const part of content) {
    if (partText(part).trim().length > 0) {
      return true
    }
  }

  return false
}

export function messageAttachmentRefs(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return EMPTY_ATTACHMENT_REFS
  }

  return value.every(ref => typeof ref === 'string') ? value : EMPTY_ATTACHMENT_REFS
}

export function pickPrimaryPreviewTarget(targets: string[]): string[] {
  if (targets.length <= 1) {
    return targets
  }

  const localUrl = targets.find(value => /^https?:\/\/(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])/i.test(value))

  return [localUrl || targets[targets.length - 1]]
}
