import { atom } from 'nanostores'

export type CustomMcpIconKind = 'codicon' | 'emoji' | 'url'

export interface CustomMcpIcon {
  kind: CustomMcpIconKind
  value: string
}

const STORAGE_KEY = 'hermes.custom-mcp-icons.v1'

export function normalizeMcpServerKey(server: string): string {
  return server.trim().toLowerCase().replace(/\s+/g, '-')
}

export function isSafeCustomIconUrl(url: string): boolean {
  const trimmed = url.trim()

  if (!trimmed) {
    return false
  }

  if (/^data:image\/(png|jpeg|jpg|webp|gif|svg\+xml);base64,/i.test(trimmed)) {
    return true
  }

  try {
    const parsed = new URL(trimmed)

    return parsed.protocol === 'https:' || parsed.protocol === 'http:'
  } catch {
    return false
  }
}

const VALID_ICON_KINDS = new Set<string>(['codicon', 'emoji', 'url'])

function parseStoredIconEntry(entry: unknown): CustomMcpIcon | null {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
    return null
  }

  const record = entry as { kind?: unknown; value?: unknown }

  if (typeof record.kind !== 'string' || !VALID_ICON_KINDS.has(record.kind) || typeof record.value !== 'string') {
    return null
  }

  const value = record.value.trim()

  if (!value || (record.kind === 'url' && !isSafeCustomIconUrl(value))) {
    return null
  }

  return { kind: record.kind as CustomMcpIconKind, value }
}

function readStoredIcons(): Record<string, CustomMcpIcon> {
  if (typeof window === 'undefined') {
    return {}
  }

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)

    if (!raw) {
      return {}
    }

    const parsed = JSON.parse(raw) as unknown

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {}
    }

    const result: Record<string, CustomMcpIcon> = {}

    for (const [key, entry] of Object.entries(parsed)) {
      const normalized = normalizeMcpServerKey(key)
      const icon = normalized ? parseStoredIconEntry(entry) : null

      if (icon) {
        result[normalized] = icon
      }
    }

    return result
  } catch {
    return {}
  }
}

function persistIcons(next: Record<string, CustomMcpIcon>): void {
  if (typeof window === 'undefined') {
    return
  }

  try {
    if (Object.keys(next).length === 0) {
      window.localStorage.removeItem(STORAGE_KEY)
    } else {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    }
  } catch {
    // Storage quota or restricted context; keep in-memory state.
  }
}

/**
 * User-defined icons for custom MCP servers (keyed by normalized server slug).
 * Checked ahead of curated brand glyphs and generic monograms so custom MCPs
 * can carry their own emoji, codicon, or image URL directly in the Activity Log.
 */
export const $customMcpIcons = atom<Record<string, CustomMcpIcon>>(readStoredIcons())

export function setCustomMcpIcon(server: string, icon: CustomMcpIcon): boolean {
  const key = normalizeMcpServerKey(server)
  const value = icon.value.trim()

  if (!key || !value) {
    return false
  }

  if (icon.kind === 'url' && !isSafeCustomIconUrl(value)) {
    return false
  }

  const next = {
    ...$customMcpIcons.get(),
    [key]: { kind: icon.kind, value }
  }

  $customMcpIcons.set(next)
  persistIcons(next)

  return true
}

export function clearCustomMcpIcon(server: string): void {
  const key = normalizeMcpServerKey(server)

  if (!key) {
    return
  }

  const current = $customMcpIcons.get()

  if (!(key in current)) {
    return
  }

  const next = { ...current }
  delete next[key]
  $customMcpIcons.set(next)
  persistIcons(next)
}
