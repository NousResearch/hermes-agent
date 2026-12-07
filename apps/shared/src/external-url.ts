/**
 * Which URLs Desktop hands to a browser when asked to open something
 * externally. Electron's `openExternalUrl` (shell.openExternal) and the
 * browser-hosted bridge (window.open) share this one rule, so an agent- or
 * tool-supplied `javascript:` or custom-scheme link is refused on both hosts.
 *
 * `file:` is its own kind: only a host with a local file opener may act on it.
 */

const WEB_PROTOCOLS = new Set(['http:', 'https:', 'mailto:'])

export interface ExternalUrlTarget {
  kind: 'file' | 'web'
  /** `web`: the normalized URL. `file`: the trimmed input, left for the host's file opener to parse. */
  url: string
}

/** Classify an external URL; null for empty, malformed or unsupported-scheme input. */
export function externalUrlTarget(rawUrl: string): ExternalUrlTarget | null {
  const raw = String(rawUrl || '').trim()

  if (!raw) {
    return null
  }

  let parsed: URL

  try {
    parsed = new URL(raw)
  } catch {
    return null
  }

  if (parsed.protocol === 'file:') {
    return { kind: 'file', url: raw }
  }

  return WEB_PROTOCOLS.has(parsed.protocol) ? { kind: 'web', url: parsed.toString() } : null
}

// Reject ambiguous escapes and path separators that Obsidian or the OS could
// interpret differently. A URI hash is separate from an encoded note heading.
// eslint-disable-next-line no-control-regex -- reject control characters in decoded URI parameters
const UNSAFE_OBSIDIAN_FIELD = /[\\%\x00-\x1f\x7f\uFFFD]/

/** Canonicalize the vault-relative Markdown note form of Obsidian's open action. */
export function obsidianNoteUrl(raw: string): string | null {
  if (!raw.startsWith('obsidian://open?') || /%(?![\da-f]{2})/i.test(raw)) {
    return null
  }

  const parsed = new URL(raw)
  const { searchParams } = parsed
  const vault = searchParams.get('vault')
  const file = searchParams.get('file')

  if (
    parsed.hash ||
    searchParams.size !== 2 ||
    !vault?.trim() ||
    !file ||
    /[/:]/.test(vault) ||
    UNSAFE_OBSIDIAN_FIELD.test(vault) ||
    UNSAFE_OBSIDIAN_FIELD.test(file)
  ) {
    return null
  }

  const [path] = file.split('#', 1)

  if (path.includes(':') || !path.toLowerCase().endsWith('.md') || path.split('/').some(part => /^[. ]*$/.test(part))) {
    return null
  }

  return `obsidian://open?vault=${encodeURIComponent(vault)}&file=${encodeURIComponent(file)}`
}
