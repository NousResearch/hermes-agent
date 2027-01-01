import { clipUnits } from '@hermes/shared/text-clip'

import { ANNOTATE_CSS_KEYS, ANNOTATE_HTML_BUDGET } from './tokens'

export interface ElementSnapshot {
  className?: string
  css: Record<string, string>
  html?: string
  id?: string
  inside?: string
  role?: string
  selector: string
  tag: string
  text: string
}

export interface CompactIdentity {
  css: Record<string, string>
  html: string
  /** The frame or component the element is in, when it is in one. */
  inside?: string
  selector: string
  tag: string
  text: string
}

const MAX_TEXT = 80
// A cut selector finds nothing, so this only stops a runaway one.
const MAX_SELECTOR = 600
const MAX_CSS_VALUE = 80

const SEMANTIC_TAGS = new Set([
  'a',
  'button',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'img',
  'input',
  'label',
  'select',
  'textarea'
])

function clip(value: string, max: number): string {
  const trimmed = value.replace(/\s+/g, ' ').trim()

  if (trimmed.length <= max) {
    return trimmed
  }

  return `${clipUnits(trimmed, max - 1)}…`
}

/**
 * Markup keeps its own clip: it arrives already budgeted and redacted from the
 * guest, and this is the backstop for a snapshot built anywhere else. Newlines
 * collapse but the tag structure survives — `clip` alone would be fine, this
 * just names the different budget.
 */
function clipHtml(value: string): string {
  return clip(value, ANNOTATE_HTML_BUDGET)
}

/** Keep only the curated CSS snapshot, drop empties and the whole document. */
export function compactIdentity(snapshot: ElementSnapshot): CompactIdentity {
  const css: Record<string, string> = {}

  for (const key of ANNOTATE_CSS_KEYS) {
    const raw = snapshot.css[key] || snapshot.css[key.replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase())]

    if (!raw || raw === 'normal' || raw === 'none' || raw === 'auto' || raw === '0px') {
      continue
    }

    css[key] = clip(raw, MAX_CSS_VALUE)
  }

  const tag = (snapshot.tag || 'div').toLowerCase()
  const selector = clip(snapshot.selector || tag, MAX_SELECTOR)
  const text = clip(snapshot.text || '', MAX_TEXT)
  const html = clipHtml(snapshot.html || '')

  return { css, html, ...(snapshot.inside ? { inside: clip(snapshot.inside, MAX_SELECTOR) } : {}), selector, tag, text }
}

export function formatIdentityLine(identity: CompactIdentity): string {
  if (!identity.text) {
    return identity.selector || identity.tag
  }

  const label = `"${identity.text}"`

  return SEMANTIC_TAGS.has(identity.tag) ? `${identity.tag} ${label}` : label
}
