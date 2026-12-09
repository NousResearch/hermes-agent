import { isBlockedRemoteFileMediaPath, isLocalFilesystemImageTarget } from '@/lib/media'
import {
  hasAsciiControlChar,
  MAX_FILE_LINK_TARGET_LENGTH,
  normalizeUrlForPrefixCheck,
  previewMarkdownHref,
  stripFileLinkFragment,
  trimAsciiSpaces
} from '@/lib/preview-targets'

/**
 * Where a click in the desktop markdown preview goes.
 *
 * Electron denies every `target=_blank` / `window.open` (GHSA-9f4c-93c8-jc8g),
 * so a web link has to travel through `ExternalLink` like chat links do. A
 * `#fragment` href is the app's HashRouter, so a table-of-contents click must
 * scroll the note instead of changing the route. A path to a sibling note is
 * protected from Streamdown's URL hardening by the same `#preview/…` door
 * chat transcripts use, and resolved against the note's directory on click.
 */
export type PreviewMarkdownLink =
  | { kind: 'external'; href: string }
  | { kind: 'file'; target: string }
  | { kind: 'hash'; fragment: string }
  | { kind: 'inert' }

const SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i
const HEADING_SELECTOR = 'h1, h2, h3, h4, h5, h6'
const NOTE_DIRECTORY_RE = /^(.*)[\\/][^\\/]*$/

/** Composed and decomposed spellings look identical on screen and must slug
 *  alike, or a TOC written on another editor misses its own heading (#81055). */
export function previewHeadingSlug(text: string): string {
  return text
    .normalize('NFC')
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\p{M}\-_ ]+/gu, '')
    .replace(/ +/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '')
}

function nextHeadingId(text: string, counts: Map<string, number>): string | null {
  const base = previewHeadingSlug(text)

  if (!base) {
    return null
  }

  const seen = counts.get(base) ?? 0

  counts.set(base, seen + 1)

  return seen === 0 ? base : `${base}-${seen}`
}

interface HastNode {
  children?: HastNode[]
  properties?: Record<string, unknown>
  tagName?: string
  type: string
  value?: string
}

function hastText(node: HastNode): string {
  if (node.type === 'text') {
    return node.value ?? ''
  }

  return (node.children ?? []).map(hastText).join('')
}

/** Rehype attacher: GitHub-style ids on headings, duplicates numbered
 *  `slug`, `slug-1`, … the way generated TOCs expect. */
export function rehypePreviewHeadingIds() {
  return (tree: HastNode) => {
    const counts = new Map<string, number>()

    const visit = (node: HastNode) => {
      if (node.type === 'element' && node.tagName && /^h[1-6]$/.test(node.tagName)) {
        const id = nextHeadingId(hastText(node), counts)

        if (id) {
          node.properties = { ...node.properties, id }
        }
      }

      for (const child of node.children ?? []) {
        visit(child)
      }
    }

    visit(tree)
  }
}

interface MdastNode {
  children?: MdastNode[]
  identifier?: string
  title?: null | string
  type: string
  url?: string
}

/** A link that names a local file rather than a web resource, remote UNC/SMB
 *  share, or in-note anchor. */
export function isPreviewFileHref(href: string): boolean {
  if (!href || href.length > MAX_FILE_LINK_TARGET_LENGTH || hasAsciiControlChar(href)) {
    return false
  }

  const raw = trimAsciiSpaces(href)
  const prefixCheck = normalizeUrlForPrefixCheck(raw)

  if (
    !prefixCheck ||
    prefixCheck !== raw ||
    prefixCheck.startsWith('#') ||
    prefixCheck.startsWith('\\') ||
    /^www\./i.test(prefixCheck) ||
    isBlockedRemoteFileMediaPath(raw)
  ) {
    return false
  }

  if (/^file:/i.test(prefixCheck)) {
    return isLocalFilesystemImageTarget(raw)
  }

  return !SCHEME_RE.test(prefixCheck) || /^[A-Za-z]:[\\/]/.test(prefixCheck)
}

/** Remark attacher. Streamdown's hardener rewrites `../note.md` against a
 *  dummy origin and drops `file:` outright, so file links are wrapped in the
 *  `#preview/…` hash before that pass and unwrapped by the link component. */
export function remarkPreviewFileLinks() {
  return (tree: MdastNode) => {
    const definitions = new Map<string, { title?: null | string; url: string }>()

    const collectDefinitions = (node: MdastNode) => {
      if (node.type === 'definition' && node.identifier && typeof node.url === 'string') {
        const key = node.identifier.toLowerCase()

        if (!definitions.has(key)) {
          definitions.set(key, { title: node.title, url: node.url })
        }
      }

      for (const child of node.children ?? []) {
        collectDefinitions(child)
      }
    }

    collectDefinitions(tree)

    const visit = (node: MdastNode) => {
      const children = node.children

      if (!children) {
        return
      }

      for (let index = 0; index < children.length; index += 1) {
        const child = children[index]

        if (!child) {
          continue
        }

        if (child.type === 'link' && child.url && isPreviewFileHref(child.url)) {
          child.url = previewMarkdownHref(stripFileLinkFragment(trimAsciiSpaces(child.url)))
        } else if (child.type === 'linkReference' && child.identifier) {
          const definition = definitions.get(child.identifier.toLowerCase())

          if (definition && isPreviewFileHref(definition.url)) {
            children[index] = {
              children: child.children ?? [],
              title: definition.title ?? null,
              type: 'link',
              url: previewMarkdownHref(stripFileLinkFragment(trimAsciiSpaces(definition.url)))
            }
          }
        }

        visit(children[index])
      }
    }

    visit(tree)
  }
}

export function decodeHashFragment(href: string): string {
  const raw = href.replace(/^#/, '')

  try {
    return decodeURIComponent(raw)
  } catch {
    return raw
  }
}

/** Directory a note's relative links resolve against. */
export function noteDirectory(filePath?: string): string | undefined {
  const match = filePath?.match(NOTE_DIRECTORY_RE)

  if (!match) {
    return undefined
  }

  return match[1] || '/'
}

export function findPreviewHeading(root: ParentNode, fragment: string): HTMLElement | null {
  const decoded = decodeHashFragment(fragment).normalize('NFC')

  if (!decoded) {
    return null
  }

  const headings = [...root.querySelectorAll<HTMLElement>(HEADING_SELECTOR)]
  const slugged = previewHeadingSlug(decoded)

  return (
    headings.find(heading => heading.id === decoded) ??
    headings.find(heading => heading.id === slugged || heading.id.toLowerCase() === decoded.toLowerCase()) ??
    null
  )
}

export function scrollPreviewHeading(root: ParentNode, fragment: string): boolean {
  const heading = findPreviewHeading(root, fragment)

  if (!heading) {
    return false
  }

  heading.scrollIntoView({ block: 'start' })

  return true
}
