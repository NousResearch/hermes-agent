'use client'

import type { Unstable_DirectiveFormatter, Unstable_DirectiveSegment, Unstable_TriggerItem } from '@assistant-ui/core'
import { type FC, type MouseEvent, useCallback, useRef, useState } from 'react'

import { isPastedContentPath } from '@/app/chat/composer/large-paste'
import { type I18nContextValue, useI18n } from '@/i18n'
import { markBidiIsolated } from '@/lib/bidi'
import { layoutRect } from '@/lib/browser-zoom'
import { ExternalLink, openLink } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import { openResponseAnnotations, parseResponseAnnotations } from '@/lib/response-annotations'
import { useSessionLinkTitle } from '@/lib/session-link-title'
import { parseSessionRefValue, sessionRefFallbackLabel } from '@/lib/session-refs'
import { cn } from '@/lib/utils'

import { AnnotationFallbackPopover } from './annotation-fallback-popover'
import {
  referenceKind,
  referenceRe,
  referenceStyle,
  unwrapReferenceValue,
  WIRE_REFERENCE_KINDS
} from './reference-kinds'

const HERMES_REF_TYPES = WIRE_REFERENCE_KINDS
type HermesRefType = (typeof HERMES_REF_TYPES)[number]

/** Icon glyphs come from the shared reference vocabulary, so the popover row
 *  and the chip can never drift apart. */
const iconPathsFor = (type: string) => referenceStyle(type).paths

const SVG_ATTRS =
  'xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'

/**
 * The class + attributes that make any element an inline reference. Pair with
 * the `.ref` rules in styles.css, which own the per-kind accent — pass the kind
 * and the theme decides the colour.
 *
 * One helper for every surface: the composer's contenteditable chips, a sent
 * message's mentions, a markdown link, a completion row's glyph. If it points
 * at something from inside text, it goes through here.
 */
export function refAttrs(kind?: string, extra?: string): { className: string; 'data-ref'?: string } {
  const className = extra ? `ref ${extra}` : 'ref'

  return kind ? { className, 'data-ref': referenceKind(kind) } : { className }
}

/** The same thing as a raw attribute string, for HTML built by hand. */
export function refAttrsHtml(kind?: string): string {
  return kind ? `class="ref" data-ref="${referenceKind(kind)}"` : 'class="ref"'
}

/** SVG markup string for embedding directly in HTML (composer contenteditable). */
export function directiveIconSvg(type: string) {
  const inner = iconPathsFor(type)
    .map(d => `<path d="${d}"/>`)
    .join('')

  return `<svg ${SVG_ATTRS}>${inner}</svg>`
}

function iconElementFromPaths(paths: string[]) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('fill', 'none')
  svg.setAttribute('stroke', 'currentColor')
  svg.setAttribute('stroke-linecap', 'round')
  svg.setAttribute('stroke-linejoin', 'round')
  svg.setAttribute('stroke-width', '2')
  svg.setAttribute('viewBox', '0 0 24 24')
  svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg')

  for (const d of paths) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
    path.setAttribute('d', d)
    svg.append(path)
  }

  return svg
}

export function directiveIconElement(type: string) {
  return iconElementFromPaths(iconPathsFor(type))
}

/** Commands, skills, and themes are three more reference kinds — no separate
 *  pill styling, just the shared `.ref` treatment with their own accent. */
export type SlashChipKind = 'command' | 'skill' | 'theme'

export function slashIconElement(kind: SlashChipKind) {
  return iconElementFromPaths(iconPathsFor(kind))
}

/** The glyph for a reference kind. Size, spacing, and opacity come from the
 *  `.ref > svg` rules — the icon only has to say which shape it is. */
const DirectiveIcon: FC<{ type: string; className?: string }> = ({ type, className }) => (
  <svg
    className={className}
    fill="none"
    stroke="currentColor"
    strokeLinecap="round"
    strokeLinejoin="round"
    strokeWidth={2}
    viewBox="0 0 24 24"
    xmlns="http://www.w3.org/2000/svg"
  >
    {iconPathsFor(type).map(d => (
      <path d={d} key={d} />
    ))}
  </svg>
)

/**
 * Parses our composer's `@type:value` references into directive segments
 * so they render as inline chips in user messages instead of raw text.
 *
 * Supported types: file, folder, url, image. Anything else stays plain text.
 *
 * Mirrors the Python `agent/context_references.REFERENCE_PATTERN` syntax:
 * the value may be wrapped in backticks, single quotes, or double quotes so
 * paths with spaces/parens/etc. survive parsing intact.
 */
const CANONICAL_DIRECTIVE_RE = /:([\w-]{1,64})\[([^\]\n]{1,1024})\](?:\{name=([^}\n]{1,1024})\})?/g

const HERMES_DIRECTIVE_RE = referenceRe()

// A skill referenced in a sent message — either the invocation that opens it
// (`/work fix the leak`, which is all a skill turn ever renders as) or one
// named mid-prose (`clean this up with /clean`). The composer inserts both as
// pills, so the sent message renders them as pills too rather than flattening
// back to raw text.
//
// #71664 deliberately excluded a LEADING slash, and was right then: a command
// only ever executed, so it never reached a rendered message as text. Skill
// turns now project back onto their invocation, so that precondition is gone
// and `^` joins the lookbehind.
//
// Unlike the composer's caret-anchored trigger, this scans finished text, so
// it must reject a token that continues into a path: `/usr/local/bin` would
// otherwise chip as `/usr`. `(?![\w-]*\/)` requires the token to end at
// something other than another slash.
const SLASH_SKILL_RE = /(?<=^|\s)\/([a-zA-Z][\w-]*)(?![\w-]*\/)/g

// The optimistic attachment ref for an OS-dropped image is a Markdown image
// wrapping a renderer-local object URL (`![alt](blob:file:///…)`) — a string
// this same module's producer (optimisticAttachmentRef) serializes. Recognize
// exactly that form so the ref renders as a thumbnail instead of leaking the
// raw Markdown and the blob URL into visible message text. Only `blob:` URLs
// qualify: a plain-http/data markdown image is foreign input and stays text.
const BLOB_MARKDOWN_IMAGE_RE = /!\[([^\]\n]{0,512})\]\((blob:[^)\s]{1,2048})\)/g

function needsQuoting(value: string): boolean {
  return /[\s()[\]{}<>"'`]/.test(value)
}

export function formatRefValue(value: string, kind?: string): string {
  // Bare references lose sentence punctuation during chip parsing. Only a
  // generated file/folder knows those characters belong to the literal path.
  const literalEnding = (kind === 'file' || kind === 'folder') && /[,.;!?]$/.test(value)

  if (!needsQuoting(value) && !literalEnding) {
    return value
  }

  if (!value.includes('`')) {
    return `\`${value}\``
  }

  if (!value.includes('"')) {
    return `"${value}"`
  }

  if (!value.includes("'")) {
    return `'${value}'`
  }

  return value
}

export const hermesDirectiveFormatter: Unstable_DirectiveFormatter = {
  serialize(item: Unstable_TriggerItem): string {
    const metadata = item.metadata as { rawText?: unknown; insertId?: unknown } | undefined
    const rawText = typeof metadata?.rawText === 'string' ? metadata.rawText : null
    const insertId = typeof metadata?.insertId === 'string' ? metadata.insertId : null

    // Live-completion items carry the gateway's original `text` field via metadata.
    if (rawText) {
      // Palette starters (`@file:` with empty value) — insert verbatim so the
      // user can keep typing the path inline.
      if (rawText.endsWith(':') && !insertId) {
        return rawText
      }

      // Simple references like `@diff` / `@staged`.
      if (!insertId) {
        return rawText
      }

      // Colon-less completions (`@diff`, `@staged`, agent mentions like
      // `@researcher`) are plain inline text, not typed references. classify()
      // gives them `insertId = text`, and the typed-reference branch below
      // would mint a bogus `@simple:` kind around them — the composer showed
      // "@simple:`@mr-tester`" for a picked agent mention.
      if (!rawText.includes(':')) {
        return rawText
      }

      // Typed references with a value — quote when needed.
      const kindMatch = rawText.match(/^@([^:]+):/)
      const kind = kindMatch?.[1] ?? item.type

      return `@${kind}:${formatRefValue(insertId, kind)}`
    }

    // Fallback for legacy callers that pass raw `id` strings.
    if (item.id === `${item.type}:`) {
      return `@${item.id}`
    }

    return `@${item.type}:${formatRefValue(item.id, item.type)}`
  },
  parse(text: string): readonly Unstable_DirectiveSegment[] {
    return parseDirectiveText(text)
  }
}

function parseDirectiveText(text: string): Unstable_DirectiveSegment[] {
  const matches = [
    ...Array.from(text.matchAll(CANONICAL_DIRECTIVE_RE)).map(match => ({
      start: match.index ?? 0,
      end: (match.index ?? 0) + match[0].length,
      type: match[1] || 'tool',
      label: match[2] || match[3] || '',
      id: match[3] || match[2] || ''
    })),
    ...Array.from(text.matchAll(HERMES_DIRECTIVE_RE)).map(match => {
      const id = unwrapReferenceValue(match[2] || '')

      return {
        start: match.index ?? 0,
        end: (match.index ?? 0) + match[0].length,
        type: match[1] || 'file',
        label: refChipLabel(match[1] || 'file', id),
        id
      }
    }),
    ...Array.from(text.matchAll(SLASH_SKILL_RE)).map(match => ({
      start: match.index ?? 0,
      end: (match.index ?? 0) + match[0].length,
      type: 'skill',
      label: match[1],
      id: `/${match[1]}`
    })),
    ...Array.from(text.matchAll(BLOB_MARKDOWN_IMAGE_RE)).map(match => ({
      start: match.index ?? 0,
      end: (match.index ?? 0) + match[0].length,
      type: 'image',
      label: match[1] || 'image',
      id: match[2]
    }))
  ]
    .filter(match => match.id)
    .sort((a, b) => a.start - b.start)

  const segments: Unstable_DirectiveSegment[] = []
  let cursor = 0

  for (const match of matches) {
    if (match.start < cursor) {
      continue
    }

    if (match.start > cursor) {
      segments.push({ kind: 'text', text: text.slice(cursor, match.start) })
    }

    segments.push({
      kind: 'mention',
      type: match.type,
      label: match.label,
      id: match.id
    })
    cursor = match.end
  }

  if (cursor < text.length) {
    segments.push({ kind: 'text', text: text.slice(cursor) })
  }

  return segments
}

/** The single display label for a `@kind:value` reference — used by the `@`
 *  popover row, the composer chip, and the sent-message chip alike, so a
 *  reference reads the same everywhere. Upstream keeps one label on the
 *  directive node and hands it to every consumer verbatim; our wire format
 *  (`@kind:value`) can't carry a label, so this is the shared deriver that
 *  holds the same invariant.
 *
 *  Paths keep their directory for the reason links keep theirs: a bare
 *  basename can't tell two references apart (`src`, `index.ts`, `main.tsx`
 *  repeat all over a repo), and browsing into `apps/desktop/` only to be
 *  handed a chip reading `desktop` throws away the context you navigated for.
 *  The chip's `truncate` cuts the overflow. */
export function refChipLabel(type: string, id: string): string {
  if (type === 'annotation') {return parseResponseAnnotations(id)?.label || id}

  if (type === 'terminal') {
    return id || 'terminal'
  }

  if (type === 'session') {
    return sessionRefFallbackLabel(id)
  }

  if (type === 'url') {
    try {
      const { hostname, pathname, search } = new URL(id)
      const path = `${pathname}${search}`.replace(/\/$/, '')

      return `${hostname.replace(/^www\./i, '')}${path}` || id
    } catch {
      return id
    }
  }

  // `./` is noise the completer emits, not part of the reference. A trailing
  // slash is kept — it's what distinguishes a folder from a file.
  return id.replace(/^\.\//, '') || id
}

/** Opens the referenced session the way a sidebar ⌘-click would: jump to it if
 *  it's already a tile/main, otherwise open a stacked tab (never steals main
 *  from under the chat you're reading). Lazy-imports so the composer's rich
 *  editor can pull this module in without booting the profile/REST stack. */
export function openSessionRef(value: string) {
  const { sessionId } = parseSessionRefValue(value)

  if (!sessionId) {
    return
  }

  triggerHaptic('selection')
  // The `tab` intent routes nothing; the visit entry uses the registered live router.
  void import('@/app/open-session').then(({ openSession }) => openSession(sessionId, () => undefined, 'tab'))
}

/** What activating a directive of a given kind does. The single source of truth
 *  for "you can act on this reference," shared by every surface that renders a
 *  chip: the composer's hover pill (`ComposerDirectiveActions`) and the sent
 *  message's clickable chip below. A kind with no entry is inert everywhere.
 *
 *  Add a kind here and both surfaces light up — that's the whole point of one
 *  table. `icon`/`label` are for the pill; the transcript chip carries its own
 *  glyph and only reads `run`. */
export interface DirectiveAction {
  /** The web target of a reference kind that IS a link. A kind with an `href`
   *  renders as a real anchor so it inherits the one link surface's gestures:
   *  plain click opens the in-app pane, ⌘/Ctrl-click (or middle-click) escapes
   *  to the system browser, and the context-menu coordinator resolves the link
   *  verbs. A button has neither. */
  href?: (value: string) => string
  icon: string
  label: (t: I18nContextValue['t']) => string
  run: (
    value: string,
    options?: {
      native?: boolean
      editable?: boolean
      anchor?: { left: number; top: number; bottom: number; width: number }
    }
  ) => void
}

export const DIRECTIVE_ACTIONS: Record<string, DirectiveAction> = {
  annotation: {
    icon: 'comment-discussion',
    label: t => t.composer.openDirective,
    run: (value, options) =>
      openResponseAnnotations({ value, editable: options?.editable ?? false, anchor: options?.anchor })
  },
  session: {
    icon: 'link-external',
    label: t => t.composer.openDirective,
    run: openSessionRef
  },
  url: {
    href: value => value,
    icon: 'link-external',
    label: t => t.composer.openDirective,
    run: openLink
  }
}

/** A `@session:<profile>/<id>` reference in the user transcript (directive
 *  segments), rendered as a chip like the other composer refs. Clicking it
 *  opens the session as a tab. */
export const SessionRefChip: FC<{
  label?: string
  value: string
}> = ({ label, value }) => {
  const resolved = useSessionLinkTitle(value, label)

  return <DirectiveChip id={value} label={resolved} onClick={() => openSessionRef(value)} type="session" />
}

/** A `@session:` reference in assistant markdown (`#session/` links rewritten
 *  in `preprocessMarkdown`). Reads as an ordinary inline link — the agent wrote
 *  it mid-sentence — with the funnel icon leading the resolved title. */
export const SessionRefLink: FC<{
  label?: string
  value: string
}> = ({ label, value }) => {
  const resolved = useSessionLinkTitle(value, label)

  return (
    <a
      {...refAttrs('session', 'wrap-anywhere')}
      dir="auto"
      href="#"
      onClick={event => {
        event.preventDefault()
        event.stopPropagation()
        openSessionRef(value)
      }}
      title={value}
    >
      <DirectiveIcon type="session" />
      {resolved}
    </a>
  )
}

/** A skill referenced inside a sent message — the rendered twin of the
 *  composer's slash pill, so a picked skill stays a chip after send. */
export const SlashChip: FC<{ kind: SlashChipKind; label: string; value: string }> = ({ kind, label, value }) => (
  <span {...refAttrs(kind)} data-slot="aui_slash-chip" dir="auto" title={value}>
    <DirectiveIcon type={kind} />
    {label}
  </span>
)

function directiveChipText(type: string, id: string, label: string, pastedContent: string) {
  if (type === 'file' && isPastedContentPath(id)) {
    return pastedContent
  }

  return type === 'annotation' ? <span data-annotation-label="">{label}</span> : label
}

/** A directive reference in a sent message. A kind whose action declares an
 *  `href` (url) renders as a real anchor — every transcript link's gestures
 *  come from `ExternalLink` and the context-menu coordinator. An action
 *  without an `href` (a session, or an `onClick` override) stays a button;
 *  a kind with no action is an inert span. */
export const DirectiveChip: FC<{
  type: string
  label: string
  id: string
  nested?: boolean
  onClick?: () => void
}> = ({ type, label, id, nested, onClick }) => {
  const { t } = useI18n()
  const [fallback, setFallback] = useState<{
    anchor: { bottom: number; left: number; top: number }
    opener: HTMLElement | null
  } | null>(null)
  const fallbackRef = useRef(fallback)
  fallbackRef.current = fallback
  const parsedAnnotation = type === 'annotation' ? parseResponseAnnotations(id) : null
  const closeFallback = useCallback((restoreFocus = false) => {
    const opener = fallbackRef.current?.opener
    setFallback(null)

    if (restoreFocus && opener?.isConnected) {
      opener.focus({ preventScroll: true })
    }
  }, [])
  // An `onClick` override is a bespoke activation, not the kind's link action —
  // an override must not turn its carrier into a link.
  const action = onClick || (type === 'annotation' && !parsedAnnotation) ? undefined : DIRECTIVE_ACTIONS[type]
  const activate =
    onClick ??
    (type === 'annotation' && parsedAnnotation
      ? (opener?: HTMLElement | null) => {
          const anchor = opener ? layoutRect(opener) : { bottom: 0, left: 0, top: 0 }
          const wasOpen = fallbackRef.current !== null
          const claimed = openResponseAnnotations({
            anchor: opener ? opener.getBoundingClientRect() : undefined,
            editable: false,
            value: id
          })

          if (claimed || wasOpen) {
            setFallback(null)

            return
          }

          setFallback({ anchor, opener: opener ?? null })
        }
      : action
        ? () => action.run(id)
        : undefined)
  const href = action?.href?.(id)

  const body = (
    <>
      <DirectiveIcon type={type} />
      {directiveChipText(type, id, label, t.desktop.pastedContent)}
    </>
  )

  const props = {
    ...refAttrs(type, cn('wrap-anywhere', activate && 'cursor-pointer')),
    'data-directive-id': id,
    'data-slot': 'aui_directive-chip',
    dir: 'auto',
    title: type === 'annotation' ? undefined : id
  }

  if (href) {
    return (
      // The explicit className must come after the spread so it wins over the
      // refAttrs className — `ExternalLink` prepends its own `ref` class.
      <ExternalLink {...props} className="wrap-anywhere cursor-pointer" href={href}>
        {body}
      </ExternalLink>
    )
  }

  if (!activate) {
    return <span {...props}>{body}</span>
  }

  // Stopping the event keeps a chip click from also opening the bubble's edit composer.
  const onClickChip = (event: MouseEvent<HTMLElement>) => {
    event.stopPropagation()
    activate(event.currentTarget)
  }

  // Annotation chips (sent-message rendering) open their popover on hover/focus
  // and close it on leave/blur; other kinds keep the plain click activation.
  const annotationHandlers =
    type === 'annotation'
      ? {
          'aria-expanded': fallback ? true : undefined,
          'aria-haspopup': 'dialog' as const,
          onBlur: () => openResponseAnnotations({ value: id, editable: false, interaction: 'leave' }),
          onPointerDown: (event: MouseEvent) => event.stopPropagation(),
          onPointerLeave: () => openResponseAnnotations({ value: id, editable: false, interaction: 'leave' })
        }
      : {}

  // `nested`: a file-only turn renders its chips inside the bubble's own edit button, where a
  // <button> is invalid markup, so the chip is a focusable span with button semantics.
  const chip = nested ? (
    <span
      {...props}
      {...annotationHandlers}
      onClick={onClickChip}
      onFocus={event => {
        if (type === 'annotation') {
          openResponseAnnotations({
            value: id,
            editable: false,
            anchor: event.currentTarget.getBoundingClientRect(),
            interaction: 'focus'
          })
        }
      }}
      onKeyDown={event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          event.stopPropagation()
          activate(event.currentTarget)
        }
      }}
      onPointerEnter={event => {
        if (type === 'annotation') {
          openResponseAnnotations({
            value: id,
            editable: false,
            anchor: event.currentTarget.getBoundingClientRect(),
            interaction: 'hover'
          })
        }
      }}
      role="button"
      tabIndex={0}
    >
      {body}
    </span>
  ) : (
    <button
      {...props}
      {...annotationHandlers}
      onClick={onClickChip}
      onFocus={event => {
        if (type === 'annotation') {
          openResponseAnnotations({
            value: id,
            editable: false,
            anchor: event.currentTarget.getBoundingClientRect(),
            interaction: 'focus'
          })
        }
      }}
      onPointerEnter={event => {
        if (type === 'annotation') {
          openResponseAnnotations({
            value: id,
            editable: false,
            anchor: event.currentTarget.getBoundingClientRect(),
            interaction: 'hover'
          })
        }
      }}
      type="button"
    >
      {body}
    </button>
  )

  return (
    <>
      {chip}
      {fallback && parsedAnnotation ? (
        <AnnotationFallbackPopover
          anchor={fallback.anchor}
          data={parsedAnnotation}
          onClose={closeFallback}
          opener={fallback.opener}
        />
      ) : null}
    </>
  )
}

// A chip's own label must never vote on the direction of the prose around it —
// a leading Latin `@file:` before Hebrew text still leaves the line RTL, while
// the chip itself resolves with `dir="auto"`.
markBidiIsolated(SessionRefChip)
markBidiIsolated(SessionRefLink)
markBidiIsolated(SlashChip)
markBidiIsolated(DirectiveChip)
