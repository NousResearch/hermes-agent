import DOMPurify from 'dompurify'
import { type ReactNode, useMemo, useRef } from 'react'

import type { Translations } from '@/i18n/types'
import {
  type DocumentPreviewSource,
  documentPreviewSourceAttributes,
  fingerprintDocumentBytes
} from '@/lib/document-anchor'
import {
  DOCUMENT_PREVIEW_CLASS,
  type DocumentActiveContent,
  DocumentPreviewError,
  type DocumentPreviewFailure,
  documentPreviewFailureOf,
  renderDocumentPreview
} from '@/lib/document-preview'

import { DocumentSelectionAction, rememberPickedObject } from './preview-document-selection'
import { resolveBinaryPreviewDataUrl } from './preview-file-watch'

/**
 * Renders the HTML fragment produced by `renderDocumentPreview`. The fragment is
 * generated locally from the document's own XML with every text node escaped,
 * and it passes through DOMPurify anyway: a preview pane must never be the
 * place where a hostile .docx gets to run markup in the app's renderer.
 */

const ALLOWED_TAGS = [
  'br',
  'caption',
  'div',
  'em',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'img',
  'li',
  'ol',
  'p',
  's',
  'section',
  'span',
  'strong',
  'table',
  'tbody',
  'td',
  'th',
  'thead',
  'tr',
  'u',
  'ul'
]

const ALLOWED_ATTR = ['alt', 'class', 'colspan', 'rowspan', 'src', 'style']

// The only `data-*` attributes that survive: stable handles on paragraphs,
// slides, shapes, sheets and cells that later selection/anchoring work reads.
const ANCHOR_ATTR = new Set([
  'data-anchor',
  'data-cell',
  'data-para-id',
  'data-shape-id',
  'data-shape-kind',
  'data-sheet-name',
  'data-slide-part'
])

let purifier: ReturnType<typeof DOMPurify> | null = null

/** Own DOMPurify instance so the anchor hook never leaks into other sanitizers. */
function documentPurifier(): ReturnType<typeof DOMPurify> {
  if (!purifier) {
    purifier = DOMPurify(window)
    purifier.addHook('uponSanitizeAttribute', (_node, data) => {
      if (data.attrName.startsWith('data-') && !ANCHOR_ATTR.has(data.attrName)) {
        data.keepAttr = false
      }
    })
  }

  return purifier
}

/** Only inline `data:` images may load: a preview never reaches the network. */
const LOCAL_URI = /^data:image\/(?:bmp|gif|jpeg|png|webp);base64,/i

const DOCUMENT_CSS = `
.${DOCUMENT_PREVIEW_CLASS} {
  color: var(--color-foreground);
  font-family: var(--font-sans);
  font-size: 0.875rem;
  line-height: 1.65;
  padding: 1.25rem 1.5rem 4rem;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-page {
  margin: 0 auto;
  max-width: 52rem;
}
.${DOCUMENT_PREVIEW_CLASS} h1,
.${DOCUMENT_PREVIEW_CLASS} h2,
.${DOCUMENT_PREVIEW_CLASS} h3,
.${DOCUMENT_PREVIEW_CLASS} h4,
.${DOCUMENT_PREVIEW_CLASS} h5,
.${DOCUMENT_PREVIEW_CLASS} h6 {
  font-weight: 600;
  letter-spacing: -0.01em;
  line-height: 1.3;
  margin: 1.4em 0 0.5em;
}
.${DOCUMENT_PREVIEW_CLASS} h1 { font-size: 1.5rem }
.${DOCUMENT_PREVIEW_CLASS} h2 { font-size: 1.2rem }
.${DOCUMENT_PREVIEW_CLASS} h3 { font-size: 1.05rem }
.${DOCUMENT_PREVIEW_CLASS} h4 { font-size: 0.975rem }
.${DOCUMENT_PREVIEW_CLASS} h5,
.${DOCUMENT_PREVIEW_CLASS} h6 { font-size: 0.9rem }
.${DOCUMENT_PREVIEW_CLASS} p { margin: 0 0 0.7em; white-space: pre-wrap; overflow-wrap: anywhere }
.${DOCUMENT_PREVIEW_CLASS} p:last-child { margin-bottom: 0 }
.${DOCUMENT_PREVIEW_CLASS} .doc-empty { margin: 0; height: 0.7em }
.${DOCUMENT_PREVIEW_CLASS} .doc-center { text-align: center }
.${DOCUMENT_PREVIEW_CLASS} .doc-right { text-align: right }
.${DOCUMENT_PREVIEW_CLASS} .doc-justify { text-align: justify }
.${DOCUMENT_PREVIEW_CLASS} .doc-tab { display: inline-block; width: 2.4em }
.${DOCUMENT_PREVIEW_CLASS} ul,
.${DOCUMENT_PREVIEW_CLASS} ol { margin: 0.3em 0 0.9em; padding-left: 1.35rem }
.${DOCUMENT_PREVIEW_CLASS} ul { list-style: disc }
.${DOCUMENT_PREVIEW_CLASS} ol { list-style: decimal }
.${DOCUMENT_PREVIEW_CLASS} li { margin: 0.15em 0 }
.${DOCUMENT_PREVIEW_CLASS} li > p:only-child { display: inline; margin: 0 }
.${DOCUMENT_PREVIEW_CLASS} ul.doc-list-1 { margin-left: 1.1rem }
.${DOCUMENT_PREVIEW_CLASS} ul.doc-list-2 { margin-left: 2.2rem }
.${DOCUMENT_PREVIEW_CLASS} ul.doc-list-3 { margin-left: 3.3rem }
.${DOCUMENT_PREVIEW_CLASS} .doc-image {
  border-radius: 0.375rem;
  display: block;
  height: auto;
  margin: 0.6rem 0;
  max-width: 100%;
}
.${DOCUMENT_PREVIEW_CLASS} table.doc-table {
  border-collapse: collapse;
  font-size: 0.8125rem;
  margin: 0.6rem 0 1.1rem;
  width: 100%;
}
.${DOCUMENT_PREVIEW_CLASS} table.doc-table th,
.${DOCUMENT_PREVIEW_CLASS} table.doc-table td {
  border: 1px solid var(--color-border);
  padding: 0.3rem 0.5rem;
  text-align: left;
  vertical-align: top;
}
.${DOCUMENT_PREVIEW_CLASS} table.doc-table thead th {
  background: var(--color-muted);
  font-weight: 600;
}
.${DOCUMENT_PREVIEW_CLASS} table.doc-table caption {
  caption-side: top;
  color: var(--color-muted-foreground);
  font-size: 0.75rem;
  padding-bottom: 0.3rem;
  text-align: left;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-number {
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-formula {
  color: var(--color-muted-foreground);
  font-family: var(--font-mono, ui-monospace, monospace);
  font-style: italic;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-rownum {
  background: var(--color-muted);
  color: var(--color-muted-foreground);
  font-variant-numeric: tabular-nums;
  font-weight: 500;
  text-align: right;
  width: 2.75rem;
}
.${DOCUMENT_PREVIEW_CLASS} table.doc-spreadsheet td {
  max-width: 24rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-sheet { margin-bottom: 2.25rem }
.${DOCUMENT_PREVIEW_CLASS} .doc-sheet > h2 {
  border-bottom: 1px solid var(--color-border);
  font-size: 0.9375rem;
  margin: 0 0 0.5rem;
  padding-bottom: 0.25rem;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-slide {
  border: 1px solid var(--color-border);
  border-radius: 0.5rem;
  margin: 0 0 1rem;
  padding: 0.9rem 1rem;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-slide-label {
  color: var(--color-muted-foreground);
  font-size: 0.6875rem;
  letter-spacing: 0.06em;
  margin-bottom: 0.35rem;
  text-transform: uppercase;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-chart {
  border: 1px dashed var(--color-border);
  border-radius: 0.375rem;
  color: var(--color-muted-foreground);
  font-size: 0.8125rem;
  margin: 0.5rem 0;
  padding: 0.75rem;
}
.${DOCUMENT_PREVIEW_CLASS} .doc-bullet { position: relative }
.${DOCUMENT_PREVIEW_CLASS} .doc-bullet::before {
  color: var(--color-muted-foreground);
  content: '•';
  left: -0.85rem;
  position: absolute;
}
`

export function sanitizeDocumentHtml(html: string): string {
  return documentPurifier().sanitize(html, {
    ALLOWED_ATTR,
    ALLOWED_TAGS,
    ALLOWED_URI_REGEXP: LOCAL_URI,
    ALLOW_DATA_ATTR: true,
    FORBID_TAGS: ['script', 'style', 'iframe', 'object', 'embed', 'link']
  })
}

export interface DocumentNoticeLabels {
  approximate: string
  embeds: (count: number) => string
  external: (count: number) => string
  macros: string
  truncated: string
}

export function DocumentPreviewBody({
  activeContent,
  html,
  labels,
  selection,
  source,
  truncated
}: {
  activeContent?: DocumentActiveContent
  html: string
  labels: DocumentNoticeLabels
  /** The chat that owns this tab: selections become chips in its composer only. */
  selection?: { copy: PreviewCopy; owner: string }
  /** Path + byte fingerprint of the rendered file; selections anchor to it. */
  source?: DocumentPreviewSource
  truncated?: boolean
}) {
  const clean = useMemo(() => sanitizeDocumentHtml(html), [html])
  const rootRef = useRef<HTMLDivElement | null>(null)
  const pickedRef = useRef<Element | null>(null)
  const notices = [
    labels.approximate,
    activeContent?.macros ? labels.macros : '',
    activeContent?.externalLinks ? labels.external(activeContent.externalLinks) : '',
    activeContent?.embeddedObjects ? labels.embeds(activeContent.embeddedObjects) : '',
    truncated ? labels.truncated : ''
  ].filter(Boolean)

  return (
    <div className="h-full w-full overflow-auto">
      <style>{DOCUMENT_CSS}</style>
      <div
        className="border-b border-border/60 bg-muted/35 px-3 py-1.5 text-[0.68rem] text-muted-foreground"
        data-slot="document-preview-notice"
      >
        {notices.join(' · ')}
        {selection && source && (
          <DocumentSelectionAction
            copy={selection.copy}
            owner={selection.owner}
            pickedRef={pickedRef}
            rootRef={rootRef}
          />
        )}
      </div>
      <div
        className={DOCUMENT_PREVIEW_CLASS}
        data-selectable-text="true"
        onClick={rememberPickedObject(pickedRef)}
        ref={rootRef}
        {...(source ? documentPreviewSourceAttributes(source) : {})}
      >
        <div className="doc-page" dangerouslySetInnerHTML={{ __html: clean }} />
      </div>
    </div>
  )
}

/** The document slice of the pane's load state. */
export interface DocumentPreviewState {
  documentActiveContent?: DocumentActiveContent
  /** Set when the container cannot be shown: drives the explicit fallback card. */
  documentFailure?: DocumentPreviewFailure
  /** Rendered Office/ODF fragment. */
  documentHtml?: string
  /** Session the file was read for; owns the selection chips. */
  documentOwner?: string
  documentSource?: DocumentPreviewSource
  documentTruncated?: boolean
}

/** Bytes behind a `data:` URL, base64 or percent-encoded: the renderer needs the container, not a decoded string. */
function dataUrlToBytes(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',')

  if (comma < 0 || !dataUrl.startsWith('data:')) {
    throw new DocumentPreviewError('Invalid document data URL')
  }

  const metadata = dataUrl
    .slice(5, comma)
    .split(';')
    .map(part => part.trim().toLowerCase())
  const payload = dataUrl.slice(comma + 1)

  if (!metadata.includes('base64')) {
    return new TextEncoder().encode(decodeURIComponent(payload))
  }

  const binary = atob(payload)
  const bytes = new Uint8Array(binary.length)

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index)
  }

  return bytes
}

/**
 * Read an Office/ODF container (local IPC or the gateway, per session) and
 * render it locally, then commit the result while the load is still current.
 * No macro, embedded object or external relationship is run or fetched. Every
 * container failure and a size-refused read map to a fallback card; unrelated
 * errors (missing file, permission) propagate to the pane.
 */
export async function loadDocumentPreviewState(
  filePath: string,
  sessionId: string | undefined,
  isCurrent: () => boolean,
  commit: (next: DocumentPreviewState & { loading: false }) => void
): Promise<void> {
  const next = await readDocumentPreviewState(filePath, sessionId)

  if (isCurrent()) {
    commit({ ...next, loading: false })
  }
}

/** The size gate is the read itself: local IPC refuses past the data-URL cap
 *  (`EFBIG`) and the gateway past its own (413) before reading a byte, and the
 *  renderer refuses past `DOCUMENT_PREVIEW_MAX_BYTES`. All three are the
 *  "too large" card, for local and remote files alike. */
async function readDocumentPreviewState(filePath: string, sessionId?: string): Promise<DocumentPreviewState> {
  try {
    const dataUrl = await resolveBinaryPreviewDataUrl(filePath, undefined, true, sessionId)
    const bytes = dataUrlToBytes(dataUrl)
    const rendered = renderDocumentPreview(bytes, filePath)

    return {
      documentActiveContent: rendered.activeContent,
      documentHtml: rendered.html,
      ...(sessionId ? { documentOwner: sessionId } : {}),
      documentSource: { fingerprint: await fingerprintDocumentBytes(bytes), path: filePath },
      documentTruncated: rendered.truncated
    }
  } catch (error) {
    const failure = documentPreviewFailureOf(error)

    if (!failure) {
      throw error
    }

    return { documentFailure: failure }
  }
}

type PreviewCopy = Translations['preview']

/** Plain-language "why not" card per failure. */
const FAILURE_CARDS: Record<DocumentPreviewFailure, (copy: PreviewCopy, label: string) => [string, string]> = {
  corrupt: (copy, label) => [copy.documentUnreadableTitle, copy.documentUnreadableBody(label)],
  encrypted: (copy, label) => [copy.documentEncryptedTitle, copy.documentEncryptedBody(label)],
  legacy: (copy, label) => [copy.documentLegacyTitle, copy.documentLegacyBody(label)],
  'too-large': (copy, label) => [
    copy.documentTooLargeTitle,
    copy.documentTooLargeBody(label)
  ],
  unsupported: (copy, label) => [copy.documentUnreadableTitle, copy.documentUnreadableBody(label)]
}

/** The rendered document, its localized fallback card, or null while there is
 *  nothing document-specific to show (not a document, or still loading). */
export function documentPreviewView<Action>(
  previewKind: string | undefined,
  state: DocumentPreviewState,
  label: string,
  copy: PreviewCopy,
  Empty: (props: { body: string; primaryAction?: Action; title: string }) => ReactNode,
  primaryAction?: Action
): ReactNode {
  if (previewKind !== 'document') {
    return null
  }

  if (state.documentFailure) {
    const [title, body] = FAILURE_CARDS[state.documentFailure](copy, label)

    return <Empty body={body} primaryAction={primaryAction} title={title} />
  }

  if (state.documentHtml === undefined) {
    return null
  }

  return (
    <DocumentPreviewBody
      activeContent={state.documentActiveContent}
      html={state.documentHtml}
      labels={{
        approximate: copy.documentApproximate,
        embeds: copy.documentEmbedsBlocked,
        external: copy.documentExternalBlocked,
        macros: copy.documentMacrosBlocked,
        truncated: copy.documentTruncated
      }}
      selection={state.documentOwner ? { copy, owner: state.documentOwner } : undefined}
      source={state.documentSource}
      truncated={state.documentTruncated}
    />
  )
}
