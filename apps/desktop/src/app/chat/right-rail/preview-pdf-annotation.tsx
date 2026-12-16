import { type FormEvent, useEffect, useId, useMemo, useRef, useState } from 'react'

import { readDocumentBytesFor } from '@/app/chat/composer/document-selection-send'
import { requestComposerFocus } from '@/app/chat/composer/focus'
import { useI18n } from '@/i18n'
import { en } from '@/i18n/en'
import type { Translations } from '@/i18n/types'
import {
  anchorFromPdfSelection,
  dataUrlBytes,
  DOCUMENT_EXCERPT_MAX_CHARS,
  fingerprintDocumentBytes,
  revalidateDocumentAnchors
} from '@/lib/document-anchor'
import {
  addDocumentSelection,
  type AddDocumentSelectionResult,
  DOCUMENT_SELECTION_CHIP_LIMIT
} from '@/store/document-selections'
import { notify } from '@/store/notifications'

/**
 * "Annotate a passage" for a PDF in the preview rail.
 *
 * The PDF renders in Chromium's native viewer, which exposes neither the page
 * on screen nor the text selection to the app. Rather than guess either, the
 * user types the page number and the quote, and the chip goes through the same
 * anchor (`anchorFromPdfSelection`) and chip store as an Office selection,
 * marked `provenance: 'user-provided'` and annotate-only. The clipboard is never
 * read; a paste into the field is the user's own keystroke.
 *
 * Before the chip is added, the file is re-read through the owning chat's file
 * bridge and must hash to the exact bytes this preview shows, and the preview
 * must still show the same file for the same chat; otherwise the user reloads.
 */

/** Highest page number accepted: far above any real PDF, far below unsafe integers. */
export const PDF_ANNOTATION_MAX_PAGE = 100_000

export type PdfAnnotationInput =
  | { ok: false; error: 'page' | 'quote-empty' | 'quote-long' }
  | { ok: true; page: number; text: string }

/** A positive whole page number and a non-empty quote of at most the excerpt bound. Nothing is clipped. */
export function validatePdfAnnotationInput(pageText: string, quote: string): PdfAnnotationInput {
  const digits = pageText.trim()
  const page = /^\d{1,6}$/.test(digits) ? Number(digits) : Number.NaN

  if (!Number.isSafeInteger(page) || page < 1 || page > PDF_ANNOTATION_MAX_PAGE) {
    return { error: 'page', ok: false }
  }

  const text = quote.trim()

  if (!text) {
    return { error: 'quote-empty', ok: false }
  }

  if (text.length > DOCUMENT_EXCERPT_MAX_CHARS) {
    return { error: 'quote-long', ok: false }
  }

  return { ok: true, page, text }
}

export type PdfAnnotationResult =
  | AddDocumentSelectionResult
  | Extract<PdfAnnotationInput, { ok: false }>['error']
  | 'stale'

export interface PdfAnnotationRequest {
  /** The base64 data URL the viewer is showing (the exact bytes on screen). */
  dataUrl: string
  /** True while the preview still shows `path` from `dataUrl` for `owner`. */
  isCurrent: () => boolean
  owner: null | string | undefined
  pageText: string
  path: string
  quote: string
  /** Fresh bytes of a path through the owner's file bridge. */
  read: (path: string) => Promise<Uint8Array | null>
}

/** Validate, pin to the shown bytes, confirm they are still the file on disk, then add the chip. */
export async function addPdfAnnotation(request: PdfAnnotationRequest): Promise<PdfAnnotationResult> {
  const { dataUrl, isCurrent, owner, pageText, path, quote, read } = request

  if (!owner) {
    return 'no-owner'
  }

  const input = validatePdfAnnotationInput(pageText, quote)

  if (!input.ok) {
    return input.error
  }

  let fingerprint

  try {
    fingerprint = await fingerprintDocumentBytes(dataUrlBytes(dataUrl))
  } catch {
    return 'stale'
  }

  const anchor = anchorFromPdfSelection(
    { fingerprint, path },
    { page: input.page, text: input.text },
    { intent: 'annotate', provenance: 'user-provided' }
  )

  if (!anchor) {
    return 'page'
  }

  const [check] = await revalidateDocumentAnchors([anchor], read)

  if (check?.status !== 'current' || !isCurrent()) {
    return 'stale'
  }

  return addDocumentSelection(owner, anchor)
}

/** The form's copy, from the active catalog's `preview.pdfAnnotation*` keys (Cancel is `common.cancel`). */
export function pdfAnnotationCopy(t: Pick<Translations, 'common' | 'preview'>) {
  const { preview } = t

  return {
    add: preview.pdfAnnotationAdd,
    cancel: t.common.cancel,
    documentSelectionFull: preview.documentSelectionFull,
    documentSelectionNoChat: preview.documentSelectionNoChat,
    hint: preview.pdfAnnotationHint,
    invalidPage: preview.pdfAnnotationInvalidPage,
    open: preview.pdfAnnotationOpen,
    pageLabel: preview.pdfAnnotationPageLabel,
    quoteEmpty: preview.pdfAnnotationQuoteEmpty,
    quoteLabel: preview.pdfAnnotationQuoteLabel,
    quoteLong: preview.pdfAnnotationQuoteLong,
    stale: preview.pdfAnnotationStale
  }
}

export type PdfAnnotationCopy = ReturnType<typeof pdfAnnotationCopy>

/** The English copy, for callers and tests that pin it. */
export const PDF_ANNOTATION_COPY_EN: PdfAnnotationCopy = pdfAnnotationCopy(en)

function resultMessage(result: PdfAnnotationResult, copy: PdfAnnotationCopy): null | string {
  switch (result) {
    case 'added':
    case 'duplicate':
      return null
    case 'full':
      return copy.documentSelectionFull(DOCUMENT_SELECTION_CHIP_LIMIT)
    case 'no-owner':
      return copy.documentSelectionNoChat
    case 'page':
      return copy.invalidPage(PDF_ANNOTATION_MAX_PAGE)
    case 'quote-empty':
      return copy.quoteEmpty
    case 'quote-long':
      return copy.quoteLong(DOCUMENT_EXCERPT_MAX_CHARS)
    case 'stale':
      return copy.stale
  }
}

export function PdfAnnotationAction({
  copy: copyOverrides,
  dataUrl,
  owner,
  path,
  read
}: {
  /** Overrides on the active locale's copy (tests); the form reads the catalog by default. */
  copy?: Partial<PdfAnnotationCopy>
  dataUrl: string
  /** The chat that owns this preview tab: the chip goes to its composer only. */
  owner: string
  path: string
  /** Injected for tests; defaults to the owner's file bridge. */
  read?: (path: string) => Promise<Uint8Array | null>
}) {
  const { t } = useI18n()
  const copy = useMemo(() => ({ ...pdfAnnotationCopy(t), ...copyOverrides }), [t, copyOverrides])
  const [open, setOpen] = useState(false)
  const [pageText, setPageText] = useState('')
  const [quote, setQuote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const ids = useId()
  // The preview this form was opened on; a reload, a new file or a new owner makes it stale.
  const shown = useRef({ dataUrl, owner, path })
  shown.current = { dataUrl, owner, path }

  // A different file or chat starts a fresh form rather than carrying a page/quote across.
  useEffect(() => {
    setOpen(false)
    setPageText('')
    setQuote('')
    setError(null)
  }, [owner, path])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)

    const opened = { dataUrl, owner, path }

    try {
      const result = await addPdfAnnotation({
        dataUrl,
        isCurrent: () =>
          shown.current.dataUrl === opened.dataUrl &&
          shown.current.owner === opened.owner &&
          shown.current.path === opened.path,
        owner,
        pageText,
        path,
        quote,
        read: read ?? readDocumentBytesFor(owner)
      })

      const message = resultMessage(result, copy)

      if (message) {
        setError(message)

        if (result === 'full' || result === 'no-owner') {
          notify({ kind: result === 'full' ? 'warning' : 'info', message })
        }

        return
      }

      setOpen(false)
      setPageText('')
      setQuote('')
      requestComposerFocus('active')
    } finally {
      setBusy(false)
    }
  }

  if (!open) {
    return (
      <div className="flex justify-end px-2 py-1 text-xs" data-slot="pdf-annotation">
        <button
          className="rounded px-1.5 py-0.5 font-medium text-foreground hover:bg-muted"
          data-slot="pdf-annotation-open"
          onClick={() => setOpen(true)}
          type="button"
        >
          {copy.open}
        </button>
      </div>
    )
  }

  const over = quote.trim().length > DOCUMENT_EXCERPT_MAX_CHARS

  return (
    <form
      className="flex flex-col gap-1.5 border-b border-border px-3 py-2 text-xs"
      data-slot="pdf-annotation"
      onSubmit={event => void submit(event)}
    >
      <p className="text-muted-foreground">{copy.hint}</p>
      <label className="flex items-center gap-2" htmlFor={`${ids}-page`}>
        <span className="w-14 shrink-0">{copy.pageLabel}</span>
        <input
          autoComplete="off"
          className="w-20 rounded border border-border bg-background px-1.5 py-0.5"
          data-slot="pdf-annotation-page"
          id={`${ids}-page`}
          inputMode="numeric"
          onChange={event => setPageText(event.target.value)}
          value={pageText}
        />
      </label>
      <label className="flex flex-col gap-1" htmlFor={`${ids}-quote`}>
        <span>{copy.quoteLabel}</span>
        <textarea
          className="min-h-16 rounded border border-border bg-background px-1.5 py-1"
          data-slot="pdf-annotation-quote"
          id={`${ids}-quote`}
          onChange={event => setQuote(event.target.value)}
          rows={3}
          value={quote}
        />
      </label>
      <div className="flex items-center gap-2">
        <span className={over ? 'text-destructive' : 'text-muted-foreground'} data-slot="pdf-annotation-count">
          {quote.trim().length}/{DOCUMENT_EXCERPT_MAX_CHARS}
        </span>
        {error && (
          <span className="text-destructive" data-slot="pdf-annotation-error" role="alert">
            {error}
          </span>
        )}
        <span className="flex-1" />
        <button
          className="rounded px-1.5 py-0.5 text-muted-foreground hover:bg-muted"
          onClick={() => setOpen(false)}
          type="button"
        >
          {copy.cancel}
        </button>
        <button
          className="rounded bg-muted px-1.5 py-0.5 font-medium text-foreground hover:bg-muted/70 disabled:opacity-50"
          data-slot="pdf-annotation-add"
          disabled={busy || over}
          type="submit"
        >
          {copy.add}
        </button>
      </div>
    </form>
  )
}
