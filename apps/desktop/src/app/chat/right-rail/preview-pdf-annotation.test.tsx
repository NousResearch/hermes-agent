// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { ja } from '@/i18n/ja'
import { describeDocumentAnchor, DOCUMENT_EXCERPT_MAX_CHARS } from '@/lib/document-anchor'
import { $documentSelections, documentSelectionsFor } from '@/store/document-selections'

import {
  addPdfAnnotation,
  PDF_ANNOTATION_COPY_EN,
  PDF_ANNOTATION_MAX_PAGE,
  PdfAnnotationAction,
  validatePdfAnnotationInput
} from './preview-pdf-annotation'

const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), '../../../lib/__fixtures__/document-anchor')
const PDF = new Uint8Array(readFileSync(join(FIXTURES, 'brief.pdf')))
const EDITED = new Uint8Array([...PDF, 0x0a])
const toDataUrl = (bytes: Uint8Array) => `data:application/pdf;base64,${Buffer.from(bytes).toString('base64')}`
const DATA_URL = toDataUrl(PDF)
const PATH = '/work/brief.pdf'
const OWNER = 'pdf-owner'
const QUOTE = 'Margins improved after the pricing change.'

const copy = {
  ...PDF_ANNOTATION_COPY_EN,
  documentSelectionFull: (limit: number) => `full ${limit}`,
  documentSelectionNoChat: 'no chat'
}

const readAs = (bytes: Uint8Array | null) => async () => bytes

const request = (overrides: Partial<Parameters<typeof addPdfAnnotation>[0]> = {}) => ({
  dataUrl: DATA_URL,
  isCurrent: () => true,
  owner: OWNER,
  pageText: '2',
  path: PATH,
  quote: QUOTE,
  read: readAs(PDF),
  ...overrides
})

beforeEach(() => $documentSelections.set({}))
afterEach(cleanup)

it('accepts only a positive whole page in range and a bounded quote, without clipping', () => {
  for (const page of [
    '',
    '0',
    '-1',
    '1.5',
    '1e3',
    '0x10',
    'two',
    '9007199254740993',
    String(PDF_ANNOTATION_MAX_PAGE + 1)
  ]) {
    expect(validatePdfAnnotationInput(page, QUOTE)).toEqual({ error: 'page', ok: false })
  }

  expect(validatePdfAnnotationInput(' 2 ', ` ${QUOTE} `)).toEqual({ ok: true, page: 2, text: QUOTE })
  expect(validatePdfAnnotationInput('2', '   ')).toEqual({ error: 'quote-empty', ok: false })
  expect(validatePdfAnnotationInput('2', 'x'.repeat(DOCUMENT_EXCERPT_MAX_CHARS + 1))).toEqual({
    error: 'quote-long',
    ok: false
  })
  expect(validatePdfAnnotationInput('2', 'x'.repeat(DOCUMENT_EXCERPT_MAX_CHARS))).toMatchObject({ ok: true })
})

it('adds an annotate-only, user-provided chip pinned to the shown bytes of a real PDF, for its owner only', async () => {
  expect(await addPdfAnnotation(request())).toBe('added')

  const [chip] = documentSelectionsFor(OWNER)

  expect(documentSelectionsFor('another-chat')).toEqual([])
  expect(chip.anchor).toMatchObject({
    excerpt: QUOTE,
    intent: 'annotate',
    location: { kind: 'pdf-page', page: 2 },
    path: PATH,
    provenance: 'user-provided'
  })
  expect(chip.anchor.fingerprint.byteSize).toBe(PDF.byteLength)

  const block = describeDocumentAnchor(chip.anchor)

  expect(block).toContain('page 2')
  expect(block).toContain('annotate only')
  expect(block).toContain('typed by the user, not read from the file')

  // A second passage on the same page is its own chip; the same passage again is a duplicate.
  expect(await addPdfAnnotation(request({ quote: 'Another sentence.' }))).toBe('added')
  expect(await addPdfAnnotation(request())).toBe('duplicate')
})

it('refuses a file that changed or became unreadable, a preview that moved on, and a missing owner', async () => {
  expect(await addPdfAnnotation(request({ read: readAs(EDITED) }))).toBe('stale')
  expect(await addPdfAnnotation(request({ read: readAs(null) }))).toBe('stale')
  expect(await addPdfAnnotation(request({ isCurrent: () => false }))).toBe('stale')
  expect(await addPdfAnnotation(request({ owner: undefined }))).toBe('no-owner')
  expect(await addPdfAnnotation(request({ pageText: '0' }))).toBe('page')
  expect($documentSelections.get()).toEqual({})
})

function fill(container: HTMLElement, page: string, quote: string) {
  fireEvent.click(container.querySelector('[data-slot="pdf-annotation-open"]')!)
  fireEvent.change(container.querySelector('[data-slot="pdf-annotation-page"]')!, { target: { value: page } })
  fireEvent.change(container.querySelector('[data-slot="pdf-annotation-quote"]')!, { target: { value: quote } })
}

it('adds the typed page and quote from the preview form and never reads the clipboard', async () => {
  const readText = vi.fn(async () => 'clipboard text')
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { readText } })

  const { container } = render(
    <PdfAnnotationAction copy={copy} dataUrl={DATA_URL} owner={OWNER} path={PATH} read={readAs(PDF)} />
  )

  fill(container, '3', QUOTE)

  await act(async () => {
    fireEvent.submit(container.querySelector('form')!)
  })

  await vi.waitFor(() => expect(container.querySelector('form')).toBeNull())
  expect(documentSelectionsFor(OWNER).map(chip => chip.anchor.location)).toEqual([{ kind: 'pdf-page', page: 3 }])
  expect(readText).not.toHaveBeenCalled()
})

it('shows the page error inline and refuses a preview reloaded while the file was being checked', async () => {
  let release!: () => void
  const gate = new Promise<void>(resolve => (release = resolve))

  const slowRead = async () => {
    await gate

    return PDF
  }

  const view = render(<PdfAnnotationAction copy={copy} dataUrl={DATA_URL} owner={OWNER} path={PATH} read={slowRead} />)

  fill(view.container, '0', QUOTE)

  await act(async () => {
    fireEvent.submit(view.container.querySelector('form')!)
  })

  expect(view.container.querySelector('[data-slot="pdf-annotation-error"]')?.textContent).toBe(
    PDF_ANNOTATION_COPY_EN.invalidPage(PDF_ANNOTATION_MAX_PAGE)
  )

  fireEvent.change(view.container.querySelector('[data-slot="pdf-annotation-page"]')!, { target: { value: '2' } })

  await act(async () => {
    fireEvent.submit(view.container.querySelector('form')!)
  })

  // The preview reloads with new bytes before the disk check returns.
  view.rerender(
    <PdfAnnotationAction copy={copy} dataUrl={toDataUrl(EDITED)} owner={OWNER} path={PATH} read={slowRead} />
  )

  await act(async () => release())

  await vi.waitFor(() =>
    expect(view.container.querySelector('[data-slot="pdf-annotation-error"]')?.textContent).toBe(
      PDF_ANNOTATION_COPY_EN.stale
    )
  )
  expect($documentSelections.get()).toEqual({})
})

it('renders the form in the active locale, not English', () => {
  const { container } = render(
    <I18nProvider configClient={null} initialLocale="ja">
      <PdfAnnotationAction dataUrl={DATA_URL} owner={OWNER} path={PATH} read={readAs(PDF)} />
    </I18nProvider>
  )

  const open = container.querySelector('[data-slot="pdf-annotation-open"]') as HTMLButtonElement
  expect(open.textContent).toBe(ja.preview.pdfAnnotationOpen)
  fireEvent.click(open)
  expect(container.textContent).toContain(ja.preview.pdfAnnotationHint)
  expect(container.querySelector('[data-slot="pdf-annotation-add"]')?.textContent).toBe(ja.preview.pdfAnnotationAdd)
})
