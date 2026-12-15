// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { sanitizeDocumentHtml } from '@/app/chat/right-rail/preview-document'
import { captureDocumentSelection } from '@/app/chat/right-rail/preview-document-selection'
import { documentPreviewSourceAttributes, fingerprintDocumentBytes } from '@/lib/document-anchor'
import { DOCUMENT_PREVIEW_CLASS, renderDocumentPreview } from '@/lib/document-preview'
import { clearSessionDraft, mainComposerScope, takeSessionDraft } from '@/store/composer'
import {
  $documentSelections,
  addDocumentSelection,
  DOCUMENT_SELECTION_CHIP_LIMIT,
  documentSelectionsFor
} from '@/store/document-selections'
import { $notifications } from '@/store/notifications'

import { gateDocumentSelectionSend } from '../document-selection-send'
import { composerPlainText, RICH_INPUT_SLOT } from '../rich-editor'

import { useComposerDraft } from './use-composer-draft'
import { useComposerSubmit } from './use-composer-submit'

// Only the assistant-ui adapter is substituted. The draft hook, the submit hook, the chip store,
// the anchor capture and the send gate are the real ones; the file bridge is the injected reader.
const runtime = vi.hoisted(() => {
  let text = ''

  return {
    composer: { setText: (next: string) => void (text = next) },
    getState: () => ({ text }),
    reset: () => void (text = ''),
    subscribe: () => () => {}
  }
})

vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => runtime.composer }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) =>
    selector({ composer: runtime.getState() }),
  useComposerRuntime: () => runtime
}))

const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), '../../../../lib/__fixtures__/document-anchor')
const fixture = (name: string) => new Uint8Array(readFileSync(join(FIXTURES, name)))
const SENTENCE = 'Margins improved after the pricing change.'
const SESSION = 'doc-select-session'
const OTHER = 'doc-select-other'

/** What the file bridge returns for each path right now (null = unreadable). */
const disk = new Map<string, Uint8Array | null>()
const onSubmit = vi.fn<(text: string, options?: unknown) => Promise<boolean>>()
let submitDraft: () => void
let busy = false

function Harness({ scope }: { scope: string }) {
  const draft = useComposerDraft({
    activeQueueSessionKey: scope,
    focusKey: null,
    inputDisabled: false,
    queueEditRef: { current: null },
    sessionId: scope
  })

  const submit = useComposerSubmit({
    ...draft,
    activeQueueSessionKey: scope,
    attachments: [],
    busy,
    disabled: false,
    drainNextQueued: async () => false,
    exitQueuedEdit: () => false,
    inputDisabled: false,
    onCancel: () => {},
    onSteer: async () => true,
    onSteerHidden: async () => true,
    onSubmit,
    queueCurrentDraft: () => false,
    queueEdit: null,
    queuedPrompts: [],
    readDocumentBytes: () => async path => {
      const bytes = disk.get(path)

      if (bytes === undefined) {
        throw new Error('ENOENT')
      }

      return bytes
    },
    sessionId: scope
  })

  submitDraft = submit.submitDraft

  return (
    <div
      contentEditable
      data-slot={RICH_INPUT_SLOT}
      data-testid="editor"
      ref={draft.editorRef}
      suppressContentEditableWarning
    />
  )
}

/** Mount a document render the way the preview pane does and return its root. */
async function mountPreview(name: string, path: string): Promise<HTMLElement> {
  const bytes = fixture(name)
  const root = window.document.createElement('div')

  root.className = DOCUMENT_PREVIEW_CLASS

  for (const [key, value] of Object.entries(
    documentPreviewSourceAttributes({ fingerprint: await fingerprintDocumentBytes(bytes), path })
  )) {
    root.setAttribute(key, value)
  }

  root.innerHTML = sanitizeDocumentHtml(renderDocumentPreview(bytes, path).html)
  window.document.body.append(root)
  disk.set(path, bytes)

  return root
}

function selectWithin(element: Element, text: string): Selection {
  const node = Array.from(element.childNodes).find(child => child.textContent?.includes(text))!
  const start = node.textContent!.indexOf(text)
  const range = window.document.createRange()
  const selection = window.getSelection()!

  range.setStart(node.firstChild ?? node, start)
  range.setEnd(node.firstChild ?? node, start + text.length)
  selection.removeAllRanges()
  selection.addRange(range)

  return selection
}

function type(editor: HTMLElement, text: string) {
  editor.textContent = text
  editor.dispatchEvent(new Event('input', { bubbles: true }))
  act(() => runtime.composer.setText(text))
}

/** The gate hashes real bytes (crypto.subtle), so let its promises settle. */
const settle = () => act(async () => void (await new Promise(resolve => setTimeout(resolve, 30))))

async function pinSecondSentence(): Promise<{ editor: HTMLElement; root: HTMLElement }> {
  const root = await mountPreview('report.docx', '/work/report.docx')
  const { getByTestId } = render(<Harness scope={SESSION} />)
  const second = root.querySelector('[data-anchor="p4"]')!
  const anchor = captureDocumentSelection(root, selectWithin(second, SENTENCE), null)!

  expect(addDocumentSelection(SESSION, anchor)).toBe('added')

  return { editor: getByTestId('editor'), root }
}

beforeEach(() => {
  busy = false
  runtime.reset()
  onSubmit.mockReset()
  onSubmit.mockResolvedValue(true)
  disk.clear()
  $documentSelections.set({})
  $notifications.set([])
})

afterEach(() => {
  cleanup()
  window.document.body.replaceChildren()
  mainComposerScope.clear()
  clearSessionDraft(SESSION)
  clearSessionDraft(OTHER)
})

it('sends the typed words plus a bounded reference to the SECOND identical sentence, then clears', async () => {
  const { editor } = await pinSecondSentence()

  type(editor, 'Make this one past tense')
  act(() => submitDraft())
  await settle()

  expect(onSubmit).toHaveBeenCalledTimes(1)
  const sent = onSubmit.mock.calls[0][0]

  expect(sent.startsWith('Make this one past tense\n\n')).toBe(true)
  expect(sent).toContain('paragraph p4')
  expect(sent).toContain('2nd of 2 matches')
  expect(sent).toContain(`> ${SENTENCE}`)
  expect(sent).toContain('edit this object only')
  // Only the selection is quoted, never the rest of the file.
  expect(sent).not.toContain('Support costs stayed flat.')
  expect(documentSelectionsFor(SESSION)).toEqual([])
  expect(composerPlainText(editor).trim()).toBe('')
})

it('blocks the send when the file changed on disk, keeping the draft and the chip', async () => {
  const { editor } = await pinSecondSentence()

  disk.set('/work/report.docx', fixture('report-edited.docx'))
  type(editor, 'Make this one past tense')
  act(() => submitDraft())
  await settle()

  expect(onSubmit).not.toHaveBeenCalled()
  expect(composerPlainText(editor).trim()).toBe('Make this one past tense')
  expect(documentSelectionsFor(SESSION)).toHaveLength(1)
  expect($notifications.get().at(-1)?.message).toContain('report.docx changed or can')
})

it('blocks the send when the file can no longer be read', async () => {
  const { editor } = await pinSecondSentence()

  disk.delete('/work/report.docx')
  type(editor, 'Make this one past tense')
  act(() => submitDraft())
  await settle()

  expect(onSubmit).not.toHaveBeenCalled()
  expect(composerPlainText(editor).trim()).toBe('Make this one past tense')
  expect(documentSelectionsFor(SESSION)).toHaveLength(1)
})

it('a rejected send gives back the ORIGINAL draft and the chip, not the composed reference text', async () => {
  const { editor } = await pinSecondSentence()

  onSubmit.mockResolvedValue(false)
  type(editor, 'Make this one past tense')
  act(() => submitDraft())
  await settle()

  expect(onSubmit).toHaveBeenCalledTimes(1)
  expect(composerPlainText(editor).trim()).toBe('Make this one past tense')
  expect(takeSessionDraft(SESSION).text).toBe('Make this one past tense')
  expect(documentSelectionsFor(SESSION)).toHaveLength(1)
})

it('holds chips while a reply is running instead of steering them into it', async () => {
  busy = true
  const { editor } = await pinSecondSentence()

  type(editor, 'Make this one past tense')
  act(() => submitDraft())
  await settle()

  expect(onSubmit).not.toHaveBeenCalled()
  expect(composerPlainText(editor).trim()).toBe('Make this one past tense')
  expect(documentSelectionsFor(SESSION)).toHaveLength(1)
})

it('a clicked chart is sent as that chart shape on its slide; another chat sends no chip', async () => {
  const root = await mountPreview('charts.pptx', '/work/charts.pptx')
  const chart = root.querySelector('[data-shape-kind="chart"]')!

  window.getSelection()!.removeAllRanges()
  const anchor = captureDocumentSelection(root, window.getSelection(), chart)!

  expect(addDocumentSelection(SESSION, anchor)).toBe('added')

  // The OTHER chat's composer has no chip of its own: a plain send, no reference.
  const other = render(<Harness scope={OTHER} />)

  type(other.getByTestId('editor'), 'unrelated')
  act(() => submitDraft())
  await settle()
  expect(onSubmit.mock.calls[0][0]).toBe('unrelated')
  other.unmount()

  const { getByTestId } = render(<Harness scope={SESSION} />)

  type(getByTestId('editor'), 'Switch to a line chart')
  act(() => submitDraft())
  await settle()

  const sent = onSubmit.mock.calls[1][0]

  expect(sent).toMatch(/slide 1 chart shape id \d+/)
  expect(sent).toContain('Revenue chart')
})

it('refuses a cross-paragraph drag and caps the chip list', async () => {
  const root = await mountPreview('report.docx', '/work/report.docx')
  const range = window.document.createRange()

  range.setStart(root.querySelector('[data-anchor="p2"]')!.firstChild!, 0)
  range.setEnd(root.querySelector('[data-anchor="p3"]')!.firstChild!, 3)
  window.getSelection()!.removeAllRanges()
  window.getSelection()!.addRange(range)
  expect(captureDocumentSelection(root, window.getSelection(), null)).toBeNull()

  const blocks = Array.from(root.querySelectorAll('[data-anchor^="p"]'))

  window.getSelection()!.removeAllRanges()
  const results = blocks
    .slice(0, DOCUMENT_SELECTION_CHIP_LIMIT)
    .map(block => addDocumentSelection(SESSION, captureDocumentSelection(root, window.getSelection(), block)!))

  expect(results.slice(0, DOCUMENT_SELECTION_CHIP_LIMIT)).toEqual(Array(DOCUMENT_SELECTION_CHIP_LIMIT).fill('added'))
  // The same object again is a duplicate; a new one past the limit is refused.
  expect(addDocumentSelection(SESSION, captureDocumentSelection(root, null, blocks[0])!)).toBe('duplicate')
  const narrower = captureDocumentSelection(
    root,
    selectWithin(root.querySelector('[data-anchor="p4"]')!, 'Margins'),
    null
  )!

  expect(addDocumentSelection(SESSION, narrower)).toBe('full')
  expect(documentSelectionsFor(SESSION)).toHaveLength(DOCUMENT_SELECTION_CHIP_LIMIT)
  expect(addDocumentSelection(null, captureDocumentSelection(root, null, blocks[0])!)).toBe('no-owner')
})

it('the gate refuses a chip owned by another chat', async () => {
  const root = await mountPreview('report.docx', '/work/report.docx')
  const anchor = captureDocumentSelection(root, null, root.querySelector('[data-anchor="p3"]'))!
  const chip = { anchor, key: 'k', owner: OTHER }

  await expect(gateDocumentSelectionSend('hi', SESSION, [chip], async () => fixture('report.docx'))).resolves.toEqual({
    files: ['report.docx'],
    ok: false,
    reason: 'wrong-owner'
  })
})
