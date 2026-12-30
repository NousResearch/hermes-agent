import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { $composerAutopredict, setComposerAutopredict } from '@/store/composer-autopredict'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'
import { $messages } from '@/store/session'

import { HistoryGhost, useHistorySuggestion } from './history-ghost'
import { rememberPrompt, resetPromptHistoryCache } from './prompt-history'
import { RICH_INPUT_SLOT } from './rich-editor'

function Composer({
  gateway,
  onBeforeAccept = () => undefined,
  trigger = null
}: {
  gateway: HermesGateway
  onBeforeAccept?: () => void
  trigger?: unknown
}) {
  const editorRef = useRef<HTMLDivElement>(null)
  const { candidates } = useHistorySuggestion({ gateway, profile: 'default', sessionId: null })

  return (
    <>
      <div contentEditable data-slot={RICH_INPUT_SLOT} ref={editorRef} role="textbox" tabIndex={0} />
      <HistoryGhost
        candidates={candidates}
        disabled={false}
        editorRef={editorRef}
        onBeforeAccept={onBeforeAccept}
        trigger={trigger}
      />
    </>
  )
}

function GatedComposer({ gateway }: { gateway: HermesGateway }) {
  const editorRef = useRef<HTMLDivElement>(null)
  const enabled = useStore($composerAutopredict)
  const { candidates } = useHistorySuggestion({ enabled, gateway, profile: 'default', sessionId: null })

  return (
    <>
      <div contentEditable data-slot={RICH_INPUT_SLOT} ref={editorRef} role="textbox" tabIndex={0} />
      <HistoryGhost
        candidates={candidates}
        disabled={!enabled}
        editorRef={editorRef}
        onBeforeAccept={vi.fn()}
        trigger={null}
      />
    </>
  )
}

const nextFrame = () =>
  act(async () => {
    await new Promise(resolve => window.requestAnimationFrame(resolve))
  })

// useResizeObserver keeps one observer for the whole file, so it is stubbed before the first render.
let notifyResize: ResizeObserverCallback = () => undefined
const observed = new Set<Element>()

const resize = (element: Element) => {
  expect(observed).toContain(element)
  notifyResize([{ target: element } as unknown as ResizeObserverEntry], {} as ResizeObserver)
}

beforeAll(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: ResizeObserverCallback) {
        notifyResize = callback
      }
      observe = (element: Element) => void observed.add(element)
      unobserve = (element: Element) => void observed.delete(element)
      disconnect = () => observed.clear()
    }
  )
})

afterAll(() => {
  vi.unstubAllGlobals()
})

beforeEach(() => {
  setComposerAutopredict(true)
})

afterEach(() => {
  cleanup()
  setComposerAutopredict(true)
  resetPromptHistoryCache()
  $messages.set([])
  vi.restoreAllMocks()
})

it.each(['disconnect', 'pick'])('clears the painted suffix on %s without editing the draft', async change => {
  const client = (entries: string[]) => ({
    socketIdentity: {} as object | null,
    request: vi.fn().mockResolvedValue({ entries })
  })
  const a = client(['private on A'])
  // jsdom does not lay out the two spans on a line.
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  const { rerender } = render(<Composer gateway={a as unknown as HermesGateway} />)
  const editor = screen.getByRole('textbox')
  editor.focus()
  editor.textContent = 'priv'
  window.getSelection()!.collapse(editor.firstChild, 4)
  // Let selectionchange and the editor mutation settle before switching sockets.
  await nextFrame()
  await nextFrame()
  expect(screen.queryByText('ate on A')).not.toBeNull()

  if (change === 'disconnect') {
    a.socketIdentity = null
    act(() => noteGatewaySocketState())
  } else {
    rerender(<Composer gateway={client([]) as unknown as HermesGateway} />)
  }

  await nextFrame()
  expect(screen.queryByText('ate on A')).toBeNull()
  expect(editor.textContent).toBe('priv')
  expect(editor.ownerDocument.activeElement).toBe(editor)
})

it('follows the editor when it is resized under an unchanged suggestion', async () => {
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  const width = vi.spyOn(Element.prototype, 'clientWidth', 'get').mockReturnValue(400)
  const gateway = { socketIdentity: {}, request: vi.fn().mockResolvedValue({ entries: ['private on A'] }) }
  render(<Composer gateway={gateway as unknown as HermesGateway} />)
  const editor = screen.getByRole('textbox')
  editor.focus()
  editor.textContent = 'priv'
  window.getSelection()!.collapse(editor.firstChild, 4)
  await nextFrame()
  await nextFrame()
  const overlay = screen.getByText('ate on A').parentElement!
  expect(overlay.style.width).toBe('400px')

  width.mockReturnValue(250)
  act(() => resize(editor))

  expect(overlay.style.width).toBe('250px')
})

const pendingSaveGateway = () => {
  let fail: (error: unknown) => void = () => undefined
  const gateway = {
    connectionState: 'open',
    socketIdentity: {},
    request: vi.fn((method: string) =>
      method === 'prompt.history.add'
        ? new Promise((_resolve, reject) => (fail = reject))
        : Promise.resolve({ entries: [] })
    )
  } as unknown as HermesGateway

  return { fail: (error: unknown) => fail(error), gateway }
}

async function typeDraft(text: string) {
  const editor = screen.getByRole('textbox')
  editor.focus()
  editor.textContent = text
  window.getSelection()!.collapse(editor.firstChild, text.length)
  await nextFrame()
  await nextFrame()

  return editor
}

it('never offers a credential another chat sent, while its save is pending or after it times out', async () => {
  const { fail, gateway } = pendingSaveGateway()
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={gateway} />)
  // Sent from another chat; the owner has not answered yet.
  rememberPrompt(gateway, null, 'default', 'use sk-made-up-key-0000 for staging')
  const editor = await typeDraft('use sk')
  expect(screen.queryByText('-made-up-key-0000 for staging')).toBeNull()

  await act(async () => fail(new Error('request timed out')))
  await nextFrame()
  editor.textContent = 'use s'
  window.getSelection()!.collapse(editor.firstChild, 5)
  await nextFrame()
  expect(screen.queryByText('k-made-up-key-0000 for staging')).toBeNull()
  expect(editor.textContent).toBe('use s')
})

it('takes a just-sent prompt off the screen once the owner refuses it', async () => {
  const { fail, gateway } = pendingSaveGateway()
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={gateway} />)
  // No shape the pre-check knows; the owner's broader detector refuses it later.
  rememberPrompt(gateway, null, 'default', 'use the vault phrase plum-otter-42')
  const editor = await typeDraft('use the')
  expect(screen.queryByText('vault phrase plum-otter-42')).not.toBeNull()

  // No keystroke, caret move or socket change: only the failed save.
  await act(async () => fail(new Error('request timed out')))
  await nextFrame()
  expect(screen.queryByText('vault phrase plum-otter-42')).toBeNull()
  expect(editor.textContent).toBe('use the')
})

it("skips a credential in this chat's own transcript and still completes its ordinary prompts", async () => {
  const { gateway } = pendingSaveGateway()
  const user = (id: string, text: string) =>
    ({ id, parts: [{ text, type: 'text' }], role: 'user' }) as unknown as ChatMessage
  // Newest last: the key is the newest match for the draft.
  $messages.set([user('u1', 'use the staging box'), user('u2', 'use sk-made-up-key-0000 for staging')])
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={gateway} />)
  await typeDraft('use ')
  expect(screen.queryByText('sk-made-up-key-0000 for staging')).toBeNull()
  expect(screen.queryByText('the staging box')).not.toBeNull()
})

const autopredictGateway = (entries: string[]) =>
  ({
    socketIdentity: {} as object | null,
    request: vi.fn().mockResolvedValue({ entries })
  }) as unknown as HermesGateway

it('takes a painted suffix on Tab, then leaves the second Tab to move focus', async () => {
  const onBeforeAccept = vi.fn()
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={autopredictGateway(['private suffix'])} onBeforeAccept={onBeforeAccept} />)
  const editor = await typeDraft('priv')
  expect(screen.queryByText('ate suffix')).not.toBeNull()

  let firstAllowed = true
  act(() => {
    firstAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
  })

  // Consumed: the suffix lands in the draft, focus never leaves, Undo has its point.
  expect(firstAllowed).toBe(false)
  expect(editor.textContent).toBe('private suffix')
  expect(editor.ownerDocument.activeElement).toBe(editor)
  expect(onBeforeAccept).toHaveBeenCalledTimes(1)
  expect(screen.queryByText('ate suffix')).toBeNull()

  // A second Tab in the same tick — no frame has run — belongs to the browser.
  let secondAllowed = false
  act(() => {
    secondAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
  })
  expect(secondAllowed).toBe(true)
  expect(editor.textContent).toBe('private suffix')

  // The completed prompt paints no ghost again on the frames that follow.
  await nextFrame()
  await nextFrame()
  expect(screen.queryByText('ate suffix')).toBeNull()
  expect(editor.textContent).toBe('private suffix')
})

it('leaves Tab alone when nothing is painted or the key is modified', async () => {
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)

  // No candidate matches the draft: Tab is the browser's from the first press.
  const plain = render(<Composer gateway={autopredictGateway(['private suffix'])} />)
  const unmatched = await typeDraft('zzz')
  expect(screen.queryByText('ate suffix')).toBeNull()
  let allowed = false
  act(() => {
    allowed = fireEvent.keyDown(unmatched, { key: 'Tab' })
  })
  expect(allowed).toBe(true)
  plain.unmount()

  render(<Composer gateway={autopredictGateway(['private suffix'])} />)
  const painted = await typeDraft('priv')
  expect(screen.queryByText('ate suffix')).not.toBeNull()

  // Shift/Ctrl/Alt/Meta and IME Tab keep their browser meaning even while a ghost shows.
  const modified: KeyboardEventInit[] = [
    { shiftKey: true },
    { ctrlKey: true },
    { altKey: true },
    { metaKey: true },
    { isComposing: true }
  ]

  for (const init of modified) {
    let untouched = false
    act(() => {
      untouched = fireEvent.keyDown(painted, { key: 'Tab', ...init })
    })
    expect({ init, untouched }).toEqual({ init, untouched: true })
  }

  expect(painted.textContent).toBe('priv')
  expect(screen.queryByText('ate suffix')).not.toBeNull()
})

it('gives Tab to an open / or @ completion list', async () => {
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={autopredictGateway(['private suffix'])} trigger={{ kind: '/' }} />)
  const editor = await typeDraft('priv')

  // The popover owns the keys and the draft's tail, so no ghost paints and Tab is free.
  expect(screen.queryByText('ate suffix')).toBeNull()
  let allowed = false
  act(() => {
    allowed = fireEvent.keyDown(editor, { key: 'Tab' })
  })
  expect(allowed).toBe(true)
  expect(editor.textContent).toBe('priv')
})

it('clears a painted suffix and releases Right arrow and Tab when autopredict is turned off', async () => {
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<GatedComposer gateway={autopredictGateway(['private suffix'])} />)
  const editor = await typeDraft('priv')
  expect(screen.queryByText('ate suffix')).not.toBeNull()

  act(() => setComposerAutopredict(false))

  // No stale ghost stays painted, and the editor's own Right arrow and Tab work again.
  expect(screen.queryByText('ate suffix')).toBeNull()
  let defaultAllowed = false
  act(() => {
    defaultAllowed = fireEvent.keyDown(editor, { key: 'ArrowRight' })
  })
  expect(defaultAllowed).toBe(true)
  act(() => {
    defaultAllowed = fireEvent.keyDown(editor, { key: 'Tab' })
  })
  expect(defaultAllowed).toBe(true)
  expect(editor.textContent).toBe('priv')
})

it('skips the history fetch while off and paints again once switched back on', async () => {
  setComposerAutopredict(false)
  const gateway = autopredictGateway(['private suffix'])
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<GatedComposer gateway={gateway} />)
  await typeDraft('priv')

  expect(gateway.request).not.toHaveBeenCalled()
  expect(screen.queryByText('ate suffix')).toBeNull()

  act(() => setComposerAutopredict(true))
  await nextFrame()
  // A fresh keystroke re-derives the suggestion from the now-warm history cache.
  await typeDraft('priv')

  expect(screen.queryByText('ate suffix')).not.toBeNull()
})

function historyUser(id: string, text: string) {
  return { id, role: 'user', parts: [{ type: 'text', text }] } satisfies ChatMessage
}

async function moveCaret(editor: HTMLElement) {
  editor.ownerDocument.dispatchEvent(new Event('selectionchange'))
  await nextFrame()
}

it('checks a possible match once and never screens unrelated pastes', async () => {
  const checks = vi.spyOn(await import('@/lib/browser-client-log-redaction'), 'hasCredentialShape')
  const text = 'first\nriver crossing\nriver bank'
  const paste = 'different request '.repeat(50000)
  $messages.set([historyUser('a', text), historyUser('b', paste)])
  render(<Composer gateway={autopredictGateway([])} />)
  const editor = await typeDraft('rive')
  await moveCaret(editor)
  expect(screen.queryByText('r bank')).not.toBeNull()
  expect(checks).not.toHaveBeenCalledWith(paste.trim())
  expect(checks.mock.calls.filter(([input]) => input === text)).toHaveLength(1)
})

it('skips exact lines and stops at the newest safe completion', async () => {
  const checks = vi.spyOn(await import('@/lib/browser-client-log-redaction'), 'hasCredentialShape')
  const equal = 'earlier\nriver\nother'
  const winner = 'river near\nriver delta'
  const blocked = 'river denied\nprivate part'
  checks.mockImplementation(text => text === blocked)
  $messages.set(['river old', winner, blocked, equal].map((text, i) => historyUser(String(i), text)))
  render(<Composer gateway={autopredictGateway(['river shared'])} />)
  await typeDraft('river')
  expect(screen.queryByText('delta')).not.toBeNull()
  expect(checks).toHaveBeenCalledWith(blocked)
  expect(checks).toHaveBeenCalledWith(winner)
  expect(checks).not.toHaveBeenCalledWith('river old')
  expect(checks).not.toHaveBeenCalledWith(equal)
})

it('rechecks a reused part on edit, including changes to a different line', async () => {
  const blocked = 'river deny\nprivate part'
  const checks = vi.spyOn(await import('@/lib/browser-client-log-redaction'), 'hasCredentialShape')
  checks.mockImplementation(text => text === blocked)
  const message = historyUser('a', 'river safe')
  $messages.set([message])
  render(<Composer gateway={autopredictGateway([])} />)
  const editor = await typeDraft('rive')
  expect(screen.queryByText('r safe')).not.toBeNull()
  message.parts[0]!.text = blocked
  await moveCaret(editor)
  expect(checks).toHaveBeenCalledWith(blocked)
  expect(screen.queryByText('r deny')).toBeNull()
  expect(screen.queryByText('r safe')).toBeNull()
  message.parts[0]!.text = 'river deny\npublic part'
  await moveCaret(editor)
  expect(screen.queryByText('r deny')).not.toBeNull()
  expect(editor.textContent).toBe('rive')
})

it('drops an approval on a nonmatch and does not transfer it to a replacement', async () => {
  const checks = vi.spyOn(await import('@/lib/browser-client-log-redaction'), 'hasCredentialShape')
  const original = 'river crossing'
  const message = historyUser('changing', original)
  $messages.set([message])
  render(<Composer gateway={autopredictGateway([])} />)
  const editor = await typeDraft('rive')
  for (const text of ['lake crossing', original]) {
    message.parts[0]!.text = text
    await moveCaret(editor)
  }
  message.parts = historyUser('replacement', original).parts
  await moveCaret(editor)
  expect(screen.queryByText('r crossing')).not.toBeNull()
  expect(checks.mock.calls.filter(([text]) => text === original)).toHaveLength(3)
})

it('refreshes shared history on empty focus before the first letter, without reading the transcript', async () => {
  const walk = vi.spyOn($messages, 'get')
  const clock = vi.spyOn(Date, 'now').mockReturnValue(120_000)
  const request = vi
    .fn()
    .mockResolvedValueOnce({ entries: [] })
    .mockResolvedValue({ entries: ['Zebra crossing'] })
  const gateway = { connectionState: 'open', socketIdentity: {}, request } as unknown as HermesGateway
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  render(<Composer gateway={gateway} />)
  await nextFrame()
  expect(request).toHaveBeenCalledTimes(1)
  clock.mockReturnValue(181_000)
  const editor = screen.getByRole('textbox')
  editor.focus()
  await nextFrame()
  expect(request).toHaveBeenCalledTimes(2)
  expect(request).toHaveBeenLastCalledWith('prompt.history.list', { profile: 'default' })
  editor.blur()
  editor.focus()
  await nextFrame()
  expect(walk).not.toHaveBeenCalled()
  expect(screen.queryByText('Zebra crossing')).toBeNull()
  await typeDraft('Z')
  expect(screen.queryByText('ebra crossing')).not.toBeNull()
  expect(fireEvent.keyDown(editor, { key: 'Tab' })).toBe(false)
  expect(editor.textContent).toBe('Zebra crossing')
  expect(request).toHaveBeenCalledTimes(2)
})

it('does not read history on blank lines, selections, chips, mid-line carets or blur', async () => {
  const walk = vi.spyOn($messages, 'get')
  render(<Composer gateway={autopredictGateway([])} />)
  const editor = await typeDraft('   ')
  const selection = window.getSelection()!
  editor.textContent = 'river'
  selection.collapse(editor.firstChild, 2)
  await moveCaret(editor)
  selection.selectAllChildren(editor)
  await moveCaret(editor)
  const chip = editor.ownerDocument.createElement('span')
  chip.setAttribute('data-ref-text', 'example')
  editor.append(chip)
  selection.collapse(editor, 2)
  await moveCaret(editor)
  editor.blur()
  editor.textContent = 'river'
  await moveCaret(editor)
  expect(walk).not.toHaveBeenCalled()
  await typeDraft('riv')
  expect(walk).toHaveBeenCalled()
})
