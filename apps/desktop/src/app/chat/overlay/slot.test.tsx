import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useEffect } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib'
import { CHAT_OVERLAY_AREA, type ChatOverlay, useChatOverlay } from '@/sdk/areas'
import { $selectedStoredSessionId } from '@/store/session'

import { FloatingComposerSurface } from '../composer/floating-surface'
import { caretOffsetInEditor } from '../composer/rich-editor'
import { ComposerSurfaceProvider } from '../composer/scope'

const remove: (() => void)[] = []
const activity = vi.fn()
const live = new Map<string, ChatOverlay>()
let resize: () => void

vi.mock('@/hooks/use-resize-observer', () => ({
  useResizeObserver: (fn: () => void) => {
    resize = fn
    useEffect(fn, [fn])
  }
}))

function Probe() {
  const chat = useChatOverlay(32)
  const { onActivity } = chat
  useEffect(() => onActivity(activity), [onActivity])
  live.set(chat.sessionId!, chat)
  return (
    <span>
      {chat.sessionId}:{chat.composer.top}
    </span>
  )
}

function pane(id: string, visible = true, switching = false) {
  return (
    <PaneVisibleContext value={visible}>
      <ComposerSurfaceProvider value={id}>
        <div data-chat-surface="" data-testid={id}>
          <div data-slot="composer-bounds" />
          <FloatingComposerSurface
            overlay={{ busy: false, focused: true, landing: false, sessionId: id }}
            suppressOverlay={switching}
          >
            <div data-slot="composer-dock">
              <div className="status-drawer">
                <div data-slot="composer-status-stack">
                  <div data-slot="card" />
                </div>
              </div>
              <div data-slot="composer-surface">
                <input aria-label={id} data-slot="composer-rich-input" />
              </div>
            </div>
          </FloatingComposerSurface>
        </div>
      </ComposerSurfaceProvider>
    </PaneVisibleContext>
  )
}

let tray = 50
beforeEach(() => {
  tray = 50
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const x = this.closest('[data-testid="b"]') ? 800 : 10
    if (this.dataset.slot === 'composer-surface') {
      return new DOMRect(x + 50, 600, 500, 80)
    }
    if (this.classList.contains('status-drawer')) {
      return new DOMRect(x, 600 - tray, 600, tray)
    }
    if (this.dataset.slot === 'card') {
      return new DOMRect(x + 55, 550, 490, 50)
    }
    return new DOMRect(x, this.dataset.slot === 'composer-bounds' ? 30 : 0, 600, 700)
  })
})
afterEach(() => {
  cleanup()
  for (const dispose of remove.splice(0)) {
    dispose()
  }
  vi.useRealTimers()
  live.clear()
  vi.restoreAllMocks()
  activity.mockClear()
})

it('does no overlay work until a registration appears and releases the maximum reserve on removal', async () => {
  render(pane('a'))
  const bounds = screen.getByTestId('a').firstElementChild as HTMLElement
  expect(screen.getByTestId('a').querySelector('[data-slot="chat-overlay"]')).toBeNull()
  act(() => {
    remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  })
  await screen.findByText('a:520')
  const clearance = () => bounds.style.getPropertyValue('--chat-overlay-clearance')
  expect(clearance()).toBe('32px')
  function Larger() {
    useChatOverlay(999)
    return null
  }
  act(() => {
    remove.push(registry.register({ id: 'larger', area: CHAT_OVERLAY_AREA, render: Larger }))
  })
  expect(clearance()).toBe('120px')
  act(() => remove.pop()!())
  expect(clearance()).toBe('32px')
  act(() => remove.pop()!())
  expect(clearance()).toBe('')
  expect(screen.queryByText('a:520')).toBeNull()
})

it.each(['new render', 'same object'])('retires actions on same-ID re-registration: %s', async kind => {
  const item = { id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }
  const dispose = registry.register(item)
  render(pane('a'))
  await screen.findByText('a:520')
  const previous = live.get('a')!
  act(() => {
    dispose()
    remove.push(registry.register(kind === 'same object' ? item : { ...item, render: () => <Probe /> }))
  })
  const late = vi.fn()
  previous.onActivity(late)
  fireEvent.input(screen.getByLabelText('a'))
  expect(late).not.toHaveBeenCalled()
  expect(activity).toHaveBeenCalledExactlyOnceWith({ type: 'input' })
})

it('shares one local pointer measurement per frame and discards moves on leave or removal', async () => {
  const second = vi.fn()
  function Other() {
    const { onActivity } = useChatOverlay()
    useEffect(() => onActivity(second), [onActivity])
    return null
  }
  remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  remove.push(registry.register({ id: 'other', area: CHAT_OVERLAY_AREA, render: Other }))
  render(pane('a'))
  await screen.findByText('a:520')
  const surface = screen.getByTestId('a')
  const bounds = surface.firstElementChild!
  const measure = vi.fn(bounds.getBoundingClientRect.bind(bounds))
  bounds.getBoundingClientRect = measure
  vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame'] })
  const move = (clientX: number) => fireEvent(surface, new MouseEvent('pointermove', { clientX, clientY: 80 }))
  move(30)
  move(60)
  vi.advanceTimersToNextFrame()
  expect(measure).toHaveBeenCalledTimes(1)
  expect(activity).toHaveBeenCalledExactlyOnceWith({ type: 'pointer', x: 50, y: 50 })
  expect(second.mock.calls).toEqual(activity.mock.calls)
  move(70)
  act(() => remove.pop()!())
  fireEvent.pointerLeave(surface)
  vi.advanceTimersToNextFrame()
  expect(activity.mock.calls.slice(1)).toEqual([[{ type: 'leave' }]])
  expect(second).toHaveBeenCalledTimes(1)
  move(90)
  act(() => remove.pop()!())
  vi.advanceTimersToNextFrame()
  expect(measure).toHaveBeenCalledTimes(1)
})

it('focuses a restored contenteditable draft at the end without moving an existing caret', async () => {
  remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  render(pane('a'))
  await screen.findByText('a:520')
  const input = screen.getByLabelText('a')
  const editor = input.ownerDocument.createElement('div')
  editor.setAttribute('contenteditable', 'true')
  editor.dataset.slot = 'composer-rich-input'
  editor.textContent = 'restored draft'
  input.replaceWith(editor)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  live.get('a')!.focusComposer()
  expect(editor.ownerDocument.activeElement).toBe(editor)
  expect(editor.contains(selection.anchorNode)).toBe(true)
  expect(caretOffsetInEditor(editor)).toBe(editor.textContent.length)
  selection.collapse(editor.firstChild, 3)
  live.get('a')!.focusComposer()
  expect(caretOffsetInEditor(editor)).toBe(3)
})

it('follows the clipped tray and ignores a mounted card when folded without remounting', async () => {
  remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  render(pane('a'))
  const node = await screen.findByText('a:520')
  expect(live.get('a')!.composer).toMatchObject({ left: 55, width: 490 })
  tray = 20
  act(() => resize())
  expect(node.textContent).toBe('a:550')
  tray = 0
  act(() => resize())
  expect(node.textContent).toBe('a:570')
  expect(live.get('a')!.composer.left).toBe(50)
})

it('drops stale actions across navigation and observes scroll state on the new dock', async () => {
  remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  const { rerender } = render(pane('a'))
  await screen.findByText('a:520')
  const old = live.get('a')!
  rerender(pane('a', true, true))
  expect(screen.queryByText('a:520')).toBeNull()
  rerender(pane('b'))
  await screen.findByText('b:520')
  const draft = screen.getByLabelText('b')
  old.focusComposer()
  expect(draft.ownerDocument.activeElement).not.toBe(draft)
  await act(async () => {
    draft.closest('[data-slot="composer-dock"]')!.setAttribute('data-thread-scrolled-up', '')
  })
  expect(live.get('b')!.scrolledUp).toBe(true)
  fireEvent.input(draft)
  expect(activity).toHaveBeenCalledTimes(1)
})

it('mounts the layer once per chat while a switch rebinds the runtime id', async () => {
  let mounts = 0
  const seen: (string | null)[] = []

  function Counted() {
    const { sessionId } = useChatOverlay()
    useEffect(() => {
      mounts += 1
    }, [])
    useEffect(() => {
      seen.push(sessionId)
    }, [sessionId])

    return <span>runtime:{sessionId ?? 'none'}</span>
  }

  // The stored id is selected at the click; the runtime id drops to null and
  // is bound again only after the resume's awaits.
  const chat = (runtimeId: string | null) => (
    <ComposerSurfaceProvider value="main">
      <div data-chat-surface="">
        <div data-slot="composer-bounds" />
        <FloatingComposerSurface overlay={{ busy: false, focused: true, landing: false, sessionId: runtimeId }}>
          <div data-slot="composer-dock">
            <div data-slot="composer-surface" />
          </div>
        </FloatingComposerSurface>
      </div>
    </ComposerSurfaceProvider>
  )

  $selectedStoredSessionId.set('stored-a')
  remove.push(registry.register({ id: 'counted', area: CHAT_OVERLAY_AREA, render: Counted }))
  remove.push(() => $selectedStoredSessionId.set(null))
  const { rerender } = render(chat('runtime-a'))
  await screen.findByText('runtime:runtime-a')
  act(() => {
    $selectedStoredSessionId.set('stored-b')
    rerender(chat(null))
  })
  await screen.findByText('runtime:none')
  rerender(chat('runtime-b'))
  await screen.findByText('runtime:runtime-b')

  expect(mounts).toBe(2)
  expect(seen).toEqual(['runtime-a', null, 'runtime-b'])
})

it('scopes focus and activity to the owning tile, without passing the draft or raw events', async () => {
  remove.push(registry.register({ id: 'probe', area: CHAT_OVERLAY_AREA, render: Probe }))
  const { rerender } = render(
    <>
      {pane('a')}
      {pane('b')}
    </>
  )
  await screen.findByText('b:520')
  const old = live.get('b')!
  const draft = screen.getByLabelText('b')
  old.focusComposer()
  expect(draft.ownerDocument.activeElement).toBe(draft)
  fireEvent.input(draft, { target: { value: 'private' } })
  expect(activity.mock.calls).toEqual([[{ type: 'input' }]])
  rerender(
    <>
      {pane('a')}
      {pane('b', false)}
    </>
  )
  expect(screen.queryByText('b:520')).toBeNull()
  screen.getByLabelText('a').focus()
  old.focusComposer()
  fireEvent.input(draft)
  expect(activity).toHaveBeenCalledTimes(1)
  expect(draft.ownerDocument.activeElement).toBe(screen.getByLabelText('a'))
})
