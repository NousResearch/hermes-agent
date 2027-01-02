import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import { PaneGroupContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { $composerPopout, $composerPopoutGesturesEnabled, setComposerPoppedOut } from '@/store/composer-popout'
import { $frontedChat } from '@/store/fronted-chat'

import { FloatingComposerSurface } from './floating-surface'
import { claimFloatingComposer, pinFloatingComposerCapture } from './floating-target'
import { getActiveComposer, markActiveComposer } from './focus'
import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from './scope'

function Surface({
  id,
  visible = true,
  groupId = id,
  children
}: {
  id: string
  visible?: boolean
  groupId?: string
  children?: ReactNode
}) {
  return (
    <PaneGroupContext value={groupId}>
      <PaneVisibleContext value={visible}>
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, target: id }}>
          <ComposerSurfaceProvider value={id}>
            <div
              data-chat-surface=""
              data-composer-surface-id={id}
              data-testid={`pane-${id}`}
              data-tree-group={groupId}
            >
              <button>Focus {id}</button>
              <FloatingComposerSurface>
                {children ?? <input aria-label={`Draft ${id}`} defaultValue={id} />}
              </FloatingComposerSurface>
            </div>
          </ComposerSurfaceProvider>
        </ComposerScopeProvider>
      </PaneVisibleContext>
    </PaneGroupContext>
  )
}

// Floating is opt-in (the dock lock is the default); these exercise the float.
beforeEach(() => $composerPopoutGesturesEnabled.set(true))

afterEach(async () => {
  cleanup()
  await act(async () => {})
  $composerPopout.set({ poppedOut: false, position: { bottom: 24, right: 24 } })
})

it('shares one visible composer while preserving each editor and draft across clicks, focus and docking', () => {
  render(
    <>
      <Surface id="a" />
      <Surface id="b" />
    </>
  )
  const a = screen.getByLabelText('Draft a')
  const b = screen.getByLabelText('Draft b')
  fireEvent.change(a, { target: { value: 'draft for a' } })
  fireEvent.change(b, { target: { value: 'draft for b' } })
  const hostA = a.closest<HTMLElement>('[data-composer-owner]')!
  const hostB = b.closest<HTMLElement>('[data-composer-owner]')!
  markActiveComposer('b')
  act(() => claimFloatingComposer('a'))
  expect(getActiveComposer('focus')).toBe('a')
  act(() => setComposerPoppedOut(true))
  expect(hostA.parentElement).toBe(globalThis.document.body)
  expect(hostA.style.display).toBe('contents')
  expect(hostB.style.display).toBe('none')
  fireEvent.pointerMove(screen.getByTestId('pane-b'), { clientX: 500, clientY: 100 })
  expect(hostA.style.display).toBe('contents')
  fireEvent.pointerDown(screen.getByTestId('pane-b'))
  expect(hostA.style.display).toBe('none')
  expect(hostB.style.display).toBe('contents')
  fireEvent.pointerOver(b)
  expect(hostB.style.display).toBe('contents')
  let releaseCapture!: () => void
  act(() => {
    releaseCapture = pinFloatingComposerCapture('b')
  })
  fireEvent.pointerDown(screen.getByTestId('pane-a'))
  expect(hostB.style.display).toBe('contents')
  expect(getActiveComposer('focus')).toBe('b')
  act(() => releaseCapture())
  fireEvent.keyDown(globalThis.document.body, { key: 'Tab' })
  fireEvent.focusIn(screen.getByRole('button', { name: 'Focus a' }))
  fireEvent.keyUp(globalThis.document.body, { key: 'Tab' })
  expect(hostA.style.display).toBe('contents')
  expect(hostB.style.display).toBe('none')
  act(() => setComposerPoppedOut(false))
  expect(screen.getByLabelText('Draft a')).toBe(a)
  expect(screen.getByLabelText('Draft b')).toBe(b)
  expect((a as HTMLInputElement).value).toBe('draft for a')
  expect((b as HTMLInputElement).value).toBe('draft for b')
  expect(hostA.closest('[data-chat-surface]')).toBe(screen.getByTestId('pane-a'))
  expect(hostB.closest('[data-chat-surface]')).toBe(screen.getByTestId('pane-b'))
})

it.each([false, true])('keeps click-selected ownership through delayed events (floating=%s)', floating => {
  render(
    <>
      <Surface id="a" />
      <Surface id="b" />
    </>
  )
  act(() => setComposerPoppedOut(floating))
  const paneB = screen.getByTestId('pane-b')
  fireEvent.pointerOver(paneB, { clientX: 500, clientY: 100 })
  fireEvent.pointerDown(paneB, { clientX: 500, clientY: 100 })
  fireEvent.pointerUp(paneB, { clientX: 500, clientY: 100 })
  expect(getActiveComposer('focus')).toBe('b')

  fireEvent.pointerOver(screen.getByTestId('pane-a'), { clientX: 500, clientY: 100 })
  fireEvent.focusIn(screen.getByRole('button', { name: 'Focus a' }))
  expect(getActiveComposer('focus')).toBe('b')
})

it('hands the floating recipient to a visible tab when its old tab hides or closes', async () => {
  function Tabs() {
    const [first, setFirst] = useState(true)

    return (
      <>
        <button onClick={() => setFirst(false)}>Switch</button>
        <Surface groupId="tabs" id="a" visible={first} />
        <Surface groupId="tabs" id="b" visible={!first} />
      </>
    )
  }

  render(<Tabs />)
  act(() => setComposerPoppedOut(true))
  await act(async () => fireEvent.click(screen.getByText('Switch')))
  expect(screen.getByLabelText('Draft b').closest<HTMLElement>('[data-composer-owner]')!.style.display).toBe('contents')
  expect(screen.queryByLabelText('Draft a')).not.toBeNull()
})

it.each([false, true])('gives a chat that mounts late the keyboard it was promised (floating=%s)', async floating => {
  const chat = (id: string) => (
    <Surface id={id} key={id}>
      <div aria-label={`Message ${id}`} data-slot="composer-rich-input" role="textbox" tabIndex={-1} />
    </Surface>
  )

  // A browser refuses focus inside an inert host; jsdom does not.
  const focus = HTMLElement.prototype.focus

  const focusSpy = vi.spyOn(HTMLElement.prototype, 'focus').mockImplementation(function (this: HTMLElement, options) {
    if (!this.closest('[inert]')) {
      focus.call(this, options)
    }
  })

  onTestFinished(() => focusSpy.mockRestore())

  const view = render([chat('old')])
  act(() => setComposerPoppedOut(floating))
  const old = screen.getByLabelText('Message old')
  old.focus()
  act(() => $frontedChat.set({ target: 'late' }))
  expect(globalThis.document.activeElement).toBe(old)
  view.rerender([chat('old'), chat('late')])
  await waitFor(() => expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Message late')))
})
