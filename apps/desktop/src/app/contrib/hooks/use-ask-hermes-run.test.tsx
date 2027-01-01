import { act, cleanup, renderHook } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $hermesQuestions, askHermes, draftForHermes } from '@/store/ask-hermes'
import { stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $gatewayState } from '@/store/session'
import { type SessionTileDelegate, setSessionTileDelegate } from '@/store/session-states'

import { useAskHermesRun } from './use-ask-hermes-run'

const owner = { connectionId: 'studio', profile: 'omar' }
const here = { connectionId: 'local', profile: 'default' }
const chat = { runtimeId: 'run-1', storedSessionId: 'chat-1' }
const submitToSession = vi.fn()
const showChats = vi.fn()

const mount = (open: Parameters<typeof useAskHermesRun>[0], path = '/') =>
  renderHook(() => useAskHermesRun(open, showChats), {
    wrapper: ({ children }) => <MemoryRouter initialEntries={[path]}>{children}</MemoryRouter>
  })

beforeEach(() => {
  submitToSession.mockResolvedValue({ runtimeSessionId: 'run-1', storedSessionId: 'chat-1' })
  setSessionTileDelegate({ submitToSession, updateSession: vi.fn() } as unknown as SessionTileDelegate)
  $gatewayState.set('open')
})

afterEach(() => {
  cleanup()
  submitToSession.mockReset()
  showChats.mockReset()
  $hermesQuestions.set([])
  $notifications.set([])
  clearNotifications()
})

it('waits for the connection, then sends once to its own new chat, never as a command', async () => {
  $gatewayState.set('connecting')
  const open = vi.fn(async () => chat)
  mount(open, '/settings')
  act(() => askHermes('/new where is it', here))
  expect(open).not.toHaveBeenCalled()

  act(() => $gatewayState.set('open'))
  await vi.waitFor(() => expect(submitToSession).toHaveBeenCalledExactlyOnceWith('run-1', '“/new where is it”'))
  expect(open).toHaveBeenCalledExactlyOnceWith('center', { listed: false, profile: 'default', route: here })
  // Asked from Settings: it must not stay on top of the new chat.
  expect(showChats).toHaveBeenCalledOnce()
})

it('keeps every key out of the old chat until the new one is in front', async () => {
  window.document.body.innerHTML = ['main', 'tile:chat-1']
    .map(
      id =>
        `<div data-composer-target="${id}"><div contenteditable data-slot="composer-rich-input" tabindex="0"></div></div>`
    )
    .join('')
  const [oldBox, newBox] = [...window.document.querySelectorAll<HTMLElement>('[data-slot="composer-rich-input"]')]
  const heard = vi.fn()
  window.document.body.addEventListener('keydown', heard)
  const press = (key: string) =>
    window.document.activeElement!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key }))
  let opened = (_chat: typeof chat) => {}
  mount(() => new Promise(resolve => (opened = resolve)), '/cron')

  oldBox!.focus()
  act(() => askHermes('every weekday at 8', here))
  press('Enter')
  // The page or search box that closes hands the keyboard back to the chat behind it.
  oldBox!.focus()
  press('Enter')
  press('a')
  expect(window.document.activeElement).toBe(window.document.body)
  expect(heard).not.toHaveBeenCalled()

  await act(async () => opened(chat))
  newBox!.focus()
  press('Enter')
  expect(heard).not.toHaveBeenCalled()
  press('a')
  expect(window.document.activeElement).toBe(newBox)
  expect(heard).toHaveBeenCalledOnce()

  // A click is the person choosing where to type.
  act(() => askHermes('and another', here))
  oldBox!.dispatchEvent(new Event('pointerdown', { bubbles: true }))
  oldBox!.focus()
  expect(window.document.activeElement).toBe(oldBox)
  window.document.body.removeEventListener('keydown', heard)
  window.document.body.innerHTML = ''
})

it("does not wait for the window's machine when the question goes to another one", async () => {
  $gatewayState.set('closed')
  const open = vi.fn(async () => chat)
  mount(open)
  act(() => askHermes('where is it', owner))

  await vi.waitFor(() => expect(submitToSession).toHaveBeenCalledOnce())
  expect($hermesQuestions.get()).toEqual([])
  expect($notifications.get()).toEqual([])
})

it('keeps the words when the chat cannot be opened or refuses them', async () => {
  const open = vi.fn<() => Promise<typeof chat | undefined>>(async () => undefined)
  mount(open)
  act(() => askHermes('where is it', owner))
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))

  open.mockResolvedValue(chat)
  submitToSession.mockRejectedValue(new Error('refused'))
  act(() => $notifications.get()[0]!.action!.onClick())
  await vi.waitFor(() => expect(takeSessionDraft('chat-1').text).toBe('where is it'))
})

it('leaves an unsent message in the new chat and sends nothing', async () => {
  stashSessionDraft('chat-0', 'my own words', [])
  const open = vi.fn(async () => chat)
  mount(open, '/settings')
  act(() => draftForHermes('I got an error', owner))

  await vi.waitFor(() => expect(takeSessionDraft('chat-1').text).toBe('I got an error'))
  expect(open).toHaveBeenCalledExactlyOnceWith('center', { listed: false, profile: 'omar', route: owner })
  expect(showChats).toHaveBeenCalledOnce()
  expect(submitToSession).not.toHaveBeenCalled()
  expect(takeSessionDraft('chat-0').text).toBe('my own words')
})

it('keeps the words of an unsent message whose chat did not open, and never leaves the page for it again', async () => {
  const writeClipboard = vi.fn(async () => true)
  vi.stubGlobal('hermesDesktop', { writeClipboard })
  const open = vi.fn(async () => undefined)
  mount(open, '/settings')
  act(() => draftForHermes('I got an error', owner))
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))

  // Text typed since then is on the page: the button must not open a chat over it.
  act(() => $notifications.get()[0]!.action!.onClick())
  await vi.waitFor(() => expect(writeClipboard).toHaveBeenCalledExactlyOnceWith('I got an error'))
  expect($hermesQuestions.get()).toEqual([])
  expect(open).toHaveBeenCalledOnce()
  vi.unstubAllGlobals()
})
