import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { closeBrowserNotifications, showBrowserNotification } from '@/lib/browser-notifications'
import { dispatchNativeNotification } from '@/store/native-notifications'

import { useNotificationsSeen } from './use-notifications-seen'

vi.mock('@/store/shell-variant', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  usePortalShell: () => true
}))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function Chat({ sessionId }: { sessionId: string }) {
  useNotificationsSeen(sessionId)

  return null
}

/** Two chats open as tabs; only *front* is painted. */
const tabs = (front: string) =>
  ['chat-1', 'chat-2'].map(id => (
    <PaneVisibleContext.Provider key={id} value={id === front}>
      <Chat sessionId={id} />
    </PaneVisibleContext.Provider>
  ))

it("closes a chat's browser notifications when that chat is seen, never an unseen chat's approval", async () => {
  let open: { close: () => void; tag?: string; title: string }[] = []

  const registration = {
    active: { state: 'activated' },
    getNotifications: async () => open,
    showNotification: async (title: string, options: NotificationOptions) => {
      const one = { close: () => void (open = open.filter(other => other !== one)), tag: options.tag, title }
      open.push(one)
    }
  }

  vi.stubGlobal('isSecureContext', true)
  vi.stubGlobal('Notification', { permission: 'granted' })
  vi.stubGlobal('navigator', { serviceWorker: { register: async () => registration } })
  Object.assign(window, { hermesDesktop: { notifySeen: closeBrowserNotifications } })
  const focused = vi.spyOn(window.document, 'hasFocus').mockReturnValue(false)
  const titles = () => open.map(one => one.title)

  await showBrowserNotification({ kind: 'approval', sessionId: 'chat-1', title: 'Approval 1' })
  await showBrowserNotification({ kind: 'approval', sessionId: 'chat-2', title: 'Approval 2' })
  await showBrowserNotification({ coalesceKey: 'disk-full', sessionId: 'chat-1', title: 'Disk full' })

  // On screen, but the user is in another window.
  const view = render(tabs('chat-1'))
  await act(async () => {})
  expect(titles()).toEqual(['Approval 1', 'Approval 2', 'Disk full'])

  focused.mockReturnValue(true)
  window.dispatchEvent(new Event('focus'))
  await vi.waitFor(() => expect(titles()).toEqual(['Approval 2', 'Disk full']))

  // The main chat is another one, yet a prompt in the chat on screen needs no OS notification.
  const notify = vi.fn(async () => true)
  Object.assign(window.hermesDesktop, { notify })
  const ask = (sessionId: string) => dispatchNativeNotification({ kind: 'approval', sessionId, title: 'Approval' })
  expect([ask('chat-1'), ask('chat-2')]).toEqual([false, true])

  // Under an expanded Browser it is mounted, not seen.
  act(() => $expandedPane.set('preview'))
  view.rerender(tabs('chat-2'))
  await act(async () => {})
  expect(titles()).toEqual(['Approval 2', 'Disk full'])

  act(() => $expandedPane.set(null))
  await vi.waitFor(() => expect(titles()).toEqual(['Disk full']))
})
