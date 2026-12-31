// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { $notifications, clearNotifications } from '@/store/notifications'

import type { PreviewPermissionEvent } from '../../../../electron/preview-guest-permissions'

import { PreviewPermission, usePreviewPermission } from './preview-permission'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initial = desktopWindow.hermesDesktop
const answer = vi.fn(async () => undefined)
const stop = vi.fn(async () => undefined)
let emit!: (event: PreviewPermissionEvent) => void

beforeEach(() => {
  answer.mockClear()
  desktopWindow.hermesDesktop = {
    answerPreviewPermission: answer,
    onPreviewPermission: (callback: typeof emit) => {
      emit = callback

      return () => undefined
    },
    stopPreviewCapture: stop
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  clearNotifications()
  desktopWindow.hermesDesktop = initial
})

const webviewRef = { current: { getWebContentsId: () => 7 } }

function Tab() {
  const permission = usePreviewPermission(webviewRef)

  return (
    <>
      <button onClick={permission.stop}>{permission.inUse ?? 'nothing in use'}</button>
      <PreviewPermission {...permission} />
    </>
  )
}

const pane = (visible: boolean) => (
  <PaneVisibleContext value={visible}>
    <Tab />
  </PaneVisibleContext>
)

const openTab = (visible = true) => render(pane(visible))

const request = { id: 3, origin: 'https://meet.test', wants: ['camera', 'microphone'] as ('camera' | 'microphone')[] }
const say = (event: Partial<PreviewPermissionEvent>) =>
  act(async () => emit({ inUse: [], request: null, site: 'https://meet.test', webContentsId: 7, ...event }))

describe('PreviewPermission', () => {
  it('names the site and what it wants, and ignores a click that was already on its way to the page', async () => {
    const now = vi.spyOn(performance, 'now').mockReturnValue(1000)
    openTab()
    await say({ request })
    expect(screen.getByRole('group').textContent).toContain('https://meet.test')
    expect(screen.getByRole('group').textContent).toContain('camera and microphone')
    // It takes no keyboard focus either: a key meant for the page must not answer it.
    expect(screen.getByRole('group').matches(':focus-within')).toBe(false)

    now.mockReturnValue(1200)
    fireEvent.click(screen.getByRole('button', { name: 'Allow' }))
    expect(answer).not.toHaveBeenCalled()

    now.mockReturnValue(1600)
    fireEvent.click(screen.getByRole('button', { name: 'Allow' }))
    expect(answer).toHaveBeenCalledExactlyOnceWith(7, 3, true)
    expect(screen.queryByRole('group')).toBeNull()
  })

  it.each(['Block', 'Close'])('refuses with %s', async name => {
    openTab()
    await say({ request })
    fireEvent.click(screen.getByRole('button', { name }))

    expect(answer).toHaveBeenCalledExactlyOnceWith(7, 3, false)
  })

  it("leaves another tab's question alone, and does not answer one it cannot show for the user", async () => {
    openTab()
    await say({ request, webContentsId: 8 })
    expect(screen.queryByRole('group')).toBeNull()
    cleanup()

    openTab(false)
    await say({ request })
    expect(screen.queryByRole('group')).toBeNull()
    expect(answer).toHaveBeenCalledExactlyOnceWith(7, 3, null)
  })

  it('shows what the page was given until it is gone, and stops it', async () => {
    openTab()
    await say({ inUse: ['camera'] })
    fireEvent.click(screen.getByRole('button', { name: 'camera' }))
    expect(stop).toHaveBeenCalledExactlyOnceWith(7)

    await say({})
    expect(screen.getByRole('button', { name: 'nothing in use' })).toBeTruthy()
  })

  it('keeps a question the user has seen when they leave, whatever the page is told meanwhile', async () => {
    const notices = $notifications.get().length
    const view = openTab()
    await say({ request })
    view.rerender(pane(false))
    await say({ request, systemRefused: true })
    expect(answer).not.toHaveBeenCalled()
    expect($notifications.get()).toHaveLength(notices + 1)

    view.rerender(pane(true))
    expect(screen.getByRole('group').textContent).toContain('https://meet.test')
  })

  it('tells a system refusal that the next update replaces at once', async () => {
    const notices = $notifications.get().length
    openTab()
    await act(async () => {
      emit({ inUse: [], request: null, site: 'https://meet.test', systemRefused: true, webContentsId: 7 })
      emit({ inUse: ['microphone'], request: null, site: 'https://meet.test', webContentsId: 7 })
    })
    expect($notifications.get()).toHaveLength(notices + 1)
    expect(screen.getByRole('button', { name: 'microphone' })).toBeTruthy()
  })
})
