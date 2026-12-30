import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { PAGE_STAYED } from '@/lib/preview-leave'
import { $previewTabs, closeAgentPreview, closeRightRail, closeRightRailTab, openPreview } from '@/store/preview'

import type { PreviewLeaveEvent } from '../../../../electron/preview-guest-leave'

import { actOnActivePreview } from './preview-act'
import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initial = desktopWindow.hermesDesktop
const PAGE = 'https://docs.example/form'
const allow = vi.fn(async () => true)
let stay!: (event: PreviewLeaveEvent) => void

beforeEach(() => {
  allow.mockClear()
  desktopWindow.hermesDesktop = {
    allowPreviewLeave: allow,
    onPreviewLeave: (callback: typeof stay) => {
      stay = callback

      return () => undefined
    }
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  closeRightRail()
  desktopWindow.hermesDesktop = initial
})

async function openForm(visible = true) {
  openPreview({ kind: 'url', label: '', source: PAGE, url: PAGE })
  const [tab] = $previewTabs.get()
  let rendered!: ReturnType<typeof render>

  await act(async () => {
    rendered = render(
      <PaneVisibleContext value={visible}>
        <PreviewPane onClose={() => closeRightRailTab(tab.id)} tabId={tab.id} target={tab.target} />
      </PaneVisibleContext>
    )
  })

  const page = Object.assign(rendered.container.querySelector('webview') as HTMLElement, {
    getTitle: () => 'Form',
    getURL: () => PAGE,
    getWebContentsId: () => 7,
    loadURL: vi.fn(async (_url: string) => undefined),
    reloadIgnoringCache: vi.fn()
  })

  act(() => void page.dispatchEvent(new Event('did-stop-loading')))

  const go = () =>
    act(() => void page.dispatchEvent(Object.assign(new Event('did-start-navigation'), { isInPlace: false, isMainFrame: true })))

  const input = () => page.dispatchEvent(Object.assign(new Event('ipc-message'), { channel: 'preview-user-input' }))
  const refuse = (details: Partial<PreviewLeaveEvent> = {}) => act(async () => stay({ webContentsId: 7, ...details }))
  const press = (name: string) => act(async () => void fireEvent.click(screen.getByRole('button', { name })))

  const address = () => screen.getByRole('textbox') as HTMLInputElement

  const typeAddress = (url: string) =>
    act(async () => {
      fireEvent.focus(address())
      fireEvent.change(address(), { target: { value: url } })
      fireEvent.keyDown(address(), { key: 'Enter' })
    })

  return { address, go, input, page, press, refuse, tab, typeAddress }
}

it('names the address, keeps the page on Stay, and goes there once on Leave', async () => {
  const { address, page, press, refuse, typeAddress } = await openForm()

  await typeAddress('https://other.example/')
  await refuse()
  expect(screen.getByRole('form').textContent).toContain('https://other.example')
  expect(address().value).toBe(PAGE)

  await press('Stay')
  expect(screen.queryByRole('form')).toBeNull()
  expect(allow).not.toHaveBeenCalled()

  await typeAddress('https://other.example/')
  await refuse()
  page.loadURL.mockClear()
  await press('Leave')
  expect(allow).toHaveBeenCalledExactlyOnceWith(7)
  expect(page.loadURL).toHaveBeenCalledExactlyOnceWith('https://other.example/')
})

it('repeats a reload as a reload, and a gesture or link of the page itself', async () => {
  const { go, page, press, refuse } = await openForm()

  await press('Reload page')
  await refuse()
  await press('Leave')
  expect(page.reloadIgnoringCache).toHaveBeenCalledTimes(2)
  go()

  await refuse({ link: 'https://docs.example/next' })
  // The page cannot swap the question the user is reading.
  await refuse({ link: 'https://evil.example/' })
  await press('Leave')
  expect(page.loadURL).toHaveBeenLastCalledWith('https://docs.example/next')
})

it('closes a tab only when its page lets go or the user says Leave', async () => {
  const { input, page, press, refuse, tab } = await openForm()
  input()

  act(() => closeRightRailTab(tab.id))
  expect(page.loadURL).toHaveBeenLastCalledWith('about:blank')
  await refuse()
  await press('Stay')
  expect($previewTabs.get()).toHaveLength(1)

  act(() => closeRightRailTab(tab.id))
  await refuse()
  await press('Leave')
  expect($previewTabs.get()).toHaveLength(0)
})

it('closes a tab at once when nobody used its page, or the page does not object', async () => {
  const { go, input, tab } = await openForm()
  input()
  act(() => closeRightRailTab(tab.id))
  go()
  expect($previewTabs.get()).toHaveLength(0)
  cleanup()

  const untouched = await openForm()
  act(() => closeRightRailTab(untouched.tab.id))
  expect($previewTabs.get()).toHaveLength(0)
})

it('tells an agent that the page stayed, and asks nobody while the page is off screen', async () => {
  const { input, page, refuse, tab } = await openForm(false)
  page.reloadIgnoringCache.mockImplementation(() => void stay({ webContentsId: 7 }))

  let result!: Awaited<ReturnType<typeof actOnActivePreview>>
  await act(async () => {
    result = await actOnActivePreview({ kind: 'reload' })
  })
  expect(result).toEqual({ error: PAGE_STAYED, success: false })
  expect(screen.queryByRole('form')).toBeNull()

  input()
  act(() => closeAgentPreview(tab.sessionId ?? null, []))
  await refuse()
  expect($previewTabs.get().map(({ id }) => id)).toEqual([tab.id])
  expect(screen.queryByRole('form')).toBeNull()
})
