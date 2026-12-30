import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { PAGE_STAYED } from '@/lib/preview-leave'
import { noteAgentTouch } from '@/lib/preview-touch'
import { $notifications, clearNotifications } from '@/store/notifications'
import {
  $previewTabs,
  closeAgentPreview,
  closeRightRail,
  closeRightRailTab,
  isSilentPreviewTabUpdate,
  openPreview,
  setPreviewScope
} from '@/store/preview'

import type { PreviewLeaveEvent, PreviewNavigationNotice } from '../../../../electron/preview-guest-leave'

import { actOnActivePreview } from './preview-act'
import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initial = desktopWindow.hermesDesktop
const PAGE = 'https://docs.example/form'
const announce = vi.fn((_guest: number, _notice: PreviewNavigationNotice) => undefined)
const repeatStep = vi.fn(async () => true)
let stay!: (event: PreviewLeaveEvent) => void

beforeEach(() => {
  announce.mockClear()
  repeatStep.mockClear()
  clearNotifications()
  desktopWindow.hermesDesktop = {
    announcePreviewNavigation: announce,
    onPreviewLeave: (callback: typeof stay) => {
      stay = callback

      return () => undefined
    },
    repeatPreviewStep: repeatStep
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  closeRightRail()
  desktopWindow.hermesDesktop = initial
})

let questions = 0

const announced = () => {
  const kind = announce.mock.lastCall?.[1].kind

  return kind === 'none' ? undefined : kind
}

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
    canGoBack: () => true,
    getWebContentsId: () => 7,
    goBack: vi.fn(),
    loadURL: vi.fn(async (_url: string) => undefined),
    reloadIgnoringCache: vi.fn()
  })

  act(() => void page.dispatchEvent(new Event('did-stop-loading')))

  const go = () =>
    act(() => void page.dispatchEvent(Object.assign(new Event('did-start-navigation'), { isInPlace: false, isMainFrame: true })))

  const input = () => page.dispatchEvent(Object.assign(new Event('ipc-message'), { channel: 'preview-user-input' }))
  /** The page objects to what was announced last, or to `details`. */
  const refuse = (details: Partial<PreviewLeaveEvent> = {}) =>
    act(async () => stay({ command: announced(), question: ++questions, webContentsId: 7, ...details }))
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

type Form = Awaited<ReturnType<typeof openForm>>

it('names the address, keeps the page on Stay, and goes there once on Leave', async () => {
  const { address, page, press, refuse, typeAddress } = await openForm()

  await typeAddress('https://other.example/')
  await refuse()
  expect(screen.getByRole('form').textContent).toContain('https://other.example')
  expect(address().value).toBe(PAGE)

  await press('Stay')
  expect(screen.queryByRole('form')).toBeNull()
  expect(announce.mock.lastCall?.[1].question).toBeUndefined()

  await typeAddress('https://other.example/')
  await refuse()
  page.loadURL.mockClear()
  await press('Leave')
  expect(announce).toHaveBeenLastCalledWith(7, { kind: 'open', question: questions, url: 'https://other.example/' })
  expect(page.loadURL).toHaveBeenCalledExactlyOnceWith('https://other.example/')
})

it('repeats a reload as a reload, and a gesture or link of the page itself', async () => {
  const { go, page, press, refuse } = await openForm()

  await press('Reload page')
  await refuse()
  await press('Leave')
  expect(page.reloadIgnoringCache).toHaveBeenCalledTimes(2)
  go()

  await refuse({ command: undefined, link: 'https://docs.example/next' })
  // The page cannot swap the question the user is reading.
  await refuse({ command: undefined, link: 'https://evil.example/' })
  await press('Leave')
  expect(page.loadURL).toHaveBeenLastCalledWith('https://docs.example/next')
})

it('leaves Back to main, which knows the page it was for, and says so when that page is gone', async () => {
  const { page, press, refuse } = await openForm()

  await press('Back')
  expect(page.goBack).toHaveBeenCalledOnce()
  await refuse()
  await press('Leave')
  // One step back from wherever the page is by now may be another page.
  expect(page.goBack).toHaveBeenCalledOnce()
  expect(repeatStep).toHaveBeenCalledExactlyOnceWith(7, questions)
  expect($notifications.get()).toEqual([])

  repeatStep.mockResolvedValueOnce(false)
  await press('Back')
  await refuse()
  await press('Leave')
  expect($notifications.get()[0].message).toContain('no longer in this tab')
})

it.each([
  ['an address', async (form: Form) => form.typeAddress('https://other.example/')],
  ['Reload', async (form: Form) => form.press('Reload page')],
  ['Back', async (form: Form) => form.press('Back')],
  [
    'closing the tab',
    async (form: Form) => {
      form.input()
      act(() => closeRightRailTab(form.tab.id))
    }
  ]
])('keeps the question for %s while the page changes its address, and drops it with the page', async (_name, leave) => {
  const form = await openForm()

  await leave(form)
  act(() => void form.page.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: true, url: PAGE })))
  await form.refuse()
  expect(screen.queryByRole('form')).not.toBeNull()
  act(() => void form.page.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: true, url: PAGE })))
  expect(screen.queryByRole('form')).not.toBeNull()

  act(() => void form.page.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://docs.example/next' })))
  expect(screen.queryByRole('form')).toBeNull()
  expect($previewTabs.get()).toHaveLength(1)
})

it.each<[string, (form: Form) => Promise<unknown> | void]>([
  ['the user goes to another place in the page', form => form.typeAddress(`${PAGE}#end`)],
  ['the agent acts in the tab', form => act(() => noteAgentTouch(form.tab.id))]
])('drops the question about an address once %s', async (_name, newer) => {
  const form = await openForm()

  await form.typeAddress('https://other.example/')
  await form.refuse()
  expect(screen.queryByRole('form')).not.toBeNull()
  await newer(form)
  expect(screen.queryByRole('form')).toBeNull()
})

describe('a close that ends later', () => {
  it('stays in the background when a chat off screen asked for it', async () => {
    const { go, input, tab } = await openForm(false)
    const silent: boolean[] = []
    $previewTabs.set([{ ...tab, sessionId: 'hidden-chat' }])
    input()
    const stop = $previewTabs.listen(() => silent.push(isSilentPreviewTabUpdate()))

    void closeAgentPreview({ runtimeId: 'hidden-runtime', sessionId: 'hidden-chat' }, [])
    go()
    stop()
    expect($previewTabs.get()).toHaveLength(0)
    expect(silent).toEqual([true])
  })

  it('closes the tab of the profile it began in', async () => {
    const { go, input, tab } = await openForm()
    input()
    act(() => closeRightRailTab(tab.id))
    act(() => void setPreviewScope('other'))
    go()
    act(() => setPreviewScope('default'))
    expect($previewTabs.get()).toHaveLength(0)
  })
})

it('ends a Leave before the agent does anything in the tab', async () => {
  const { tab } = await openForm()

  noteAgentTouch(tab.id)
  expect(announce).toHaveBeenLastCalledWith(7, { kind: 'none' })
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
  page.reloadIgnoringCache.mockImplementation(() => void stay({ command: 'reload', question: ++questions, webContentsId: 7 }))

  let result!: Awaited<ReturnType<typeof actOnActivePreview>>
  await act(async () => {
    result = await actOnActivePreview({ kind: 'reload' })
  })
  expect(result).toEqual({ error: PAGE_STAYED, success: false })
  expect(screen.queryByRole('form')).toBeNull()

  input()
  act(() => void closeAgentPreview(tab.sessionId ?? null, []))
  await refuse()
  expect($previewTabs.get().map(({ id }) => id)).toEqual([tab.id])
  expect(screen.queryByRole('form')).toBeNull()
})
