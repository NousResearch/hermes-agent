import { useStore } from '@nanostores/react'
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
  markBrowserTabPopped,
  openPreview,
  popOutBrowserTab,
  setPreviewScope
} from '@/store/preview'

import type { PreviewLeaveEvent, PreviewNavigationNotice } from '../../../../electron/preview-guest-leave-question'
import type { PreviewPermissionEvent } from '../../../../electron/preview-guest-permissions'
import type { PreviewSignInEvent } from '../../../../electron/preview-guest-sign-in'

import { actOnActivePreview } from './preview-act'
import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initial = desktopWindow.hermesDesktop
const PAGE = 'https://docs.example/form'
const announce = vi.fn((_guest: number, _notice: PreviewNavigationNotice) => undefined)
const repeatStep = vi.fn(async () => true)
let stay!: (event: PreviewLeaveEvent) => void
let permission!: (event: PreviewPermissionEvent) => void
let signIn!: (event: PreviewSignInEvent) => void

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
    onPreviewPermission: (callback: typeof permission) => {
      permission = callback

      return () => undefined
    },
    onPreviewSignIn: (callback: typeof signIn) => {
      signIn = callback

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

/** The pane as its tile mounts it: a link opened from the app reaches it through the tab. */
function LivePane({ tabId }: { tabId: string }) {
  const tab = useStore($previewTabs).find(({ id }) => id === tabId)

  return tab ? <PreviewPane onClose={() => closeRightRailTab(tabId)} tabId={tabId} target={tab.target} /> : null
}

async function openForm(visible = true) {
  openPreview({ kind: 'url', label: '', source: PAGE, url: PAGE })
  const [tab] = $previewTabs.get()
  let rendered!: ReturnType<typeof render>

  await act(async () => {
    rendered = render(
      <PaneVisibleContext value={visible}>
        <LivePane tabId={tab.id} />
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
    act(
      () =>
        void page.dispatchEvent(
          Object.assign(new Event('did-start-navigation'), { isInPlace: false, isMainFrame: true })
        )
    )

  const input = () => page.dispatchEvent(Object.assign(new Event('ipc-message'), { channel: 'preview-user-input' }))
  /** The page objects to what was announced last, or to `details`. */
  const refuse = (details: Partial<PreviewLeaveEvent> = {}) =>
    act(async () => stay({ command: announced(), question: ++questions, webContentsId: 7, ...details }))
  /** Late enough to be meant for what is on screen. */
  const press = (name: string) =>
    act(async () => {
      const clock = vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 1_000)
      fireEvent.click(screen.getByRole('button', { name }))
      clock.mockRestore()
    })

  const address = () => screen.getAllByRole('textbox')[0] as HTMLInputElement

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
  act(
    () =>
      void form.page.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: true, url: PAGE }))
  )
  await form.refuse()
  expect(screen.queryByRole('form')).not.toBeNull()
  act(
    () =>
      void form.page.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: true, url: PAGE }))
  )
  expect(screen.queryByRole('form')).not.toBeNull()

  act(
    () => void form.page.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://docs.example/next' }))
  )
  expect(screen.queryByRole('form')).toBeNull()
  expect($previewTabs.get()).toHaveLength(1)
})

it('drops the question about an address for a newer one, and keeps it while the agent acts', async () => {
  const form = await openForm()

  await form.typeAddress('https://other.example/')
  await form.refuse()
  act(() => noteAgentTouch(form.tab.id))
  expect(screen.queryByRole('form')).not.toBeNull()
  await form.typeAddress(`${PAGE}#end`)
  expect(screen.queryByRole('form')).toBeNull()
})

it('asks before a page with unsaved text pops out, and pops it out once after Leave', async () => {
  const openBrowserWindow = vi.fn(async (_tabId: string) => ({ ok: true }))
  const previewPagesUnsaved = vi.fn(async () => true)
  Object.assign(desktopWindow.hermesDesktop!, { openBrowserWindow, previewPagesUnsaved })
  const { press, tab } = await openForm()
  const popOut = () => act(async () => popOutBrowserTab(tab.id))

  await popOut()
  expect(previewPagesUnsaved).toHaveBeenCalledWith([7], [])
  expect(screen.getByRole('form').textContent).toContain('loads again in the other window')
  await press('Stay')
  expect(openBrowserWindow).not.toHaveBeenCalled()

  await popOut()
  await press('Leave')
  expect(openBrowserWindow).toHaveBeenCalledExactlyOnceWith(tab.id)
  act(() => markBrowserTabPopped(tab.id, false))
})

it('tells main how its question about closing the window ended, also when it only went away', async () => {
  const { page, press, refuse } = await openForm()
  const end = (kind: string) => [7, { kind, question: questions }]

  await refuse({ command: 'move' })
  await press('Stay')
  expect(announce).toHaveBeenLastCalledWith(...end('none'))

  await refuse({ command: 'move' })
  act(() => void page.dispatchEvent(Object.assign(new Event('did-navigate'), { url: PAGE })))
  expect(announce).toHaveBeenLastCalledWith(...end('none'))

  await refuse({ command: 'move' })
  await press('Leave')
  expect(announce).toHaveBeenCalledWith(...end('move'))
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
  page.reloadIgnoringCache.mockImplementation(
    () => void stay({ command: 'reload', question: ++questions, webContentsId: 7 })
  )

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

it('asks again when the same link is opened again after Stay', async () => {
  const { address, page, press, refuse } = await openForm()
  const link = 'https://other.example/'
  const open = () => act(async () => openPreview({ kind: 'url', label: '', source: link, url: link }))

  for (const times of [1, 2, 3]) {
    await open()
    expect(page.loadURL).toHaveBeenCalledTimes(times)
    expect(page.loadURL).toHaveBeenLastCalledWith(link)
    await refuse()
    await press('Stay')
    expect(address().value).toBe(PAGE)
  }
})

describe('one question at a time', () => {
  const ask = {
    permission: (id = 1) =>
      act(async () =>
        permission({ inUse: [], request: { id, origin: PAGE, wants: ['camera'] }, site: '', webContentsId: 7 })
      ),
    signIn: (more: Partial<NonNullable<PreviewSignInEvent['request']>> = {}) =>
      act(async () =>
        signIn({
          request: { coversPage: false, id: 2, origin: 'https://accounts.example', popup: true, retry: false, ...more },
          webContentsId: 7
        })
      )
  }

  const shown = () =>
    ['preview-leave', 'preview-sign-in', 'preview-permission'].filter(slot =>
      window.document.querySelector(`[data-slot="${slot}"]:not([hidden])`)
    )

  it('takes the one the user caused, then the sign-in with what was typed, then the permission', async () => {
    const { press, refuse } = await openForm()
    await ask.permission()
    expect(shown()).toEqual(['preview-permission'])
    await ask.signIn()
    expect(shown()).toEqual(['preview-sign-in'])
    fireEvent.change(window.document.querySelector('input[name="password"]')!, { target: { value: 'half typed' } })

    await press('Reload page')
    await refuse()
    expect(shown()).toEqual(['preview-leave'])

    await press('Stay')
    expect(shown()).toEqual(['preview-sign-in'])
    expect(window.document.querySelector<HTMLInputElement>('input[name="password"]')!.value).toBe('half typed')
    await press('Cancel')
    expect(shown()).toEqual(['preview-permission'])
  })

  it('keeps one the agent caused behind a sign-in or certificate the user is answering', async () => {
    const { press, refuse, tab } = await openForm()
    await ask.signIn({ certificate: true })
    noteAgentTouch(tab.id)
    await refuse({ command: undefined, link: 'https://docs.example/next' })
    expect(shown()).toEqual(['preview-sign-in'])

    await press('Cancel')
    expect(shown()).toEqual(['preview-leave'])
    // It came up under a click that was meant for the one before.
    await act(async () => void fireEvent.click(screen.getByRole('button', { name: 'Leave' })))
    expect(shown()).toEqual(['preview-leave'])
    await press('Leave')
    expect(shown()).toEqual([])
  })

  it('shows the address of the page that asks to stay, not of a site waiting for a sign-in', async () => {
    const { address, press, refuse } = await openForm()
    await ask.signIn({ address: 'https://asking.example/', coversPage: true, popup: false })
    expect(address().value).toBe('https://asking.example/')

    await press('Reload page')
    await refuse()
    expect(address().value).toBe(PAGE)
    expect(shown()).toEqual(['preview-leave'])
  })
})
