import {
  applyProviderAuthEvent,
  EMPTY_PROVIDER_AUTH_HEALTH_STATE,
  GatewayTransportError,
  hydrateProviderAuthState
} from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { NotificationStack, ToastAskButton } from '@/components/notifications'
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Sheet, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $hermesQuestions, $onlyAgent } from '@/store/ask-hermes'
import { $billingBlocks, setBillingBlock } from '@/store/billing-block'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { $profiles } from '@/store/profile'
import { $profileRemoteOverrides } from '@/store/profile-remote-override'
import { $providerAuthHealth } from '@/store/provider-auth-health'
import { $connection, $currentProvider, $gatewayState } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { $visitorAccess } from '@/store/visitor-access'
import { stubResizeObserver } from '@/test/jsdom'

import { ComboboxInput } from '../settings/combobox-input'

import { AskAboutErrorButton, ErrorToasts } from './error-toasts'
import { watchTypedText } from './typed-text'

vi.mock('@/lib/platform', async original => {
  const actual = await original<{ isBrowserHostedDesktop: () => boolean }>()

  return { ...actual, isBrowserHostedDesktop: vi.fn(actual.isBrowserHostedDesktop) }
})

const here = { connectionId: null, profile: 'default' }
const ready = $desktopOnboarding.get()
const access = $visitorAccess.get()

const show = () =>
  render(
    <ToastAskButton value={AskAboutErrorButton}>
      <NotificationStack />
    </ToastAskButton>
  )

const button = () => screen.queryByRole('button', { name: 'Ask Hermes' })

beforeAll(stubResizeObserver)

beforeEach(() => {
  setPortalPreferred(true)
  $onlyAgent.set(here)
  $gatewayState.set('open')
  $desktopOnboarding.set({ ...ready, configured: true })
  window.location.hash = '#/settings?tab=config:voice'
})

afterEach(() => {
  cleanup()
  clearNotifications()
  $hermesQuestions.set([])
  $billingBlocks.set({})
  $providerAuthHealth.set(EMPTY_PROVIDER_AUTH_HEALTH_STATE)
  $visitorAccess.set(access)
  $desktopOnboarding.set(ready)
  window.location.hash = ''
})

it('hands the error to a new chat as an unsent message, for the agent and page it came up on', async () => {
  notifyError(new Error('EACCES: /home/omar/x'), 'Could not save settings')
  show()

  // The person moves on before pressing it.
  window.location.hash = '#/artifacts'
  fireEvent.click(button()!)

  await waitFor(() => expect($hermesQuestions.get()).toHaveLength(1))
  const question = $hermesQuestions.get()[0]!
  expect(question).toMatchObject({ owner: here, unsent: true })
  expect(question.text).toMatch(/What failed: Could not save settings\nWhere I was: Settings › Voice/)
  expect(question.text).toContain('> EACCES: ~/x')
})

it('closes the dialog and the sheet it came up over before the chat opens', async () => {
  notifyError(new Error('It broke'), 'Could not save')
  show()
  const page = render(
    <Sheet defaultOpen>
      <SheetContent aria-describedby={undefined}>
        <SheetTitle>Agent</SheetTitle>
        <Dialog defaultOpen>
          <DialogContent aria-describedby={undefined}>
            <DialogTitle>Name</DialogTitle>
          </DialogContent>
        </Dialog>
      </SheetContent>
    </Sheet>
  )
  const open = () => page.baseElement.querySelectorAll('[role=dialog]').length
  expect(open()).toBe(2)
  let left = -1
  const stop = $hermesQuestions.listen(() => (left = open()))

  fireEvent.click(button()!)
  await waitFor(() => expect($hermesQuestions.get()).toHaveLength(1))
  stop()
  expect(left).toBe(0)
})

it('goes to the machine that reported the error when that is known', async () => {
  notify({ kind: 'error', message: 'It broke', owner: { connectionId: 'local', profile: 'ops' } })
  show()
  fireEvent.click(button()!)
  await waitFor(() => expect($hermesQuestions.get()[0]?.owner).toEqual({ connectionId: 'local', profile: 'ops' }))
})

describe('stays away when it cannot help', () => {
  const retry = { label: 'Retry', onClick: vi.fn() }

  it.each<[string, () => unknown]>([
    ['a confirmation', () => notify({ kind: 'success', message: 'Saved' })],
    ['a warning', () => notify({ kind: 'warning', message: 'Check this' })],
    ['an error with a button', () => notifyError(new Error('It broke'), 'Failed', { action: retry })],
    [
      'an error with only a second button',
      () => notify({ kind: 'error', message: 'It broke', secondaryAction: retry })
    ],
    ['a dropped connection', () => notifyError(new GatewayTransportError('disconnected', 'gone'), 'Failed')],
    ['a dropped connection in plain words', () => notify({ kind: 'error', message: 'WebSocket closed' })],
    ['a payment refusal', () => notifyError(new Error('402: {"detail":"x"}'), 'Failed')],
    ['a sign-in refusal', () => notifyError({ message: 'x', needsOauthLogin: true }, 'Failed')],
    ['a missing model', () => notify({ kind: 'error', message: 'No LLM provider configured' })],
    ['a chat that could not be opened', () => notifyError(new Error('It broke'), 'No chat', { askHermes: false })]
  ])('%s', (_name, raise) => {
    raise()
    show()
    expect(button()).toBeNull()
  })

  it.each<[string, () => void]>([
    ['the connection is down', () => $gatewayState.set('closed')],
    ['the agent is out of credits', () => void setBillingBlock('s', { provider: 'nous' } as never)],
    [
      "the agent's sign-in has expired",
      () => {
        const entry = { connectionId: '', profile: 'default', provider: $currentProvider.get(), status: 'stale' }
        $providerAuthHealth.set({ ...EMPTY_PROVIDER_AUTH_HEALTH_STATE, entries: { x: entry as never } })
      }
    ],
    ['no model is connected', () => $desktopOnboarding.set({ ...ready, configured: false })],
    ['the visitor has to sign up', () => $visitorAccess.set({ kind: 'sign_up_required' } as never)],
    ['the shell is the classic one', () => setPortalPreferred(false)]
  ])('while %s', (_name, change) => {
    notifyError(new Error('It broke'), 'Failed')
    show()
    expect(button()).not.toBeNull()
    act(change)
    expect(button()).toBeNull()
  })

  it('hides Ask Hermes only for the agent borrowing the expired login on this machine', () => {
    const owner = { connectionId: 'local', profile: 'work' }
    const stale = { checked_at: 1, cli_command: '', provider: 'nous', provider_label: 'Nous Portal', status: 'stale' }
    const original = $currentProvider.get()
    const hydrate = (profile: string, machine: string) => {
      act(() => $providerAuthHealth.set(hydrateProviderAuthState($providerAuthHealth.get(), [stale], profile, machine)))
    }
    try {
      $currentProvider.set('nous')
      notify({ kind: 'error', message: 'It broke', owner })
      show()
      hydrate('work', 'studio')
      hydrate('other', 'local')
      expect(button()).not.toBeNull()
      hydrate('work', 'local')
      expect(button()).toBeNull()
      const own = { ...stale, profile: 'work', status: 'healthy' }
      act(() => $providerAuthHealth.set(applyProviderAuthEvent($providerAuthHealth.get(), own, 'local').state))
      expect(button()).not.toBeNull()
      act(() => $providerAuthHealth.set(hydrateProviderAuthState($providerAuthHealth.get(), [], 'work', 'local')))
      expect(button()).not.toBeNull()
    } finally {
      act(() => $currentProvider.set(original))
    }
  })

  it('but not while only another agent, or the same name on another machine, is out of credits', () => {
    notifyError(new Error('It broke'), 'Failed')
    show()
    act(() => {
      setBillingBlock('s', { provider: 'nous' } as never, { profile: 'scout' })
      setBillingBlock('t', { provider: 'nous' } as never, { connectionId: 'studio' })
    })
    expect(button()).not.toBeNull()
  })

  it('while the machine the error came from is out of reach', () => {
    notify({ kind: 'error', message: 'It broke', owner: { connectionId: 'studio', profile: 'omar' } })
    show()
    expect(button()).toBeNull()
  })
})

describe('knows whose error it is', () => {
  const registry = (...ids: string[]) =>
    ({ connections: ids.map(id => ({ id, kind: 'local' })), primary: ids[0] }) as never
  const agents = (...names: string[]) => names.map(name => ({ name })) as never

  afterEach(() => {
    $connectionsRegistry.set(null)
    $profiles.set([])
    $connection.set(null)
    $profileRemoteOverrides.set({})
  })

  beforeEach(() => $connection.set({ mode: 'local', source: 'local' } as never))

  const raise = () => {
    render(<ErrorToasts />)
    act(() => void notifyError(new Error('It broke'), 'Could not save'))
  }

  it('with one agent on one machine', async () => {
    $connectionsRegistry.set(registry('local'))
    $profiles.set(agents('default'))
    raise()
    fireEvent.click(button()!)
    await waitFor(() => expect($hermesQuestions.get()[0]?.owner).toEqual({ connectionId: 'local', profile: 'default' }))
  })

  it.each([
    ['two agents', registry('local'), agents('default', 'scout')],
    ['two machines', registry('local', 'studio'), agents('default')],
    ['agents still loading', registry('local'), agents()],
    ['machines still loading', null, agents('default')]
  ])('and never guesses with %s', (_name, machines, profiles) => {
    $connectionsRegistry.set(machines)
    $profiles.set(profiles)
    raise()
    expect(button()).toBeNull()
  })

  it.each<[string, () => void]>([
    ['HERMES_DESKTOP_REMOTE_URL', () => $connection.set({ mode: 'remote', source: 'env' } as never)],
    ["a profile's own remote", () => $connection.set({ mode: 'remote', source: 'profile' } as never)],
    [
      "a profile's own remote the window is not on yet",
      () => $profileRemoteOverrides.set({ default: { host: 'far', url: 'https://far' } })
    ],
    ['a remote that is not saved', () => $connection.set({ mode: 'remote', source: 'settings' } as never)],
    ['no connection yet', () => $connection.set(null)]
  ])('and never takes %s for the saved machine', (_name, change) => {
    $connectionsRegistry.set(registry('local'))
    change()
    // Another machine empties the list; its agents load after it.
    $profiles.set(agents('default'))
    raise()
    expect(button()).toBeNull()
  })

  it('in a browser, where the serving gateway is the only machine', () => {
    vi.mocked(isBrowserHostedDesktop).mockReturnValue(true)
    $connectionsRegistry.set(registry('local'))
    $connection.set({ mode: 'remote', source: 'settings' } as never)
    $profiles.set(agents('default'))
    raise()
    vi.mocked(isBrowserHostedDesktop).mockReset()
    expect(button()).not.toBeNull()
  })
})

describe('never costs typed text', () => {
  let stop: () => void

  beforeEach(() => {
    stop = watchTypedText()
    notifyError(new Error('It broke'), 'Could not save')
  })

  afterEach(() => stop())

  const settle = () => new Promise(resolve => setTimeout(resolve, 700))

  // Focus is all it takes, so no way of editing after it (typing, Tab, undo, a picked suggestion) can be missed.
  it.each([
    ['a settings field', <input aria-label="field" key="a" />],
    ['a long text', <textarea aria-label="field" key="b" />],
    ['a code editor', <div aria-label="field" contentEditable key="c" suppressContentEditableWarning tabIndex={0} />]
  ])('from the moment %s has focus until its page is left, also after it folds away', async (_name, form) => {
    const page = render(form)
    show()
    expect(button()).not.toBeNull()

    act(() => screen.getByLabelText('field').focus())
    expect(button()).toBeNull()

    page.unmount()
    window.location.hash = '#/settings?tab=b'
    await act(settle)
    expect(button()).toBeNull()

    window.location.hash = '#/artifacts'
    await waitFor(() => expect(button()).not.toBeNull())
  })

  const options = ['model-a', 'model-b']

  const model = () => {
    const Field = () => {
      const [value, setValue] = useState('model-a')

      return <ComboboxInput aria-label="field" onChange={setValue} options={options} value={value} />
    }

    render(<Field />)
    show()
    const field = screen.getByLabelText<HTMLInputElement>('field')
    act(() => field.focus())

    return field
  }

  it('after a suggestion is picked with the mouse', async () => {
    const field = model()
    fireEvent.click(await screen.findByRole('option', { name: 'model-b' }))
    await act(settle)
    expect(field.value).toBe('model-b')
    expect(button()).toBeNull()
  })

  it('after the field is cleared', async () => {
    const field = model()
    fireEvent.change(field, { target: { value: '' } })
    await act(settle)
    expect(button()).toBeNull()
  })

  it.each(['Escape', 'Tab'])('after the suggestion list closes with %s', async key => {
    const field = model()
    fireEvent.change(field, { target: { value: 'model' } })
    fireEvent.keyDown(field, { key })
    await act(settle)
    expect(screen.queryByRole('option')).toBeNull()
    expect(button()).toBeNull()
  })

  it('in a chat, until the field and any dialog are gone', async () => {
    window.location.hash = '#/'
    const dialog = render(<div role="dialog" />)
    const page = render(<input aria-label="field" />)
    show()
    act(() => screen.getByLabelText('field').focus())
    page.unmount()
    await act(settle)
    expect(button()).toBeNull()

    dialog.unmount()
    await waitFor(() => expect(button()).not.toBeNull())
  })

  it('and stays for a switch, a menu, a terminal and the message box of a chat', () => {
    render(
      <>
        <button aria-label="a switch" role="switch" />
        <button aria-label="a menu" role="combobox" />
        <input aria-label="a checkbox" type="checkbox" />
        <div className="xterm">
          <textarea aria-label="a terminal" />
        </div>
        <div
          aria-label="a message box"
          contentEditable
          data-slot="composer-rich-input"
          suppressContentEditableWarning
          tabIndex={0}
        />
      </>
    )
    show()

    for (const name of ['a switch', 'a menu', 'a checkbox', 'a terminal', 'a message box']) {
      act(() => screen.getByLabelText(name).focus())
      expect(button(), name).not.toBeNull()
    }
  })
})
