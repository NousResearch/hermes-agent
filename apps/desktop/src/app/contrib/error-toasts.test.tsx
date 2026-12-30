import { EMPTY_PROVIDER_AUTH_HEALTH_STATE, GatewayTransportError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { NotificationStack, ToastAskButton } from '@/components/notifications'
import { $hermesQuestions, $onlyAgent } from '@/store/ask-hermes'
import { $billingBlock } from '@/store/billing-block'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { $profiles } from '@/store/profile'
import { $providerAuthHealth } from '@/store/provider-auth-health'
import { $currentProvider, $gatewayState } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import { $visitorAccess } from '@/store/visitor-access'
import { stubResizeObserver } from '@/test/jsdom'

import { AskAboutErrorButton, ErrorToasts } from './error-toasts'
import { watchTypedText } from './typed-text'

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
  $billingBlock.set(null)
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
    ['the agent is out of credits', () => $billingBlock.set({ at: 1, block: {} as never, sessionId: 's' })],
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

  it('while the machine the error came from is out of reach', () => {
    notify({ kind: 'error', message: 'It broke', owner: { connectionId: 'studio', profile: 'omar' } })
    show()
    expect(button()).toBeNull()
  })
})

describe('knows whose error it is', () => {
  const registry = (...ids: string[]) => ({ connections: ids.map(id => ({ id, kind: 'local' })), primary: ids[0] }) as never
  const agents = (...names: string[]) => names.map(name => ({ name })) as never

  afterEach(() => {
    $connectionsRegistry.set(null)
    $profiles.set([])
  })

  const raise = () => {
    render(<ErrorToasts />)
    act(() => void notifyError(new Error('It broke'), 'Could not save'))
  }

  it('with one agent on one machine', async () => {
    $connectionsRegistry.set(registry('local'))
    $profiles.set(agents('default'))
    raise()
    fireEvent.click(button()!)
    await waitFor(() =>
      expect($hermesQuestions.get()[0]?.owner).toEqual({ connectionId: 'local', profile: 'default' })
    )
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
})

describe('never costs typed text', () => {
  let stop: () => void

  beforeEach(() => {
    stop = watchTypedText()
    notifyError(new Error('It broke'), 'Could not save')
  })

  afterEach(() => stop())

  it.each([
    [
      'a dialog field',
      <div key="a" role="dialog">
        <input aria-label="field" />
      </div>,
      '#/connections'
    ],
    ['a settings field', <input aria-label="field" key="b" />, '#/settings'],
    ['a long text', <textarea aria-label="field" key="c" />, '#/settings?agentProfile=default'],
    ['a code editor', <div aria-label="field" contentEditable key="d" />, '#/connections']
  ])('while %s holds some, and is back once it is gone', async (_name, form, hash) => {
    window.location.hash = hash
    const page = render(form)
    show()
    expect(button()).not.toBeNull()

    const field = screen.getByLabelText('field')
    fireEvent.input(field, { target: field instanceof HTMLInputElement ? { value: 'mine' } : { textContent: 'mine' } })
    expect(button()).toBeNull()

    page.unmount()
    window.location.hash = '#/artifacts'
    await waitFor(() => expect(button()).not.toBeNull())
  })

  it('also after the field folds away on the same page', async () => {
    window.location.hash = '#/settings?tab=a'
    const page = render(<input aria-label="field" />)
    show()
    fireEvent.input(screen.getByLabelText('field'), { target: { value: 'mine' } })
    page.unmount()
    window.location.hash = '#/settings?tab=b'
    await new Promise(resolve => setTimeout(resolve, 700))
    expect(button()).toBeNull()
  })

  it("but not for a chat's own message box, which keeps its text", () => {
    render(<div aria-label="field" contentEditable data-slot="composer-rich-input" />)
    show()
    fireEvent.input(screen.getByLabelText('field'), { target: { textContent: 'mine' } })
    expect(button()).not.toBeNull()
  })
})
