import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { GatewayServiceStatus, HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { resolveTranslations } from '@/i18n/registry'
import { isLocalGatewayTarget, shouldOfferGatewayAutostart } from '@/lib/gateway-autostart'
import { resetGatewayAutostartOffer } from '@/store/gateway-autostart'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { GatewayAutostartCheckbox, GatewayAutostartInfo, useGatewayAutostartOffer } from './gateway-autostart-offer'

const errors = vi.hoisted(() => vi.fn())
vi.mock('@/store/notifications', () => ({ notifyError: errors }))

const original = window.hermesDesktop
const copy = en.gatewayAutostart

const status = (overrides: Partial<GatewayServiceStatus> = {}): GatewayServiceStatus => ({
  available: true,
  backend: 'launchd',
  installed: false,
  enabled: false,
  choice: null,
  managed: false,
  reason: null,
  ...overrides
})

function bridge(initial: GatewayServiceStatus) {
  const api = {
    get: vi.fn(async () => initial),
    set: vi.fn(async (enabled: boolean) =>
      status({ installed: enabled, enabled, choice: enabled ? 'install' : 'decline' })
    ),
    onChanged: vi.fn(() => () => undefined)
  }

  window.hermesDesktop = { ...original, gatewayService: api }

  return api
}

let finished = vi.fn()

/** The shape both onboarding surfaces use: checkbox while offered, apply then finish. */
function Harness({ connectionId }: { connectionId?: string }) {
  const offer = useGatewayAutostartOffer(connectionId)

  return (
    <>
      {offer.offered && <GatewayAutostartCheckbox checked={offer.keepRunning} onChange={offer.setKeepRunning} />}
      <button
        onClick={() => {
          void offer.apply()
          finished()
        }}
        type="button"
      >
        Finish
      </button>
    </>
  )
}

beforeEach(() => {
  finished = vi.fn()
  $connection.set({ mode: 'local', connectionId: 'local' } as HermesConnection)
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = original
  $connection.set(null)
  resetGatewayAutostartOffer()
  vi.clearAllMocks()
})

test('offers a pre-checked choice on a first decision and installs on finish', async () => {
  const api = bridge(status())
  render(<Harness />)

  const box = await screen.findByRole('switch', { name: copy.title })
  expect(box.getAttribute('aria-checked')).toBe('true')
  // One line plus an ⓘ: the why is the switch's description (the tooltip text), never a visible caption.
  expect(screen.getByRole('button', { name: copy.infoLabel })).toBeTruthy()
  expect(screen.getByText(`${copy.tooltip} ${copy.changeLater}`).id).toBe(box.getAttribute('aria-describedby'))

  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(true))
  expect(finished).toHaveBeenCalledTimes(1)
})

test('an unchecked box records the decline on finish', async () => {
  const api = bridge(status())
  render(<Harness />)

  fireEvent.click(await screen.findByRole('switch', { name: copy.title }))
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(false))
})

test.each([
  ['already installed', status({ installed: true })],
  ['already enabled', status({ installed: true, enabled: true })],
  ['choice already recorded', status({ choice: 'decline' })],
  ['unavailable here', status({ available: false, reason: 'container' })]
])('never asks or overwrites when %s', async (_label, initial) => {
  const api = bridge(initial)
  render(<Harness />)

  await waitFor(() => expect(api.get).toHaveBeenCalled())
  await act(async () => undefined)
  expect(screen.queryByRole('switch')).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  await act(async () => undefined)
  expect(api.set).not.toHaveBeenCalled()
  expect(finished).toHaveBeenCalledTimes(1)
})

test('a remote or other-connection target never queries the local service', async () => {
  const api = bridge(status())
  $connection.set({ mode: 'remote', connectionId: 'cloud' } as HermesConnection)
  const view = render(<Harness />)

  await act(async () => undefined)
  expect(api.get).not.toHaveBeenCalled()
  view.unmount()

  $connection.set({ mode: 'local', connectionId: 'local' } as HermesConnection)
  render(<Harness connectionId="ssh-box" />)
  await act(async () => undefined)
  expect(api.get).not.toHaveBeenCalled()
})

test('a failed apply warns without blocking onboarding', async () => {
  const api = bridge(status())
  api.set.mockRejectedValueOnce(new Error('App execution alias is turned off'))
  render(<Harness />)

  await screen.findByRole('switch', { name: copy.title })
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))

  expect(finished).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(errors).toHaveBeenCalledWith(expect.any(Error), copy.applyFailed))
})

test('local-target and offer predicates fail closed', () => {
  expect(isLocalGatewayTarget(null)).toBe(false)
  expect(isLocalGatewayTarget({ mode: 'remote' })).toBe(false)
  expect(isLocalGatewayTarget({ mode: 'local' })).toBe(true)
  expect(isLocalGatewayTarget({ mode: 'local', connectionId: 'a' }, 'b')).toBe(false)
  expect(shouldOfferGatewayAutostart(null)).toBe(false)
  expect(shouldOfferGatewayAutostart(status())).toBe(true)
  expect(shouldOfferGatewayAutostart(status({ enabled: true }))).toBe(false)
})

test('hides the offer immediately when onChanged reports a settled choice from another screen', async () => {
  let listener: ((next: GatewayServiceStatus) => void) | undefined
  const api = {
    get: vi.fn(async () => status()),
    set: vi.fn(async () => status({ installed: false, choice: 'decline' })),
    onChanged: vi.fn((cb: (next: GatewayServiceStatus) => void) => {
      listener = cb

      return () => {
        listener = undefined
      }
    })
  }
  window.hermesDesktop = { ...original, gatewayService: api }

  render(<Harness />)
  expect(await screen.findByRole('switch', { name: copy.title })).toBeTruthy()

  act(() => {
    listener?.(status({ installed: false, choice: 'decline' }))
  })

  await waitFor(() => expect(screen.queryByRole('switch', { name: copy.title })).toBeNull())
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  expect(api.set).not.toHaveBeenCalled()
})

/** A bridge whose reads settle by hand and whose onChanged listeners the test can fire. */
function controlledBridge() {
  const reads: Array<(next: GatewayServiceStatus) => void> = []
  const listeners = new Set<(next: GatewayServiceStatus) => void>()

  const api = {
    get: vi.fn(() => new Promise<GatewayServiceStatus>(resolve => reads.push(resolve))),
    set: vi.fn(async (enabled: boolean) =>
      status({ installed: enabled, enabled, choice: enabled ? 'install' : 'decline' })
    ),
    onChanged: vi.fn((listener: (next: GatewayServiceStatus) => void) => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    })
  }

  window.hermesDesktop = { ...original, gatewayService: api }

  return { api, emit: (next: GatewayServiceStatus) => listeners.forEach(listener => listener(next)), reads }
}

test('an unchecked choice survives a switch to another onboarding panel', async () => {
  const api = bridge(status())
  const first = render(<Harness />)

  fireEvent.click(await screen.findByRole('switch', { name: copy.title }))
  first.unmount()

  render(<Harness />)
  const box = await screen.findByRole('switch', { name: copy.title })
  expect(box.getAttribute('aria-checked')).toBe('false')

  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  await waitFor(() => expect(api.set).toHaveBeenCalledWith(false))
  expect(api.set).toHaveBeenCalledTimes(1)
})

test('finishing before the offer renders installs nothing, even after the slow read resolves', async () => {
  const { api, reads } = controlledBridge()
  render(<Harness />)

  await waitFor(() => expect(reads).toHaveLength(1))
  expect(screen.queryByRole('switch', { name: copy.title })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  expect(finished).toHaveBeenCalledTimes(1)

  await act(async () => reads[0](status()))
  await act(async () => undefined)
  expect(api.set).not.toHaveBeenCalled()
  // The offer is still open for the next completion: nothing was settled on the user's behalf.
  expect(await screen.findByRole('switch', { name: copy.title })).toBeTruthy()
})

test('two panels attaching while the first read is in flight share one get()', async () => {
  const { api, reads } = controlledBridge()
  render(
    <>
      <Harness />
      <Harness />
    </>
  )

  await waitFor(() => expect(reads).toHaveLength(1))
  await act(async () => undefined)
  expect(api.get).toHaveBeenCalledTimes(1)

  await act(async () => reads[0](status()))
  expect(await screen.findAllByRole('switch', { name: copy.title })).toHaveLength(2)
  expect(api.get).toHaveBeenCalledTimes(1)
})

test('a late status read never reopens a choice a newer onChanged settled', async () => {
  const { api, emit, reads } = controlledBridge()
  render(<Harness />)

  await waitFor(() => expect(reads).toHaveLength(1))
  act(() => emit(status({ choice: 'decline' })))
  await act(async () => reads[0](status()))

  expect(screen.queryByRole('switch', { name: copy.title })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  await act(async () => undefined)
  expect(api.set).not.toHaveBeenCalled()
})

/** Hover the ⓘ until Radix mounts its tip, and return the tip's content element. */
async function openInfoTip() {
  const info = screen.getByRole('button', { name: copy.infoLabel })
  fireEvent.pointerMove(info, { pointerType: 'mouse' })

  return waitFor(() => {
    const content = info.ownerDocument.body.querySelector('[data-slot="tooltip-content"]')
    expect(content).toBeTruthy()

    return content as HTMLElement
  })
}

test('the onboarding ⓘ tip renders above the onboarding surface', async () => {
  render(<GatewayAutostartCheckbox checked onChange={() => undefined} />)

  expect((await openInfoTip()).className).toContain('z-(--z-onboarding-popover)')
})

test('the Settings ⓘ tip keeps the ordinary over-modal layer', async () => {
  render(<GatewayAutostartInfo text={copy.tooltip} />)

  const content = await openInfoTip()
  expect(content.className).toContain('z-(--z-over-modal)')
  expect(content.className).not.toContain('z-(--z-onboarding-popover)')
})

test.each([
  ['classic', false, 'You can change this anytime in Settings → Gateway.'],
  ['redesigned', true, 'You can change this anytime in Settings → System → Startup.']
])('the %s shell names its own Settings path through the catalog alone', async (_shell, portal, changeLater) => {
  const previous = $shellChoice.get()
  $shellChoice.set(portal)

  try {
    bridge(status())
    render(
      <I18nProvider configClient={null}>
        <Harness />
      </I18nProvider>
    )

    const box = await screen.findByRole('switch', { name: copy.title })
    expect(box.ownerDocument.getElementById(box.getAttribute('aria-describedby') ?? '')?.textContent).toBe(
      `${copy.tooltip} ${changeLater}`
    )
  } finally {
    $shellChoice.set(previous)
  }
})

test('one changeLater key: the base catalog names the classic page and the redesign overlay its own', () => {
  expect(resolveTranslations('en', 'classic').gatewayAutostart.changeLater).toBe(
    'You can change this anytime in Settings → Gateway.'
  )
  expect(resolveTranslations('en', 'redesign').gatewayAutostart.changeLater).toBe(
    'You can change this anytime in Settings → System → Startup.'
  )
})
