import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { GatewayServiceStatus, HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { $connection } from '@/store/session'

import {
  GatewayAutostartCheckbox,
  isLocalGatewayTarget,
  shouldOfferGatewayAutostart,
  useGatewayAutostartOffer
} from './gateway-autostart-offer'

const errors = vi.hoisted(() => vi.fn())
vi.mock('@/store/notifications', () => ({ notifyError: errors }))

const original = window.hermesDesktop
const copy = en.gatewayAutostart

const status = (overrides: Partial<GatewayServiceStatus> = {}): GatewayServiceStatus => ({
  available: true,
  backend: 'launchd',
  installed: false,
  choice: null,
  managed: false,
  reason: null,
  ...overrides
})

function bridge(initial: GatewayServiceStatus) {
  const api = {
    get: vi.fn(async () => initial),
    set: vi.fn(async (enabled: boolean) => status({ installed: enabled, choice: enabled ? 'install' : 'decline' })),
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
  vi.clearAllMocks()
})

test('offers a pre-checked choice on a first decision and installs on finish', async () => {
  const api = bridge(status())
  render(<Harness />)

  const box = await screen.findByRole('checkbox', { name: copy.title })
  expect(box.getAttribute('aria-checked')).toBe('true')
  expect(screen.getByText(copy.description)).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(true))
  expect(finished).toHaveBeenCalledTimes(1)
})

test('an unchecked box records the decline on finish', async () => {
  const api = bridge(status())
  render(<Harness />)

  fireEvent.click(await screen.findByRole('checkbox', { name: copy.title }))
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))

  await waitFor(() => expect(api.set).toHaveBeenCalledWith(false))
})

test.each([
  ['already installed', status({ installed: true })],
  ['choice already recorded', status({ choice: 'decline' })],
  ['unavailable here', status({ available: false, reason: 'container' })]
])('never asks or overwrites when %s', async (_label, initial) => {
  const api = bridge(initial)
  render(<Harness />)

  await waitFor(() => expect(api.get).toHaveBeenCalled())
  await act(async () => undefined)
  expect(screen.queryByRole('checkbox')).toBeNull()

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

  await screen.findByRole('checkbox', { name: copy.title })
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
  expect(await screen.findByRole('checkbox', { name: copy.title })).toBeTruthy()

  act(() => {
    listener?.(status({ installed: false, choice: 'decline' }))
  })

  await waitFor(() => expect(screen.queryByRole('checkbox', { name: copy.title })).toBeNull())
  fireEvent.click(screen.getByRole('button', { name: 'Finish' }))
  expect(api.set).not.toHaveBeenCalled()
})
