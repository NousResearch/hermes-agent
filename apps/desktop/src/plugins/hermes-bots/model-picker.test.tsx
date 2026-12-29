/**
 * The bot's model field opens the composer's own catalog menu. Exercised
 * through the real `ModelCatalogMenu`, because the shared menu IS the feature:
 * only configured providers, with search, staged into the dialog's form.
 *
 * Also pinned: the catalog read rides the BOT's own route, and a wedged bot
 * socket (#95279) ends in an error rather than endless loading rows.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'
import { ModelPicker } from './model-picker'
import type { RosterRow } from './types'

const { hostMock } = vi.hoisted(() => ({
  hostMock: { request: vi.fn(), requestProfile: vi.fn() }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const sdk = await vi.importActual<typeof HermesSdk>('@hermes/plugin-sdk')

  return { ...sdk, host: { ...sdk.host, ...hostMock }, usePluginI18n: () => translateBots }
})

const CATALOG = {
  providers: [
    { models: ['claude-sonnet-5-5', 'claude-opus-5-5'], name: 'Claude Code', slug: 'claude-code' },
    { models: ['glm-5'], name: 'OpenCode Go', slug: 'opencode-go' }
  ]
}

const localBot = { name: 'scout' } as RosterRow

const remoteBot = {
  connectionId: 'remote-a',
  name: 'scout',
  remoteSource: true,
  route: { connectionId: 'remote-a', mode: 'remote', profile: 'scout', targetProfile: 'backend-scout' },
  sourceScoped: true
} as RosterRow

const onChange = vi.fn()

function mount(
  bot: RosterRow,
  initial = { model: '', provider: '' },
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
) {
  function Form() {
    const [value, setValue] = useState(initial)

    return (
      <ModelPicker
        bot={bot}
        onChange={next => {
          onChange(next)
          setValue(next)
        }}
        value={value}
      />
    )
  }

  return render(
    <QueryClientProvider client={client}>
      <Form />
    </QueryClientProvider>
  )
}

const openMenu = () => fireEvent.keyDown(screen.getByRole('button'), { key: 'Enter' })

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

beforeEach(() => {
  hostMock.request.mockResolvedValue(CATALOG)
  hostMock.requestProfile.mockResolvedValue(CATALOG)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe('picking a model', () => {
  it('filters by search and stages provider and model together', async () => {
    mount(localBot)
    openMenu()
    await screen.findByText(/sonnet/i)

    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'glm' } })
    await waitFor(() => expect(screen.queryByText(/sonnet/i)).toBeNull())
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' })

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ model: 'glm-5', provider: 'opencode-go' }))
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(screen.getByRole('button').textContent).toContain('opencode-go: glm-5')
  })

  it('picks on click, with no options submenu to open', async () => {
    mount(localBot)
    openMenu()

    const row = (await screen.findByText(/opus/i)).closest('[role="menuitem"]')!

    expect(row.getAttribute('aria-haspopup')).toBeNull()
    fireEvent.click(row)

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ model: 'claude-opus-5-5', provider: 'claude-code' }))
    expect(onChange).toHaveBeenCalledTimes(1)
  })

  it('shift-click stars a row without picking it or closing the menu', async () => {
    mount(localBot)
    openMenu()
    fireEvent.click((await screen.findByText(/opus/i)).closest('[role="menuitem"]')!, { shiftKey: true })

    expect(onChange).not.toHaveBeenCalled()
    expect(screen.getByRole('menu')).toBeTruthy()
  })

  it('goes back to inheriting', async () => {
    mount(localBot, { model: 'glm-5', provider: 'opencode-go' })
    openMenu()
    fireEvent.click(await screen.findByRole('menuitem', { name: /inherit/i }))

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ model: '', provider: '' }))
  })
})

describe('the catalog read', () => {
  it("asks for the bot profile's configured providers only", async () => {
    mount(localBot)
    expect(hostMock.request).not.toHaveBeenCalled()
    openMenu()

    await waitFor(() =>
      expect(hostMock.request).toHaveBeenCalledWith('model.options', { explicit_only: true, profile: 'scout' })
    )
  })

  it("rides a remote bot's own route", async () => {
    mount(remoteBot)
    openMenu()

    await waitFor(() =>
      expect(hostMock.requestProfile).toHaveBeenCalledWith(remoteBot.route, 'model.options', {
        explicit_only: true,
        profile: 'backend-scout'
      })
    )
    expect(hostMock.request).not.toHaveBeenCalled()
  })

  it('never dispatches for a row whose connection was removed', async () => {
    mount({ name: 'ghost', remoteSource: true } as RosterRow)
    openMenu()

    expect(await screen.findByText(/no connection owner/i)).toBeTruthy()
    expect(hostMock.request).not.toHaveBeenCalled()
    expect(hostMock.requestProfile).not.toHaveBeenCalled()
  })

  it('reports a gateway that never answers', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    hostMock.requestProfile.mockReturnValue(new Promise(() => undefined))
    // The app's client keeps React Query's default retries: the picker must
    // turn them off itself, or the error waits for every attempt.
    mount(remoteBot, undefined, new QueryClient({ defaultOptions: { queries: { staleTime: 60_000 } } }))
    openMenu()
    await vi.advanceTimersByTimeAsync(25_000)

    expect(await screen.findByText(/did not answer/i)).toBeTruthy()
    expect(hostMock.requestProfile).toHaveBeenCalledTimes(1)
  })
})

// The shared menu folds `x-fast` into the `x` row. A profile stores a plain
// model id, so the fast id must stay reachable from that row's Fast switch.
describe('a model with a -fast sibling', () => {
  const FAST_CATALOG = { providers: [{ models: ['grok-4', 'grok-4-fast'], name: 'xAI', slug: 'xai' }] }

  // The menu opens with the current pick already keyboard-selected; with no
  // pick, the first ArrowDown selects the Grok row.
  const openFastSwitch = async ({ picked = false } = {}) => {
    openMenu()
    await screen.findByRole('menuitem', { name: /grok 4/i })

    const input = screen.getByRole('textbox')

    if (!picked) {
      fireEvent.keyDown(input, { key: 'ArrowDown' })
    }

    fireEvent.keyDown(input, { key: 'ArrowRight' })

    return screen.findByRole('switch', { name: 'Fast' })
  }

  beforeEach(() => {
    hostMock.request.mockResolvedValue(FAST_CATALOG)
    hostMock.requestProfile.mockResolvedValue(FAST_CATALOG)
  })

  it('lists the pair once and picks the fast id from the Fast switch', async () => {
    mount(localBot)
    const toggle = await openFastSwitch()

    expect(screen.getAllByRole('menuitem', { name: /grok/i })).toHaveLength(1)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    fireEvent.click(toggle)

    expect(onChange).toHaveBeenLastCalledWith({ model: 'grok-4-fast', provider: 'xai' })
  })

  it('shows an agent on the fast id as Fast on, and switches it back to the base id', async () => {
    mount(localBot, { model: 'grok-4-fast', provider: 'xai' })
    const toggle = await openFastSwitch({ picked: true })

    expect(toggle.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(toggle)

    expect(onChange).toHaveBeenLastCalledWith({ model: 'grok-4', provider: 'xai' })
  })

  it('offers no Ultrafast switch, since a profile cannot store a speed setting', async () => {
    const withUltrafast = {
      providers: [{ ...FAST_CATALOG.providers[0], capabilities: { 'grok-4': { fast: true, ultrafast: true } } }]
    }

    hostMock.request.mockResolvedValue(withUltrafast)
    hostMock.requestProfile.mockResolvedValue(withUltrafast)
    mount(localBot)
    await openFastSwitch()

    expect(screen.queryByRole('switch', { name: 'Ultrafast' })).toBeNull()
  })
})

describe('a pair the catalog does not list', () => {
  it('still reads on the trigger, and can be typed by hand', async () => {
    mount(localBot, { model: 'custom-model', provider: 'my-router' })
    expect(screen.getByRole('button').textContent).toContain('my-router: custom-model')

    openMenu()
    fireEvent.click(await screen.findByRole('menuitem', { name: /enter manually/i }))

    fireEvent.change(await screen.findByDisplayValue('custom-model'), { target: { value: 'other-model' } })
    expect(onChange).toHaveBeenCalledWith({ model: 'other-model', provider: 'my-router' })
  })
})
