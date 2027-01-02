/**
 * The request bus as the APP wires it: the listener lives at plugin scope, so a plugin
 * that asks for Bot Mode's profile editor while the Bots pane is parked (unmounted —
 * its zone's active slot belongs to another tab) must still get the editor, and the
 * pane must open it as soon as it has a roster to resolve the name against.
 *
 * The bus's own unit tests live in `edit-profile-request.test.ts`; these drive the
 * pane, because the wiring is the half that can silently break.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { translateBotsIn } from './i18n-test-helper'

const { request, requestProfile, revealPane } = vi.hoisted(() => ({
  request: vi.fn(),
  requestProfile: vi.fn(),
  revealPane: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  // The roster's own read path: `profiles.list` on the active bot. Everything else
  // the pane might ask for in these tests is an unexpected call.
  request.mockImplementation(async (method: string) => {
    if (method === 'profiles.list') {
      return { profiles: [{ name: 'bill-burr' }, { name: 'zulu' }] }
    }

    throw new Error(`unexpected ${method}`)
  })

  return {
    ...sdk,
    host: {
      ...sdk.host,
      agents: vi.fn(async () => {
        throw new Error('no union roster')
      }),
      request,
      requestProfile,
      revealPane,
      state: {
        ...sdk.host.state,
        connectionId: atom<null | string>('local'),
        gateway: atom('open'),
        profile: atom('default')
      }
    },
    usePluginI18n: () => translateBotsIn('en')
  }
})

import { BOT_PROFILE_EDIT_PANE, requestBotProfileEditor, watchBotProfileEditRequests } from './edit-profile-request'
import { BotsPane } from './roster-pane'

const stopWatching: Array<() => void> = []

afterEach(() => {
  while (stopWatching.length) {
    stopWatching.pop()?.()
  }

  cleanup()
  vi.clearAllMocks()
})

/** Start the listener the way `register()` does. */
function watch() {
  const stop = watchBotProfileEditRequests()

  stopWatching.push(stop)

  return stop
}

function renderPane() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <BotsPane />
    </QueryClientProvider>
  )
}

const dialog = () => screen.queryByRole('dialog')

describe('opening Bot Mode’s profile editor from outside the pane', () => {
  it('opens the editor named by a request that arrives while the pane is on screen', async () => {
    watch()
    renderPane()

    await screen.findByText(/bill burr/i)

    expect(requestBotProfileEditor('bill-burr')).toBe(true)

    const open = await screen.findByRole('dialog')

    expect(open.textContent).toMatch(/bill/i)
  })

  it('reveals the Bots pane so a parked pane can answer at all', async () => {
    watch()

    requestBotProfileEditor('bill-burr')

    expect(revealPane).toHaveBeenCalledWith(BOT_PROFILE_EDIT_PANE)
  })

  it('opens it for a request that landed while the pane was parked, as soon as it mounts', async () => {
    watch()

    // No pane mounted: exactly the state of a request from another plugin's surface.
    requestBotProfileEditor('zulu')

    renderPane()

    const open = await screen.findByRole('dialog')

    expect(open.textContent).toMatch(/zulu/i)
  })

  it('opens nothing for a name the roster does not hold, and forgets the request', async () => {
    watch()
    renderPane()

    await screen.findByText(/bill burr/i)

    requestBotProfileEditor('ghost-bot')

    await waitFor(() => expect(dialog()).toBeNull())
    // The wish was consumed — a later roster poll must not pop the dialog open.
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(dialog()).toBeNull()
  })
})
