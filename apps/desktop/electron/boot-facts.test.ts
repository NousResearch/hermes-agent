import assert from 'node:assert/strict'

import { test } from 'vitest'

import { BOOT_FACTS_CHANNEL, collectBootFacts, registerBootFactsIpc } from './boot-facts'

// Every window's preload used to make five blocking `sendSync` trips (one per
// fact). These tests pin the one-round-trip contract: all five values come back
// from a single handler, and the per-window sender id reaches the sources whose
// answer depends on the window route.
test('collectBootFacts returns every pre-paint payload from one call', () => {
  const sources = {
    featureFlags: (senderId: number) => ({ launchId: `window-${senderId}` }) as never,
    hud: () => ({ clientPlacement: true, nativeDrag: false }),
    localSkin: () => ({ profile: 'research', skin: { name: 'nous' } }),
    translucency: () => ({ glass: true, translucency: false }),
    uiPreferences: () => ({ exists: true, generation: 'g', revision: 3, values: { 'hermes.desktop.mode': 'dark' } })
  } as never

  const facts = collectBootFacts(sources, 42)

  assert.deepEqual(facts, {
    featureFlags: { launchId: 'window-42' },
    hud: { clientPlacement: true, nativeDrag: false },
    localSkin: { profile: 'research', skin: { name: 'nous' } },
    translucency: { glass: true, translucency: false },
    uiPreferences: { exists: true, generation: 'g', revision: 3, values: { 'hermes.desktop.mode': 'dark' } }
  })
})

test('registerBootFactsIpc answers the one channel with the whole payload', () => {
  const listeners = new Map<string, (event: { returnValue: unknown; sender: { id: number } }) => void>()

  registerBootFactsIpc(
    {
      on: (channel, listener) => {
        listeners.set(channel, listener)
      }
    },
    {
      featureFlags: () => ({ launchId: 'one' }) as never,
      hud: () => ({ nativeDrag: true }) as never,
      localSkin: senderId => (senderId === 7 ? { profile: 'seven', skin: { name: 'mono' } } : null),
      translucency: () => ({ glass: false, translucency: true }),
      uiPreferences: () => null
    }
  )

  assert.deepEqual([...listeners.keys()], [BOOT_FACTS_CHANNEL])

  const event = { returnValue: undefined as unknown, sender: { id: 7 } }

  listeners.get(BOOT_FACTS_CHANNEL)!(event)

  assert.deepEqual(event.returnValue, {
    featureFlags: { launchId: 'one' },
    hud: { nativeDrag: true },
    localSkin: { profile: 'seven', skin: { name: 'mono' } },
    translucency: { glass: false, translucency: true },
    uiPreferences: null
  })
})
