// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { bootRenderer } from '@/lib/ui-preferences/boot'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { peekBootConfig, takeBootConfig } from './boot-language'

afterEach(() => {
  clearWebappSession()
  vi.unstubAllGlobals()
})

// A read that waits for the app is what put a French Webapp's words behind a second round trip.
it('asks for the saved language alongside the preferences, before the app loads', async () => {
  seedWebappSession('webapp-token')
  let answerPreferences = () => {}
  const asked: string[] = []

  vi.stubGlobal('fetch', async (input: URL) => {
    asked.push(input.pathname)

    if (input.pathname === '/api/ui-preferences') {
      await new Promise<void>(resolve => {
        answerPreferences = resolve
      })

      return new Response(JSON.stringify({ exists: false, revision: 0, values: {} }))
    }

    return new Response(JSON.stringify({ display: { language: 'fr' } }))
  })

  const loadApp = vi.fn(async () => 'app')
  const boot = bootRenderer(loadApp)

  await expect(peekBootConfig()).resolves.toEqual({ display: { language: 'fr' } })
  expect(asked.sort()).toEqual(['/api/config', '/api/ui-preferences'])
  expect(loadApp).not.toHaveBeenCalled()

  answerPreferences()
  await expect(boot).resolves.toBe('app')
  // Handed over once: a later read must reach the server.
  expect(takeBootConfig()).not.toBeNull()
  expect(takeBootConfig()).toBeNull()
})
