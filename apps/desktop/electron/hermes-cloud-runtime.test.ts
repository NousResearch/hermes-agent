/**
 * The legacy `hermes:cloud:agent-sign-in` channel: a row the local gateway saved mints
 * through the coordinator (its gateway token route); every other URL keeps the desktop
 * sign-in's portal-confirmed exchange.
 */

import { expect, test } from 'vitest'

import { type HermesCloudRuntime, registerHermesCloudIpc } from './hermes-cloud-runtime'

function register(routes: (url: string) => boolean) {
  const handlers = new Map<string, (...args: any[]) => Promise<any>>()
  const desktopSignIns: Array<[string, null | string]> = []
  const ensured: string[] = []

  const cloud = {
    normalizeUrl: (url: string) => url.replace(/\/+$/, ''),
    machines: { routes },
    agentAuth: {
      signIn: async (url: string, agentId: null | string) => {
        desktopSignIns.push([url, agentId])

        return { baseUrl: url, connected: true }
      }
    }
  } as unknown as HermesCloudRuntime

  registerHermesCloudIpc({ handle: (channel, handler) => void handlers.set(channel, handler as any) }, cloud, {
    portalBaseUrl: () => 'https://portal.example.test',
    clearLegacyPortalCookies: async () => true,
    ensureAgentToken: async url => {
      ensured.push(url)

      return 'PASS'
    }
  })

  const signIn = (url: string, agentId?: string) => handlers.get('hermes:cloud:agent-sign-in')!({}, url, agentId)

  return { signIn, desktopSignIns, ensured }
}

test('a gateway-saved row connects through its gateway pass, not the desktop sign-in', async () => {
  const h = register(() => true)

  await expect(h.signIn('https://m1.cloud.example.test/', 'renderer-hint')).resolves.toEqual({
    baseUrl: 'https://m1.cloud.example.test',
    connected: true
  })
  expect(h.ensured).toEqual(['https://m1.cloud.example.test/'])
  expect(h.desktopSignIns).toEqual([])
})

test('a hand-saved row (or no local gateway) keeps the desktop sign-in exchange', async () => {
  const h = register(() => false)

  await h.signIn('https://m2.cloud.example.test', 'agt_2')
  expect(h.desktopSignIns).toEqual([['https://m2.cloud.example.test', 'agt_2']])
  expect(h.ensured).toEqual([])
})
