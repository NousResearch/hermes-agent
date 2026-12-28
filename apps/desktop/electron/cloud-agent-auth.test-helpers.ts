/** Shared fixtures of the cloud-agent bearer tests (cloud-agent-auth, its registry, and the
 *  coordinator wiring main.ts runs over them). */

import type { NativeTokenSet } from './native-oauth'

export const AGENT_URL = 'https://agent-1.cloud.example.test'
export const EVIL_URL = 'https://evil.example'

export function memoryIo(initial = '') {
  let text = initial

  return {
    io: {
      readText: () => {
        if (!text) {
          throw new Error('ENOENT')
        }

        return text
      },
      writeText: (next: string) => {
        text = next
      }
    },
    text: () => text
  }
}

export const agentTokens = (overrides: Partial<NativeTokenSet> = {}): NativeTokenSet => ({
  accessToken: 'AGENT-AT-1',
  refreshToken: '',
  expiresAt: 10_000,
  provider: 'hermes-cloud-agent',
  userId: 'agt_1',
  ...overrides
})

export const gatewayTokens = (overrides: Partial<NativeTokenSet> = {}): NativeTokenSet => ({
  accessToken: 'GW-AT',
  refreshToken: 'GW-RT',
  expiresAt: 1,
  provider: 'nous',
  userId: 'u1',
  ...overrides
})
