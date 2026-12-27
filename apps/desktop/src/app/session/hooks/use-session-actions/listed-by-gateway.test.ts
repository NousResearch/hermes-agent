// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $sessions, setSessions } from '@/store/session'
import { hydrateSidebarSnapshot, saveSidebarSnapshot } from '@/store/sidebar-snapshot'

import { makeSessionInfo } from '../../../../test/session-info'

import { listedByGateway } from './listed-by-gateway'

afterEach(() => {
  setSessions([])
  vi.unstubAllGlobals()
})

it('takes a gateway’s word for a chat, not the list kept from the last launch', async () => {
  vi.stubGlobal('hermesDesktop', { api: async () => Promise.reject(new Error('404: Session not found')) })
  const chat = makeSessionInfo({ id: 'chat', profile: 'default' })

  saveSidebarSnapshot('kept', [chat])
  hydrateSidebarSnapshot('kept')
  expect($sessions.get()).toHaveLength(1)
  expect(await listedByGateway('chat')).toBe(false)

  setSessions([chat])
  expect(await listedByGateway('chat')).toBe(true)
  expect(await listedByGateway('deleted')).toBe(false)
})
