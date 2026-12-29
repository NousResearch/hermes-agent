// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { composerServiceTier } from '@/lib/model-status-label'
import { setConnection, setCurrentFastMode, setCurrentServiceTier } from '@/store/session'

import { desktopSessionCreateParams } from './session-create-request'

vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))

async function speedParams(tier: string, fast: boolean) {
  setCurrentServiceTier(tier)
  setCurrentFastMode(fast)
  const params = await desktopSessionCreateParams('')

  return { fast: params.fast, has_fast: 'fast' in params, service_tier: params.service_tier }
}

beforeEach(() => {
  setConnection({ mode: 'local', baseUrl: '' } as never)
})

afterEach(() => {
  setCurrentServiceTier('')
  setCurrentFastMode(false)
})

describe('the speed a new chat is created with', () => {
  // `fast: false` pins Normal over the profile; a composer with no speed must send none.
  it.each(['auto', 'cold', 'flex', 'scale', ''])('a profile tier the composer cannot render rides (%s)', async word => {
    expect(await speedParams(composerServiceTier(word), false)).toEqual({
      fast: undefined,
      has_fast: false,
      service_tier: undefined
    })
  })

  it('an explicit Normal pick still pins Normal', async () => {
    expect(await speedParams('normal', false)).toMatchObject({ fast: false, has_fast: true })
  })

  it('Fast and Ultrafast picks are sent as before', async () => {
    expect(await speedParams('priority', true)).toMatchObject({ fast: true, service_tier: undefined })
    expect(await speedParams('ultrafast', true)).toMatchObject({ fast: true, service_tier: 'ultrafast' })
  })
})
