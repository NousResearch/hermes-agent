// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $portalAgentAvatars,
  $portalAgentPhotos,
  resolvePortalAgentAvatar,
  setPortalAgentAvatar
} from './portal-agent-avatar'
import { persistPortalAgentAppearance, syncProfileAvatarFromGateway } from './portal-agent-avatar-sync'
import { $profileColors } from './profile'

const gatewayRequest = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: gatewayRequest,
  requestGatewayForProfile: gatewayRequest
}))

const PHOTO = `data:image/png;base64,${btoa('not-a-160px-face-raster')}`
const OWNER = { connectionId: 'conn-a', profile: 'writer' }

interface Call {
  connectionId: null | string
  method: string
  params: Record<string, unknown>
  profile: string
}

let calls: Call[] = []
let rows: Array<Record<string, unknown>> = []
let asset: { data?: string; found?: boolean } = { data: PHOTO, found: true }
let configureReply: Record<string, unknown> = { applied: { ui_meta: true } }

function configureMeta(): Record<string, unknown> {
  const call = calls.find(entry => entry.method === 'profiles.configure')
  const uiMeta = call?.params.ui_meta as Record<string, unknown> | undefined

  return (uiMeta?.['hermes-bots'] as Record<string, unknown> | undefined) ?? {}
}

beforeEach(() => {
  calls = []
  $portalAgentAvatars.set({})
  $portalAgentPhotos.set({})
  $profileColors.set({})
  asset = { data: PHOTO, found: true }
  configureReply = { applied: { ui_meta: true } }
  rows = [
    {
      has_avatar: true,
      name: 'writer',
      ui_meta: { 'hermes-bots': { color: '#6d28d9', shape: 'orb:158:inv' } },
      ui_meta_revisions: { 'hermes-bots': 4 }
    }
  ]
  gatewayRequest.mockImplementation(
    async (connectionId: null | string, profile: string, method: string, params: Record<string, unknown> = {}) => {
      calls.push({ connectionId, method, params, profile })

      switch (method) {
        case 'profiles.list':
          return { profiles: rows }

        case 'profiles.get_asset':
          return asset

        case 'profiles.configure':
          return configureReply

        default:
          return { ok: true }
      }
    }
  )
})

describe('portal agent appearance sync', () => {
  it('mirrors a server avatar, orb shape, and color without writing back', async () => {
    await syncProfileAvatarFromGateway(OWNER)

    expect($portalAgentAvatars.get()['conn-a:writer']).toMatchObject({
      color: '#6d28d9',
      index: 158,
      inverted: true
    })
    expect($portalAgentPhotos.get()['conn-a:writer']).toBe(PHOTO)
    expect(
      resolvePortalAgentAvatar('writer', $portalAgentAvatars.get(), $profileColors.get(), undefined, 'conn-a').image
    ).toBe(PHOTO)
    expect($profileColors.get().writer).toBeUndefined()
    expect(calls.map(call => call.method)).toEqual(['profiles.list', 'profiles.get_asset'])
    expect(calls[0]).toMatchObject({ connectionId: 'conn-a', profile: 'writer' })
  })

  it('persists an orb through CAS while preserving title, groups, pinned, and screenAutoOpen', async () => {
    rows = [
      {
        has_avatar: true,
        name: 'writer',
        ui_meta: {
          'hermes-bots': {
            color: '#00f279',
            groups: ['Core'],
            pinned: true,
            screenAutoOpen: true,
            shape: 'blobatar',
            title: 'Writer'
          }
        },
        ui_meta_revisions: { 'hermes-bots': 2 }
      }
    ]

    await persistPortalAgentAppearance(OWNER, { index: 158, inverted: true })

    expect($portalAgentAvatars.get()['conn-a:writer']).toMatchObject({ index: 158, inverted: true })
    expect(configureMeta()).toMatchObject({
      color: '#00f279',
      custom: true,
      groups: ['Core'],
      imageKind: 'shape',
      pinned: true,
      screenAutoOpen: true,
      shape: 'orb:158:inv',
      title: 'Writer'
    })

    const configure = calls.find(call => call.method === 'profiles.configure')

    expect(configure?.params.ui_meta_expected_revisions).toEqual({ 'hermes-bots': 2 })
    // Picking an orb while the server still holds has_avatar clears the stale asset so it cannot override the orb.
    expect(calls.find(call => call.method === 'profiles.set_asset')?.params).toMatchObject({
      asset: 'avatar',
      clear: true,
      name: 'writer'
    })
  })

  it('persists a color change without clearing a custom photo or its asset', async () => {
    rows = [
      {
        has_avatar: true,
        name: 'writer',
        ui_meta: { 'hermes-bots': { title: 'Writer' } },
        ui_meta_revisions: { 'hermes-bots': 1 }
      }
    ]
    setPortalAgentAvatar('writer', { image: PHOTO }, 'conn-a')

    await persistPortalAgentAppearance(OWNER, { color: '#00f279' })

    expect($portalAgentAvatars.get()['conn-a:writer']?.color).toBe('#00f279')
    expect($profileColors.get().writer).toBeUndefined()
    expect(
      resolvePortalAgentAvatar('writer', $portalAgentAvatars.get(), $profileColors.get(), undefined, 'conn-a').image
    ).toBe(PHOTO)
    expect(configureMeta()).toMatchObject({ color: '#00f279', custom: true })
    expect(configureMeta()).not.toHaveProperty('shape')
    expect(calls.some(call => call.method === 'profiles.set_asset')).toBe(false)
  })

  it('uploads a custom photo through the asset store', async () => {
    await persistPortalAgentAppearance(OWNER, { image: PHOTO })

    expect(configureMeta()).toMatchObject({ custom: true, imageKind: 'photo' })
    expect(calls.find(call => call.method === 'profiles.set_asset')?.params).toMatchObject({
      asset: 'avatar',
      data: PHOTO,
      name: 'writer'
    })
  })

  it('clears the server asset only when a custom photo is explicitly removed', async () => {
    setPortalAgentAvatar('writer', { image: PHOTO }, 'conn-a')

    await persistPortalAgentAppearance(OWNER, { image: null })

    expect(configureMeta()).toMatchObject({ imageKind: 'shape' })
    expect(calls.find(call => call.method === 'profiles.set_asset')?.params).toMatchObject({
      asset: 'avatar',
      clear: true,
      name: 'writer'
    })
  })
})
