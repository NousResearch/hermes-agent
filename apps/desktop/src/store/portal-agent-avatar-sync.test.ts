// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { mirrorOrbAppearanceToPortal, saveBotMeta } from '@/plugins/hermes-bots/data'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { keepRoute } from '@/store/gateway-kept-routes'

import {
  $portalAgentAvatars,
  $portalAgentPhotos,
  resolvePortalAgentAvatar,
  setPortalAgentAvatar
} from './portal-agent-avatar'
import {
  persistPortalAgentAppearance,
  syncAllProfileAvatarsFromGateway,
  syncBackgroundProfileAvatars,
  syncProfileAvatarFromGateway
} from './portal-agent-avatar-sync'
import { $profileColors } from './profile'

const gatewayRequest = vi.hoisted(() => vi.fn())
const releaseRoute = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: gatewayRequest,
  requestGatewayForProfile: gatewayRequest,
  retainGatewayForAgent: async () => releaseRoute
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
  releaseRoute.mockClear()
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

  it('hydrates custom photos for all profiles from one profiles.list call on boot/reconnect and retries after transient failure', async () => {
    const photoDefault = `data:image/png;base64,${btoa('default-custom-photo-data')}`
    const photoSecond = `data:image/png;base64,${btoa('second-custom-photo-data')}`

    rows = [
      { has_avatar: true, name: 'default', ui_meta: { 'hermes-bots': { imageKind: 'photo' } } },
      { has_avatar: true, name: 'research', ui_meta: { 'hermes-bots': { imageKind: 'photo' } } },
      { has_avatar: false, name: 'plain', ui_meta: { 'hermes-bots': { shape: 'orb:12' } } }
    ]

    gatewayRequest.mockRejectedValueOnce(new Error('gateway restarting'))
    await syncAllProfileAvatarsFromGateway({ connectionId: 'conn-a', profile: 'default' })
    expect($portalAgentPhotos.get()['conn-a:default']).toBeUndefined()

    gatewayRequest.mockImplementation(
      async (connectionId: null | string, profile: string, method: string, params: Record<string, unknown> = {}) => {
        calls.push({ connectionId, method, params, profile })

        if (method === 'profiles.list') {
          return { profiles: rows }
        }

        if (method === 'profiles.get_asset') {
          return {
            data: params.name === 'default' ? photoDefault : photoSecond,
            found: true
          }
        }

        return { ok: true }
      }
    )

    await syncAllProfileAvatarsFromGateway({ connectionId: 'conn-a', profile: 'default' })

    expect($portalAgentPhotos.get()['conn-a:default']).toBe(photoDefault)
    expect($portalAgentPhotos.get()['conn-a:research']).toBe(photoSecond)
    expect($portalAgentAvatars.get()['conn-a:plain']).toMatchObject({ index: 12, inverted: false })
    expect(calls.filter(call => call.method === 'profiles.list')).toHaveLength(1)
    expect(calls.filter(call => call.method === 'profiles.get_asset').map(call => call.params.name)).toEqual([
      'default',
      'research'
    ])
    // One gateway (the one that listed) answers every profile's asset read; the
    // cache entries above stay keyed by each profile.
    expect(calls.filter(call => call.method === 'profiles.get_asset').map(call => call.profile)).toEqual([
      'default',
      'default'
    ])

    // Re-running while photos are already hydrated in memory skips redundant get_asset fetches.
    calls = []
    await syncAllProfileAvatarsFromGateway({ connectionId: 'conn-a', profile: 'default' })
    expect(calls.filter(call => call.method === 'profiles.list')).toHaveLength(1)
    expect(calls.filter(call => call.method === 'profiles.get_asset')).toHaveLength(0)
  })

  it.each([
    { delayed: 'profiles.list', photoEdit: {}, expectedImage: PHOTO },
    { delayed: 'profiles.get_asset', photoEdit: { image: null }, expectedImage: null },
    { delayed: 'profiles.get_asset', photoEdit: { image: null }, expectedImage: null, cleared: true }
  ])(
    'keeps a Bot Mode orb edit made while a background $delayed is pending',
    async ({ cleared = false, delayed, photoEdit, expectedImage }) => {
      if (cleared) {
        setPortalAgentAvatar('writer', { image: null }, 'conn-a')
      }

      const requested = Promise.withResolvers<void>()
      const release = Promise.withResolvers<void>()
      rows.push({ name: 'reader', ui_meta: { 'hermes-bots': { shape: 'orb:42' } } })
      gatewayRequest.mockImplementation(async (_connectionId, _profile, method) => {
        if (method === delayed) {
          requested.resolve()
          await release.promise
        }

        if (method === 'profiles.list') {
          return { profiles: rows }
        }

        if (method === 'profiles.get_asset') {
          return asset
        }
      })

      const pending = syncAllProfileAvatarsFromGateway({ ...OWNER, background: true })
      await requested.promise
      mirrorOrbAppearanceToPortal('writer', { color: '#00f279', shape: 'orb:12', ...photoEdit }, 'conn-a')
      release.resolve()
      await pending

      const avatars = $portalAgentAvatars.get()
      const writer = resolvePortalAgentAvatar('writer', avatars, $profileColors.get(), undefined, 'conn-a')
      expect(writer).toMatchObject({ image: expectedImage, index: 12, inverted: false, mask: { id: 'green' } })
      expect(avatars['conn-a:reader']?.index).toBe(42)
    }
  )

  it('never lets a list that was in flight overwrite an appearance edit made meanwhile', async () => {
    const heldList = Promise.withResolvers<{ profiles: typeof rows }>()
    let held = true

    gatewayRequest.mockImplementation(
      async (connectionId: null | string, profile: string, method: string) => {
        calls.push({ connectionId, method, params: {}, profile })

        if (method === 'profiles.list') {
          if (held) {
            held = false

            return heldList.promise
          }

          return { profiles: rows }
        }

        if (method === 'profiles.configure') {
          return configureReply
        }

        return { ok: true }
      }
    )

    const hydrated = syncAllProfileAvatarsFromGateway({ connectionId: 'conn-a', profile: 'default' })

    // The user picks a new color while `profiles.list` is still on the wire.
    await persistPortalAgentAppearance(OWNER, { color: '#00f279' })
    heldList.resolve({ profiles: rows })
    await hydrated

    // The stale row (color #6d28d9) must not win over that newer intent.
    expect($portalAgentAvatars.get()['conn-a:writer']?.color).toBe('#00f279')
  })

  it.each([
    ['kept', 'kept-conn', () => keepRoute('kept-conn', 'default')],
    [
      'primary',
      'primary-conn',
      () => {
        setPrimaryGatewayConnectionId('primary-conn', 'local')

        return () => setPrimaryGatewayConnectionId(null)
      }
    ]
  ])('rereads a background machine when its %s socket reconnects, not on each one-off socket', async (_, id, hold) => {
    const drop = hold()
    const lists = () => calls.filter(call => call.method === 'profiles.list').map(call => call.profile)

    try {
      await syncBackgroundProfileAvatars(id, 'default')
      await syncBackgroundProfileAvatars(id, 'writer')
      await syncBackgroundProfileAvatars(id, 'default')
    } finally {
      drop()
    }

    expect(lists()).toEqual(['default', 'default'])
  })

  it('reads a machine without a lasting socket once, holding the one-off socket until the photos arrive', async () => {
    let photoAtRelease: null | string | undefined
    releaseRoute.mockImplementation(() => {
      photoAtRelease = $portalAgentPhotos.get()['solo-conn:writer']
    })
    gatewayRequest.mockRejectedValueOnce(new Error('offline'))
    await syncBackgroundProfileAvatars('solo-conn', 'writer')
    gatewayRequest.mockResolvedValueOnce({ profiles: rows }).mockRejectedValueOnce(new Error('offline'))

    await syncBackgroundProfileAvatars('solo-conn', 'writer')
    await syncBackgroundProfileAvatars('solo-conn', 'writer')
    await syncBackgroundProfileAvatars('solo-conn', 'writer')
    releaseRoute.mockReset()

    expect(photoAtRelease).toBe(PHOTO)
    expect(calls.filter(call => call.method === 'profiles.list')).toHaveLength(1)
  })

  it('does not reread a machine whose gateway refused to return a photo', async () => {
    gatewayRequest
      .mockResolvedValueOnce({ profiles: rows })
      .mockRejectedValueOnce(new JsonRpcGatewayError('unreadable', { code: 5066 }))

    await syncBackgroundProfileAvatars('refused-conn', 'writer')
    await syncBackgroundProfileAvatars('refused-conn', 'writer')

    expect(calls).toEqual([])
  })

  const holdRead = (delayed: string) => {
    const requested = Promise.withResolvers<void>()
    const release = Promise.withResolvers<void>()
    const answer = gatewayRequest.getMockImplementation()!
    let held = true
    gatewayRequest.mockImplementation(async (...args) => {
      if (held && args[2] === delayed) {
        held = false
        requested.resolve()
        await release.promise
      }

      return answer(...args)
    })

    return { release: release.resolve, requested: requested.promise }
  }

  it('keeps a Bot Mode edit that repeats the cached color and orb', async () => {
    setPortalAgentAvatar('writer', { color: '#00f279', index: 12, inverted: false }, 'conn-a')
    rows.push({ name: 'reader', ui_meta: { 'hermes-bots': { shape: 'orb:42' } } })
    setPortalAgentAvatar('reader', { index: 7, inverted: false }, 'conn-a')
    const read = holdRead('profiles.list')

    const pending = syncAllProfileAvatarsFromGateway({ ...OWNER, background: true })
    await read.requested
    mirrorOrbAppearanceToPortal('reader', { shape: 'orb:7' }, 'conn-a')
    await saveBotMeta({ connectionId: 'conn-a', name: 'writer' } as RosterRow, { color: '#00f279', shape: 'orb:12' })
    read.release()
    await pending

    expect($portalAgentAvatars.get()['conn-a:writer']).toEqual({ color: '#00f279', index: 12, inverted: false })
    expect($portalAgentAvatars.get()['conn-a:reader']?.index).toBe(42)
  })

  it.each(['profiles.list', 'profiles.get_asset'])(
    'writes shared profile colors when This device becomes active while a background %s is pending',
    async delayed => {
      const local = { connectionId: 'local', profile: 'default' }
      const look = { ui_meta: { 'hermes-bots': { color: '#6d28d9' } } }
      rows.push({ name: 'reader', ...look }, { name: 'editor', ...look }, { name: 'saver', ...look })
      setPortalAgentAvatar('editor', { color: '#00f279' }, 'local')
      const read = holdRead(delayed)

      const background = syncAllProfileAvatarsFromGateway({ ...local, background: true })
      await read.requested
      await new Promise(resolve => setTimeout(resolve))
      void syncAllProfileAvatarsFromGateway({ ...local, background: true })
      expect($profileColors.get()).toEqual({})

      await saveBotMeta('editor', { color: '#00f279' })
      const foreground = syncAllProfileAvatarsFromGateway(local)
      await persistPortalAgentAppearance({ connectionId: 'local', profile: 'saver' }, { color: '#00f279' })
      read.release()
      await Promise.all([background, foreground])

      expect($portalAgentPhotos.get().writer).toBe(PHOTO)
      expect($profileColors.get()).toEqual({
        editor: '#00f279',
        reader: '#6d28d9',
        saver: '#00f279',
        writer: '#6d28d9'
      })
    }
  )

  it('reads the serving machine in the background without writing shared profile colors', async () => {
    rows.push({ name: 'reader' })
    $profileColors.set({ reader: '#00f279' })
    await syncAllProfileAvatarsFromGateway({ background: true, connectionId: 'local', profile: 'default' })

    expect($portalAgentAvatars.get().writer?.color).toBe('#6d28d9')
    expect($profileColors.get()).toEqual({ reader: '#00f279' })

    await syncAllProfileAvatarsFromGateway({ connectionId: 'local', profile: 'default' })
    expect($profileColors.get()).toEqual({ reader: '#00f279', writer: '#6d28d9' })
  })
})
