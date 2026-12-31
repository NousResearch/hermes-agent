import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $petInfo, setPetInfo } from './pet'
import {
  $petGallery,
  adoptPet,
  findKnownGalleryPet,
  type GatewayRequest,
  loadPetGallery,
  resetPetGallery,
  setPetEnabled,
  setPetScale
} from './pet-gallery'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, pinNewChatProfile } from './profile'
import { $selectedStoredSessionId, setConnection } from './session'

function localGallery() {
  return {
    enabled: true,
    active: 'boba',
    pets: [{ slug: 'boba', displayName: 'Boba', installed: true }]
  }
}

describe('pet gallery pet.info sync', () => {
  beforeEach(() => {
    resetPetGallery()
    setPetInfo({ enabled: false })
  })

  afterEach(() => {
    resetPetGallery()
    setPetInfo({ enabled: false })
    vi.restoreAllMocks()
  })

  it('uses pet.info.meta and keeps the cached spritesheet when the revision is current', async () => {
    setPetInfo({
      enabled: true,
      slug: 'boba',
      displayName: 'Old Boba',
      scale: 0.33,
      spritesheetBase64: 'large-sprite-payload',
      spritesheetRevision: '100:2048',
      frameW: 192,
      frameH: 208
    })

    const requestMock = vi.fn(async (method: string) => {
      if (method === 'pet.gallery') {
        return localGallery()
      }

      if (method === 'pet.info.meta') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.5,
          spritesheetRevision: '100:2048'
        }
      }

      if (method === 'pet.info') {
        throw new Error('full pet.info should not be called for an unchanged sprite')
      }

      throw new Error(`unexpected method: ${method}`)
    })

    const request = requestMock as unknown as GatewayRequest

    await loadPetGallery(request)

    const methods = requestMock.mock.calls.map(([method]) => method)
    expect(methods).toContain('pet.info.meta')
    expect(methods).not.toContain('pet.info')
    expect($petInfo.get()).toMatchObject({
      enabled: true,
      slug: 'boba',
      displayName: 'Boba',
      scale: 0.5,
      spritesheetBase64: 'large-sprite-payload',
      spritesheetRevision: '100:2048',
      frameW: 192,
      frameH: 208
    })
  })

  it('fetches full pet.info when metadata reports a new spritesheet revision', async () => {
    setPetInfo({
      enabled: true,
      slug: 'boba',
      displayName: 'Boba',
      scale: 0.33,
      spritesheetBase64: 'old-sprite-payload',
      spritesheetRevision: '100:2048'
    })

    const requestMock = vi.fn(async (method: string) => {
      if (method === 'pet.gallery') {
        return localGallery()
      }

      if (method === 'pet.info.meta') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.33,
          spritesheetRevision: '101:4096'
        }
      }

      if (method === 'pet.info') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.33,
          spritesheetBase64: 'new-sprite-payload',
          spritesheetRevision: '101:4096'
        }
      }

      throw new Error(`unexpected method: ${method}`)
    })

    const request = requestMock as unknown as GatewayRequest

    await loadPetGallery(request)

    const methods = requestMock.mock.calls.map(([method]) => method)
    expect(methods).toContain('pet.info.meta')
    expect(methods).toContain('pet.info')
    expect($petInfo.get().spritesheetBase64).toBe('new-sprite-payload')
    expect($petInfo.get().spritesheetRevision).toBe('101:4096')
  })

  it('falls back to full pet.info when an older gateway lacks metadata', async () => {
    const requestMock = vi.fn(async (method: string) => {
      if (method === 'pet.gallery') {
        return localGallery()
      }

      if (method === 'pet.info.meta') {
        throw new Error('JSON-RPC -32601: Method not found')
      }

      if (method === 'pet.info') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba from legacy gateway',
          scale: 0.4,
          spritesheetBase64: 'legacy-full-payload',
          spritesheetRevision: '99:1024'
        }
      }

      throw new Error(`unexpected method: ${method}`)
    })

    const request = requestMock as unknown as GatewayRequest

    await loadPetGallery(request)

    const methods = requestMock.mock.calls.map(([method]) => method)
    expect(methods).toContain('pet.info.meta')
    expect(methods).toContain('pet.info')
    expect($petInfo.get()).toMatchObject({
      enabled: true,
      slug: 'boba',
      displayName: 'Boba from legacy gateway',
      spritesheetBase64: 'legacy-full-payload',
      spritesheetRevision: '99:1024'
    })
  })

  it('keeps mutation sync on metadata when the selected pet sprite is unchanged', async () => {
    $petGallery.set(localGallery())
    setPetInfo({
      enabled: true,
      slug: 'boba',
      displayName: 'Boba',
      scale: 0.33,
      spritesheetBase64: 'large-sprite-payload',
      spritesheetRevision: '100:2048'
    })

    const requestMock = vi.fn(async (method: string) => {
      if (method === 'pet.select') {
        return { ok: true, slug: 'boba', displayName: 'Boba' }
      }

      if (method === 'pet.info.meta') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.33,
          spritesheetRevision: '100:2048'
        }
      }

      if (method === 'pet.info') {
        throw new Error('full pet.info should not be called after an unchanged select')
      }

      throw new Error(`unexpected method: ${method}`)
    })

    const request = requestMock as unknown as GatewayRequest

    await expect(adoptPet(request, 'boba', 'Could not adopt pet.')).resolves.toBe(true)

    const methods = requestMock.mock.calls.map(([method]) => method)
    expect(methods).toEqual(['pet.select', 'pet.info.meta'])
    expect($petInfo.get().spritesheetBase64).toBe('large-sprite-payload')
  })
})

describe('pet RPCs stay with the agent they started for (HADESK-675)', () => {
  afterEach(() => {
    vi.useRealTimers()
    resetPetGallery()
    setPetInfo({ enabled: false })
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $selectedStoredSessionId.set(null)
    $activeGatewayProfile.set('default')
    setConnection(null)
  })

  it('a debounced resize persists to the pet that was resized, not the chat focused 200 ms later', async () => {
    vi.useFakeTimers()
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    setPetInfo({ enabled: true, scale: 0.33, slug: 'dot', spritesheetBase64: 'x' })

    const calls: Array<[string, Record<string, unknown>]> = []
    const request = (async (method: string, params: Record<string, unknown> = {}) => {
      calls.push([method, params])

      return { ok: true, scale: params.scale }
    }) as unknown as GatewayRequest

    setPetScale(request, 0.5)
    // Another agent's chat takes focus before the debounce fires.
    pinNewChatProfile('bravo')
    await vi.advanceTimersByTimeAsync(250)

    expect(calls).toEqual([['pet.scale', { profile: 'default', scale: 0.5 }]])
  })

  it("drops a gallery reply that lands after another agent's pet took the screen", async () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')

    let release: () => void = () => {}
    const gate = new Promise<void>(resolve => (release = resolve))
    const request = (async (method: string) => {
      if (method === 'pet.gallery') {
        await gate

        return localGallery()
      }

      return { enabled: false }
    }) as unknown as GatewayRequest

    const load = loadPetGallery(request)
    pinNewChatProfile('bravo')
    release()
    await load

    expect($petGallery.get()).toBeNull()
  })
})

describe('setPetEnabled and findKnownGalleryPet on cold start', () => {
  beforeEach(() => {
    resetPetGallery()
    setPetInfo({ enabled: false })
  })

  afterEach(() => {
    resetPetGallery()
    setPetInfo({ enabled: false })
  })

  it('disables an active pet via pet.disable even when $petGallery has not loaded yet', async () => {
    setPetInfo({ enabled: true, slug: 'boba', displayName: 'Boba' })
    const calls: string[] = []
    const request = (async (method: string) => {
      calls.push(method)
      if (method === 'pet.disable') {
        return { ok: true }
      }
      if (method === 'pet.info.meta' || method === 'pet.info') {
        return { enabled: false }
      }
      return {}
    }) as unknown as GatewayRequest

    await expect(
      setPetEnabled(request, false, { fallback: 'Could not hide pet.', noneAvailable: 'None.' })
    ).resolves.toBe(true)

    expect(calls).toEqual(['pet.disable', 'pet.info.meta'])
    expect($petInfo.get().enabled).toBe(false)
  })

  it('loads localOnly gallery on enable when $petGallery is null and activates the first installed pet', async () => {
    const calls: Array<[string, Record<string, unknown>]> = []
    const request = (async (method: string, params: Record<string, unknown> = {}) => {
      calls.push([method, params])
      if (method === 'pet.gallery') {
        return {
          enabled: false,
          active: '',
          pets: [{ slug: 'boba', displayName: 'Boba', installed: true }]
        }
      }
      if (method === 'pet.select') {
        return { ok: true, slug: 'boba', displayName: 'Boba' }
      }
      if (method === 'pet.info.meta' || method === 'pet.info') {
        return { enabled: true, slug: 'boba', displayName: 'Boba' }
      }
      return {}
    }) as unknown as GatewayRequest

    await expect(
      setPetEnabled(request, true, { fallback: 'Could not show pet.', noneAvailable: 'None.' })
    ).resolves.toBe(true)

    expect(calls.map(([m]) => m)).toEqual(['pet.gallery', 'pet.select', 'pet.info.meta', 'pet.info'])
    expect(calls[0][1]).toEqual(expect.objectContaining({ localOnly: true }))
  })

  it('findKnownGalleryPet queries localOnly gallery and returns null for unknown slugs', async () => {
    const calls: Array<[string, Record<string, unknown>]> = []
    const request = (async (method: string, params: Record<string, unknown> = {}) => {
      calls.push([method, params])
      return {
        enabled: false,
        active: '',
        pets: [{ slug: 'boba', displayName: 'Boba', installed: true }]
      }
    }) as unknown as GatewayRequest

    await expect(findKnownGalleryPet(request, 'notapet', 'Lookup failed.')).resolves.toBeNull()
    await expect(findKnownGalleryPet(request, 'Boba', 'Lookup failed.')).resolves.toEqual({
      slug: 'boba',
      displayName: 'Boba',
      installed: true
    })

    expect(calls).toHaveLength(1)
    expect(calls[0][0]).toBe('pet.gallery')
    expect(calls[0][1]).toEqual(expect.objectContaining({ localOnly: true }))
  })
})
