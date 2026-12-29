import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $petInfo, setPetInfo } from './pet'
import { $petGallery, adoptPet, type GatewayRequest, loadPetGallery, resetPetGallery, setPetScale } from './pet-gallery'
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

  it('retries an incomplete catalog on the next open, then caches a complete response', async () => {
    let fullCalls = 0
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'pet.info.meta') { return { enabled: false } }
      if (method === 'pet.gallery' && params?.localOnly) { return localGallery() }
      if (method === 'pet.gallery') {
        fullCalls++
        return { ...localGallery(), catalogComplete: fullCalls > 1, pets: fullCalls > 1
          ? [...localGallery().pets, { slug: 'remote', displayName: 'Remote', installed: false }]
          : localGallery().pets }
      }
      throw new Error(`unexpected method: ${method}`)
    }) as unknown as GatewayRequest

    await loadPetGallery(request)
    expect($petGallery.get()?.pets.map(pet => pet.slug)).toEqual(['boba'])
    await loadPetGallery(request)
    expect($petGallery.get()?.pets.map(pet => pet.slug)).toEqual(['boba', 'remote'])
    await loadPetGallery(request)
    expect(fullCalls).toBe(2)
  })

  it('caches a catalog from an older gateway without the completeness field', async () => {
    const request = vi.fn(async (method: string) => {
      if (method === 'pet.gallery') { return localGallery() }
      if (method === 'pet.info.meta') { return { enabled: false } }
      throw new Error(`unexpected method: ${method}`)
    }) as unknown as GatewayRequest

    await loadPetGallery(request)
    await loadPetGallery(request)
    expect(vi.mocked(request).mock.calls.filter(([method]) => method === 'pet.gallery')).toHaveLength(2)
  })

  it('shares the full in-flight load and retains a complete catalog after a failed forced refresh', async () => {
    let release!: (value: object) => void
    const full = new Promise<object>(resolve => { release = resolve })
    let fullCalls = 0
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'pet.info.meta') { return { enabled: false } }
      if (method === 'pet.gallery' && params?.localOnly) { return localGallery() }
      if (method === 'pet.gallery') {
        fullCalls++
        if (fullCalls === 1) { return full }
        throw new Error('offline')
      }
      throw new Error(`unexpected method: ${method}`)
    }) as unknown as GatewayRequest

    const first = loadPetGallery(request)
    await vi.waitFor(() => expect(fullCalls).toBe(1))
    const second = loadPetGallery(request)
    release({ ...localGallery(), catalogComplete: true, pets: [...localGallery().pets, { slug: 'remote', displayName: 'Remote', installed: false }] })
    await Promise.all([first, second])
    expect(fullCalls).toBe(1)
    await loadPetGallery(request, { force: true })
    await loadPetGallery(request)
    expect(fullCalls).toBe(2)
    expect($petGallery.get()?.pets.map(pet => pet.slug)).toEqual(['boba', 'remote'])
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
