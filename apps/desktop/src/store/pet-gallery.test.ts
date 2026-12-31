import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from './connection-registry-state'
import { $petInfo, setPetInfo } from './pet'
import {
  $petGallery,
  $petGalleryError,
  $petGalleryStatus,
  adoptPet,
  type GatewayRequest,
  loadPetGallery,
  resetPetGallery,
  setPetScale
} from './pet-gallery'
import { $petGenError, generateDrafts, resetPetGen } from './pet-generate'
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

  it('sends no selection while the focused chat belongs to another connection', async () => {
    setConnection({ mode: 'local' } as never)
    $connectionsRegistry.set({ connections: [{ id: 'homelab', label: 'Studio box' }] } as never)
    $newChatRoute.set({ connectionId: 'homelab', profile: 'default' })
    $petGallery.set(localGallery())
    const request = vi.fn(async () => ({ ok: true }))

    const send = request as unknown as GatewayRequest
    await expect(adoptPet(send, 'boba', 'failed')).resolves.toBe(false)
    await expect(generateDrafts(send, { prompt: 'a fox' })).resolves.toBe(false)

    expect(request).not.toHaveBeenCalled()
    expect($petGalleryError.get()).toContain('Studio box')
    expect($petGenError.get()).toContain('Studio box')

    // Back on a chat of this window's machine the picker works again and the notice is gone.
    $newChatRoute.set(null)
    await loadPetGallery(send)
    $petGallery.set(localGallery())
    $petGalleryStatus.set('ready')
    $petGalleryError.set('old notice')
    await loadPetGallery(send)
    expect($petGalleryError.get()).toBeNull()
    await expect(adoptPet(send, 'boba', 'failed')).resolves.toBe(true)
    expect(request).toHaveBeenCalledWith('pet.select', { profile: 'default', slug: 'boba' })

    resetPetGen()
    $connectionsRegistry.set(null)
    setConnection(null)
  })
})
