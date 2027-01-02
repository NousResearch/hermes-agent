// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $petGallery, $petGalleryError, capturePetImportRoute, type GatewayRequest, importPet, loadPetGallery, resetPetGallery } from './pet-gallery'

vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

const readResult = 'data:application/octet-stream;base64,YWJj'

class MockFileReader {
  result: string | null = null
  error: Error | null = null
  onload: (() => void) | null = null
  onerror: (() => void) | null = null

  readAsDataURL() {
    this.result = readResult
    this.onload?.()
  }
}

afterEach(() => {
  resetPetGallery()
  vi.unstubAllGlobals()
})

describe('local pet import', () => {
  it.each(['avatar.vrm', 'sprite.webp'])('uploads %s and selects the imported pet', async filename => {
    vi.stubGlobal('FileReader', MockFileReader)
    const request = vi.fn(async (method: string) => {
      if (method === 'pet.import') {
        return { ok: true, slug: 'avatar', displayName: 'Avatar' }
      }
      if (method === 'pet.info.meta') {
        return { enabled: false }
      }
      throw new Error(`unexpected RPC: ${method}`)
    })
    const file = new File(['abc'], filename)
    const route = capturePetImportRoute()

    expect(await importPet(request as unknown as GatewayRequest, file, 'failed', 'changed', route)).toBe(true)
    expect(request).toHaveBeenCalledWith('pet.import', { filename, dataBase64: 'YWJj', profile: route.owner })
    expect($petGallery.get()).toMatchObject({ enabled: true, active: 'avatar', pets: [{ slug: 'avatar', imported: true }] })
  })

  it('surfaces a gateway failure without selecting a pet', async () => {
    vi.stubGlobal('FileReader', MockFileReader)
    const request = vi.fn().mockRejectedValue(new Error('Invalid VRM')) as GatewayRequest

    expect(await importPet(request, new File(['bad'], 'bad.vrm'), 'failed', 'changed', capturePetImportRoute())).toBe(false)
    expect($petGallery.get()).toBeNull()
    expect($petGalleryError.get()).toBe('Invalid VRM')
  })

  it('does not send a selected file if the original route changed', async () => {
    vi.stubGlobal('FileReader', MockFileReader)
    const request = vi.fn() as GatewayRequest
    const route = { ...capturePetImportRoute(), isCurrent: () => false }

    expect(await importPet(request, new File(['abc'], 'avatar.vrm'), 'failed', 'changed', route)).toBe(false)
    expect(request).not.toHaveBeenCalled()
  })

  it.each(['local', 'catalog'])('refreshes after import while the old %s response is pending', async phase => {
    vi.stubGlobal('FileReader', MockFileReader)
    let resolveOld!: (value: object) => void
    const oldResponse = new Promise<object>(resolve => { resolveOld = resolve })
    const empty = { enabled: false, active: '', pets: [], catalogComplete: false }
    const imported = { slug: 'avatar', displayName: 'Avatar', installed: true, imported: true }
    const catalog = {
      enabled: true,
      active: 'avatar',
      pets: [imported, { slug: 'dex-pet', displayName: 'Dex Pet', installed: false }],
      catalogComplete: true
    }
    let localCalls = 0
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'pet.gallery' && params?.localOnly) {
        localCalls++
        if (localCalls === 1) { return phase === 'local' ? oldResponse : empty }
        return { ...empty, enabled: true, active: 'avatar', pets: [imported] }
      }
      if (method === 'pet.gallery') { return phase === 'catalog' && localCalls === 1 ? oldResponse : catalog }
      if (method === 'pet.import') { return { ok: true, slug: 'avatar', displayName: 'Avatar' } }
      if (method === 'pet.info.meta') { return { enabled: false } }
      throw new Error(`unexpected RPC: ${method}`)
    }) as unknown as GatewayRequest

    const pending = loadPetGallery(request)
    if (phase === 'catalog') {
      await vi.waitFor(() => expect(request).toHaveBeenCalledWith('pet.gallery', expect.not.objectContaining({ localOnly: true })))
    }
    expect(await importPet(request, new File(['abc'], 'avatar.vrm'), 'failed', 'changed', capturePetImportRoute())).toBe(true)
    await vi.waitFor(() => expect($petGallery.get()?.pets.map(pet => pet.slug)).toEqual(['avatar', 'dex-pet']))
    resolveOld(empty)
    await pending
    expect($petGallery.get()).toMatchObject(catalog)
  })
})
