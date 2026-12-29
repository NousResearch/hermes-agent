import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { resetPetGallery } from '@/store/pet-gallery'
import { $gatewayState } from '@/store/session'

import { PetSettings } from './pet-settings'

const defaultRequest = async (method: string, _params?: Record<string, unknown>): Promise<unknown> => {
  if (method === 'pet.gallery') { return { enabled: false, active: '', pets: [] } }
  if (method === 'pet.info.meta') { return { enabled: false } }
  if (method === 'pet.import') { return { ok: true, slug: 'avatar', displayName: 'avatar' } }
  throw new Error(`unexpected RPC: ${method}`)
}
const request = vi.fn(defaultRequest)

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway: request }) }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))

afterEach(() => {
  cleanup()
  resetPetGallery()
  request.mockReset()
  request.mockImplementation(defaultRequest)
})

describe('pet file picker', () => {
  it('offers VRM and WebP files beside search and imports the selection', async () => {
    $gatewayState.set('open')
    const view = render(<I18nProvider><PetSettings /></I18nProvider>)
    const browse = await screen.findByRole('button', { name: 'Browse…' })
    const search = screen.getByRole('textbox', { name: 'Search pets…' })
    expect(browse.parentElement).toBe(search.closest('div')?.parentElement)
    fireEvent.click(browse)
    const input = view.container.querySelector<HTMLInputElement>('input[type="file"]')!
    expect(input.accept).toBe('.vrm,.webp')
    fireEvent.change(input, { target: { files: [new File(['test'], 'avatar.vrm')] } })
    await waitFor(() => expect(request).toHaveBeenCalledWith('pet.import', expect.objectContaining({ filename: 'avatar.vrm', dataBase64: 'dGVzdA==' })))
    await screen.findByText('avatar', { selector: 'span' })
  })

  it('shows remote pets without reopening Settings when import interrupts the catalog', async () => {
    let release!: (value: { enabled: boolean; active: string; pets: never[] }) => void
    const oldCatalog = new Promise<{ enabled: boolean; active: string; pets: never[] }>(resolve => { release = resolve })
    let imported = false
    request.mockImplementation(async (method, params) => {
      if (method === 'pet.import') {
        imported = true
        return { ok: true, slug: 'avatar', displayName: 'avatar' }
      }
      if (method === 'pet.info.meta') { return { enabled: false } }
      if (method === 'pet.gallery') {
        if (!params?.localOnly && !imported) { return oldCatalog }
        const pets = imported ? [{ slug: 'avatar', displayName: 'avatar', installed: true, imported: true }] : []
        if (imported && !params?.localOnly) { pets.push({ slug: 'remote', displayName: 'Remote pet', installed: true, imported: true }) }
        return { enabled: imported, active: imported ? 'avatar' : '', pets }
      }
      throw new Error(`unexpected RPC: ${method}`)
    })
    $gatewayState.set('open')
    const view = render(<I18nProvider><PetSettings /></I18nProvider>)
    await waitFor(() => expect(request).toHaveBeenCalledWith('pet.gallery', expect.not.objectContaining({ localOnly: true })))
    fireEvent.click(await screen.findByRole('button', { name: 'Browse…' }))
    const input = view.container.querySelector<HTMLInputElement>('input[type="file"]')!
    fireEvent.change(input, { target: { files: [new File(['test'], 'avatar.vrm')] } })
    await screen.findByText('Remote pet')
    release({ enabled: false, active: '', pets: [] })
    await screen.findByText('avatar', { selector: 'span' })
    expect(screen.getByText('Remote pet')).toBeTruthy()
  })
})
