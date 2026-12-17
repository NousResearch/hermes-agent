import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { resetPetGallery } from '@/store/pet-gallery'
import { $gatewayState } from '@/store/session'

import { PetSettings } from './pet-settings'

const request = vi.fn(async (method: string) => {
  if (method === 'pet.gallery') { return { enabled: false, active: '', pets: [] } }
  if (method === 'pet.info.meta') { return { enabled: false } }
  if (method === 'pet.import') { return { ok: true, slug: 'avatar', displayName: 'avatar' } }
  throw new Error(`unexpected RPC: ${method}`)
})

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway: request }) }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))

afterEach(() => {
  cleanup()
  resetPetGallery()
  request.mockClear()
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
})
