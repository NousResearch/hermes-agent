import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $petGallery, $petGalleryStatus, resetPetGallery } from '@/store/pet-gallery'
import { $newChatRoute } from '@/store/profile'
import { $gatewayState, setConnection } from '@/store/session'

const request = vi.fn(async (_method: string, _params?: object) => ({ displayName: 'Rusty', ok: true, slug: 'rusty' }))

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({ useGatewayRequest: () => ({ requestGateway: request }) }))

const { PetSettings } = await import('./pet-settings')

const sent = () => request.mock.calls.map(([method]) => method).filter(method => /rename|remove/.test(method))

beforeEach(() => {
  setConnection({ mode: 'local' } as never)
  $connectionsRegistry.set({ connections: [{ id: 'homelab', label: 'Studio box' }] } as never)
  $newChatRoute.set({ connectionId: 'homelab', profile: 'default' })
  $petGallery.set({
    active: '',
    enabled: false,
    pets: [{ displayName: 'Fox', generated: true, installed: true, slug: 'fox' }]
  })
  $petGalleryStatus.set('ready')
})

afterEach(() => {
  cleanup()
  request.mockClear()
  resetPetGallery()
  $newChatRoute.set(null)
  $connectionsRegistry.set(null)
  setConnection(null)
  $gatewayState.set('idle')
})

it("keeps the rename dialog and the typed name while another machine's chat is open", async () => {
  render(<PetSettings />)
  fireEvent.click(screen.getByRole('button', { name: /rename/i }))
  const input = await screen.findByDisplayValue('Fox')
  fireEvent.change(input, { target: { value: 'Rusty' } })
  fireEvent.keyDown(input, { key: 'Enter' })

  expect(screen.getByDisplayValue('Rusty')).toBeTruthy()
  expect(screen.getByRole('alert').textContent).toContain('Studio box')
  expect(sent()).toEqual([])

  $newChatRoute.set(null)
  fireEvent.keyDown(input, { key: 'Enter' })
  await waitFor(() => expect(screen.queryByDisplayValue('Rusty')).toBeNull())
  expect(sent()).toEqual(['pet.rename'])
})

it('says in the delete dialog why the pet is not deleted', async () => {
  render(<PetSettings />)
  fireEvent.click(screen.getByRole('button', { name: /delete/i }))
  const dialog = await screen.findByRole('dialog')
  fireEvent.click([...dialog.querySelectorAll('button')].find(button => /delete/i.test(button.textContent ?? ''))!)

  await waitFor(() => expect(dialog.textContent).toContain('Studio box'))
  expect(sent()).toEqual([])
})
