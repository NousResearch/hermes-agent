// @vitest-environment jsdom
import type * as Sdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $notifications } from '@/store/notifications'
import { providePortalPresentation } from '@/store/shell-presentation'

import type * as AvatarImage from './avatar-image'
import type * as Data from './data'
import { $botMeta } from './data'
import { EditProfileDialog } from './edit-profile-dialog'
import type * as Routing from './routing'
import type { RosterRow } from './types'

const { requestForBot, saveBotMeta } = vi.hoisted(() => ({ requestForBot: vi.fn(), saveBotMeta: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async importOriginal => ({
  ...(await importOriginal<typeof Sdk>()),
  CapabilitiesView: undefined,
  ConnectorsTab: undefined,
  usePortalShell: () => true
}))
vi.mock('./avatar-image', async importOriginal => ({
  ...(await importOriginal<typeof AvatarImage>()),
  probeImagen: () => undefined
}))
vi.mock('./data', async importOriginal => ({ ...(await importOriginal<typeof Data>()), saveBotMeta }))
vi.mock('./routing', async importOriginal => ({ ...(await importOriginal<typeof Routing>()), requestForBot }))

const bot = { name: 'scout', title: 'Scout', description: 'Finds things' } as unknown as RosterRow

beforeEach(() => {
  $botMeta.set({})
  requestForBot.mockReset().mockResolvedValue({})
  saveBotMeta.mockReset().mockResolvedValue({ serverOutcome: 'persisted', serverPersisted: true })
})
afterEach(cleanup)

const save = async (onClose: () => void) => {
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(onClose).toHaveBeenCalled())
}

// #169253: every gateway must store the clear, including ones that treat an empty --text as a read.
it('sends a cleared description as text an older gateway also writes', async () => {
  const onClose = vi.fn()
  render(<EditProfileDialog bot={bot} onClose={onClose} open />)
  fireEvent.change(screen.getByDisplayValue('Finds things'), { target: { value: '' } })
  await save(onClose)

  const argv = requestForBot.mock.calls[0]?.[2].argv as string[]
  expect(argv.slice(0, 4)).toEqual(['profile', 'describe', 'scout', '--text'])
  expect(argv[4]).toBeTruthy()
  expect(argv[4]?.trim()).toBe('')
})

// #169254: the photo was uploaded elsewhere and this dialog opened before reading it, so the picker
// shows the old artwork as current. Picking that same artwork still has to drop the photo.
it('sends the photo removal for picked artwork even when the photo was never loaded', async () => {
  const onClose = vi.fn()
  $botMeta.set({ scout: { custom: true, imageKind: 'photo', shape: 'orb:5' } })
  render(<EditProfileDialog bot={bot} onClose={onClose} open />)
  fireEvent.click(screen.getByRole('button', { name: 'Avatar 6' }))
  await save(onClose)

  expect(saveBotMeta).toHaveBeenCalledWith(bot, expect.objectContaining({ image: null, imageKind: 'shape' }))
})

it('offers Retry, never an empty persona box, when SOUL.md could not be read', async () => {
  providePortalPresentation(atom(true))
  let readable = false
  requestForBot.mockImplementation(async (_bot, method: string) => {
    if (method === 'profiles.describe' && !readable) {
      throw new Error('Could not read SOUL.md: EACCES')
    }

    if (method === 'model.options') {
      return { providers: [{ models: ['a-model'], slug: 'nous' }] }
    }

    return method === 'profiles.describe' ? { soul: '# Persona' } : {}
  })
  const onClose = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <EditProfileDialog bot={bot} onClose={onClose} open />
    </QueryClientProvider>
  )
  fireEvent.click(screen.getByRole('button', { name: /advanced|model/i }))

  expect(await screen.findByText('Could not read SOUL.md: EACCES')).toBeTruthy()
  // Title and Description only: no persona box to type into.
  expect(screen.getAllByRole('textbox')).toHaveLength(2)

  readable = true
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  expect(await screen.findByDisplayValue('# Persona')).toBeTruthy()
  // A model without a provider cannot be saved. The dialog closes over it, so the message is all that says so: it stays.
  fireEvent.change(await screen.findByPlaceholderText('editor.gatewayDefault'), { target: { value: 'my-model' } })
  await save(onClose)
  // Newest first; the saves above left theirs.
  expect($notifications.get()[0]).toMatchObject({
    closesAfterMs: undefined,
    message: expect.stringContaining('sectionsFailed')
  })
  expect(requestForBot.mock.calls.some(call => call[1] === 'profiles.configure')).toBe(false)
})
