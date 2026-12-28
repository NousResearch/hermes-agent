// @vitest-environment jsdom
import type * as Sdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as AvatarImage from './avatar-image'
import type * as Data from './data'
import { $botMeta } from './data'
import { EditProfileDialog } from './edit-profile-dialog'
import type * as Routing from './routing'
import type { RosterRow } from './types'

const { requestForBot, saveBotMeta } = vi.hoisted(() => ({ requestForBot: vi.fn(), saveBotMeta: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async importOriginal => ({
  ...(await importOriginal<typeof Sdk>()),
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
