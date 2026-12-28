// @vitest-environment jsdom
import type * as Sdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as AvatarImage from './avatar-image'
import type * as Data from './data'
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
