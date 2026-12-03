// @vitest-environment jsdom
import type * as Sdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as AvatarImage from './avatar-image'
import { EditProfileDialog } from './edit-profile-dialog'
import type * as ProfileConfig from './profile-config'
import type { RosterRow } from './types'

vi.mock('@hermes/plugin-sdk', async importOriginal => ({
  ...(await importOriginal<typeof Sdk>()),
  usePortalShell: () => true
}))

vi.mock('./profile-config', async importOriginal => ({
  ...(await importOriginal<typeof ProfileConfig>()),
  AdvancedProfileConfig: () => <div data-testid="advanced-config" />
}))

vi.mock('./avatar-image', async importOriginal => ({
  ...(await importOriginal<typeof AvatarImage>()),
  probeImagen: () => undefined
}))

const bot = { name: 'scout', title: 'Scout', description: '' } as unknown as RosterRow

afterEach(cleanup)

const pickerFrame = () =>
  document.querySelector<HTMLElement>('[data-slot="agent-orb-picker"]')!.parentElement as HTMLElement

// #163640: the artwork grid's 8 columns divide the picker's width, so opening
// Advanced (which widens the dialog) blew each orb up from ~32px to ~150px.
// The picker's width must not follow the dialog's.
it('keeps the artwork picker at one capped width whether Advanced is open or closed', () => {
  render(<EditProfileDialog bot={bot} onClose={vi.fn()} open />)

  const closedCap = getComputedStyle(pickerFrame()).maxWidth

  fireEvent.click(screen.getByRole('button', { name: /advanced/i }))
  expect(screen.getByTestId('advanced-config')).toBeTruthy()

  const openCap = getComputedStyle(pickerFrame()).maxWidth

  expect(closedCap).not.toBe('')
  expect(closedCap).not.toBe('none')
  expect(openCap).toBe(closedCap)
})
