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
  window.document.querySelector<HTMLElement>('[data-slot="agent-orb-picker"]')!.parentElement as HTMLElement

// The artwork grid lays out 8 equal columns across the picker's width (agent-orb.css).
const GRID_COLUMNS = 8

// jsdom has no layout, so the widest a grid cell can get is read from the bound that
// guarantees it: the picker's resolved max-width. Only an absolute length bounds the
// cell; a relative one (100%, vw, none) lets it follow the dialog. Returns NaN otherwise.
const widestCellPx = () => {
  const cap = getComputedStyle(pickerFrame()).maxWidth
  const [, amount, unit] = /^([\d.]+)(px|rem)$/.exec(cap) ?? []

  return (Number(amount) * (unit === 'rem' ? 16 : 1)) / GRID_COLUMNS
}

// #163640: the artwork grid's 8 columns divide the picker's width. The dialog
// used to widen when Advanced opened, which blew each orb up from ~32px to
// ~150px; the picker's own cap now keeps the orb size fixed at any dialog
// width. A grid cell's widest size must stay small and identical with Advanced
// open or closed.
it('bounds each artwork cell to the same small size whether Advanced is open or closed', () => {
  render(<EditProfileDialog bot={bot} onClose={vi.fn()} open />)

  const closedCell = widestCellPx()

  fireEvent.click(screen.getByRole('button', { name: /advanced/i }))
  expect(screen.getByTestId('advanced-config')).toBeTruthy()

  const openCell = widestCellPx()

  expect(closedCell).toBeLessThanOrEqual(40)
  expect(openCell).toBe(closedCell)
})
