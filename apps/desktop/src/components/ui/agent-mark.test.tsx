import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { BotBadge } from '@/plugins/hermes-bots/avatar'
import { $portalAgentAvatars } from '@/store/portal-agent-avatar'
import { $profileColors } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $profileColors.set({})
  $portalAgentAvatars.set({})
})

const badge = (extra?: { color?: string; image?: string; shape?: string }) => (
  <div data-testid="badge">
    <BotBadge
      color={extra?.color ?? '#00f279'}
      image={extra?.image}
      name="research"
      shape={extra?.shape ?? 'orb:137:inv'}
      size={24}
    />
  </div>
)

it('draws a bot as the redesign’s circular artwork orb with its mask, index, invert flag, and size', () => {
  $shellChoice.set(true)
  $profileColors.set({ research: '#00f279' })
  render(badge())

  const orb = screen
    .getByTestId('badge')
    .querySelector('[data-bot-face="research"] > [data-slot="agent-orb"]') as HTMLElement

  expect(orb).not.toBeNull()
  expect(orb.querySelector('svg[data-bot-face], svg[data-hb-math]')).toBeNull()
  expect(orb.dataset.mask).toBe('green')
  expect(orb.dataset.avatarIndex).toBe('137')
  expect(orb.dataset.inverted).toBe('true')
  expect(orb.style.width).toBe('24px')
  expect(orb.style.height).toBe('24px')
})

it('renders a custom uploaded photo cleanly inside the circular orb in redesign', () => {
  $shellChoice.set(true)
  render(badge({ image: 'data:image/png;base64,iVBORw0KGgo=' }))

  const orb = screen
    .getByTestId('badge')
    .querySelector('[data-bot-face="research"] > [data-slot="agent-orb"]') as HTMLElement
  const img = orb.querySelector('img')

  expect(img).not.toBeNull()
  expect(img?.getAttribute('src')).toBe('data:image/png;base64,iVBORw0KGgo=')
})

it('keeps the bot’s own face in classic when using legacy shapes', () => {
  $shellChoice.set(false)
  render(badge({ color: '#cc8855', shape: 'drop' }))

  expect(screen.getByTestId('badge').querySelector('svg')).not.toBeNull()
  expect(screen.getByTestId('badge').querySelector('img')).toBeNull()
  // One marker per bot: a row is looked up by it.
  expect(screen.getByTestId('badge').querySelectorAll('[data-bot-face="research"]')).toHaveLength(1)
})
