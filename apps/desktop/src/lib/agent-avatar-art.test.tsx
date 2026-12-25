// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { AgentOrb } from '@/components/ui/agent-orb'
import { PORTAL_AVATAR_COUNT, PORTAL_AVATAR_GRID } from '@/store/portal-agent-avatar'

import { agentAvatarArt, AVATAR_SHEET_GRID } from './agent-avatar-art'

afterEach(cleanup)

const all = Array.from({ length: PORTAL_AVATAR_COUNT }, (_, index) => ({ index, ...agentAvatarArt(index) }))

it('gives every avatar its own cell across sixteen sub-sheets', () => {
  expect(new Set(all.map(art => art.url)).size).toBe(16)
  expect(new Set(all.map(art => `${art.url} ${art.row} ${art.column}`)).size).toBe(PORTAL_AVATAR_COUNT)
})

it('keeps each avatar at its place in the whole artwork', () => {
  for (const { column, index, row, url } of all) {
    const sheet = Number(/agent-avatars-(\d\d)\.webp/.exec(url)![1])
    const wholeRow = Math.floor(sheet / AVATAR_SHEET_GRID) * AVATAR_SHEET_GRID + row
    const wholeColumn = (sheet % AVATAR_SHEET_GRID) * AVATAR_SHEET_GRID + column

    expect(wholeRow * PORTAL_AVATAR_GRID + wholeColumn).toBe(index)
  }
})

it('paints an orb from its own sub-sheet only', () => {
  const { container } = render(<AgentOrb image={null} index={137} />)
  const art = container.querySelector<HTMLElement>('.portal-agent-orb-art')!

  // 137 is row 8, column 9: the first row and second column of sub-sheet 10.
  expect(art.style.backgroundImage).toContain('agent-avatars-10')
  expect(art.style.backgroundPosition).toBe(`${(1 / 3) * 100}% 0%`)
})
