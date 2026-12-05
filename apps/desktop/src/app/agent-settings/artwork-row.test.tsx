// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import type * as ReactQuery from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $portalAgentAvatars, $portalAgentPhotos, setPortalAgentAvatar } from '@/store/portal-agent-avatar'
import type * as AvatarSync from '@/store/portal-agent-avatar-sync'
import type * as ShellVariant from '@/store/shell-variant'
import type { ProfileInfo } from '@/types/hermes'

import { AgentGeneralSettings } from './settings-general'

// Read the shipped stylesheet directly so Vitest's CSS stub never masks real rules.
const settingsEditorCss = readFileSync(resolve(process.cwd(), 'src/app/agent-settings/settings-editor.css'), 'utf8')

const TEST_PHOTO =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

const PROFILE: ProfileInfo = {
  has_env: false,
  is_default: true,
  model: null,
  name: 'default',
  path: '/tmp/default',
  provider: null,
  skill_count: 0
}

vi.mock('@tanstack/react-query', async importOriginal => ({
  ...(await importOriginal<typeof ReactQuery>()),
  useQuery: () => ({ data: { profiles: [PROFILE] }, isError: false, isPending: false })
}))

vi.mock('@/store/shell-variant', async importOriginal => ({
  ...(await importOriginal<typeof ShellVariant>()),
  usePortalShell: () => true
}))

vi.mock('@/store/portal-agent-avatar-sync', async importOriginal => ({
  ...(await importOriginal<typeof AvatarSync>()),
  persistPortalAgentAppearance: vi.fn(async (_owner, patch: AvatarSync.PortalAgentAppearancePatch) => {
    setPortalAgentAvatar('default', patch, 'local')
  }),
  syncProfileAvatarFromGateway: vi.fn(async () => undefined)
}))

afterEach(() => {
  cleanup()
  for (const el of window.document.head.querySelectorAll('style[data-artwork-row-test]')) {
    el.remove()
  }
  $portalAgentAvatars.set({})
  $portalAgentPhotos.set({})
  vi.clearAllMocks()
})

function isContainerRule(rule: CSSRule): rule is CSSRule & { conditionText: string; cssRules: CSSRuleList } {
  return 'conditionText' in rule && 'cssRules' in rule
}

/** Flatten parsed CSSOM rules matching a given unnamed row container width (in rem) so jsdom's
 *  getComputedStyle reflects real @container cascade precedence without layout. */
function mountSettingsStylesForRowWidth(rowWidthRem: number): void {
  const doc = window.document
  const parserStyle = doc.createElement('style')
  parserStyle.dataset.artworkRowTest = 'parser'
  parserStyle.textContent = settingsEditorCss
  doc.head.appendChild(parserStyle)

  const sheet = parserStyle.sheet
  const activeChunks: string[] = []

  if (sheet) {
    for (const rule of Array.from(sheet.cssRules)) {
      if (isContainerRule(rule)) {
        const cond = String(rule.conditionText).trim()
        const minMatch = /^\(min-width:\s*([\d.]+)rem\)$/.exec(cond)

        if (minMatch && rowWidthRem >= Number(minMatch[1])) {
          for (const inner of Array.from(rule.cssRules)) {
            activeChunks.push(inner.cssText)
          }
        }
      } else {
        activeChunks.push(rule.cssText)
      }
    }
  }

  parserStyle.remove()

  const activeStyle = doc.createElement('style')
  activeStyle.dataset.artworkRowTest = 'active'
  activeStyle.textContent = activeChunks.join('\n')
  doc.head.appendChild(activeStyle)
}

function renderGeneralSettings(rowWidthRem: number) {
  mountSettingsStylesForRowWidth(rowWidthRem)

  return render(
    <MemoryRouter initialEntries={['/settings?agentProfile=default&panel=settings&tab=agent:general']}>
      <section className="agent-settings-body">
        <AgentGeneralSettings
          onProfileRenamed={vi.fn(async () => undefined)}
          owner={{ connectionId: 'local', profile: 'default' }}
        />
      </section>
    </MemoryRouter>
  )
}

function artworkElements(container: HTMLElement) {
  const root = container.querySelector<HTMLElement>('.agent-avatar-setting')!
  const row = root.querySelector<HTMLElement>('[data-slot="settings-row"]')!
  const grid = row.firstElementChild as HTMLElement
  const actionCol = grid.children[1] as HTMLElement
  const actions = root.querySelector<HTMLElement>('.agent-avatar-setting-actions')!

  return { actionCol, actions, grid }
}

it('start-aligns artwork actions on narrow/stacked rows so wrapped controls never orphan right-aligned', () => {
  setPortalAgentAvatar('default', { image: TEST_PHOTO }, 'local')
  const { container } = renderGeneralSettings(24)
  const { actions } = artworkElements(container)

  expect(getComputedStyle(actions).justifyContent).toBe('flex-start')
})

it('keeps artwork stacked and uncapped at medium row widths (28rem..42rem) while sibling rows stay capped', () => {
  setPortalAgentAvatar('default', { image: TEST_PHOTO }, 'local')
  const { container } = renderGeneralSettings(32)
  const { actionCol, actions, grid } = artworkElements(container)

  expect(getComputedStyle(grid).gridTemplateColumns).toBe('minmax(0, 1fr)')
  expect(getComputedStyle(actionCol).maxWidth).toBe('none')
  expect(getComputedStyle(actions).justifyContent).toBe('flex-start')

  // Sibling non-artwork rows (e.g. Name) still keep the 16rem control column cap.
  const nameRow = container.querySelector<HTMLElement>('[data-slot="settings-row"]')!
  const nameActionCol = nameRow.firstElementChild!.children[1] as HTMLElement
  expect(getComputedStyle(nameActionCol).maxWidth).toBe('16rem')
})

it('drops the 16rem cap and aligns artwork actions beside the label at wide desktop widths (>= 42rem)', () => {
  setPortalAgentAvatar('default', { image: TEST_PHOTO }, 'local')
  const { container } = renderGeneralSettings(48)
  const { actionCol, actions, grid } = artworkElements(container)

  expect(getComputedStyle(grid).gridTemplateColumns).toBe('minmax(12rem, 1fr) minmax(0, auto)')
  expect(getComputedStyle(actionCol).maxWidth).toBe('none')
  expect(getComputedStyle(actionCol).justifySelf).toBe('end')
  expect(getComputedStyle(actions).justifyContent).toBe('flex-end')
})

it('renders the preview orb with Choose artwork, Upload photo, and conditional Remove photo', () => {
  const { container } = renderGeneralSettings(48)
  const { actions } = artworkElements(container)

  expect(actions.querySelector('[data-slot="agent-orb"]')).not.toBeNull()
  expect(screen.getByRole('button', { name: 'Choose artwork' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Upload photo' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Remove photo' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Choose artwork' }))
  expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy()
  expect(container.querySelector('[data-slot="agent-orb-picker"]')).not.toBeNull()

  act(() => {
    setPortalAgentAvatar('default', { image: TEST_PHOTO }, 'local')
  })
  expect(screen.getByRole('button', { name: 'Remove photo' })).toBeTruthy()
})
