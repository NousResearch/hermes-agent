// @vitest-environment jsdom
import { contrastRatio, relativeLuminance } from '@hermes/shared/color'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'

import { AppearanceOverview } from '@/app/settings/appearance-overview'
import { registry } from '@/contrib/registry'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import { hexToOklch } from '@/themes/color'
import {
  derivePaneSurfacePalette,
  derivePaneSurfaceVars,
  normalizePaneColorPick
} from '@/themes/pane-surface-color'
import { apcaLc, BASE_COLOR_SWATCHES, type DARK_VARIANTS } from '@/themes/precision-studio'

import { $layoutEditMode } from '../edit-mode'

import { group, split } from './model'
import {
  $paneSurfaceColors,
  pruneUnknownPaneColors,
  resetPaneSurfaceColors,
  sanitizePaneColors,
  setPaneSurfaceColor
} from './pane-colors'
import {
  applyLayoutPreset,
  deleteUserPreset,
  layoutPresetPaneColors,
  saveCurrentLayoutAs,
  snapshotChatLayout
} from './presets'
import { TreeEditBar } from './renderer/edit-bar'
import { TreeGroup } from './renderer/tree-group'
import { $layoutTree, adoptContributedPanes, declareDefaultTree, resetLayoutTree } from './store'

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
})

const disposers: Array<() => void> = []

function registerPane(id: string, title: string) {
  disposers.push(
    registry.register({
      id,
      area: 'panes',
      title,
      render: () => <div data-testid={`pane-body-${id}`}>{title} body</div>
    })
  )
}

beforeEach(() => {
  window.localStorage.clear()
  $layoutEditMode.set(false)
  resetPaneSurfaceColors()
})

afterEach(() => {
  cleanup()
  $layoutEditMode.set(false)
  resetPaneSurfaceColors()

  while (disposers.length > 0) {
    disposers.pop()?.()
  }
})

describe('per-pane surface derivation guardrails', () => {
  const PICKS = [...BASE_COLOR_SWATCHES.map(s => s.id), '#ff0000', '#00ff00', '#0000ff', '#ffffff', '#050505']

  const MODES: ReadonlyArray<{ mode: 'light' | 'dark'; variant: (typeof DARK_VARIANTS)[number] }> = [
    { mode: 'light', variant: 'default' },
    { mode: 'dark', variant: 'default' },
    { mode: 'dark', variant: 'dimmed' },
    { mode: 'dark', variant: 'high-contrast' }
  ]

  it('normalizes swatch ids, custom hexes, and follow-theme sentinels without collapsing slate', () => {
    expect(normalizePaneColorPick('slate')).toBe('slate')
    expect(normalizePaneColorPick('PINE')).toBe('pine')
    expect(normalizePaneColorPick('#123456')).toBe('custom:#123456')
    expect(normalizePaneColorPick('custom:#abc')).toBe('custom:#aabbcc')
    expect(normalizePaneColorPick('follow')).toBeNull()
    expect(normalizePaneColorPick('')).toBeNull()
    expect(normalizePaneColorPick('not-a-color')).toBeNull()
    expect(normalizePaneColorPick(null)).toBeNull()
  })

  it('enforces monotonic elevation, low-chroma clamp, WCAG AA + APCA text, and focus ring contrast per pane', () => {
    for (const pick of PICKS) {
      for (const { mode, variant } of MODES) {
        const palette = derivePaneSurfacePalette(pick, mode, variant)
        expect(palette, `${pick} ${mode}/${variant}`).not.toBeNull()
        const p = palette!

        const chain =
          mode === 'dark'
            ? [p.surfaces.inset, p.surfaces.canvas, p.surfaces.sidebar, p.surfaces.stage, p.surfaces.card, p.surfaces.control, p.surfaces.elevated]
            : [p.surfaces.inset, p.surfaces.canvas, p.surfaces.sidebar, p.surfaces.stage, p.surfaces.card, p.surfaces.elevated]

        for (let i = 1; i < chain.length; i += 1) {
          expect(relativeLuminance(chain[i])!).toBeGreaterThan(relativeLuminance(chain[i - 1])!)
        }

        const chromaCap = mode === 'dark' ? (variant === 'high-contrast' ? 0.016 : 0.026) : 0.024

        for (const hex of Object.values(p.surfaces)) {
          expect(hexToOklch(hex)!.c).toBeLessThanOrEqual(chromaCap)
        }

        const isHc = mode === 'dark' && variant === 'high-contrast'

        for (const surface of [p.surfaces.sidebar, p.surfaces.stage, p.surfaces.card, p.surfaces.elevated]) {
          expect(contrastRatio(p.text.primary, surface) ?? 0).toBeGreaterThanOrEqual(isHc ? 12.0 : 9.0)
          expect(Math.abs(apcaLc(p.text.primary, surface))).toBeGreaterThanOrEqual(isHc ? 95 : 85)
          expect(contrastRatio(p.text.secondary, surface) ?? 0).toBeGreaterThanOrEqual(isHc ? 7.5 : 5.5)
          expect(Math.abs(apcaLc(p.text.secondary, surface))).toBeGreaterThanOrEqual(isHc ? 75 : 60)
          expect(contrastRatio(p.brand.focusRing, surface) ?? 0).toBeGreaterThanOrEqual(isHc ? 4.5 : 3.0)
        }
      }
    }
  })

  it('re-derives light and dark scoped CSS variables from the same stored hue intent', () => {
    const darkVars = derivePaneSurfaceVars('pine', { isSidebarPane: false, mode: 'dark', variant: 'default' })
    const lightVars = derivePaneSurfaceVars('pine', { isSidebarPane: false, mode: 'light', variant: 'default' })
    const sidebarVars = derivePaneSurfaceVars('pine', { isSidebarPane: true, mode: 'dark', variant: 'default' })

    expect(darkVars).not.toBeNull()
    expect(lightVars).not.toBeNull()
    expect(relativeLuminance(lightVars!['--pane-surface-bg'])!).toBeGreaterThan(0.8)
    expect(relativeLuminance(darkVars!['--pane-surface-bg'])!).toBeLessThan(0.1)
    expect(sidebarVars!['--pane-surface-bg']).toBe(sidebarVars!['--portal-sidebar-background'])
    expect(darkVars!['--pane-surface-bg']).toBe(darkVars!['--portal-surface-stage'])
    expect(darkVars!['--ui-editor-surface-background']).toBe(darkVars!['--pane-surface-bg'])
    expect(darkVars!['--ring']).toBe(darkVars!['--portal-focus-ring-color'])
  })
})

describe('per-pane colour persistence, presets, reset, and unknown-pane validation', () => {
  it('sanitizes invalid values and drops unknown pane ids on load and hydration', () => {
    expect(
      sanitizePaneColors(
        {
          files: 'pine',
          browser: '#224433',
          unknownPane: 'plum',
          badColor: 'neon-garbage',
          '': 'slate'
        },
        new Set(['files', 'browser'])
      )
    ).toEqual({
      files: 'pine',
      browser: 'custom:#224433'
    })

    registerPane('workspace', 'Chat')
    registerPane('files', 'Files')

    const tree = split('row', [group(['workspace'], { id: 'g-chat' }), group(['files'], { id: 'g-files' })])
    declareDefaultTree(tree)
    $layoutTree.set(tree)

    setPaneSurfaceColor('files', 'warm-stone')
    setPaneSurfaceColor('ghost-removed-pane', 'indigo')
    expect($paneSurfaceColors.get()).toEqual({ files: 'warm-stone', 'ghost-removed-pane': 'indigo' })

    adoptContributedPanes()
    expect($paneSurfaceColors.get()).toEqual({ files: 'warm-stone' })

    pruneUnknownPaneColors(new Set(['workspace']))
    expect($paneSurfaceColors.get()).toEqual({})
  })

  it('round-trips per-pane colours in saved user layout presets and snapshot undo', () => {
    registerPane('sessions', 'Chats')
    registerPane('workspace', 'Chat')
    registerPane('files', 'Files')
    registerPane('browser', 'Browser')

    const tree = split('row', [
      group(['sessions'], { id: 'g-sessions' }),
      group(['workspace'], { id: 'g-chat' }),
      group(['files'], { id: 'g-files' }),
      group(['browser'], { id: 'g-browser' })
    ])

    declareDefaultTree(tree)
    $layoutTree.set(tree)

    setPaneSurfaceColor('sessions', 'warm-stone')
    setPaneSurfaceColor('files', 'pine')
    setPaneSurfaceColor('browser', '#2a1f3d')

    saveCurrentLayoutAs('Studio Trio')
    const savedId = 'user-studio-trio'

    try {
      expect(layoutPresetPaneColors(savedId)).toEqual({
        sessions: 'warm-stone',
        files: 'pine',
        browser: 'custom:#2a1f3d'
      })

      const undo = snapshotChatLayout()
      resetPaneSurfaceColors()
      expect($paneSurfaceColors.get()).toEqual({})

      undo.revert()
      expect($paneSurfaceColors.get()).toEqual({
        sessions: 'warm-stone',
        files: 'pine',
        browser: 'custom:#2a1f3d'
      })

      resetPaneSurfaceColors()
      applyLayoutPreset(savedId, tree)
      expect($paneSurfaceColors.get()).toEqual({
        sessions: 'warm-stone',
        files: 'pine',
        browser: 'custom:#2a1f3d'
      })

      resetLayoutTree()
      expect($paneSurfaceColors.get()).toEqual({})
    } finally {
      deleteUserPreset(savedId)
    }
  })
})

describe('layout edit mode panel colour UI, visibility, and accessibility', () => {
  it('hides colour controls outside edit mode while keeping scoped CSS variables applied on the pane', () => {
    registerPane('files', 'Files')
    const node = group(['files'], { id: 'zone-files' })

    setPaneSurfaceColor('files', 'pine')
    $layoutEditMode.set(false)

    const { container } = render(<TreeGroup node={node} />)
    const zone = container.querySelector<HTMLElement>('[data-tree-group="zone-files"]')!

    expect(zone.dataset.paneSurfaceTinted).toBe('true')
    expect(zone.style.getPropertyValue('--pane-surface-bg')).toMatch(/^#[0-9a-f]{6}$/)
    expect(zone.style.getPropertyValue('--ui-editor-surface-background')).toBe(
      zone.style.getPropertyValue('--pane-surface-bg')
    )
    expect(container.querySelector('[data-pane-color-trigger="files"]')).toBeNull()
  })

  it('exposes labelled swatch controls in edit mode, supports keyboard and custom hex, and resets from edit bar', () => {
    registerPane('files', 'Files')
    registerPane('overview', 'Overview')
    const filesNode = group(['files'], { id: 'zone-files' })
    const overviewNode = group(['overview'], { id: 'zone-overview' })

    $layoutEditMode.set(true)

    render(
      <>
        <TreeEditBar />
        <TreeGroup node={filesNode} />
        <TreeGroup node={overviewNode} />
      </>
    )

    const filesTrigger = screen.getByRole('button', { name: 'Panel colour for Files' })
    const overviewTrigger = screen.getByRole('button', { name: 'Panel colour for Overview' })
    const resetBtn = screen.getByRole('button', { name: 'Reset colours' })

    expect(filesTrigger.getAttribute('aria-haspopup')).toBe('dialog')
    expect(overviewTrigger.getAttribute('aria-haspopup')).toBe('dialog')
    expect((resetBtn as HTMLButtonElement).disabled).toBe(true)

    fireEvent.click(filesTrigger)
    const dialog = screen.getByRole('dialog', { name: 'Panel colour for Files' })

    const followBtn = within(dialog).getByRole('button', { name: 'Follow theme' })
    expect(followBtn.getAttribute('aria-pressed')).toBe('true')

    const pineBtn = within(dialog).getByRole('button', { name: 'Pine' })
    fireEvent.click(pineBtn)
    expect($paneSurfaceColors.get().files).toBe('pine')
    expect(pineBtn.getAttribute('aria-pressed')).toBe('true')
    expect((resetBtn as HTMLButtonElement).disabled).toBe(false)

    const hexInput = within(dialog).getByLabelText('Custom panel colour hex')
    fireEvent.change(hexInput, { target: { value: '#2b3a4a' } })
    expect($paneSurfaceColors.get().files).toBe('custom:#2b3a4a')

    // Escape closes the popover cleanly.
    fireEvent.keyDown(dialog, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Panel colour for Files' })).toBeNull()

    // Reset colours button in Layouts palette clears overrides without exiting edit mode.
    fireEvent.click(resetBtn)
    expect($paneSurfaceColors.get()).toEqual({})
    expect($layoutEditMode.get()).toBe(true)
    expect((resetBtn as HTMLButtonElement).disabled).toBe(true)
  })

  it('opens layout edit mode from the Settings -> Appearance entry point', () => {
    render(
      <MemoryRouter initialEntries={['/settings?tab=appearance']}>
        <QueryClientProvider client={new QueryClient()}>
          <AppearanceOverview advanced={null} />
        </QueryClientProvider>
      </MemoryRouter>
    )

    expect(screen.getByText('Advanced: panel colours…')).toBeTruthy()
    expect($layoutEditMode.get()).toBe(false)

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: 'Edit panel colours' }))
    })

    expect($layoutEditMode.get()).toBe(true)
  })
})
