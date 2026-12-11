import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hiddenTreePanes, $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $approvalModes } from '@/store/approval-mode'
import { $focusedTreePaneId } from '@/store/session-focus'
import { providePortalPresentation } from '@/store/shell-presentation'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { useApprovalModeStatusbarItem } from './approval-mode-menu'

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
})

afterEach(() => {
  cleanup()
  $approvalModes.set({})
})

function Harness({
  gatewayState = 'open',
  profile = 'default',
  requestGateway
}: {
  gatewayState?: string
  profile?: string
  requestGateway: (method: string, params?: Record<string, unknown>) => Promise<unknown>
}) {
  const item = useApprovalModeStatusbarItem(profile, requestGateway, gatewayState)

  return (
    <MemoryRouter>
      <StatusbarControls items={[item]} />
    </MemoryRouter>
  )
}

describe('approval mode statusbar item', () => {
  it('scopes the hint to workspaces that declare per-profile approvals without extra mode reads', async () => {
    const previousTree = $layoutTree.get()
    const previousGroup = $activeTreeGroup.get()
    const previousHidden = $hiddenTreePanes.get()
    const room = 'plugin-workspace:room'
    const generic = 'plugin-workspace:generic'
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ value: 'off' }))
    const configReads = () => requestGateway.mock.calls.filter(([method]) => method === 'config.get').length

    const disposers = [
      registry.register({ area: 'panes', data: { approvalScope: 'per-profile' }, id: room }),
      registry.register({ area: 'panes', data: {}, id: generic })
    ]

    const layout = (roomActive: string, genericGroup = false) =>
      split('row', [
        group(['workspace'], { id: 'chat' }),
        group(genericGroup ? [generic] : [room, 'preview'], {
          active: genericGroup ? generic : roomActive,
          id: 'plugin'
        }),
        group(['files'], { id: 'side' })
      ])

    try {
      act(() => {
        $layoutTree.set(layout(room))
        $activeTreeGroup.set('chat')
        $activeTreeGroup.set('plugin')
      })
      render(<Harness requestGateway={requestGateway} />)
      expect(screen.getByRole('button', { name: 'Per profile' })).toBeTruthy()
      // Navigation never re-reads the mode: a read issued mid-write would supersede the write.
      expect(configReads()).toBe(1)

      act(() => $activeTreeGroup.set('side'))
      expect(screen.getByRole('button', { name: 'Per profile' })).toBeTruthy()
      expect($focusedTreePaneId.get()).toBe('workspace')

      // A preview fronting the room's group covers the room without leaving it.
      act(() => {
        $layoutTree.set(layout('preview'))
        $activeTreeGroup.set('plugin')
      })
      expect(screen.getByRole('button', { name: 'Per profile' })).toBeTruthy()
      act(() => $hiddenTreePanes.set(new Set([room])))
      await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
      act(() => $hiddenTreePanes.set(new Set()))

      act(() => $activeTreeGroup.set('chat'))
      await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())

      act(() => {
        $layoutTree.set(layout(room))
        $activeTreeGroup.set('plugin')
      })
      expect(screen.getByRole('button', { name: 'Per profile' })).toBeTruthy()
      act(() => $hiddenTreePanes.set(new Set([room])))
      expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy()
      act(() => $hiddenTreePanes.set(new Set()))

      // A workspace that declares no approval scope keeps the profile's menu.
      act(() => {
        $layoutTree.set(layout(room, true))
        $activeTreeGroup.set('plugin')
      })
      expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy()

      // A preview covering the remembered chat keeps the chat's menu while a room is visible beside it.
      const chatBehindPreview = (active: string) =>
        split('row', [group(['workspace', 'preview'], { active, id: 'chat' }), group([room], { id: 'plugin' })])

      act(() => {
        $layoutTree.set(chatBehindPreview('workspace'))
        $activeTreeGroup.set('chat')
      })
      act(() => $layoutTree.set(chatBehindPreview('preview')))
      expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy()
      expect(configReads()).toBe(1)
    } finally {
      cleanup()
      disposers.forEach(dispose => dispose())
      $hiddenTreePanes.set(previousHidden)
      $layoutTree.set(previousTree)
      $activeTreeGroup.set(previousGroup)
    }
  })

  it('writes the selected mode through the gateway and updates its shared trigger label', async () => {
    const requestGateway = vi.fn(async (_method, params) => ({ value: params?.value ?? 'smart' }))
    render(<Harness profile="work" requestGateway={requestGateway} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: /smart/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /manual/i }))

    await waitFor(() => {
      // The menu shows the "work" profile, so the write must name it (#125969); an unscoped
      // `config.set` would edit whichever profile the backend was launched with instead.
      expect(requestGateway).toHaveBeenCalledWith('config.set', {
        key: 'approvals.mode',
        value: 'manual',
        profile: 'work'
      })
      expect(screen.getByRole('button', { name: /manual/i })).toBeTruthy()
    })
  })

  it('syncs once the gateway opens instead of sitting on the pre-sync default', async () => {
    // Boot order: the shell (and this chip) mount while the socket is still
    // connecting, so the sync must wait for 'open' — and then actually run.
    // A sync attempted while connecting rejects ("Hermes gateway
    // unavailable") and, swallowed, would leave the chip on its optimistic
    // 'smart' default for the whole session even though the configured mode
    // is 'off'.
    const requestGateway = vi.fn(async () => ({ value: 'off' }))

    const { rerender } = render(<Harness gatewayState="connecting" profile="boot" requestGateway={requestGateway} />)

    expect(requestGateway).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /smart/i })).toBeTruthy()

    rerender(<Harness gatewayState="open" profile="boot" requestGateway={requestGateway} />)

    await waitFor(() => {
      expect(requestGateway).toHaveBeenCalledWith('config.get', { key: 'approvals.mode', profile: 'boot' })
      expect(screen.getByRole('button', { name: /off/i })).toBeTruthy()
    })
  })
})

/** Unconditional rules of a stylesheet in source order (rules inside @media/@supports are skipped). */
function topLevelRules(css: string): Array<{ selector: string; body: string }> {
  const text = css.replace(/\/\*[\s\S]*?\*\//g, '')
  const rules: Array<{ selector: string; body: string }> = []
  let depth = 0
  let start = 0
  let selector = ''

  for (let i = 0; i < text.length; i++) {
    if (text[i] === '{') {
      if (depth === 0) {
        selector = text.slice(start, i).trim()
        start = i + 1
      }

      depth++
    } else if (text[i] === '}') {
      depth--

      if (depth === 0) {
        if (!selector.startsWith('@')) {
          rules.push({ body: text.slice(start, i), selector })
        }

        start = i + 1
      }
    }
  }

  return rules
}

describe('approval mode Off on the redesign status bar', () => {
  afterEach(() => {
    providePortalPresentation(atom(false))
    delete window.document.documentElement.dataset.shell
  })

  // The bar restyles every chip the same (`portal-status-bar.css`), so Off must win its own fill and ink
  // there, and keep the slashed shield the classic bar draws: a chat running without approvals stands out.
  it('gives Off its own fill, ink and slashed shield, while Smart and Manual stay alike', async () => {
    const rules = topLevelRules(readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-status-bar.css'), 'utf8'))

    const declared = (el: Element, property: string) =>
      rules
        .filter(rule => el.matches(rule.selector))
        .map(rule => new RegExp(`(?:^|;)\\s*${property}\\s*:\\s*([^;]+)`).exec(rule.body)?.[1].trim())
        .filter(Boolean)
        .at(-1)

    window.document.documentElement.dataset.shell = 'portal'
    providePortalPresentation(atom(true))

    const chipFor = async (mode: 'manual' | 'off' | 'smart') => {
      act(() => $approvalModes.set({ default: mode }))
      const view = render(<Harness requestGateway={vi.fn(async () => ({ value: mode }))} />)
      const button = await waitFor(() => screen.getByRole('button', { name: new RegExp(`^${mode}$`, 'i') }))
      // The bar puts each item's element straight into its chip box.
      const chip = button.ownerDocument.createElement('div')
      chip.dataset.slot = 'portal-status-bar-chip'
      button.ownerDocument.body.append(chip)
      chip.append(button)

      const look = {
        background: declared(button, 'background'),
        color: declared(button, 'color'),
        glyph: button.querySelector('svg')?.innerHTML
      }

      chip.remove()
      view.unmount()

      return look
    }

    const smart = await chipFor('smart')
    const manual = await chipFor('manual')
    const off = await chipFor('off')

    expect(manual).toEqual(smart)
    expect(off.background).not.toBe(smart.background)
    expect(off.color).not.toBe(smart.color)
    expect(off.glyph).toBeTruthy()
    expect(off.glyph).not.toBe(smart.glyph)
  })
})
