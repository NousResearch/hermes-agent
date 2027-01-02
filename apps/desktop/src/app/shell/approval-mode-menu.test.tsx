import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hiddenTreePanes, $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $approvalModes, $approvalModesManaged, reconcileApprovalModeForOwner } from '@/store/approval-mode'
import type * as Gateway from '@/store/gateway'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $activeSessionId, $yoloActive } from '@/store/session'
import { $focusedTreePaneId } from '@/store/session-focus'
import { $sessionStates, writeSessionState } from '@/store/session-states'
import { providePortalPresentation } from '@/store/shell-presentation'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { useApprovalModeStatusbarItem } from './approval-mode-menu'
import { selectApprovalModeForOwner } from './approval-owner'

type Requester = (method: string, params?: Record<string, unknown>) => Promise<unknown>

// The chip dials its owner's gateway itself; each harness render names the requester that answers.
const gatewayAnswer = vi.hoisted(() => ({ current: null as null | Requester }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof Gateway>()),
  gatewayRouteState: () => ({ gateway: {}, key: 'local', open: true }),
  requestGatewayForAgent: (
    _connectionId: null | string,
    _profile: string,
    method: string,
    params?: Record<string, unknown>
  ) => gatewayAnswer.current!(method, params)
}))

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
})

afterEach(() => {
  cleanup()
  $approvalModes.set({})
  $approvalModesManaged.set({})
  clearNotifications()
})

function Harness({
  gatewayState = 'open',
  profile = 'default',
  requestGateway
}: {
  gatewayState?: string
  profile?: string
  requestGateway: Requester
}) {
  gatewayAnswer.current = requestGateway
  const item = useApprovalModeStatusbarItem({ connectionId: 'local', profile }, gatewayState)

  return (
    <MemoryRouter>
      <StatusbarControls items={[item]} />
    </MemoryRouter>
  )
}

describe('approval mode statusbar item', () => {
  it.each([
    ['smart', 'Smart', 'YOLO'],
    ['manual', 'Manual', 'YOLO'],
    ['off', 'Off', 'Off']
  ])('follows restored and live YOLO state without changing profile mode %s', async (value, normal, bypass) => {
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ value }))
    const previous = $sessionStates.get()
    const active = $activeSessionId.get()

    try {
      $sessionStates.set({ a: { ...createClientSessionState('one'), yolo: true }, b: createClientSessionState('two') })
      $activeSessionId.set('a')
      render(<Harness requestGateway={requestGateway} />)
      await screen.findByRole('button', { name: bypass })
      act(() => $activeSessionId.set('b'))
      expect(screen.getByRole('button', { name: normal })).toBeTruthy()
      act(() => {
        writeSessionState('b', state => ({ ...state, yolo: true }))
      })
      expect(screen.getByRole('button', { name: bypass })).toBeTruthy()
      act(() => {
        writeSessionState('b', state => ({ ...state, yolo: false }))
      })
      expect(screen.getByRole('button', { name: normal })).toBeTruthy()
      expect(requestGateway.mock.calls.filter(([, params]) => params?.key === 'approvals.mode')).toHaveLength(1)
    } finally {
      cleanup()
      $activeSessionId.set(active)
      $sessionStates.set(previous)
    }
  })

  it("reads the open chat's own YOLO on attach and on return, for a gateway that never pushes it", async () => {
    const active = $activeSessionId.get()
    const previous = $sessionStates.get()
    let saved = '1'

    try {
      $sessionStates.set({ a: createClientSessionState('one') })
      $activeSessionId.set('a')
      render(
        <Harness
          requestGateway={async (_method, params) =>
            params?.key !== 'yolo' ? { value: 'smart' } : params.session_id === 'a' ? { value: saved } : {}
          }
        />
      )
      expect(await screen.findByRole('button', { name: 'YOLO' })).toBeTruthy()

      // Another window turned it off, then on again.
      for (const [value, label] of [
        ['0', 'Smart'],
        ['1', 'YOLO']
      ]) {
        saved = value
        act(() => void window.dispatchEvent(new Event('focus')))
        expect(await screen.findByRole('button', { name: label })).toBeTruthy()
      }

      // A restarted gateway's snapshot, applied after the read, puts the asking mode back.
      act(() => void writeSessionState('a', state => ({ ...state, yolo: false })))
      expect(await screen.findByRole('button', { name: 'YOLO' })).toBeTruthy()
    } finally {
      cleanup()
      $activeSessionId.set(active)
      $sessionStates.set(previous)
    }
  })

  it('shows a draft armed with YOLO as YOLO, and the menu says the modes are for the other chats', async () => {
    const active = $activeSessionId.get()

    try {
      $activeSessionId.set(null)
      $yoloActive.set(true)
      render(<Harness requestGateway={async () => ({ value: 'smart' })} />)
      fireEvent.pointerDown(await screen.findByRole('button', { name: 'YOLO' }), { button: 0 })
      expect(await screen.findByText(/^YOLO is on for this chat/)).toBeTruthy()
      expect(screen.getByRole('menuitemradio', { name: /smart/i }).getAttribute('aria-checked')).toBe('true')
    } finally {
      cleanup()
      $yoloActive.set(false)
      $activeSessionId.set(active)
    }
  })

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

    fireEvent.pointerDown(await screen.findByRole('button', { name: /^smart$/i }), { button: 0 })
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
    // Not read yet: the chip says so rather than showing an assumed Smart.
    expect(screen.getByRole('button', { name: /^unknown$/i })).toBeTruthy()

    rerender(<Harness gatewayState="open" profile="boot" requestGateway={requestGateway} />)

    await waitFor(() => {
      expect(requestGateway).toHaveBeenCalledWith('config.get', { key: 'approvals.mode', profile: 'boot' })
      expect(screen.getByRole('button', { name: /off/i })).toBeTruthy()
    })
  })

  it('surfaces a visible error and stays on the effective mode when config.set rejects', async () => {
    const refusal =
      "Cannot set 'approvals.mode': it is managed by your administrator (/etc/hermes/config.yaml) and cannot be changed."
    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'config.set') {
        throw new Error(refusal)
      }

      return { value: 'manual' }
    })

    render(<Harness profile="work" requestGateway={requestGateway} />)

    fireEvent.pointerDown(await screen.findByRole('button', { name: /^manual$/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /smart/i }))

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^manual$/i })).toBeTruthy()
      expect($notifications.get()).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            kind: 'error',
            title: 'Approval mode remains Manual',
            message: expect.stringContaining('managed by your administrator')
          })
        ])
      )
    })
  })

  // The gateway's message is only a reason code, and any chat's session.info can repaint mid-save.
  it.each([
    ['storage_unavailable', undefined, "The new mode couldn't be saved to this agent's settings."],
    ['permission_denied', 'approvals.mode', expect.stringMatching(/^Set by your administrator/)],
    ['permission_denied', undefined, "The new mode couldn't be saved to this agent's settings."]
  ])('says a refused save in words (%s, %s)', async (reason, field, message) => {
    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'config.set') {
        reconcileApprovalModeForOwner({ connectionId: 'local', profile: 'work' }, 'smart')
        throw new JsonRpcGatewayError(reason, { data: { detail: 'the reason', field, reason } })
      }

      return { value: 'smart' }
    })

    render(<Harness profile="work" requestGateway={requestGateway} />)
    fireEvent.pointerDown(await screen.findByRole('button', { name: /^smart$/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /manual/i }))

    await waitFor(() =>
      expect($notifications.get()).toMatchObject([
        { detail: 'the reason', kind: 'error', message, title: 'Approval mode remains Smart' }
      ])
    )
  })

  it('warns when config.set succeeds without changing the effective mode', async () => {
    const requestGateway = vi.fn(async () => ({ value: 'manual' }))
    render(<Harness profile="work" requestGateway={requestGateway} />)

    fireEvent.pointerDown(await screen.findByRole('button', { name: /^manual$/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /smart/i }))

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^manual$/i })).toBeTruthy()
      expect($notifications.get()).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            kind: 'warning',
            title: 'Approval mode unchanged',
            message: 'Approval mode remains Manual; the requested change did not take effect.'
          })
        ])
      )
    })
  })

  it('shows administrator-managed state and disables changes when config.get reports managed', async () => {
    const requestGateway = vi.fn(async (method: string) => ({ value: 'manual', managed: method === 'config.get' }))
    render(<Harness profile="work" requestGateway={requestGateway} />)

    const trigger = await screen.findByRole('button', { name: /^manual$/i })
    fireEvent.pointerDown(trigger, { button: 0 })
    expect(await screen.findByText(/^Set by your administrator, or by the package manager/)).toBeTruthy()
    const smart = await screen.findByRole('menuitemradio', { name: /smart/i })
    expect(smart.getAttribute('aria-disabled')).toBe('true')
    fireEvent.click(smart)

    expect(requestGateway.mock.calls.filter(([method]) => method === 'config.set')).toEqual([])
  })

  it('re-syncs managed state and effective mode when policy changes after the initial read', async () => {
    let pinned = false
    const refusal =
      "Cannot set 'approvals.mode': it is managed by your administrator (/etc/hermes/config.yaml) and cannot be changed."
    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'config.set') {
        pinned = true
        throw new Error(refusal)
      }

      return pinned ? { value: 'manual', managed: true } : { value: 'smart' }
    })

    render(<Harness profile="work" requestGateway={requestGateway} />)

    fireEvent.pointerDown(await screen.findByRole('button', { name: /^smart$/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /off/i }))

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^manual$/i })).toBeTruthy()
      expect($approvalModesManaged.get()['local::work']).toBe(true)
      expect($notifications.get()).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            kind: 'error',
            title: 'Approval mode remains Manual',
            message: expect.stringContaining('managed by your administrator')
          })
        ])
      )
    })
  })

  it('suppresses notifications for superseded writes and clears a sticky error on later success', async () => {
    const owner = { connectionId: 'local', profile: 'work' }
    const labels = { manual: 'Manual', smart: 'Smart', off: 'Off' }
    const copy = {
      managedDescription: 'Managed',
      notSaved: 'Not saved',
      unchangedTitle: 'Approval mode unchanged',
      unchangedMessage: (mode: string) => `Approval mode remains ${mode}; the requested change did not take effect.`,
      updateFailed: (mode: string) => `Approval mode remains ${mode}`
    }

    let rejectStale!: (reason?: unknown) => void
    const staleRejected = selectApprovalModeForOwner(
      () =>
        new Promise((_resolve, reject) => {
          rejectStale = reject
        }),
      owner,
      'off',
      labels,
      copy
    )
    await selectApprovalModeForOwner(async () => ({ value: 'manual' }), owner, 'manual', labels, copy)
    rejectStale(new Error('stale rejection'))
    await staleRejected
    expect($notifications.get()).toEqual([])

    let resolveStale!: (value: unknown) => void
    const staleNoop = selectApprovalModeForOwner(
      () =>
        new Promise(resolve => {
          resolveStale = resolve
        }),
      owner,
      'smart',
      labels,
      copy
    )
    await selectApprovalModeForOwner(async () => ({ value: 'manual' }), owner, 'manual', labels, copy)
    resolveStale({ value: 'manual' })
    await staleNoop
    expect($notifications.get()).toEqual([])

    await selectApprovalModeForOwner(
      async method => {
        if (method === 'config.set') {
          throw new Error('temporary failure')
        }

        return { value: 'manual' }
      },
      owner,
      'smart',
      labels,
      copy
    )
    expect($notifications.get().some(item => item.id === 'approval-mode:local::work')).toBe(true)

    let resolveRetry!: (value: unknown) => void
    const retry = selectApprovalModeForOwner(
      () =>
        new Promise(resolve => {
          resolveRetry = resolve
        }),
      owner,
      'smart',
      labels,
      copy
    )
    reconcileApprovalModeForOwner(owner, 'smart')
    resolveRetry({ value: 'smart' })
    await retry
    expect($notifications.get().some(item => item.id === 'approval-mode:local::work')).toBe(false)
  })
})

/** The redesign's real stylesheets for the bar: its design tokens and the status bar's own rules. */
const BAR_CSS = [
  'styles.css',
  ...['raw', 'color', 'type', 'space', 'shape', 'motion', 'layers', 'bridge'].map(
    name => `app/redesign/tokens/${name}.css`
  ),
  'app/redesign/portal-status-bar.css'
].map(path => readFileSync(resolve(process.cwd(), 'src', path), 'utf8'))

/** A computed value with every `var()` replaced by the root's computed custom property, recursively. A
 *  property only the running app sets (the skin's `--theme-*` colours) stays as its `var()`. */
function resolveVars(value: string, root: Element, depth = 0): string {
  return value.replace(/var\((--[\w-]+)\)/g, (reference, name: string) => {
    const next = getComputedStyle(root).getPropertyValue(name).trim()

    return next && depth < 12 ? resolveVars(next, root, depth + 1) : reference
  })
}

describe('approval mode Off on the redesign status bar', () => {
  afterEach(() => {
    providePortalPresentation(atom(false))
    delete window.document.documentElement.dataset.shell
  })

  // The bar restyles every chip the same (`portal-status-bar.css`), so Off must win its own fill and ink
  // there, and keep the slashed shield the classic bar draws: a chat running without approvals stands out.
  it('gives Off its own fill, ink and slashed shield, while Smart and Manual stay alike', async () => {
    const doc = window.document
    const sheets = BAR_CSS.map(css => {
      const style = doc.createElement('style')
      style.textContent = css
      doc.head.append(style)

      return style
    })

    window.document.documentElement.dataset.shell = 'portal'
    providePortalPresentation(atom(true))

    const chipFor = async (mode: 'manual' | 'off' | 'smart') => {
      act(() => $approvalModes.set({ 'local::default': mode }))
      const view = render(<Harness requestGateway={vi.fn(async () => ({ value: mode }))} />)
      const button = await waitFor(() => screen.getByRole('button', { name: new RegExp(`^${mode}$`, 'i') }))
      // The bar puts each item's element straight into its chip box.
      const chip = button.ownerDocument.createElement('div')
      chip.dataset.slot = 'portal-status-bar-chip'
      button.ownerDocument.body.append(chip)
      chip.append(button)

      // jsdom runs the real cascade (specificity included); custom properties resolve against the root.
      const computed = getComputedStyle(button)

      const look = {
        background: resolveVars(computed.getPropertyValue('background'), doc.documentElement),
        color: resolveVars(computed.color, doc.documentElement),
        glyph: button.querySelector('svg')?.innerHTML
      }

      chip.remove()
      view.unmount()

      return look
    }

    const smart = await chipFor('smart')
    const manual = await chipFor('manual')
    const off = await chipFor('off')

    sheets.forEach(sheet => sheet.remove())

    expect(manual).toEqual(smart)
    expect(off.background).not.toBe(smart.background)
    expect(off.color).not.toBe(smart.color)
    expect(off.glyph).toBeTruthy()
    expect(off.glyph).not.toBe(smart.glyph)
  })
})
