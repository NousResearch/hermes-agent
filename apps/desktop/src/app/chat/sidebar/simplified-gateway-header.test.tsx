import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $confirmRequest } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { setInterfaceMode } from '@/store/interface-mode'
import { $profiles } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

const mocks = vi.hoisted(() => ({ restart: vi.fn(), reconnect: vi.fn(() => Promise.resolve()) }))

vi.mock('@/store/system-actions', () => ({ runGatewayRestart: mocks.restart }))
vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway: mocks.reconnect }))
// The panel's live status read is the statusbar's own hook; here the machine is simply up.
vi.mock('@/app/shell/hooks/use-status-snapshot', () => ({
  useStatusSnapshot: () => ({
    inferenceStatus: { ready: true, source: 'probe' },
    statusSnapshot: null
  })
}))

import { useNewAgentOffers } from './portal/new-agent-offers'
import { SimplifiedGatewayHeader } from './simplified-gateway-header'

const copy = en.shell.gatewayMenu
const onToggle = vi.fn()
const onNewAgent = vi.fn()
const onMove = vi.fn()

interface Mounted {
  agentCount?: number
  connectionId?: null | string
  containsFocusedChat?: boolean
  label?: string
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  open?: boolean
  selected?: boolean
}

function LocationProbe() {
  const location = useLocation()

  return <output data-testid="location">{`${location.pathname}${location.search}${location.hash}`}</output>
}

/** The header for one listed machine, as the sidebar hands it over. */
function Header({
  connectionId = null,
  label = 'Hermes host',
  selected = true,
  open = true,
  agentCount = 0,
  containsFocusedChat = false,
  moveDownDisabled = false,
  moveUpDisabled = false
}: Mounted) {
  const [machine] = useNewAgentOffers({
    agents: [{ connectionId, gateway: label, id: 'a', label: 'default', profile: 'default' }],
    owner: selected ? connectionId : 'another machine',
    sessionsByAgent: new Map()
  })

  return (
    <SimplifiedGatewayHeader
      agentCount={agentCount}
      containsFocusedChat={containsFocusedChat}
      machine={machine}
      moveDownDisabled={moveDownDisabled}
      moveUpDisabled={moveUpDisabled}
      onMove={onMove}
      onNewAgent={onNewAgent}
      onToggle={onToggle}
      open={open}
    />
  )
}

function mount(props: Mounted = {}) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Header {...props} />
          <LocationProbe />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

const heading = (label = 'Hermes host') => screen.getByRole('group', { name: label })
const statusButton = (label = 'Hermes host') => screen.getByRole('button', { name: copy.deviceActions(label) })
const toggleLabel = (label = 'Hermes host', open = true) =>
  open ? copy.collapseAgentsFor(label) : copy.expandAgentsFor(label)
const popover = () => screen.queryByRole('dialog')

async function escape() {
  fireEvent.keyDown(popover()!, { key: 'Escape' })
  await act(async () => undefined)
}

beforeEach(() => {
  stubMenuDomApis()
  onToggle.mockReset()
  onNewAgent.mockReset()
  onMove.mockReset()
  mocks.restart.mockReset()
  mocks.reconnect.mockReset().mockResolvedValue(undefined)
  $gatewayState.set('open')
  $profiles.set([{ name: 'default' }] as never)
  setInterfaceMode('simple')
})

afterEach(() => {
  cleanup()
  $confirmRequest.set(null)
  $fleetRoster.set(null)
  $connectionsRegistry.set(null)
  $gatewayState.set('idle')
  $profiles.set([])
  setInterfaceMode('advanced')
})

describe('the device row’s resting and folded states', () => {
  it('says Connected in the reserved slot and omits the count while expanded', () => {
    mount({ agentCount: 2, open: true })

    expect(heading().querySelector('.portal-status-value')?.textContent).toBe(copy.connected)
    expect(screen.queryByText('2 agents')).toBeNull()
    expect(heading().getAttribute('data-menu-open')).toBeNull()
  })

  it('shows the non-hidden agent count only while collapsed', () => {
    mount({ agentCount: 1, open: false })

    expect(screen.getByText('1 agent')).toBeTruthy()
    expect(heading().querySelector('.portal-status-value')?.textContent).toBe(copy.connected)
  })

  it.each([
    ['open', copy.connected],
    ['connecting', copy.connecting],
    ['idle', en.common.loading],
    ['closed', copy.offline],
    ['error', copy.offline]
  ] as const)('maps the transport state %s to its status text', (state, text) => {
    $gatewayState.set(state)
    mount()

    expect(heading().querySelector('.portal-status-value')?.textContent).toBe(text)
  })

  it('pluralizes the collapsed count for more than one agent', () => {
    mount({ agentCount: 3, open: false })

    expect(screen.getByText('3 agents')).toBeTruthy()
  })

  it('keeps the status slot compact while the folded count fades out on expand so the name never truncates', async () => {
    const origAnimate = HTMLElement.prototype.animate
    const finishes: Array<() => void> = []
    HTMLElement.prototype.animate = vi.fn(() => {
      const { promise, resolve } = Promise.withResolvers<void>()
      finishes.push(resolve)
      return { cancel: vi.fn(), finished: promise } as unknown as Animation
    })
    try {
      const renderHeader = (open: boolean) => (
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <SimplifiedGatewayHeader
                agentCount={1}
                machine={{
                  connectionId: 'local',
                  label: 'Hermes host',
                  owner: { connectionId: 'local', profile: 'default' },
                  selected: true,
                  state: 'open',
                  tip: en.profiles.newProfile
                }}
                onNewAgent={onNewAgent}
                onToggle={onToggle}
                open={open}
              />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )
      const { rerender } = render(renderHeader(false))
      expect(heading().getAttribute('data-collapsed')).toBe('true')
      expect(screen.getByText('1 agent')).toBeTruthy()

      rerender(renderHeader(true))

      // While the count is still mounted and fading out, data-collapsed stays true so the 88px status slot
      // and the count text never share the row simultaneously.
      expect(screen.getByText('1 agent')).toBeTruthy()
      expect(heading().getAttribute('data-collapsed')).toBe('true')

      await act(async () => {
        for (const finish of finishes) {
          finish()
        }
        await Promise.resolve()
      })

      expect(screen.queryByText('1 agent')).toBeNull()
      expect(heading().getAttribute('data-collapsed')).toBeNull()
    } finally {
      HTMLElement.prototype.animate = origAnimate
    }
  })

  it('points the disclosure up while open and down while folded, and both toggle', () => {
    mount({ open: true })
    const [row, caret] = screen.getAllByRole('button', { name: toggleLabel() })
    expect(row!.getAttribute('aria-expanded')).toBe('true')
    expect(caret!.getAttribute('aria-expanded')).toBe('true')
    expect(caret!.className).toContain('portal-device-caret')

    fireEvent.click(caret!)
    expect(onToggle).toHaveBeenCalledOnce()

    cleanup()
    onToggle.mockReset()
    mount({ open: false })
    const [collapsedRow, collapsedCaret] = screen.getAllByRole('button', { name: toggleLabel('Hermes host', false) })
    expect(collapsedRow!.getAttribute('aria-expanded')).toBe('false')
    expect(collapsedCaret!.getAttribute('aria-expanded')).toBe('false')
  })

  it('keeps the row, status, New agent and disclosure as separate native hit targets', () => {
    mount()

    const buttons = [...heading().querySelectorAll('button')]
    expect(buttons.length).toBeGreaterThanOrEqual(4)

    for (const button of buttons) {
      expect(button.querySelector('button')).toBeNull()
    }

    fireEvent.click(screen.getByRole('button', { name: `${en.profiles.newProfile}: Hermes host` }))
    expect(onNewAgent).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' })
    expect(onToggle).not.toHaveBeenCalled()
  })

  it('keeps the status announced when the visible text swaps for the ellipsis', () => {
    mount()

    const live = heading().querySelector('[aria-live="polite"]')
    expect(live?.textContent).toBe(copy.connected)
    expect(live?.textContent).not.toContain('1 agent')
  })

  it('unmounts the count while expanded so the device name keeps its full width', () => {
    mount({ agentCount: 1, open: true })

    expect(heading().querySelector('.portal-machine-count')).toBeNull()
  })

  it('mounts the count as a truncating, non-announced label while collapsed', () => {
    mount({ agentCount: 1, open: false })

    const count = heading().querySelector('.portal-machine-count')
    expect(count?.textContent).toBe('1 agent')
    expect(count?.getAttribute('aria-hidden')).toBe('true')
  })

  it('draws the disclosure as a non-rotating vertical flip', () => {
    mount({ open: false })
    expect(heading().querySelector<HTMLElement>('.portal-caret-flip')?.style.transform).toBe('scaleY(1)')

    cleanup()
    mount({ open: true })
    expect(heading().querySelector<HTMLElement>('.portal-caret-flip')?.style.transform).toBe('scaleY(-1)')
  })

})

describe('the unified device dropdown', () => {
  it('opens from the ellipsis without folding the machine', () => {
    mount()
    fireEvent.click(statusButton())

    expect(popover()).not.toBeNull()
    expect(onToggle).not.toHaveBeenCalled()
    expect(heading().getAttribute('data-menu-open')).toBe('true')
  })

  it('does not open on hover alone', () => {
    vi.useFakeTimers()
    mount()

    fireEvent.pointerEnter(statusButton(), { pointerType: 'mouse' })
    act(() => {
      vi.advanceTimersByTime(1_000)
    })
    expect(popover()).toBeNull()
    vi.useRealTimers()
  })

  it('opens the same dropdown by right-click and Shift+F10', async () => {
    mount()

    fireEvent.contextMenu(heading())
    expect(popover()).not.toBeNull()
    await escape()

    fireEvent.keyDown(heading(), { key: 'F10', shiftKey: true })
    expect(popover()).not.toBeNull()
  })

  it('opens above when there is no room to the right, by right-click and Shift+F10', async () => {
    mount()
    const row = heading()

    Object.defineProperty(row, 'getBoundingClientRect', {
      configurable: true,
      value: () =>
        ({
          bottom: 40,
          height: 40,
          left: 0,
          right: window.innerWidth - 10,
          top: 0,
          width: 300,
          x: 0,
          y: 0
        }) as DOMRect
    })

    fireEvent.contextMenu(row)
    expect(window.document.querySelector('[data-slot="popover-content"]')?.getAttribute('data-side')).toBe('top')
    await escape()

    fireEvent.keyDown(row, { key: 'F10', shiftKey: true })
    expect(window.document.querySelector('[data-slot="popover-content"]')?.getAttribute('data-side')).toBe('top')
  })

  it('moves focus into the popover and Escape returns it to the opener', async () => {
    mount()
    const status = statusButton()
    fireEvent.click(status)

    expect(popover()!.contains(window.document.activeElement)).toBe(true)
    await escape()

    expect(popover()).toBeNull()
    expect(window.document.activeElement).toBe(status)
  })

  it('keeps the open row lit when the pointer leaves', async () => {
    mount()
    fireEvent.click(statusButton())
    fireEvent.pointerLeave(heading(), { pointerType: 'mouse' })

    expect(popover()).not.toBeNull()
    expect(heading().getAttribute('data-menu-open')).toBe('true')
  })
})

describe('the dropdown’s mode-appropriate contents', () => {
  beforeEach(() => {
    $connectionsRegistry.set({
      connections: [{ id: null, kind: 'local', label: 'Hermes host', url: 'https://hermes.local' }],
      primary: 'local',
      version: 1
    } as never)
  })

  it('hides Address, Open system panel and Restart in Simple, keeping View activity and Reconnect', () => {
    mount()
    fireEvent.click(statusButton())

    expect(screen.queryByText('hermes.local')).toBeNull()
    expect(screen.getByRole('button', { name: copy.viewActivity })).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.reconnectDevice })).toBeTruthy()
    expect(screen.queryByRole('button', { name: copy.openSystem })).toBeNull()
    expect(screen.queryByRole('button', { name: en.commandCenter.restartGateway })).toBeNull()
  })

  it('shows Address, Open system panel and Restart in Advanced', () => {
    setInterfaceMode('advanced')
    mount()
    fireEvent.click(statusButton())

    expect(screen.getByText('hermes.local')).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.openSystem })).toBeTruthy()
    expect(screen.getByRole('button', { name: en.commandCenter.restartGateway })).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.viewActivity })).toBeTruthy()
  })

  it('sends View activity to the system logs in both modes', async () => {
    mount()
    fireEvent.click(statusButton())
    fireEvent.click(screen.getByRole('button', { name: copy.viewActivity }))

    expect(screen.getByTestId('location').textContent).toBe('/settings?tab=system#logs')

    setInterfaceMode('advanced')
    cleanup()
    mount()
    fireEvent.click(statusButton())
    fireEvent.click(screen.getByRole('button', { name: copy.viewActivity }))
    expect(screen.getByTestId('location').textContent).toBe('/settings?tab=system#logs')
    await act(async () => undefined)
  })

  it('hands Restart to the shared restart, which asks first', () => {
    setInterfaceMode('advanced')
    mount()
    fireEvent.click(statusButton())
    // The shared restart owns the one confirm (it names the machine, and every agent on a shared
    // gateway); store/system-actions.test.ts covers that nothing is sent before a yes.
    fireEvent.click(screen.getByRole('button', { name: en.commandCenter.restartGateway }))
    expect(mocks.restart).toHaveBeenCalledExactlyOnceWith(undefined, { confirm: true })
  })

  it('preserves Move up and Move down with their disabled states', () => {
    mount({ moveDownDisabled: true, moveUpDisabled: false })
    fireEvent.click(statusButton())

    fireEvent.click(screen.getByRole('button', { name: en.sidebar.gatewayGroups.moveUp }))
    expect(onMove).toHaveBeenLastCalledWith(-1)

    const down = screen.getByRole('button', { name: en.sidebar.gatewayGroups.moveDown })
    expect((down as HTMLButtonElement).disabled).toBe(true)
  })
})

describe('an inactive device', () => {
  beforeEach(() => {
    $connectionsRegistry.set({
      connections: [{ id: 'lab', kind: 'remote', label: 'Lab box', url: 'https://lab.example' }],
      primary: 'local',
      version: 1
    } as never)
    $fleetRoster.set({
      agents: [],
      sources: [{ connectionId: 'lab', kind: 'remote', label: 'Lab box', reachable: false }]
    } as never)
  })

  it('keeps its own actions and never shows active-device recovery or inference', () => {
    mount({ connectionId: 'lab', label: 'Lab box', selected: false })
    fireEvent.click(statusButton('Lab box'))

    expect(screen.getByRole('button', { name: copy.checkAgain })).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.switchToMachine })).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.machineSettings })).toBeTruthy()
    expect(screen.queryByText(copy.inferenceLabel)).toBeNull()
    expect(screen.queryByRole('button', { name: copy.viewActivity })).toBeNull()
    expect(screen.queryByRole('button', { name: copy.reconnectDevice })).toBeNull()
  })

  it('opening the dropdown never switches machines silently', () => {
    mount({ connectionId: 'lab', label: 'Lab box', selected: false })
    fireEvent.click(statusButton('Lab box'))

    expect(popover()?.querySelector('[aria-current="true"]')).toBeNull()
    expect(screen.getByRole('button', { name: copy.switchToMachine })).toBeTruthy()
  })
})

describe('the machine name of a Hermes Cloud machine', () => {
  // Every shape the canonical Cloud predicate accepts: a synced row, and a hand-saved remote the sync
  // adopted (kind stays `remote`, the Cloud link is what marks it). A plain remote is the control.
  const synced = { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'owl', kind: 'cloud', label: 'Night owl' }
  const adopted = { cloudAccountId: 'acct', cloudMachineId: 'm2', id: 'lark', kind: 'remote', label: 'Lark', url: 'https://lark.example' }
  const plain = { id: 'lab', kind: 'remote', label: 'Lab box', url: 'https://lab.example' }

  async function hoverName(row: { id: string; label: string }) {
    $connectionsRegistry.set({ connections: [row], primary: 'local', version: 1 } as never)
    mount({ connectionId: row.id, label: row.label, selected: false })
    const name = heading(row.label).querySelector('.portal-machine-name') as HTMLElement
    fireEvent.pointerMove(name, { pointerType: 'mouse' })
    // The control waits as long: a tip that never comes reads null.
    const tip = await screen.findByRole('tooltip', undefined, { timeout: 1000 }).catch(() => null)

    return { name, tip: tip?.textContent ?? null }
  }

  it.each([
    ['synced Cloud row', synced],
    ['remote the Cloud sync adopted', adopted]
  ])('says Hermes Cloud Machine on hovering the name of a %s', async (_kind, row) => {
    expect((await hoverName(row)).tip).toBe('Hermes Cloud Machine')
  })

  it('leaves the name of any other machine without a tooltip', async () => {
    const { name, tip } = await hoverName(plain)

    expect(tip).toBeNull()
    expect(name.hasAttribute('data-state')).toBe(false)
  })
})

describe('the focused chat’s machine marker', () => {
  it('marks the heading with data-active-host when the focused chat is on this machine', () => {
    mount({ containsFocusedChat: true })

    expect(heading().hasAttribute('data-active-host')).toBe(true)
  })

  it('leaves the heading unmarked when the focused chat is on another machine', () => {
    mount({ containsFocusedChat: false })

    expect(heading().hasAttribute('data-active-host')).toBe(false)
  })

  it('keeps the marker independent of aria-current, which tracks the window’s own connection', () => {
    // A remote machine can hold the focused chat while this window stays connected to its own:
    // the theme marker follows the chat, aria-current stays with the connection.
    mount({ connectionId: 'lab', containsFocusedChat: true, label: 'Lab box', selected: false })

    expect(heading('Lab box').hasAttribute('data-active-host')).toBe(true)
    expect(heading('Lab box').getAttribute('aria-current')).toBeNull()
  })
})
