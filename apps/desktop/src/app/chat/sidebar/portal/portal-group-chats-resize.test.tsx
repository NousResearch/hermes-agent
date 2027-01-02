// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GroupRegistry from '@/plugins/hermes-bots/canonical-group-registry'
import { useGatewayGroupRooms } from '@/plugins/hermes-bots/canonical-group-registry'
import type * as BotsI18n from '@/plugins/hermes-bots/i18n'
import {
  $portalGroupChatsSectionHeight,
  $portalGroupChatsSectionOpen,
  $portalPinnedSectionHeight
} from '@/store/agent-sidebar-preferences'

import { PortalGroupChats, useGroupChatMatches } from './portal-group-chats'
import { SectionResizeHandle } from './section-resize'

function GroupChats() {
  return <PortalGroupChats matches={useGroupChatMatches('')} />
}

const rooms = ['alpha', 'beta'].map((connectionId, index) => ({
  binding: { connectionId, profile: 'default', roomId: `room-${index}`, roomName: `Team ${index}` },
  key: `canonical:${connectionId}:default:room-${index}`,
  members: [],
  name: `Team ${index}`,
  room: { members: [], name: `Team ${index}`, room_id: `room-${index}` },
  updatedAt: index
}))

vi.mock('@/plugins/hermes-bots/canonical-group-registry', async original => ({
  ...(await original<typeof GroupRegistry>()),
  useGatewayGroupRoomRead: () => ({ rooms, unreadProfiles: null }),
  useGatewayGroupRooms: vi.fn(() => rooms),
  useOtherMachineRooms: () => []
}))
vi.mock('@/plugins/hermes-bots/group-chat-view', () => ({ openGroupChat: vi.fn() }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => <div role="dialog" /> }))
vi.mock('@/plugins/hermes-bots/i18n', async original => {
  const module = await original<typeof BotsI18n>()

  return { ...module, useBots: () => module.BOTS_LOCALES.en }
})

const saved = () => $portalGroupChatsSectionHeight.get()

// The Webapp at 125%: a box measures 1.25× its CSS height and the pointer moves in screen pixels.
const SCALE = 1.25
const GROUPS_PX = 200
const CAPTION_PX = 32
const ROW_PX = 36
const AGENTS_PX = 300
const AGENTS_FLOOR_PX = 48
const STOP_PX = GROUPS_PX + AGENTS_PX - AGENTS_FLOOR_PX

const box = (element: Element | null, props: Record<string, number>) => {
  if (!element) {
    return
  }

  for (const [key, value] of Object.entries(props)) {
    Object.defineProperty(element, key, { configurable: true, value })
  }
}

const section = () => screen.getByRole('region', { name: 'Group chats' })
const handle = () => screen.getByTestId('portal-group-chats-resize')

// Agents' floor as the sidebar's stylesheet sets it: stock until Group chats is sized by hand.
const FLOOR_CSS = `
  [data-slot='agent-section'] { min-height: ${2 * AGENTS_FLOOR_PX}px; }
  [data-slot='group-chats-section']:is([data-resized], [data-resizing]) ~ [data-slot='agent-section'] {
    min-height: ${AGENTS_FLOOR_PX}px;
  }
`

/** Group chats beside Agents in the sections column. jsdom has no layout, so each box the strip
 *  reads is declared: Group chats' height, its caption and first row, and Agents with its floor.
 *  `pinnedPx` puts the stock Pinned section above it, at that height. */
function renderColumn({ pinnedPx }: { pinnedPx?: number } = {}) {
  const view = render(
    <div className="portal-sidebar-sections">
      <style>{FLOOR_CSS}</style>
      {pinnedPx !== undefined && (
        <section className="portal-section" data-open="true" data-slot="pinned-section">
          <div className="portal-section-header" />
        </section>
      )}
      <GroupChats />
      <section data-slot="agent-section" />
    </div>
  )

  const groups = section()
  const pinned = view.container.querySelector<HTMLElement>("[data-slot='pinned-section']")

  box(pinned, { offsetHeight: pinnedPx ?? 0 })
  const agents = view.container.querySelector<HTMLElement>("[data-slot='agent-section']")!
  const groupsHeight = () => {
    const explicit = Number.parseFloat(groups.style.maxHeight)

    return Number.isFinite(explicit) ? explicit : GROUPS_PX
  }

  Object.defineProperty(groups, 'offsetHeight', { configurable: true, get: groupsHeight })
  Object.defineProperty(groups, 'offsetWidth', { configurable: true, get: () => 0 })
  groups.getBoundingClientRect = () => ({ height: groupsHeight() * SCALE }) as DOMRect
  box(groups.querySelector('.portal-section-header'), { offsetHeight: CAPTION_PX })
  box(groups.querySelector('.portal-section-scroll > .portal-session-item'), { offsetHeight: ROW_PX })
  Object.defineProperty(agents, 'offsetHeight', {
    configurable: true,
    get: () => Math.max(AGENTS_FLOOR_PX, GROUPS_PX + AGENTS_PX - groupsHeight())
  })

  return { agents, groups, pinned }
}

// Frames run when the test says so, the way a browser paints between pointer events.
const frames: FrameRequestCallback[] = []
const paintFrames = () => frames.splice(0).forEach(paint => paint(0))

const press = (clientY: number) => fireEvent.pointerDown(handle(), { button: 0, clientY, pointerId: 1 })

const moveTo = (clientY: number) => {
  fireEvent.pointerMove(window, { clientY, pointerId: 1 })
  paintFrames()
}
const release = () => fireEvent.pointerUp(window, { pointerId: 1 })

describe('Group chats ↔ Agents divider', () => {
  beforeEach(() => {
    vi.mocked(useGatewayGroupRooms).mockReturnValue(rooms)
    $portalGroupChatsSectionOpen.set(true)
    $portalGroupChatsSectionHeight.set(null)
    window.document.documentElement.style.setProperty('--browser-ui-scale', String(SCALE))
    frames.length = 0
    vi.stubGlobal('requestAnimationFrame', (paint: FrameRequestCallback) => frames.push(paint))
    vi.stubGlobal('cancelAnimationFrame', vi.fn())
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    window.document.documentElement.style.removeProperty('--browser-ui-scale')
    localStorage.clear()
  })

  it('drops the fixed cap on the rows: the section at rest has no height of its own', () => {
    renderColumn()

    expect(section().style.maxHeight).toBe('')
    expect(section().hasAttribute('data-resized')).toBe(false)
    expect(section().querySelector<HTMLElement>('.portal-section-scroll')?.style.maxHeight).toBe('none')
  })

  it('previews the drag in CSS pixels under the UI scale and saves it only on release', () => {
    renderColumn()
    press(100)
    // 50 screen pixels down at 125% are 40 CSS pixels.
    moveTo(150)

    expect(section().style.maxHeight).toBe(`${GROUPS_PX + 40}px`)
    expect(saved()).toBeNull()

    release()
    expect(saved()).toBe(GROUPS_PX + 40)
  })

  it('holds the edge where it is at the press, while the rules for a hand-sized section take over', () => {
    renderColumn()
    press(100)

    expect(section().hasAttribute('data-resizing')).toBe(true)
    expect(section().style.maxHeight).toBe(`${GROUPS_PX}px`)

    release()
    expect(section().style.maxHeight).toBe('')
    expect(saved()).toBeNull()
  })

  it('stops where Agents reaches its CSS floor, and the edge turns back at once', () => {
    renderColumn()
    press(100)
    moveTo(2000)
    expect(section().style.maxHeight).toBe(`${STOP_PX}px`)

    moveTo(100 - 10 * SCALE)
    expect(section().style.maxHeight).toBe(`${GROUPS_PX - 10}px`)

    moveTo(2000)
    release()
    expect(saved()).toBe(STOP_PX)
  })

  it('never goes above the caption and the first row', () => {
    renderColumn()
    press(500)
    moveTo(0)
    release()

    expect(saved()).toBe(CAPTION_PX + ROW_PX)
  })

  it('owns Escape for the gesture: the edge goes back, nothing saved', () => {
    renderColumn()

    press(100)
    moveTo(160)
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(section().style.maxHeight).toBe('')

    press(100)
    moveTo(160)
    fireEvent.pointerCancel(window, { pointerId: 1 })
    expect(section().style.maxHeight).toBe('')

    expect(saved()).toBeNull()
  })

  it('moves 16 CSS pixels per arrow at any scale; Home, End, Delete and double-click', () => {
    renderColumn()
    fireEvent.focus(handle())
    expect(handle().getAttribute('aria-valuenow')).toBe(String(GROUPS_PX))
    expect(handle().getAttribute('aria-valuemax')).toBe(String(STOP_PX))
    expect(handle().getAttribute('aria-controls')).toBe(section().id)

    fireEvent.keyDown(handle(), { key: 'End' })
    expect(saved()).toBe(STOP_PX)

    fireEvent.keyDown(handle(), { key: 'ArrowUp' })
    expect(saved()).toBe(STOP_PX - 16)

    fireEvent.keyDown(handle(), { key: 'ArrowDown' })
    expect(saved()).toBe(STOP_PX)

    fireEvent.keyDown(handle(), { key: 'Home' })
    expect(saved()).toBe(CAPTION_PX + ROW_PX)

    fireEvent.keyDown(handle(), { key: 'Delete' })
    expect(saved()).toBeNull()

    fireEvent.keyDown(handle(), { key: 'End' })
    fireEvent.doubleClick(handle())
    expect(saved()).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })

  it('stops at the rows’ own end when they run out before Agents does', () => {
    renderColumn()
    box(section().querySelector('.portal-section-scroll'), { scrollHeight: 150 })

    press(100)
    moveTo(2000)

    expect(section().style.maxHeight).toBe(`${CAPTION_PX + 150}px`)
    release()
    expect(saved()).toBe(CAPTION_PX + 150)
  })

  it('brings a saved height back on mount and hands it back to Agents’ floor', () => {
    $portalGroupChatsSectionHeight.set(320)
    renderColumn()

    expect(section().style.maxHeight).toBe('320px')
    expect(section().hasAttribute('data-resized')).toBe(true)
  })

  it('holds a Group chats sized by hand to its saved height while Pinned measures its own edge', () => {
    const pinnedRef: { current: HTMLElement | null } = { current: null }
    const view = render(
      <div className="portal-sidebar-sections">
        <section
          className="portal-section"
          data-open="true"
          data-slot="pinned-section"
          ref={node => {
            pinnedRef.current = node
          }}
        >
          <div className="portal-section-header" />
        </section>
        <section
          className="portal-section"
          data-open="true"
          data-resized=""
          data-slot="group-chats-section"
          style={{ maxHeight: 500 }}
        >
          <div className="portal-section-header" />
          <div className="portal-section-scroll">
            <div className="portal-session-item" />
          </div>
        </section>
        <section data-slot="agent-section" />
      </div>
    )
    const groups = view.container.querySelector<HTMLElement>("[data-slot='group-chats-section']")!

    render(
      <SectionResizeHandle
        atom={$portalPinnedSectionHeight}
        className="portal-pinned-resize"
        heldSelector="group-chats-section"
        label="Resize Pinned"
        sectionId="pinned"
        sectionRef={pinnedRef}
        testId="portal-pinned-resize"
      />
    )

    // Pinned's own edge is measured with Group chats frozen, and a hand-sized Group chats is not
    // worth freezing: unfreezing it would drop the height it was dragged to.
    expect(groups.style.maxHeight).toBe('500px')
  })

  it('holds stock Pinned on a keyboard nudge, but not on focus or reset', () => {
    const { pinned } = renderColumn({ pinnedPx: 126 })
    const cap = () => pinned!.style.getPropertyValue('--portal-pin-at-group-resize')

    // A read that is only a read borrows the split to measure against it, then hands it straight
    // back: focusing the separator leaves Pinned's share exactly where it was.
    fireEvent.focus(handle())
    expect(cap()).toBe('')
    expect(saved()).toBeNull()

    // A nudge is a gesture like a drag: the step lands, and Pinned holds under it.
    fireEvent.keyDown(handle(), { key: 'ArrowUp' })
    expect(cap()).toBe('126px')
    expect(saved()).toBe(GROUPS_PX - 16)

    // Delete is the way back to the stock split: the saved height and the hold both go.
    fireEvent.keyDown(handle(), { key: 'Delete' })
    paintFrames()

    expect(cap()).toBe('')
    expect(saved()).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })

  it('keeps the height Group chats was given when Pinned unmounts mid-frame', () => {
    const pinnedRef: { current: HTMLElement | null } = { current: null }
    const column = render(
      <div className="portal-sidebar-sections">
        <section
          className="portal-section"
          data-open="true"
          data-slot="pinned-section"
          ref={node => {
            pinnedRef.current = node
          }}
        >
          <div className="portal-section-header" />
          <div className="portal-section-scroll">
            <div className="portal-session-item" />
          </div>
        </section>
        <section className="portal-section" data-open="true" data-slot="group-chats-section">
          <div className="portal-section-header" />
          <div className="portal-section-scroll">
            <div className="portal-session-item" />
          </div>
        </section>
        <section data-slot="agent-section" />
      </div>
    )
    const groups = column.container.querySelector<HTMLElement>("[data-slot='group-chats-section']")!

    box(groups, { offsetHeight: 200 })

    const strip = render(
      <SectionResizeHandle
        atom={$portalPinnedSectionHeight}
        className="portal-pinned-resize"
        heldSelector="group-chats-section"
        label="Resize Pinned"
        sectionId="pinned"
        sectionRef={pinnedRef}
        testId="portal-pinned-resize"
      />
    )
    const handle = screen.getByTestId('portal-pinned-resize')

    fireEvent.pointerDown(handle, { button: 0, clientY: 100, pointerId: 1 })
    fireEvent.pointerMove(window, { clientY: 140, pointerId: 1 })
    fireEvent.pointerUp(window, { pointerId: 1 })
    // The release frame has run: whatever it was holding is let go of, once.
    paintFrames()

    // Group chats is sized by hand from here, and Pinned is taken off the sidebar: an unmount that
    // ran the stale release again would strip the height Group chats now renders with.
    groups.setAttribute('data-resized', '')
    groups.style.maxHeight = '500px'
    strip.unmount()

    expect(groups.style.maxHeight).toBe('500px')
    expect(groups.hasAttribute('data-resizing')).toBe(false)
  })

  it('stands down while Group chats is collapsed, even with a height dragged earlier', () => {
    $portalGroupChatsSectionHeight.set(320)
    $portalGroupChatsSectionOpen.set(false)
    renderColumn()

    expect(screen.queryByTestId('portal-group-chats-resize')).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })
})
