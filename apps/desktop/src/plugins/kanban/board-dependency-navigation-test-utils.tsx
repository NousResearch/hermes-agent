/**
 * Shared harness of the desktop navigation tests (board-dependency-navigation*.test.tsx).
 *
 * Only the kanban REST layer is mocked by each test file. Everything else is the real board:
 * the keyboard registry, the pin action, the edge layer and the navigation controls.
 *
 * Layout is simulated and lives in this file: a card's rectangle comes from its column (x) and
 * its row (y, or an explicit top per card), in viewport coordinates. The lane window
 * (`clientWidth`, `scrollLeft`) and the reduced-motion preference are set per test.
 * requestAnimationFrame is simulated: a callback waits until nextFrame() runs the ones queued so far.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { createPluginContext } from '@/contrib/plugin'
import { I18nProvider } from '@/i18n/context'
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { resetBinding } from '@/store/keybinds'

import { $boardSlug, $dependencyLines } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'
import plugin from './plugin'
import type { KanbanEdge } from './types'

export type Rect = { left: number; top: number; right: number; bottom: number }
export type Mode = 'off' | 'hover' | 'always'

/** The document the assertions query, read through one helper (the test files may not name `document`). */
export const scope = (): HTMLElement => document.body

export const UP = '\u2191'
export const DOWN = '\u2193'

/** Top of a card placed above the visible band (its middle is outside the band). */
export const ABOVE = -300
/** Top of a card placed below the visible band. */
export const BELOW = 2100

const CARD_WIDTH = 100
const CARD_HEIGHT = 50
const COLUMN_GAP = 200
const LANE: Rect = { left: 0, top: 0, right: 2000, bottom: 2000 }

export const boardOf = (columns: [string, string[]][], links: [string, string][]) => ({
  assignees: [],
  columns: columns.map(([name, ids]) => ({
    name,
    tasks: ids.map(id => ({ id, status: name, tenant: null, title: id }))
  })),
  edges: links.map(([parent, child]): KanbanEdge => ({ parent, child })),
  latest_event_id: 0,
  now: 0,
  tenants: []
})

export function installNavHarness(setBoard: (board: unknown) => void) {
  const disposers: Array<() => void> = []
  const originalRect = Element.prototype.getBoundingClientRect
  const originalScrollIntoView = Element.prototype.scrollIntoView
  const originalMatchMedia = window.matchMedia
  let disposeLocales: () => void = () => undefined

  let tops: Record<string, number> = {}
  let laneWidth = 2000
  let laneScroll = 0
  let reducedMotion = false
  let scrolls: { el: Element; options: unknown }[] = []
  let rectReads: Element[] = []
  const frames = new Map<number, FrameRequestCallback>()

  const isLane = (el: Element) =>
    el.classList.contains('overflow-x-auto') && el.querySelector('[data-task-id]') !== null

  // Card rectangle: column x, row y (or the explicit top). A card in a scrolled lane moves left.
  const rectOfElement = (el: Element): Rect => {
    const card = el.closest<HTMLElement>('[data-task-id]')

    if (!card) {
      return LANE
    }

    const lane = card.closest('.overflow-x-auto')
    const columns = lane ? Array.from(lane.children) : []
    const column = columns.find(col => col.contains(card))
    const colIndex = column ? columns.indexOf(column) : 0
    const cardsInColumn = column ? Array.from(column.querySelectorAll('[data-task-id]')) : []
    const row = Math.max(0, cardsInColumn.indexOf(card))
    const id = card.dataset.taskId ?? ''
    const top = tops[id] ?? 10 + 80 * row
    const left = COLUMN_GAP * colIndex + 10 - laneScroll

    return { left, top, right: left + CARD_WIDTH, bottom: top + CARD_HEIGHT }
  }

  beforeEach(() => {
    vi.useFakeTimers()
    tops = {}
    laneWidth = 2000
    laneScroll = 0
    reducedMotion = false
    scrolls = []
    rectReads = []
    frames.clear()
    disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
    // The pin key is a registered action: it exists only once the plugin is registered.
    plugin.register(createPluginContext('kanban', dispose => disposers.push(dispose)))
    $dependencyLines.set('hover')

    let lastId = 0

    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      frames.set(++lastId, callback)

      return lastId
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      frames.delete(id)
    })

    Element.prototype.getBoundingClientRect = function (this: Element) {
      rectReads.push(this)
      const r = rectOfElement(this)

      return {
        ...r,
        x: r.left,
        y: r.top,
        width: r.right - r.left,
        height: r.bottom - r.top,
        toJSON: () => r
      } as DOMRect
    }

    Element.prototype.scrollIntoView = function (this: Element, options?: unknown) {
      scrolls.push({ el: this, options })
    }

    window.matchMedia = ((query: string) => ({
      matches: reducedMotion && query.includes('prefers-reduced-motion'),
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      dispatchEvent: () => false
    })) as unknown as typeof window.matchMedia

    Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
      configurable: true,
      get(this: HTMLElement) {
        return isLane(this) ? laneWidth : 0
      }
    })
    Object.defineProperty(HTMLElement.prototype, 'scrollLeft', {
      configurable: true,
      get(this: HTMLElement) {
        return isLane(this) ? laneScroll : 0
      },
      set(this: HTMLElement, value: number) {
        if (isLane(this)) {
          laneScroll = value
        }
      }
    })
  })

  afterEach(() => {
    cleanup()
    // Reset the keys before the plugin is disposed: once disposed the store no longer knows the action,
    // so a reset that runs later does nothing and the binding leaks into the next test.
    resetBinding('kanban.toggleDependencyPin')
    resetBinding('kanban.toggleDependencyScope')
    disposers.splice(0).forEach(dispose => dispose())
    Element.prototype.getBoundingClientRect = originalRect
    Element.prototype.scrollIntoView = originalScrollIntoView
    window.matchMedia = originalMatchMedia
    Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth')
    Reflect.deleteProperty(HTMLElement.prototype, 'scrollLeft')
    disposeLocales()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    $boardSlug.set('')
    $dependencyLines.set('hover')
  })

  const advance = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  const mountShortcuts = () =>
    renderHook(
      () =>
        useKeybinds({
          archiveSelectedSession: vi.fn(),
          openNewSessionTab: vi.fn(),
          requestGateway: vi.fn(),
          startFreshSession: vi.fn(),
          toggleCommandCenter: vi.fn(),
          toggleSelectedPin: vi.fn()
        }),
      { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
    )

  const card = (id: string): HTMLElement => {
    const el = document.querySelector<HTMLElement>(`[data-task-id="${id}"]`)

    expect(el, `the card ${id} must be rendered`).not.toBeNull()

    return el!
  }

  // The page holds one band, found without a side.
  const bandRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

  const bandButton = (arrow: string) =>
    [...(bandRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
      button => button.textContent?.trim() === arrow
    ) ?? null

  const bandCounter = () => (bandRoot()?.textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

  const bandStep = (arrow: string) => {
    const button = bandButton(arrow)

    expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()
    fireEvent.click(button!)
  }

  // A real arrow key carries its physical code too; the product reads the arrows from it.
  const keyInit = (key: string) => (key.startsWith('Arrow') ? { key, code: key } : { key })

  const pressKey = (key: string) => fireEvent.keyDown(document.body, keyInit(key))

  const pressKeyOn = (el: Element, key: string) => fireEvent.keyDown(el, keyInit(key))

  // A pointer move from one element to another: the browser fires mouseout on the first, mouseover on the second.
  const moveBetween = (from: Element, to: Element | null) => {
    act(() => {
      from.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, relatedTarget: to }))
      to?.dispatchEvent(new MouseEvent('mouseover', { bubbles: true, relatedTarget: from }))
    })
  }

  const nextFrame = () =>
    act(() => {
      const due = [...frames.values()]

      frames.clear()

      for (const callback of due) {
        callback(0)
      }
    })

  // The locale goes through the desktop's real i18n provider, as in the app: React reads it from useI18n().
  const open = async (board: unknown, over: Record<string, number> = {}, mode: Mode = 'hover', locale = 'en') => {
    tops = { ...over }
    $dependencyLines.set(mode)
    setBoard(board)
    mountShortcuts()
    render(
      <I18nProvider configClient={null} initialLocale={locale}>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <KanbanBoardPage />
        </QueryClientProvider>
      </I18nProvider>
    )

    for (let i = 0; i < 50 && document.querySelectorAll('[data-task-id]').length === 0; i++) {
      await advance(0)
    }

    expect(
      document.querySelectorAll('[data-task-id]').length,
      'the board must render its cards before the test acts'
    ).toBeGreaterThan(0)
    await advance(0)
  }

  const scrollLane = () => {
    const lane = document.querySelector('.overflow-x-auto')

    expect(lane, 'the board must render its lane').not.toBeNull()
    act(() => {
      lane!.dispatchEvent(new Event('scroll'))
    })
  }

  return {
    advance,
    open,
    card,
    bandRoot,
    bandButton,
    bandCounter,
    bandStep,
    pressKey,
    pressKeyOn,
    moveBetween,
    nextFrame,
    scrollLane,
    hover: (id: string) => fireEvent.mouseEnter(card(id)),
    leave: (id: string) => fireEvent.mouseLeave(card(id)),
    hoverAndDraw: (id: string) => {
      fireEvent.mouseEnter(card(id))
      nextFrame()
    },
    dragStart: (id: string) =>
      fireEvent.dragStart(card(id), { dataTransfer: { setData: vi.fn(), setDragImage: vi.fn(), effectAllowed: '' } }),
    dragEnd: (id: string) => fireEvent.dragEnd(card(id)),
    setTops: (over: Record<string, number>) => {
      tops = { ...tops, ...over }
    },
    setLaneWindow: (width: number, scrollLeft = 0) => {
      laneWidth = width
      laneScroll = scrollLeft
    },
    setReducedMotion: (on: boolean) => {
      reducedMotion = on
    },
    /**
     * Board reload: the kanban query refetches every 60 s, so one minute of fake time triggers it.
     * The fetch resolves inside that minute, but the query notifies its observers from a setTimeout
     * scheduled after the resolution, which lands past the end of the minute: the extra 1 ms advance
     * runs it (0 ms is not enough), so the DOM shows the reloaded board when refresh returns.
     */
    refresh: async () => {
      await advance(60_000)
      await advance(1)
    },
    pinnedIds: () =>
      [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(
        el => el.dataset.taskId ?? ''
      ),
    focusedPaths: () =>
      [...document.querySelectorAll<SVGPathElement>('path[data-focused="true"]')].map(
        p => `${p.dataset.parent}>${p.dataset.child}`
      ),
    pathPairs: () =>
      [...document.querySelectorAll<SVGPathElement>('path[data-parent]')]
        .map(p => `${p.dataset.parent}>${p.dataset.child}`)
        .sort(),
    lastScroll: () => scrolls[scrolls.length - 1],
    scrolls: () => scrolls,
    rectReads: () => rectReads,
    resetRectReads: () => {
      rectReads = []
    }
  }
}
