/**
 * Pins the hook the content-visibility rule depends on: every kanban card root carries the
 * `kanban-card` class, only Chromium adds the `kanban-card--cv` skip class, the activity ring
 * (`span.kanban-arc`) of a running card stays inside that root, and the CSS rule keeps the
 * declarations the layout relies on.
 */
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

const CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'kanban.css'), 'utf8').replace(
  /\/\*[\s\S]*?\*\//g,
  ''
)

/** Declarations of a top-level rule with this exact selector, or undefined. */
function ruleBody(selector: string): string | undefined {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return CSS.match(new RegExp(`(?:^|\\})\\s*${escaped}\\s*\\{([^}]*)\\}`))?.[1]
}

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 3 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => ({
    assignees: [],
    columns: [
      {
        name: 'ready',
        tasks: [
          { id: 't_1a2b3c', status: 'ready', tenant: null, title: 'Ready card one' },
          { id: 't_4d5e6f', status: 'ready', tenant: null, title: 'Ready card two' }
        ]
      },
      {
        name: 'running',
        tasks: [{ id: 't_7a8b9c', status: 'running', tenant: null, title: 'Running card', last_heartbeat_at: null }]
      }
    ],
    latest_event_id: 0,
    now: 0,
    tenants: []
  })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

const renderBoard = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

const tileOf = (title: string) => screen.getByText(title).closest<HTMLElement>('[draggable="true"]')!

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  vi.restoreAllMocks()
  $boardSlug.set('')
})

describe('kanban card root', () => {
  it('gives every card root the kanban-card class', async () => {
    const { container } = renderBoard()

    await screen.findByText('Ready card one')
    await screen.findByText('Ready card two')
    await screen.findByText('Running card')

    const roots = Array.from(container.querySelectorAll<HTMLElement>('[draggable="true"]'))

    expect(roots.length, `expected exactly 3 card roots, got ${roots.length}`).toBe(3)

    for (const root of roots) {
      expect(
        root.classList.contains('kanban-card'),
        `card root "${root.textContent?.slice(0, 40)}" must carry the class kanban-card`
      ).toBe(true)
    }
  })

  it('adds the content-visibility skip class on Chromium', async () => {
    const { container } = renderBoard()

    await screen.findByText('Ready card one')
    await screen.findByText('Ready card two')
    await screen.findByText('Running card')

    const roots = Array.from(container.querySelectorAll<HTMLElement>('[draggable="true"]'))

    expect(roots.length).toBe(3)

    for (const root of roots) {
      expect(
        root.classList.contains('kanban-card--cv'),
        `card root "${root.textContent?.slice(0, 40)}" must carry kanban-card--cv on Chromium`
      ).toBe(true)
    }
  })

  it('keeps the content-visibility skip class off card roots under WebKit', async () => {
    vi.spyOn(navigator, 'userAgent', 'get').mockReturnValue(
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15'
    )

    const { container } = renderBoard()

    await screen.findByText('Ready card one')
    await screen.findByText('Ready card two')
    await screen.findByText('Running card')

    const roots = Array.from(container.querySelectorAll<HTMLElement>('[draggable="true"]'))

    expect(roots.length).toBe(3)

    for (const root of roots) {
      expect(
        root.classList.contains('kanban-card'),
        `card root "${root.textContent?.slice(0, 40)}" must keep the kanban-card hook under WebKit`
      ).toBe(true)
      expect(
        root.classList.contains('kanban-card--cv'),
        `card root "${root.textContent?.slice(0, 40)}" must not carry kanban-card--cv under WebKit`
      ).toBe(false)
    }
  })

  it('renders the activity ring inside the kanban-card root of a running card', async () => {
    renderBoard()

    await screen.findByText('Running card')

    const root = tileOf('Running card')
    const arc = root.querySelector('span.kanban-arc')

    expect(arc, 'a running card with a live agent must render a span.kanban-arc inside its root').not.toBeNull()
    expect(
      arc?.closest('.kanban-card'),
      'the span.kanban-arc must sit inside an element carrying the class kanban-card'
    ).toBe(root)
  })
})

describe('kanban content-visibility CSS contract', () => {
  it('keeps the load-bearing declarations in the .kanban-card--cv rule', () => {
    const body = ruleBody('.kanban-card--cv')

    expect(body, 'kanban.css must define a top-level .kanban-card--cv rule').toBeDefined()

    const declarations = body!
      .split(';')
      .map(entry => entry.trim().replace(/\s+/g, ' '))
      .filter(Boolean)

    // flex-shrink: 0 stops a skipped card from being squeezed to its padding in a long column.
    expect(declarations, 'a skipped card collapses without flex-shrink: 0').toContain('flex-shrink: 0')
    // overflow-clip-margin keeps the 1px-outside .kanban-arc ring from being clipped.
    expect(declarations, 'the activity ring is clipped without overflow-clip-margin: 2px').toContain(
      'overflow-clip-margin: 2px'
    )
    expect(declarations).toContain('content-visibility: auto')
    expect(declarations).toContain('contain-intrinsic-size: auto 100px')
  })

  it('scopes content-visibility to .kanban-card--cv so the WebKit fallback matches nothing', () => {
    const selectors = [...CSS.matchAll(/([^{}]+)\{[^{}]*content-visibility\s*:\s*auto/g)].map(match =>
      match[1].trim()
    )

    expect(selectors).toEqual(['.kanban-card--cv'])
    expect(ruleBody('.kanban-card') ?? '').not.toContain('content-visibility')
  })
})
