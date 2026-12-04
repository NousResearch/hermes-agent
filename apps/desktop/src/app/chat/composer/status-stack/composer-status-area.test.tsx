// Plugin contribution area in the composer status stack.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { registry } from '@/contrib/registry'
import {
  COMPOSER_STATUS_AREA,
  type ComposerStatusContribution,
  type ComposerStatusProps
} from '@/lib/composer-status-area'

import { ComposerStatusStack } from './index'

let unregister: (() => void) | undefined

/** Store whose label depends on the session: `labels[storedSessionId]`. */
function store(initial: Record<string, string>) {
  let labels = initial
  const subs = new Set<() => void>()

  return {
    getSnapshot: (s: ComposerStatusProps) => labels[s.storedSessionId ?? ''] ?? '',
    set(next: Record<string, string>) {
      labels = next
      subs.forEach(fn => fn())
    },
    subscribe(fn: () => void) {
      subs.add(fn)

      return () => subs.delete(fn)
    }
  }
}

function contribute(
  s: ReturnType<typeof store>,
  render: ComposerStatusContribution['render'],
  extra: Partial<ComposerStatusContribution> = {}
) {
  const data: ComposerStatusContribution = { icon: 'tasklist', render, store: s, ...extra }
  unregister = registry.register({ area: COMPOSER_STATUS_AREA, data, id: 'tarefas:hud' })
}

const stack = (sessionId = 'owner') => (
  <MemoryRouter>
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $storedId: atom(sessionId) }}>
      <ComposerStatusStack queue={null} sessionId={`runtime-${sessionId}`} />
    </SessionViewProvider>
  </MemoryRouter>
)

afterEach(() => {
  unregister?.()
  unregister = undefined
  cleanup()
})

it('starts collapsed with the native header and expands on click', () => {
  contribute(store({ owner: 'Tarefas 2' }), () => <div>linha da tarefa</div>)
  render(stack())

  const header = screen.getByRole('button', { name: /Tarefas 2/ })
  expect(header.getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByText('linha da tarefa')).toBeNull()
  fireEvent.click(header)
  expect(screen.getByText('linha da tarefa')).toBeTruthy()
})

it('honours defaultCollapsed=false', () => {
  contribute(store({ owner: 'Tarefas 1' }), () => <div>linha da tarefa</div>, { defaultCollapsed: false })
  render(stack())

  expect(screen.getByText('linha da tarefa')).toBeTruthy()
})

it('is scoped to the session: another chat renders no card', () => {
  contribute(store({ owner: 'Tarefas 1' }), () => <div>linha da tarefa</div>)
  const view = render(stack('outra'))

  expect(view.container.querySelector('[data-slot="composer-status-stack"]')).toBeNull()
})

it('hands the session to render', () => {
  contribute(store({ owner: 'Tarefas 1' }), s => <div>sessao {s.storedSessionId} ({s.sessionId})</div>, {
    defaultCollapsed: false
  })
  render(stack())

  expect(screen.getByText('sessao owner (runtime-owner)')).toBeTruthy()
})

it('appears and disappears as the plugin store changes', () => {
  const s = store({})
  contribute(s, () => <div>linha da tarefa</div>, { defaultCollapsed: false })
  render(stack())
  expect(screen.queryByText('linha da tarefa')).toBeNull()

  act(() => s.set({ owner: 'Tarefas 1' }))
  expect(screen.getByText('linha da tarefa')).toBeTruthy()

  act(() => s.set({}))
  expect(screen.queryByText('linha da tarefa')).toBeNull()
})

it('contains a throwing plugin to its own section', () => {
  contribute(
    store({ owner: 'Tarefas 1' }),
    () => {
      throw new Error('boom')
    },
    { defaultCollapsed: false }
  )
  render(stack())

  expect(screen.getByRole('button', { name: /Tarefas 1/ })).toBeTruthy()
})
