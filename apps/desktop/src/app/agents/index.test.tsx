// @vitest-environment jsdom
import { render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { SubagentNode } from '@/store/subagents'

import { SubagentRow } from './index'

afterEach(() => {
  vi.unstubAllGlobals()
})

it('shows a parked child without a duration and starts its clock only on admission', () => {
  vi.stubGlobal('matchMedia', () => ({ matches: true }))
  const now = Date.now()
  const node: SubagentNode = {
    id: 'waiting',
    parentId: null,
    goal: 'Check the change',
    status: 'queued',
    taskCount: 3,
    taskIndex: 2,
    startedAt: now - 9000,
    updatedAt: now,
    children: [],
    stream: [],
    filesRead: [],
    filesWritten: []
  }
  const view = render(<SubagentRow node={node} nowMs={now} />)
  const timer = () => view.container.querySelector('[data-slot="activity-timer"]')

  expect(timer()).toBeNull()
  expect(view.container.textContent).not.toContain('9.0s')
  expect(view.getByRole('img', { name: 'Queued' })).toBeTruthy()
  view.rerender(<SubagentRow node={{ ...node, startedAt: Date.now(), status: 'running' }} nowMs={now} />)
  expect(timer()?.textContent).toBe('0s')
  view.unmount()
})
