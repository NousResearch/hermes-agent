// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { providePortalPresentation } from '@/store/shell-presentation'

import { buildToolView, type ToolPart } from './fallback-model'
import { summarizeToolRun } from './run-summary'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

// The classic shell's wording; fallback-cron-redesign.test.ts covers the redesign's routines.
providePortalPresentation(atom(false))

const LEFT_OUT = {
  success: false,
  declined: true,
  error: 'The user left this job out on the schedule card; nothing was saved. Do not retry it.'
}

// The two ways a cron call reaches a row: the direct tool, or the tool_call bridge, whose gateway
// label ("Scheduling  create") is the row's toolName and the called tool rides in innerToolName.
const PATHS = {
  direct: { toolName: 'cronjob_manage' },
  bridged: { innerToolName: 'cronjob_manage', toolName: 'Scheduling  create' }
}

function renderRow(path: keyof typeof PATHS, args: Record<string, unknown>, result?: unknown) {
  const props = { args, result, toolCallId: `call-${Math.random()}`, ...PATHS[path] }

  return render(<ToolFallback {...(props as unknown as ComponentProps<typeof ToolFallback>)} />)
}

afterEach(cleanup)

describe.each(['direct', 'bridged'] as const)('the cron row title (%s)', path => {
  it.each([
    ['create', { success: true, name: 'Call the bank' }, 'Scheduled "Call the bank"'],
    ['update', { success: true, job: { name: 'Water' } }, 'Updated "Water"'],
    ['remove', { success: true, removed_job: { name: 'Water' } }, 'Removed "Water"'],
    ['pause', { success: true, job: { name: 'Water' } }, 'Paused "Water"'],
    ['resume', { success: true, job: { name: 'Water' } }, 'Resumed "Water"'],
    ['create', { success: true }, 'Scheduled a job']
  ])('%s reads as what happened, never the raw action', (action, result, title) => {
    renderRow(path, { action }, result)
    expect(screen.getByText(title)).toBeTruthy()
    expect(screen.queryByText(new RegExp(`\\b${action}$`))).toBeNull()
  })

  it('reads "Scheduling a job" while it runs', () => {
    const part = {
      args: { action: 'create', name: 'Call the bank' },
      toolCallId: 'p',
      type: 'tool-call',
      ...PATHS[path]
    }
    expect(buildToolView(part as ToolPart, '').title).toBe('Scheduling a job')
  })

  it('reads a job kept for the turn-end card as proposed, never as scheduled', () => {
    renderRow(path, { action: 'create', name: 'Pack' }, { success: true, proposed: true, name: 'Pack' })
    expect(screen.getByText('Proposed "Pack"')).toBeTruthy()
    expect(screen.queryByText('Scheduled "Pack"')).toBeNull()
  })

  it.each([
    ['create', 'Failed to save cron job'],
    ['update', 'Failed to update cron job'],
    ['remove', 'Failed to delete cron job'],
    ['pause', 'Failed to update cron job'],
    ['resume', 'Failed to update cron job']
  ])('reads a failed %s as failed, never as done', (action, title) => {
    const part = { args: { action, name: 'Water' }, toolCallId: 'f', type: 'tool-call', ...PATHS[path] }

    const failures = [
      { result: { success: false, error: 'Invalid schedule' } },
      { result: JSON.stringify({ success: false, error: 'Invalid schedule' }) },
      { isError: true, result: 'Tool crashed' }
    ]

    for (const failure of failures) {
      const view = buildToolView({ ...part, ...failure } as ToolPart, '')
      expect(view).toMatchObject({ status: 'error', title })
    }

    // A real success outranks a stale error flag, in the title as in the row's status.
    expect(buildToolView({ ...part, isError: true, result: { success: true } } as ToolPart, '')).toMatchObject({
      status: 'success',
      title: expect.not.stringContaining('Failed')
    })
  })

  it('distinguishes a saved job from a failed registration', () => {
    const result = {
      success: false,
      job_saved: true,
      job_id: 'water',
      retry_create: false,
      error: 'Registration failed'
    }
    const part = { args: { action: 'create' }, toolCallId: 'f', type: 'tool-call', ...PATHS[path], result }
    expect(buildToolView(part as ToolPart, '')).toMatchObject({ status: 'error', title: 'Saved but not scheduled' })
  })

  it('shows a job left out on a batched card neutrally: "Left out", no error mark', () => {
    const { container } = renderRow(path, { action: 'create', name: 'Pack' }, LEFT_OUT)
    expect(screen.getByText('Left out "Pack"')).toBeTruthy()
    expect(screen.queryByLabelText('Error')).toBeNull()
    expect(container.querySelector('.text-destructive')).toBeNull()
  })
})

describe('the group header of a batched card answer', () => {
  const saved = { success: true, name: 'Check-in' }

  it('does not count a left-out job as a failed call', () => {
    const summary = summarizeToolRun(
      [
        { args: { action: 'create' }, result: saved, toolCallId: 'a', toolName: 'cronjob_manage' },
        { args: { action: 'create' }, result: LEFT_OUT, toolCallId: 'b', toolName: 'cronjob_manage' }
      ],
      false
    )

    expect(summary).not.toMatch(/failed/)
  })

  it('does not count it through the tool_call bridge either, but still counts a real failure', () => {
    const bridged = (results: unknown[]) =>
      summarizeToolRun(
        [{ args: {}, isError: true, result: { results }, toolCallId: 'c', toolName: 'tool_call' }],
        false
      )

    expect(bridged([saved, LEFT_OUT])).not.toMatch(/failed/)
    expect(bridged([LEFT_OUT, { success: false, error: 'boom' }])).toMatch(/1 tool call failed/)
  })
})
