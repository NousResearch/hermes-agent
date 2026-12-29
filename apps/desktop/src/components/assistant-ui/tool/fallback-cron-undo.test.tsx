// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

const SAVED = {
  success: true,
  job_id: '0a1b2c3d4e5f',
  name: 'Call the bank',
  message: "Cron job 'Call the bank' created.",
  tell_user: 'Scheduled "Call the bank" (once, Tue Dec 08 09:00 PST). Undo: /cron remove 0a1b2c3d4e5f',
  undo: { job_id: '0a1b2c3d4e5f' }
}

function renderRow(props: Record<string, unknown>) {
  render(
    <ToolFallback
      {...({ args: { action: 'create' }, result: SAVED, toolCallId: 'call-1', ...props } as unknown as ComponentProps<
        typeof ToolFallback
      >)}
    />
  )
}

afterEach(cleanup)

describe('a cron job saved without a card, on the row Desktop paints', () => {
  // The Undo lives on the reply (CronUndoOnReply): a finished turn folds its tool rows away, and two
  // buttons for one job would disagree once one was pressed.
  it.each([
    [{ innerToolName: 'cronjob_manage', toolName: 'Scheduling create' }],
    [{ toolName: 'cronjob_manage' }],
    [{ innerToolName: 'web_extract', toolName: 'Reading example.com' }]
  ])('draws no Undo of its own (%o)', props => {
    renderRow(props)
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
    expect(screen.queryByText('Cronjob Manage')).toBeNull()
  })
})
