// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const deleteCronJob = vi.fn(async (_id: string) => ({ ok: true }))

vi.mock('@/api/cron', () => ({ deleteCronJob: (id: string) => deleteCronJob(id) }))

const { CronUndoAction, cronUndoJobId } = await import('./cron-undo')

describe('Undo on a job Hermes saved without a card', () => {
  afterEach(() => {
    cleanup()
    deleteCronJob.mockClear()
  })

  it('finds the job id in a direct or bridged result, and nothing elsewhere', () => {
    const line = 'Scheduled "Call the bank" (once, Tue Dec 08 09:00 PST). Undo: /cron remove 0a1b2c3d4e5f'
    expect(cronUndoJobId('cronjob_manage', { success: true, tell_user: line })).toBe('0a1b2c3d4e5f')
    expect(cronUndoJobId('tool_call', JSON.stringify({ results: [JSON.stringify({ tell_user: line })] }))).toBe('0a1b2c3d4e5f')
    expect(cronUndoJobId('cronjob_manage', { success: true, message: "Cron job 'x' created." })).toBeUndefined()
    expect(cronUndoJobId('terminal', line)).toBeUndefined()
  })

  it('removes exactly that job through the job-remove path', async () => {
    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
    expect(deleteCronJob).toHaveBeenCalledExactlyOnceWith('0a1b2c3d4e5f')
  })
})
