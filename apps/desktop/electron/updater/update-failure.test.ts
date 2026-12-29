import { expect, it } from 'vitest'

import { applyPackagedHandoff } from './packaged-handoff'
import { UpdateFailure, updateFailureClass } from './update-failure'

it('reads the class through a failed rollback, from the class or errno only', async (): Promise<void> => {
  const wrapped: unknown = await applyPackagedHandoff(
    {
      teardown: () => {
        throw new UpdateFailure('background_work_running', 'busy')
      },
      restore: () => Promise.reject(new Error('restore failed')),
      emitProgress: () => {}
    },
    async stop => {
      await stop()

      return { ok: true }
    }
  ).catch((error: unknown) => error)

  expect(wrapped).toBeInstanceOf(AggregateError)
  expect(updateFailureClass(wrapped)).toBe('background_work_running')
  expect(updateFailureClass(Object.assign(new Error('write'), { code: 'ENOSPC' }))).toBe('disk_full')
  expect(updateFailureClass(Object.assign(new Error('open'), { code: 'EACCES' }))).toBe('permission_denied')
  expect(updateFailureClass(new Error('ENOSPC /Users/alice canceled'))).toBe('unknown')
  expect(updateFailureClass('canceled')).toBe('unknown')
})
