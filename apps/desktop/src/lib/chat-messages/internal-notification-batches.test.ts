import { expect, it } from 'vitest'

import { asyncResultBody, internalNotificationNotice } from './internal-notification'
import WRAPPERS from './notice-wrappers.json'

it('keeps both process results and literal output when a busy chat folds completions', () => {
  const header =
    '[IMPORTANT: 2 background process results arrived while this session was busy. ' +
    'Treat them as one batch and give one consolidated response; preserve failures and actionable results.]'
  const first = 'Background process proc_a exited (exit code 0).\nOutput:\n[ok]\n\n[IMPORTANT: printed by the process]'
  const second = 'Background process proc_b exited (exit code 2).\nOutput:\nrelease failed'
  const content = [header, `[IMPORTANT: ${first}]`, `[IMPORTANT: ${second}]`, WRAPPERS.footer].join('\n\n')
  const expected = `${first}\n\n${second}`

  // process_complete and a declared internal_notification take different hydration paths.
  expect(asyncResultBody(content)).toBe(expected)
  expect(internalNotificationNotice(content)).toEqual({ title: '2 background process results', body: expected })
})

it('retains a failed task status when the output alone looks successful', () => {
  const content = [
    '[ASYNC DELEGATION BATCH COMPLETE]',
    '--- ✓ TASK 1/2: first  (status=completed) ---\nReady',
    '--- ✗ TASK 2/2: second  (status=failed, api_calls=1) ---\nCompiled',
    WRAPPERS.footer
  ].join('\n\n')

  expect(asyncResultBody(content)).toBe('Ready\n\nTask 2/2 failed\nCompiled')
})
