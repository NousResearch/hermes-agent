import { describe, expect, it } from 'vitest'

import type { HermesRepoStatus } from '@/global'

import type { ReviewComment } from './review-comments'
import { planPrStudioHandoff, prStudioGate, type PrStudioReview, prStudioTarget } from './review-pr-studio'

const note = (id: string, line: number, body: string, extra: Partial<ReviewComment> = {}): ReviewComment => ({
  body,
  id,
  kind: 'add',
  line,
  path: 'src/app.py',
  side: 'new',
  snippet: '',
  ...extra
})

const target = { number: 7, repo: 'octo/demo' }

describe('PR Studio hand-off', () => {
  it('keeps stored findings, sends only notes PR Studio lacks, so a retry after a lost reply never duplicates', () => {
    const stored: PrStudioReview = {
      findings: [
        { body: 'Earlier Hermes finding', id: 'f1', line: 3, path: 'src/app.py', severity: 'high', side: 'RIGHT' },
        // The first note already landed before the reply was lost.
        { body: 'Null check missing', id: 'f2', line: 10, path: 'src/app.py', severity: 'medium', side: 'RIGHT' }
      ],
      number: 7,
      repo: 'octo/demo',
      summary: 'Earlier summary',
      verdict: 'issues'
    }

    const plan = planPrStudioHandoff(
      [note('rc-1', 10, '  Null check missing '), note('rc-2', 12, 'Rename this', { endLine: 14 }), note('rc-3', 4, 'Gone', { side: 'old' })],
      stored,
      target
    )

    expect(plan).toMatchObject({ already: ['rc-1'], send: ['rc-2', 'rc-3'] })
    expect(typeof plan === 'object' && plan.args).toEqual({
      findings: [
        { body: 'Earlier Hermes finding', line: 3, path: 'src/app.py', severity: 'high', side: 'RIGHT' },
        { body: 'Null check missing', line: 10, path: 'src/app.py', severity: 'medium', side: 'RIGHT' },
        { body: 'Rename this', line: 14, path: 'src/app.py', severity: 'medium', side: 'RIGHT' },
        { body: 'Gone', line: 4, path: 'src/app.py', severity: 'medium', side: 'LEFT' }
      ],
      number: 7,
      repo: 'octo/demo',
      summary: 'Earlier summary',
      verdict: 'issues'
    })
  })

  it('refuses notes that may not match the pull request on GitHub', () => {
    const status = { ahead: 0, behind: 0 } as HermesRepoStatus
    const open = prStudioTarget({ number: 7, state: 'OPEN', url: 'https://github.com/octo/demo/pull/7' })

    expect(open).toEqual(target)
    expect(prStudioTarget({ number: 7, state: 'MERGED', url: 'https://github.com/octo/demo/pull/7' })).toBeNull()
    expect(prStudioGate('branch', status, open)).toBeNull()
    expect(prStudioGate('uncommitted', status, open)).toBe('notBranchScope')
    expect(prStudioGate('branch', { ...status, ahead: 1 }, open)).toBe('notPushed')
    expect(prStudioGate('branch', { ...status, behind: 2 }, open)).toBe('notPushed')
    expect(prStudioGate('branch', status, null)).toBe('noPullRequest')
    expect(planPrStudioHandoff([note('rc-1', 1, 'x', { stale: true })], null, target)).toBe('staleNotes')
  })
})
