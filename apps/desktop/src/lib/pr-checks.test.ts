import { describe, expect, it } from 'vitest'

import type { HermesPrCheck, HermesReviewShipInfo } from '@/global'

import { summarizePrChecks } from './pr-checks'

const HEAD = 'a'.repeat(40)
const run = (name: string, status: string, conclusion = ''): HermesPrCheck => ({
  conclusion,
  kind: 'run',
  name,
  state: '',
  status,
  url: `https://github.com/o/r/actions/runs/1/job/${name}`
})
const status = (name: string, state: string): HermesPrCheck => ({
  conclusion: '',
  kind: 'status',
  name,
  state,
  status: '',
  url: ''
})

const info = (checks: HermesPrCheck[] | null, over: Partial<HermesReviewShipInfo> = {}): HermesReviewShipInfo => ({
  ghReady: true,
  localSha: HEAD,
  pr: { branch: 'feat/x', checks, headSha: HEAD, number: 7, state: 'OPEN', url: 'https://github.com/o/r/pull/7' },
  ...over
})

describe('summarizePrChecks', () => {
  it('reads a fresh rollup for HEAD: running, then failing with each failure linked, then passing', () => {
    const running = summarizePrChecks(
      info([run('lint', 'COMPLETED', 'SUCCESS'), run('tests', 'IN_PROGRESS'), status('preview', 'PENDING')])
    )
    expect(running).toMatchObject({ passed: 1, pending: 2, state: 'pending', total: 3 })

    const failing = summarizePrChecks(
      info([run('lint', 'COMPLETED', 'SUCCESS'), run('tests', 'COMPLETED', 'FAILURE'), status('preview', 'ERROR')])
    )
    expect(failing?.state).toBe('failing')
    expect(failing?.failed.map(row => [row.name, row.url])).toEqual([
      ['tests', 'https://github.com/o/r/actions/runs/1/job/tests'],
      ['preview', '']
    ])

    expect(
      summarizePrChecks(info([run('lint', 'COMPLETED', 'SUCCESS'), run('docs', 'COMPLETED', 'SKIPPED')]))?.state
    ).toBe('passing')
  })

  it('never reports green from data that does not describe the checked-out commit', () => {
    const green = [run('lint', 'COMPLETED', 'SUCCESS')]

    // gh signed out / unreachable while the PR row is kept, or an older backend without checks.
    expect(summarizePrChecks(info(green, { ghReady: false }))?.state).toBe('unknown')
    expect(summarizePrChecks(info(green, { prLookupFailed: true }))?.state).toBe('unknown')
    expect(summarizePrChecks(info(null))?.state).toBe('unknown')
    expect(summarizePrChecks(info(green, { localSha: '' }))?.state).toBe('unknown')
    expect(summarizePrChecks(info(Array(100).fill(green[0])))?.state).toBe('incomplete')
    expect(summarizePrChecks(info([run('docs', 'COMPLETED', 'SKIPPED')]))?.state).toBe('skipped')
    // The PR head on GitHub is not the local HEAD (unpushed commit, or behind the remote).
    expect(summarizePrChecks(info(green, { localSha: 'b'.repeat(40) }))).toMatchObject({
      headShort: 'aaaaaaa',
      state: 'outdated'
    })
    expect(summarizePrChecks({ ghReady: true, pr: null })).toBeNull()
  })
})
