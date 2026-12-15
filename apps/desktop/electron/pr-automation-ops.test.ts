import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test, vi } from 'vitest'

import { prEnableAutoMerge, prReviewFeedback } from './pr-automation-ops'

// `gh` is driven through execFile; script its answers so the policy gate can be
// checked without GitHub, and record every argv it was asked to run.
vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<{ execFile: unknown }>()

  return { ...actual, execFile: vi.fn() }
})

type ExecFileCallback = (error: Error | null, stdout?: string, stderr?: string) => void

const mockExecFile = vi.mocked(await import('node:child_process')).execFile as unknown as {
  mockImplementation: (impl: (file: string, args: string[], options: object, cb: ExecFileCallback) => void) => unknown
  mockReset: () => void
}

const dirs: string[] = []

afterEach(() => {
  mockExecFile.mockReset()

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

function repoDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pr-automation-'))

  dirs.push(dir)

  return dir
}

function scriptGh(policy: { autoMergeAllowed: boolean; canEnable: boolean; headSha?: string }) {
  const calls: string[][] = []

  mockExecFile.mockImplementation((_bin, args, _opts, cb) => {
    calls.push(args)
    const query = args.find(arg => arg.startsWith('query=')) ?? ''

    if (args[0] === 'repo') {
      return cb(null, 'acme/widgets\n', '')
    }

    if (query.includes('mergeQueue')) {
      return cb(null, JSON.stringify({ data: { repository: { mergeQueue: null } } }), '')
    }

    if (query.includes('autoMergeAllowed')) {
      return cb(
        null,
        JSON.stringify({
          data: {
            repository: {
              autoMergeAllowed: policy.autoMergeAllowed,
              mergeCommitAllowed: true,
              nameWithOwner: 'acme/widgets',
              pullRequest: {
                autoMergeRequest: null,
                baseRefName: 'main',
                headRefOid: policy.headSha ?? 'head1',
                id: 'PR_1',
                isDraft: false,
                mergeStateStatus: 'BLOCKED',
                number: 7,
                state: 'OPEN',
                url: 'https://github.com/acme/widgets/pull/7',
                viewerCanDisableAutoMerge: false,
                viewerCanEnableAutoMerge: policy.canEnable
              },
              rebaseMergeAllowed: false,
              squashMergeAllowed: true
            }
          }
        }),
        ''
      )
    }

    return cb(new Error('unexpected gh call'), '', 'unexpected')
  })

  return calls
}

const wrote = (calls: string[][]) =>
  calls.some(args => args.includes('merge') || args.some(arg => arg.includes('mutation')))

test('a repository that disallows auto-merge is refused before any GitHub write, never merged', async () => {
  const calls = scriptGh({ autoMergeAllowed: false, canEnable: false })

  await assert.rejects(
    prEnableAutoMerge(repoDir(), { headSha: 'head1', method: 'SQUASH', number: 7 }, 'gh', 'git'),
    /does not allow auto-merge/
  )
  assert.equal(wrote(calls), false)
})

test('a moved head or a PR GitHub will not queue is refused without a write', async () => {
  const moved = scriptGh({ autoMergeAllowed: true, canEnable: true, headSha: 'head2' })

  await assert.rejects(
    prEnableAutoMerge(repoDir(), { headSha: 'head1', method: 'SQUASH', number: 7 }, 'gh', 'git'),
    /head moved/
  )
  assert.equal(wrote(moved), false)

  const clean = scriptGh({ autoMergeAllowed: true, canEnable: false })

  await assert.rejects(
    prEnableAutoMerge(repoDir(), { headSha: 'head1', method: 'SQUASH', number: 7 }, 'gh', 'git'),
    /will not queue/
  )
  assert.equal(wrote(clean), false)
})

test('review feedback is read-only and degrades when gh has no answer', async () => {
  const calls: string[][] = []

  mockExecFile.mockImplementation((_bin, args, _opts, cb) => {
    calls.push(args)
    cb(new Error('not logged in'), '', 'gh auth login')
  })

  assert.deepEqual(await prReviewFeedback(repoDir(), 7, 'gh', 'git'), {
    ghReady: false,
    pr: null,
    reviews: [],
    viewer: ''
  })
  assert.equal(wrote(calls), false)
})
