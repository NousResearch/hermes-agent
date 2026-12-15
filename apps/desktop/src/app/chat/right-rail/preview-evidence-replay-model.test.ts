import { describe, expect, it } from 'vitest'

import type { HermesReviewFile, HermesReviewScope } from '@/global'

import {
  captureEvidenceWorkspace,
  type EvidenceGitReader,
  formatOmissionRanges,
  loadEvidenceReplay,
  omissionRanges,
  workspaceDrift
} from './preview-evidence-replay-model'

const file = (path: string, added = 1): HermesReviewFile => ({ added, path, removed: 0, staged: false, status: 'M' })

function fakeGit(state: { files: HermesReviewFile[]; head: string; diff?: (path: string) => string }) {
  const reads: Array<{ cwd: string; path?: string; scope: HermesReviewScope }> = []

  const git: EvidenceGitReader = {
    review: {
      diff: async (cwd, path, scope) => {
        reads.push({ cwd, path, scope })

        return state.diff ? state.diff(path) : `@@ -1 +1 @@\n-old ${path}\n+new ${path}`
      },
      list: async (cwd, scope) => {
        reads.push({ cwd, scope })

        return { files: state.files }
      },
      revParse: async () => state.head
    }
  }

  return { git, reads, state }
}

describe('evidence replay workspace and patch', () => {
  it('warns when HEAD or the uncommitted file set moved after recording, not when it did not', async () => {
    const { git, state } = fakeGit({ files: [file('src/a.ts')], head: 'a'.repeat(40) })
    const recorded = await captureEvidenceWorkspace(git, '/repo')

    expect(recorded).not.toBeNull()
    expect(workspaceDrift(recorded!, await captureEvidenceWorkspace(git, '/repo'))).toBeNull()

    state.files = [file('src/a.ts', 5)]
    expect(workspaceDrift(recorded!, await captureEvidenceWorkspace(git, '/repo'))).toEqual({
      kind: 'uncommitted',
      now: 1,
      recorded: 1
    })

    state.head = 'b'.repeat(40)
    expect(workspaceDrift(recorded!, await captureEvidenceWorkspace(git, '/repo'))).toMatchObject({ kind: 'head' })
    expect(workspaceDrift(recorded!, null)).toEqual({ kind: 'unknown' })
  })

  it('detects a same-line edit without retaining the captured patch', async () => {
    const { git, state } = fakeGit({ diff: () => '+first', files: [file('a.ts')], head: 'a'.repeat(40) })
    const recorded = (await captureEvidenceWorkspace(git, '/repo'))!

    expect(JSON.stringify(recorded)).not.toContain('+first')
    state.diff = () => '+other'
    expect(workspaceDrift(recorded, await captureEvidenceWorkspace(git, '/repo'))?.kind).toBe('uncommitted')
  })

  it('reads only the recorded folder, within the file, line and character bounds', async () => {
    const files = Array.from({ length: 5 }, (_, index) => file(`f${index}.ts`))
    const long = Array.from({ length: 50 }, (_, index) => `+line ${index}`).join('\n')
    const { git, reads } = fakeGit({ diff: () => long, files, head: 'c'.repeat(40) })
    const workspace = (await captureEvidenceWorkspace(git, '/recorded'))!
    reads.length = 0

    const { patch } = (await loadEvidenceReplay(git, workspace, { maxChars: 10_000, maxFileLines: 10, maxFiles: 3 }))!

    expect(patch.scope).toBe('uncommitted')
    expect(patch.totalFiles).toBe(5)
    expect(patch.files.map(entry => entry.path)).toEqual(['f0.ts', 'f1.ts', 'f2.ts'])
    expect(patch.files.every(entry => entry.diff.split('\n').length === 10 && entry.truncatedLines === 40)).toBe(true)
    expect(reads.every(read => read.cwd === '/recorded')).toBe(true)
    // One read per file, shared by the drift digest and the displayed patch.
    expect(reads.filter(read => read.path).map(read => read.path)).toEqual(files.map(entry => entry.path))
  })

  it('uses the branch patch when the workspace was clean at recording', async () => {
    const { git } = fakeGit({ files: [], head: 'd'.repeat(40) })
    const workspace = (await captureEvidenceWorkspace(git, '/repo'))!

    expect((await loadEvidenceReplay(git, workspace))?.patch.scope).toBe('branch')
    expect(await captureEvidenceWorkspace(undefined, '/repo')).toBeNull()
  })
})

describe('evidence frame omissions', () => {
  it('groups omitted frames into 1-based ranges and ignores frames past the end', () => {
    const ranges = omissionRanges(new Set([8, 2, 6, 7, 40]), 10)

    expect(ranges).toEqual([
      [2, 2],
      [6, 8]
    ])
    expect(formatOmissionRanges(ranges)).toBe('3, 7–9')
  })
})
