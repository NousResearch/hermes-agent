import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import type { HermesReviewFile } from '@/global'
import { en } from '@/i18n/en'

import type { EvidenceSnapshot } from './preview-evidence'
import { EvidencePatchColumn, EvidenceReplayFrames } from './preview-evidence-replay'
import { captureEvidenceWorkspace, type EvidenceGitReader, type EvidenceWorkspace } from './preview-evidence-replay-model'

const copy = en.preview.web.evidence

const snap: EvidenceSnapshot = {
  bytes: 0,
  endReason: 'stopped',
  endedAt: 4_000,
  frames: [0, 1, 2, 3].map(index => ({
    at: index * 1_000,
    dataUrl: `data:image/png;base64,f${index}`,
    url: 'http://localhost/x'
  })),
  heldBack: 0,
  revision: 'abc',
  startedAt: 0,
  status: 'stopped',
  steps: [{ at: 0, frame: 2, label: 'Pay' }]
}

function Frames() {
  const [omitted, setOmitted] = useState<ReadonlySet<number>>(new Set())

  const toggle = (index: number) =>
    setOmitted(previous => {
      const next = new Set(previous)

      if (!next.delete(index)) {
        next.add(index)
      }

      return next
    })

  return <EvidenceReplayFrames copy={copy} omitted={omitted} onToggleOmit={toggle} snap={snap} />
}

afterEach(cleanup)

describe('EvidenceReplayFrames', () => {
  it('hides an explicitly omitted frame and shows where omissions are', () => {
    const { container } = render(<Frames />)

    fireEvent.click(screen.getByRole('button', { name: /Pay/ }))
    expect(container.querySelector('[data-evidence-frame="2"]')).not.toBeNull()

    fireEvent.click(screen.getByRole('button', { name: copy.omit }))

    expect(container.querySelector('[data-evidence-frame]')).toBeNull()
    expect(container.querySelector('img[src$="f2"]')).toBeNull()
    expect(screen.getByText('Frame 3 omitted')).toBeTruthy()
    expect(container.querySelector('[data-evidence-omissions]')?.getAttribute('data-evidence-omissions')).toBe('3')
    expect(container.querySelector('[data-evidence-omission-tick="2"]')).not.toBeNull()

    fireEvent.click(screen.getByRole('button', { name: copy.restore }))
    expect(container.querySelector('[data-evidence-frame="2"]')).not.toBeNull()
    expect(container.querySelector('[data-evidence-omissions]')).toBeNull()
  })
})

describe('EvidencePatchColumn', () => {
  const workspace: EvidenceWorkspace = { cwd: '/repo', fingerprint: ['a.ts +1 -0 M'], head: 'a'.repeat(40) }

  const gitAt = (head: string, files: HermesReviewFile[]): EvidenceGitReader => ({
    review: {
      diff: async () => '@@ -1 +1 @@\n-old\n+new',
      list: async () => ({ files }),
      revParse: async () => head
    }
  })

  it('shows the recorded patch beside the frames with no warning when the revision matches', async () => {
    const git = gitAt('a'.repeat(40), [{ added: 1, path: 'a.ts', removed: 0, staged: false, status: 'M' }])
    const { container } = render(<EvidencePatchColumn copy={copy} git={git} workspace={workspace} />)

    await waitFor(() => expect(container.querySelector('[data-evidence-patch="ready"]')).not.toBeNull())

    expect(container.querySelector('[data-evidence-patch-file="a.ts"]')).not.toBeNull()
    expect(container.querySelector('[data-evidence-drift]')).toBeNull()
  })

  it('shows a visible revision mismatch warning when HEAD moved', async () => {
    const git = gitAt('b'.repeat(40), [{ added: 1, path: 'a.ts', removed: 0, staged: false, status: 'M' }])
    const { container } = render(<EvidencePatchColumn copy={copy} git={git} workspace={workspace} />)

    await waitFor(() => expect(container.querySelector('[data-evidence-patch="ready"]')).not.toBeNull())

    const warning = container.querySelector('[data-evidence-drift="head"]')

    expect(warning?.getAttribute('role')).toBe('alert')
    expect(warning?.textContent).toContain('aaaaaaaaaaaa')
    expect(warning?.textContent).toContain('bbbbbbbbbbbb')
  })

  it('judges drift from the same single diff read the patch displays', async () => {
    const reads: string[] = []
    const contents = ['+recorded', '+recorded', '+edited later']

    const git: EvidenceGitReader = {
      review: {
        diff: async (_cwd, path) => {
          reads.push(path)

          return contents[Math.min(reads.length - 1, contents.length - 1)]!
        },
        list: async () => ({ files: [{ added: 1, path: 'a.ts', removed: 0, staged: false, status: 'M' }] }),
        revParse: async () => 'a'.repeat(40)
      }
    }

    const recorded = (await captureEvidenceWorkspace(git, '/repo'))!
    reads.length = 0
    const { container } = render(<EvidencePatchColumn copy={copy} git={git} workspace={recorded} />)

    await waitFor(() => expect(container.querySelector('[data-evidence-patch="ready"]')).not.toBeNull())

    expect(reads).toEqual(['a.ts'])
    expect(container.querySelector('[data-evidence-drift]')).toBeNull()
    expect(container.querySelector('[data-evidence-patch-file="a.ts"]')?.textContent).toContain('recorded')
  })

  it('says there is no local patch when the recording had no git workspace', () => {
    const { container } = render(<EvidencePatchColumn copy={copy} git={gitAt('x', [])} workspace={null} />)

    expect(container.querySelector('[data-evidence-patch="unavailable"]')).not.toBeNull()
  })
})
