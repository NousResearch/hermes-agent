import { atom } from 'nanostores'

import { hermesApi } from '@/hermes'
import { desktopFsProfile } from '@/lib/desktop-fs'

/** One visual comparison bound to a checkout (`hermes visual-proof attach`). */
export interface VisualProofReceipt {
  id: string
  step: string
  baseline: string
  verdict: string
  outcome: 'changed' | 'inconclusive' | 'match'
  regions: [number, number, number, number][]
  masks: { rect: [number, number, number, number] | null; selector: null | string }[]
  viewport: { height: number; width: number } | null
  reasons: string[]
  sha: string
  /** Why the proof no longer describes this checkout: a new commit, or changed files. */
  stale: 'commit' | 'worktree' | null
}

export interface VisualProof {
  receipts: VisualProofReceipt[]
  summary: { changed: number; inconclusive: number; match: number; stale: number; total: number }
}

const EMPTY: VisualProof = {
  receipts: [],
  summary: { changed: 0, inconclusive: 0, match: 0, stale: 0, total: 0 }
}

export const $reviewVisualProof = atom<VisualProof>(EMPTY)

let seq = 0

/** Re-read the proof for the repo Review shows. Optional: a backend without the route, or a
 *  repo with no proof attached, leaves the badge hidden. */
export async function refreshVisualProof(cwd: null | string): Promise<void> {
  const mine = (seq += 1)

  if (!cwd) {
    $reviewVisualProof.set(EMPTY)

    return
  }

  try {
    const data = await hermesApi<VisualProof>({
      path: `/api/git/review/visual-proof?path=${encodeURIComponent(cwd)}`,
      profile: desktopFsProfile()
    })

    if (mine === seq) {
      $reviewVisualProof.set(Array.isArray(data?.receipts) ? data : EMPTY)
    }
  } catch {
    if (mine === seq) {
      $reviewVisualProof.set(EMPTY)
    }
  }
}
