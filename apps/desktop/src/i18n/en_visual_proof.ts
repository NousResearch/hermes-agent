import type { VisualProofCopy } from './types_visual_proof'

export const enVisualProof: VisualProofCopy = {
  title: 'Visual proof',
  match: 'Matches baseline',
  changed: 'Changed',
  inconclusive: 'Inconclusive',
  staleCommit: 'Out of date: a new commit landed after this capture',
  staleWorktree: 'Out of date: files changed after this capture',
  allStale: 'Out of date',
  regions: count => (count === 1 ? '1 changed region' : `${count} changed regions`),
  masked: count => `${count} masked`,
  regionMap: step => `Changed regions for ${step}`
}
