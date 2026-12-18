import { describe, expect, it } from 'vitest'

import { addArtifactNote, artifactNotesPrompt, artifactVersionHash, emptyArtifactNoteStack } from './artifact-notes'

describe('artifact notes', () => {
  it('fingerprints versions distinctly and stably', () => {
    expect(artifactVersionHash('<h1>a</h1>')).toBe(artifactVersionHash('<h1>a</h1>'))
    expect(artifactVersionHash('<h1>a</h1>')).not.toBe(artifactVersionHash('<h1>b</h1>'))
    expect(artifactVersionHash('')).toMatch(/^[0-9a-f]{12}$/)
  })

  it('names the original version in the prompt and clamps drawn areas into the page', () => {
    const hash = artifactVersionHash('v1')
    const stack = addArtifactNote(emptyArtifactNoteStack(), {
      area: { height: 2, width: 2, x: -1, y: 0.5 },
      note: '  wider  ',
      versionHash: hash,
      versionNumber: 1
    })

    expect(stack.notes[0]!.area).toEqual({ height: 0.5, width: 1, x: 0, y: 0.5 })

    const same = artifactNotesPrompt({
      currentVersionHash: hash,
      currentVersionNumber: 1,
      notes: stack.notes,
      title: 'Page'
    })

    expect(same).toContain(`Comment 1 — on v1 (${hash})`)
    expect(same).toContain('Note: wider')
    expect(same).not.toContain('now shows')
  })
})
