import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseReviewFindings } from './review-findings'

// The bundled code-review skill teaches reviewers this block for Desktop local
// reviews. Its example must stay something the review pane actually accepts.
const SKILL = fileURLToPath(
  new URL('../../../../skills/software-development/requesting-code-review/SKILL.md', import.meta.url)
)

describe('review-findings block taught by the bundled code-review skill', () => {
  it('parses into the findings the example describes, none rejected', () => {
    const parsed = parseReviewFindings(readFileSync(SKILL, 'utf8'))

    expect(parsed?.rejected).toBe(0)
    expect(
      parsed?.findings.map(f => [f.severity, f.path ?? null, f.line ?? null, f.endLine ?? null, f.side])
    ).toEqual([
      ['critical', 'tools/export.py', 42, null, 'new'],
      ['major', 'src/paginate.ts', 18, 19, 'new'],
      ['minor', 'src/parse.ts', 7, null, 'old'],
      ['info', null, null, null, 'new']
    ])
    expect(parsed?.findings.every(f => f.title && f.explanation)).toBe(true)
  })
})
