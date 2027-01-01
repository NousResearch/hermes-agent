import { describe, expect, it } from 'vitest'

import { parseFrontmatter } from './frontmatter'

describe('parseFrontmatter', () => {
  it('splits the leading YAML block from the body', () => {
    const { body, meta } = parseFrontmatter('---\nname: web-research\nversion: 1.2.0\n---\n\n# Web Research\n\nSteps.')

    expect(meta).toEqual([
      ['name', 'web-research'],
      ['version', '1.2.0']
    ])
    expect(body.trim()).toBe('# Web Research\n\nSteps.')
  })

  it('keeps a nested block with its key, de-indented one level', () => {
    const { meta } = parseFrontmatter('---\nallowed-tools:\n  - Read\n  - Write\nname: x\n---\nbody')

    expect(meta).toEqual([
      ['allowed-tools', '- Read\n- Write'],
      ['name', 'x']
    ])
  })

  it('reads quoted, spaced and non-English property names', () => {
    const { meta } = parseFrontmatter(
      '\uFEFF---\r\n"title": "Trip" # draft\r\ndate created: 2026-01-02\r\nétiquettes:\r\n- a\r\n- b\r\nurl: https://x.y/z\r\ndc:title: "a\r\nb: c"\r\n---\r\nbody'
    )

    expect(meta).toEqual([
      ['title', '"Trip" # draft'],
      ['date created', '2026-01-02'],
      ['étiquettes', '- a\n- b'],
      ['url', 'https://x.y/z'],
      ['dc:title', '"a\nb: c"']
    ])
  })

  it.each(['just prose', 'intro\nname: foo', 'name:foo', '# Meeting notes\n\nSummary: shipped'])(
    'keeps a block it cannot show in full in the text: %j',
    block => {
      const content = `---\n${block}\n---\nbody`

      expect(parseFrontmatter(content)).toEqual({ body: content, meta: [] })
    }
  )

  it('returns the whole content as body when there is no frontmatter', () => {
    expect(parseFrontmatter('# Just a skill')).toMatchObject({ body: '# Just a skill', meta: [] })
  })
})
