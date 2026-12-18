import { describe, expect, it } from 'vitest'

import { selectionComposerText, selectionDenied, selectionStale, type SentSelection } from './editor-selection'

const buffer = 'première ligne\n  naïve = "日本語 ✓"\n  émoji = "🙂"\nfin\n'
const start = buffer.indexOf('naïve')
const end = buffer.indexOf('🙂') + '🙂'.length

const sent: SentSelection = {
  from: { col: 3, line: 2 },
  fromOffset: start,
  path: '/work/proj/src/ünï.py',
  text: buffer.slice(start, end),
  to: { col: 14, line: 3 },
  toOffset: end,
  unsaved: true,
  version: 7,
  workspace: '/work/proj'
}

describe('editor selection send', () => {
  it('carries the exact unsaved Unicode text with its range, buffer version and workspace', () => {
    const text = selectionComposerText(sent)

    expect(text.split('\n')[0]).toBe('@line:src/ünï.py:2-3')
    expect(text).toContain('2:3-3:14 · buffer v7 · unsaved edits · workspace /work/proj')
    expect(text).toContain(`\`\`\`\nnaïve = "日本語 ✓"\n  émoji = "🙂\n\`\`\``)
  })

  it('is stale after an edit moves or changes the selected text, fresh otherwise', () => {
    expect(selectionStale(sent, buffer)).toBe(false)
    expect(selectionStale(sent, buffer.replace('日本語', '中文'))).toBe(true)
    expect(selectionStale(sent, `# header\n${buffer}`)).toBe(true)
  })

  it('refuses credential files and keeps ordinary sources', () => {
    for (const path of ['/w/.env', '/w/.env.local', '/home/u/.ssh/id_ed25519', '/home/u/.config/gh/hosts.yml', '/h/auth.json']) {
      expect(selectionDenied(path)).toBe(true)
    }

    for (const path of ['/w/src/env.py', '/w/.environment.md', '/w/docs/ssh.md']) {
      expect(selectionDenied(path)).toBe(false)
    }
  })
})
