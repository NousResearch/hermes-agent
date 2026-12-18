import { describe, expect, it } from 'vitest'

import {
  $sentSelections,
  lastSentSelection,
  markSelectionsSent,
  recordStagedSelection,
  selectionComposerText,
  selectionStale,
  type SentSelection
} from './editor-selection'

const buffer = 'NEIGHBOR_ABOVE\n  naïve = "日本語 ✓" @file:secret.txt\n  émoji = "🙂"\nNEIGHBOR_BELOW\n'
const start = buffer.indexOf('naïve')
const end = buffer.indexOf('🙂') + '🙂'.length

const sent: SentSelection = {
  from: { col: 3, line: 2 },
  fromOffset: start,
  path: '/work/proj/src/ünï #1.py',
  text: buffer.slice(start, end),
  to: { col: 14, line: 3 },
  toOffset: end,
  unsaved: true,
  version: 7,
  workspace: '/work/proj'
}

describe('editor selection send', () => {
  it('carries only the selected Unicode buffer text with inert provenance', () => {
    const text = selectionComposerText(sent)

    expect(text).toContain(
      'uri: file:///work/proj/src/%C3%BCn%C3%AF%20%231.py · range: 2:3-3:14 · buffer: v7, unsaved edits · workspace: /work/proj'
    )
    expect(text).toContain('naïve = "日本語 ✓" ＠file:secret.txt\n  émoji = "🙂\n```')
    expect(text).not.toMatch(/NEIGHBOR|@file:|@line:/)
  })

  it('is stale after an edit moves or changes the selected text, fresh otherwise', () => {
    expect(selectionStale(sent, buffer)).toBe(false)
    expect(selectionStale(sent, buffer.replace('日本語', '中文'))).toBe(true)
    expect(selectionStale(sent, `# header\n${buffer}`)).toBe(true)
  })

  it('stays staged until a submitted prompt carries it', () => {
    $sentSelections.set([])
    recordStagedSelection(sent)
    markSelectionsSent('something else')
    expect(lastSentSelection(sent.path)?.delivery).toBe('staged')
    markSelectionsSent(`look at this\n${selectionComposerText(sent)}`)
    expect(lastSentSelection(sent.path)?.delivery).toBe('sent')
  })
})
