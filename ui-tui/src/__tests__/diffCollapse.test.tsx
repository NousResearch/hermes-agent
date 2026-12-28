import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { patchUiState, resetUiState, toggleDiffOpen } from '../app/uiStore.js'
import { DiffBlockView, toggleOpen } from '../components/diffBlockView.js'
import { MessageLine } from '../components/messageLine.js'
import { blockRenders } from '../domain/blockLayout.js'
import { summarizeDiff } from '../domain/diffSummary.js'
import { estimatedMsgHeight, heightCacheBucket, messageHeightKey } from '../lib/virtualHeights.js'
import { DEFAULT_THEME } from '../theme.js'
import type { Msg, SectionVisibility } from '../types.js'

// The shape `agent/display.py::_render_inline_unified_diff` ships: the
// `---`/`+++` pair is replaced by one arrow header, hunks and +/- lines follow.
const PATCH = [
  '```diff',
  'a/src/servidor.mjs → b/src/servidor.mjs',
  '@@ -1,3 +1,5 @@',
  ' import express from "express"',
  '-const port = 3000',
  '+const port = 4000',
  '+',
  '+app.get("/health", (_req, res) => res.json({ ok: true }))',
  ' app.listen(port)',
  'a/src/openapi.mjs → b/src/openapi.mjs',
  '@@ -12,4 +12,3 @@',
  ' export const spec = {',
  '-  paths: {}',
  '-  stale: true',
  '+  paths: { "/health": { get: { summary: "liveness" } } }',
  ' }',
  '```'
].join('\n')

const TRUNCATED = PATCH.replace(' }\n```', ' }\n… 12 diff line(s) across 1 additional file(s)\n```')

const DIFF_MSG: Msg = { kind: 'diff', role: 'assistant', text: PATCH }
const TOOL = 'Patch src/servidor.mjs (0.2s) ✓'

const render = (msg: Msg, sections?: SectionVisibility): string => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 100, isTTY: false, rows: 24 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(
    React.createElement(MessageLine, {
      cols: 100,
      msg,
      ...(sections ? { sections } : {}),
      t: DEFAULT_THEME
    }),
    {
      patchConsole: false,
      stderr: stderr as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  instance.unmount()
  instance.cleanup()

  return stripAnsi(output)
}

const renderView = (view: React.ReactElement): string => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 100, isTTY: false, rows: 24 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(view, {
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  instance.unmount()
  instance.cleanup()

  return stripAnsi(output)
}

type ReactNodeLike = React.ReactNode
type ClickableElement = React.ReactElement<{ children?: ReactNodeLike; onClick?: () => void }>

const isElement = (node: ReactNodeLike): node is ClickableElement => React.isValidElement(node)

const textOf = (node: ReactNodeLike): string => {
  if (node === null || node === undefined || typeof node === 'boolean') {
    return ''
  }

  if (typeof node === 'string' || typeof node === 'number') {
    return String(node)
  }

  if (Array.isArray(node)) {
    return node.map(textOf).join('')
  }

  return isElement(node) ? textOf(node.props.children) : ''
}

const findClickable = (node: ReactNodeLike, needle: string): ClickableElement | null => {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = findClickable(child, needle)

      if (found) {
        return found
      }
    }

    return null
  }

  if (!isElement(node)) {
    return null
  }

  if (typeof node.props.onClick === 'function' && textOf(node).includes(needle)) {
    return node
  }

  return findClickable(node.props.children, needle)
}

const files = () => summarizeDiff(PATCH).files

beforeEach(() => {
  resetUiState()
  patchUiState({ mouseTracking: 'all' })
})

describe('summarizeDiff', () => {
  it('splits the gateway-rendered arrow payload into per-file paths and line stats', () => {
    const summary = summarizeDiff(PATCH)

    expect(summary.parseable).toBe(true)
    expect(summary.files.map(file => file.path)).toEqual(['src/servidor.mjs', 'src/openapi.mjs'])
    expect(summary.files.map(file => [file.added, file.removed])).toEqual([
      [3, 1],
      [1, 2]
    ])
  })

  it('still accepts a raw unified diff, including new and deleted files', () => {
    const raw = [
      '--- /dev/null',
      '+++ b/src/new.ts',
      '@@ -0,0 +1,2 @@',
      '+one',
      '+two',
      '--- a/src/gone.ts',
      '+++ /dev/null',
      '@@ -1,2 +0,0 @@',
      '-old one',
      '-old two'
    ].join('\n')
    const summary = summarizeDiff(raw)

    expect(summary.files.map(file => [file.path, file.added, file.removed])).toEqual([
      ['src/new.ts', 2, 0],
      ['src/gone.ts', 0, 2]
    ])
  })

  it('names new and deleted files in the shipped arrow shape', () => {
    const added = summarizeDiff('```diff\n/dev/null → b/src/new.ts\n@@ -0,0 +1,1 @@\n+one\n```')
    const deleted = summarizeDiff('```diff\na/src/gone.ts → /dev/null\n@@ -1,1 +0,0 @@\n-old\n```')

    expect(added.files.map(file => [file.path, file.added, file.removed])).toEqual([['src/new.ts', 1, 0]])
    expect(deleted.files.map(file => [file.path, file.added, file.removed])).toEqual([['src/gone.ts', 0, 1]])
  })

  it('does not treat a removed line that starts with `-- ` as a file header', () => {
    const raw = [
      '--- a/x.lua',
      '+++ b/x.lua',
      '@@ -1,1 +1,1 @@',
      '--- set port',
      '++- set host'
    ].join('\n')
    const summary = summarizeDiff(raw)

    expect(summary.files).toHaveLength(1)
    expect(summary.files[0]?.path).toBe('x.lua')
    expect([summary.files[0]?.added, summary.files[0]?.removed]).toEqual([1, 1])
  })

  it('resyncs on the next file header when an older producer left hunk counts open', () => {
    // The old producer split on a removed `-- comment` line, dropping it and leaving
    // the second file's header inside a still-open hunk.
    const desynced = [
      '```diff',
      'a/f1.sql → b/f1.sql',
      '@@ -1,2 +1,2 @@',
      ' ctx',
      '-x',
      'a/f2.ts → b/f2.ts',
      '@@ -1 +1 @@',
      '-old',
      '+new',
      '```'
    ].join('\n')
    const summary = summarizeDiff(desynced)

    expect(summary.files.map(file => file.path)).toEqual(['f1.sql', 'f2.ts'])
    expect(summary.files[1]?.body).toContain('+new')
  })

  it('counts every hunk of a multi-hunk file', () => {
    const summary = summarizeDiff(
      [
        '```diff',
        'a/src/x.ts → b/src/x.ts',
        '@@ -1,1 +1,1 @@',
        '-a',
        '+b',
        '@@ -10,2 +10,2 @@',
        ' ctx',
        '-c',
        '+d',
        '```'
      ].join('\n')
    )

    expect(summary.files).toHaveLength(1)
    expect([summary.files[0]?.added, summary.files[0]?.removed]).toEqual([2, 2])
  })

  it('keeps the producer truncation notice out of the last file body', () => {
    const summary = summarizeDiff(TRUNCATED)

    expect(summary.notices).toEqual(['… 12 diff line(s) across 1 additional file(s)'])
    expect(summary.files[1]?.body).not.toContain('omitted')
  })

  it('reports a payload it cannot name as unparseable so the full diff renders', () => {
    expect(summarizeDiff('```diff\nsrc/a.mjs -> src/b.mjs\n```').parseable).toBe(false)
    expect(summarizeDiff('```diff\n@@ -1 +1 @@\n-a\n+b\n```').parseable).toBe(false)
  })
})

describe('toggleOpen', () => {
  it('opens and closes one file without touching the others', () => {
    const once = toggleOpen(new Set(), 1)
    expect([...once]).toEqual([1])
    expect([...toggleOpen(once, 0)]).toEqual([1, 0])
    expect([...toggleOpen(once, 1)]).toEqual([])
  })
})

describe('DiffBlockView', () => {
  it('reports the clicked file index', () => {
    const onToggle = vi.fn()
    const view = DiffBlockView({ cols: 100, files: files(), onToggle, open: new Set(), t: DEFAULT_THEME })
    const row = findClickable(view, 'src/openapi.mjs')

    expect(row).not.toBeNull()
    row!.props.onClick!()

    expect(onToggle).toHaveBeenCalledWith(1)
  })

  it('renders only the opened file body', () => {
    const first = renderView(
      <DiffBlockView cols={100} files={files()} onToggle={() => {}} open={new Set([0])} t={DEFAULT_THEME} />
    )
    const second = renderView(
      <DiffBlockView cols={100} files={files()} onToggle={() => {}} open={new Set([1])} t={DEFAULT_THEME} />
    )

    expect(first).toContain('const port = 4000')
    expect(first).not.toContain('paths: { "/health"')
    expect(second).toContain('paths: { "/health"')
    expect(second).not.toContain('const port = 4000')
  })

  it('keeps the basename when the path has to be truncated', () => {
    const longPath = 'apps/desktop/src/components/chat/some-very-long-file-name.tsx'
    const rendered = renderView(
      <DiffBlockView
        cols={60}
        files={[{ added: 1, body: '+x', path: longPath, removed: 0 }]}
        onToggle={() => {}}
        open={new Set()}
        t={DEFAULT_THEME}
      />
    )

    expect(rendered).toContain('…')
    expect(rendered).toContain('file-name.tsx')
  })

  it('surfaces the truncation notice as its own line', () => {
    const rendered = renderView(
      <DiffBlockView
        cols={100}
        files={summarizeDiff(TRUNCATED).files}
        notices={summarizeDiff(TRUNCATED).notices}
        onToggle={() => {}}
        open={new Set()}
        t={DEFAULT_THEME}
      />
    )

    expect(rendered).toContain('12 diff line(s)')
  })
})

describe('MessageLine inline diffs', () => {
  it('renders the patch open by default', () => {
    const rendered = render(DIFF_MSG)

    expect(rendered).toContain('const port = 4000')
    expect(rendered).toContain('const port = 3000')
  })

  it('rests as one stat row per file when the diffs section is collapsed', () => {
    const rendered = render(DIFF_MSG, { diffs: 'collapsed' })

    expect(rendered).toContain('▸ src/servidor.mjs')
    expect(rendered).toContain('▸ src/openapi.mjs')
    expect(rendered).toContain('+3')
    expect(rendered).toContain('−1')
    expect(rendered).toContain('+1')
    expect(rendered).toContain('−2')
    // The patch body stays unmounted until the row is opened.
    expect(rendered).not.toContain('const port = 4000')
    expect(rendered).not.toContain('stale: true')
  })

  it('keeps a folded row open across renders (state survives the row component)', () => {
    toggleDiffOpen(messageHeightKey(DIFF_MSG), 0)

    const rendered = render(DIFF_MSG, { diffs: 'collapsed' })

    expect(rendered).toContain('const port = 4000')
    expect(rendered).not.toContain('paths: { "/health"')
  })

  it('falls back to the open patch when clicks cannot be dispatched', () => {
    patchUiState({ mouseTracking: 'off' })

    const rendered = render(DIFF_MSG, { diffs: 'collapsed' })

    expect(rendered).toContain('const port = 4000')
    expect(rendered).not.toContain('▸ src/servidor.mjs')
  })

  it('keeps the edit tool row but drops the patch when hidden', () => {
    const rendered = render({ ...DIFF_MSG, tools: [TOOL] }, { diffs: 'hidden' })

    expect(rendered).toContain('Patch src/servidor.mjs')
    expect(rendered).not.toContain('const port = 4000')
  })

  it('paints nothing when hidden and the tool row is hidden too', () => {
    const rendered = render({ ...DIFF_MSG, tools: [TOOL] }, { diffs: 'hidden', tools: 'hidden' })

    expect(rendered).not.toContain('src/servidor.mjs')
    expect(rendered).not.toContain('const port = 4000')
  })

  it('stays transparent to transcript grouping only when it paints nothing', () => {
    const ctx = { detailsMode: 'collapsed' as const }
    const bare = { kind: 'diff' as const, role: 'assistant' as const, text: PATCH }
    const withTool = { ...bare, tools: [TOOL] }

    expect(blockRenders(bare, { ...ctx, sections: { diffs: 'hidden' } })).toBe(false)
    expect(blockRenders(bare, { ...ctx, sections: { diffs: 'collapsed' } })).toBe(true)
    expect(blockRenders(bare, ctx)).toBe(true)
    expect(blockRenders(withTool, { ...ctx, sections: { diffs: 'hidden' } })).toBe(true)
    expect(blockRenders(withTool, { ...ctx, sections: { diffs: 'hidden', tools: 'hidden' } })).toBe(false)
  })

  it('estimates folded and hidden rows close to what they paint', () => {
    const options = { compact: false, details: true }
    const bare = estimatedMsgHeight(DIFF_MSG, 100, options)
    const expanded = estimatedMsgHeight(DIFF_MSG, 100, { ...options, diffsMode: 'expanded' })
    const collapsed = estimatedMsgHeight(DIFF_MSG, 100, { ...options, diffsMode: 'collapsed' })
    const collapsedWithTool = estimatedMsgHeight(
      { ...DIFF_MSG, tools: [TOOL] },
      100,
      { ...options, diffsMode: 'collapsed' }
    )
    const hiddenWithTool = estimatedMsgHeight({ ...DIFF_MSG, tools: [TOOL] }, 100, {
      ...options,
      diffsMode: 'hidden'
    })
    const hidden = estimatedMsgHeight(DIFF_MSG, 100, { ...options, diffsMode: 'hidden' })
    const fallback = estimatedMsgHeight(DIFF_MSG, 100, { ...options, diffsFoldable: false, diffsMode: 'collapsed' })

    expect(bare).toBe(expanded)
    expect(collapsed).toBeGreaterThanOrEqual(summarizeDiff(PATCH).files.length)
    expect(collapsedWithTool).toBe(collapsed + 5) // panel header + row + margins + separator
    expect(hiddenWithTool).toBe(4) // row + header + the segment's blank lines
    expect(hidden).toBe(0)
    expect(fallback).toBe(expanded)
  })

  it('invalidates the height bucket when the diffs mode or click capability changes', () => {
    const ui = { theme: { brand: { prompt: '> ' } } }
    const key = (extra: Record<string, unknown>, layout: string) =>
      heightCacheBucket({ ...ui, ...extra }, 100, layout)

    expect(key({}, 'expanded:expanded:expanded')).not.toBe(key({}, 'expanded:expanded:collapsed'))
    expect(key({}, 'expanded:expanded:collapsed')).not.toBe(
      key({ mouseTracking: 'off' }, 'expanded:expanded:collapsed')
    )
  })
})
