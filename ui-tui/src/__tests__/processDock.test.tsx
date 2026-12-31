import { PassThrough } from 'node:stream'

import { renderSync, stringWidth } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it } from 'vitest'

import { buildProcessRows, PROCESS_RETAIN_SECONDS, type ProcessEntry } from '../app/processRoster.js'
import { AgentsPanelView, buildProcessBlock, splitDockBudget } from '../components/agentsPanel.js'
import { buildAgentRows, dockRowLimit } from '../lib/agentRows.js'
import { PROCESS_GLYPH } from '../lib/processGlyph.js'
import { DEFAULT_THEME } from '../theme.js'
import type { SubagentProgress } from '../types.js'

const NOW = 1_000_000_000

const agent = (id: string): SubagentProgress => ({
  id,
  goal: 'Investigate authentication handshake',
  depth: 0,
  index: 0,
  parentId: null,
  notes: [],
  tools: ['read_file auth.ts'],
  thinking: [],
  toolCount: 1,
  taskCount: 1,
  startedAt: NOW * 1000 - 5000,
  status: 'running'
})

const running: ProcessEntry = {
  session_id: 'proc_run',
  command: 'npm run build\n',
  status: 'running',
  uptime_seconds: 42,
  output_preview: 'compiling…\nbundled 300 modules\n\n'
}

const exited = (id: string, exitedAgoSeconds: number, exitCode = 0): ProcessEntry => ({
  session_id: id,
  command: 'pytest tests/',
  status: 'exited',
  uptime_seconds: 12 + exitedAgoSeconds,
  exit_code: exitCode,
  exited_at: NOW - exitedAgoSeconds,
  completion_reason: 'exited'
})

const paint = (element: React.ReactElement, rows = 30): string => {
  const stdout = Object.assign(new PassThrough(), { columns: 80, rows })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const view = renderSync(element, {
    stdout: stdout as unknown as NodeJS.WriteStream,
    stdin: new PassThrough() as unknown as NodeJS.ReadStream
  })

  view.unmount()
  view.cleanup()

  return stripAnsi(frames.join(''))
}

it('keeps running processes, ages finished ones out after the retention window, and carries the exit verdict', () => {
  const rows = buildProcessRows(
    [exited('old', PROCESS_RETAIN_SECONDS + 1), exited('fresh', 5, 1), running, exited('killed', 2)],
    NOW * 1000
  )

  expect(rows.map(r => r.id)).toEqual(['proc_run', 'killed', 'fresh'])
  expect(rows[0]).toMatchObject({ status: 'running', detail: 'last: bundled 300 modules', elapsedSeconds: 42 })
  expect(rows[2]).toMatchObject({ status: 'failed', detail: 'exit 1 · 5s ago', elapsedSeconds: 12 })
  // A checkpoint-recovered exit without a timestamp never lingers as a phantom row.
  expect(buildProcessRows([{ ...exited('x', 1), exited_at: null }], NOW * 1000)).toEqual([])
})

it('reads a silent process as running once it outlives the startup grace, not starting forever', () => {
  // A daemon that redirects all output to a file (`exec x11vnc ... >log 2>&1`) never prints.
  const silent = (id: string, uptime: number): ProcessEntry => ({
    session_id: id,
    command: 'exec x11vnc -forever',
    status: 'running',
    uptime_seconds: uptime,
    output_preview: ''
  })

  const rows = buildProcessRows([silent('young', 1), silent('old', 57_830)], NOW * 1000)

  expect(rows.find(r => r.id === 'young')).toMatchObject({ status: 'running', detail: 'starting' })
  expect(rows.find(r => r.id === 'old')).toMatchObject({ status: 'running', detail: 'running' })
})

it("reads the shared gateway owner's process rows: elapsed from started_epoch, last line from output_tail", () => {
  // The owner answers `process.list` with `started_epoch` + `output_tail`, never `uptime_seconds` / `output_preview`.
  const owner = (id: string, startedAgo: number, tail: string, exitedAgo?: number): ProcessEntry => ({
    session_id: id,
    command: 'exec x11vnc -forever',
    status: exitedAgo == null ? 'running' : 'exited',
    started_epoch: NOW - startedAgo,
    exited_at: exitedAgo == null ? null : NOW - exitedAgo,
    exit_code: exitedAgo == null ? null : 0,
    output_tail: tail
  })

  const rows = buildProcessRows(
    [owner('silent', 57_830, ''), owner('chatty', 30, 'listening on :5900\n'), owner('done', 20, '', 5)],
    NOW * 1000
  )

  expect(rows.find(r => r.id === 'silent')).toMatchObject({ elapsedSeconds: 57_830, detail: 'running' })
  expect(rows.find(r => r.id === 'chatty')).toMatchObject({ elapsedSeconds: 30, detail: 'last: listening on :5900' })
  expect(rows.find(r => r.id === 'done')).toMatchObject({ status: 'done', elapsedSeconds: 15 })
})

it('shows the latest redraw of a carriage-return progress line, not the first', () => {
  const progress = Array.from({ length: 100 }, (_, i) => `progress ${i}%`).join('\r')
  const [row] = buildProcessRows(
    [{ command: 'download', output_tail: `${progress}\r`, session_id: 'p', started_epoch: NOW - 30, status: 'running' }],
    NOW * 1000
  )

  expect(row?.detail).toBe('last: progress 99%')
})

it('draws every process glyph in one cell, so a ticking row repaints in place', () => {
  // Ink measures text-default emoji (⚙ ✔) as two cells where terminals draw one; a row whose
  // elapsed time ticks then repaints one column off (`019s · runnng`).
  for (const { glyph } of Object.values(PROCESS_GLYPH)) {
    expect(stringWidth(glyph)).toBe(1)
    expect(/\p{Emoji}/u.test(glyph)).toBe(false)
  }
})

it('paints a Processes block under the agents without letting either block hide the other', () => {
  const agents = Array.from({ length: 6 }, (_, i) => agent(`child-${i}`))
  const processes = buildProcessRows([running, exited('fresh', 5)], NOW * 1000)
  const limit = dockRowLimit(30)
  const budget = splitDockBudget(limit, agents.length, processes.length)
  expect(budget.agents).toBeGreaterThanOrEqual(1)
  expect(budget.processes).toBeGreaterThanOrEqual(1)
  expect(budget.agents + budget.processes).toBeLessThanOrEqual(Math.max(limit, 2))

  const agentRows = buildAgentRows(agents, [], NOW * 1000, budget.agents)
  const block = buildProcessBlock(processes, budget.processes)
  const text = paint(<AgentsPanelView cols={80} {...agentRows} processes={block} t={DEFAULT_THEME} />)

  expect(text).toContain('npm run build')
  expect(text.indexOf('live agents')).toBeGreaterThanOrEqual(0)
  expect(text.indexOf('live agents')).toBeLessThan(text.indexOf('npm run build'))

  // Processes alone still surface the dock, with the expand/collapse controls on their heading.
  const alone = paint(
    <AgentsPanelView
      cols={80}
      {...buildAgentRows([], [], NOW * 1000)}
      processes={buildProcessBlock(processes, limit)}
      t={DEFAULT_THEME}
    />
  )

  expect(alone).toContain('npm run build')
  expect(alone).toContain('pytest tests/')

  const collapsed = paint(<AgentsPanelView collapsed cols={80} {...agentRows} processes={block} t={DEFAULT_THEME} />)

  expect(collapsed.trim().split('\n')).toHaveLength(1)
})

it('shows the last line a process printed, without the control codes around it', () => {
  const tailOf = (output_tail: string) =>
    buildProcessRows(
      [{ command: 'serve', output_tail, session_id: 'p', started_epoch: NOW - 30, status: 'running' }],
      NOW * 1000
    )[0]?.detail

  expect(tailOf('\x1b[32m\x1b[4mexec\x1b[24m zsh\x1b[39m\r\n')).toBe('last: exec zsh')
  expect(tailOf('\x1b]8;;https://example.com\x07open\x1b]8;;\x07\n')).toBe('last: open')
  // A shell's exit-time `clear`, or a hidden cursor, is not a line of output.
  expect(tailOf('server up\n\x1b[H\x1b[2J\x1b[3J')).toBe('last: server up')
  expect(tailOf('\x1b[2K\x1b[?25l')).toBe('running')
})

it('keeps the end of a long command in view, where `cd DIR && /path/to/tool` commands differ', () => {
  const command = (sub: string) => `cd /home/me/work/project && /home/me/work/project/node_modules/.bin/vite ${sub}`

  const rows = buildProcessRows(
    ['build --watch', 'preview --port 5000'].map((sub, i) => ({
      command: command(sub),
      output_tail: 'ready\n',
      session_id: `p${i}`,
      started_epoch: NOW - 30,
      status: 'running'
    })),
    NOW * 1000
  )

  const lines = paint(<AgentsPanelView cols={80} {...buildAgentRows([], [], NOW * 1000)}
    processes={buildProcessBlock(rows, 5)} t={DEFAULT_THEME} />).split('\n')

  expect(lines.find(line => line.includes('build --watch'))).toMatch(/cd \/home.*….*vite build --watch · 30s · last: ready/)
  expect(lines.some(line => line.includes('vite preview --port 5000'))).toBe(true)
})
