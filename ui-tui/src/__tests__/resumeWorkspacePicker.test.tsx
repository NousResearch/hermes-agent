import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import { expect, it, vi } from 'vitest'

import { ActiveSessionSwitcher } from '../components/activeSessionSwitcher.js'
import { DEFAULT_THEME } from '../theme.js'

interface PickerOptions {
  info?: { cwd?: string; git_repo_root?: string }
  cwd?: string
  columns?: number
  supported?: boolean
  resumePicker?: boolean
}

const setup = ({ info = {}, cwd = '/owner/pkg', columns = 110, supported = true, resumePicker = true }: PickerOptions = {}) => {
  const current = {
    id: 'current',
    title: 'Current conversation',
    cwd,
    git_repo_root: '/owner',
    git_branch: 'topic',
    started_at: Date.now() / 1000 - 90000,
    last_activity_at: Date.now() / 1000,
    message_count: 3
  }
  const request = vi.fn(
    async (method: string, params: { scope?: string; workspace?: string; workspace_cwd?: string }) => {
      if (method === 'session.info') {
        return info
      }

      return {
        scope: params.scope ?? 'live',
        sessions:
          params.scope === 'stored'
            ? params.workspace || params.workspace_cwd
              ? []
              : [{ id: 'other', title: 'Other conversation' }]
            : [current]
      }
    }
  )
  const stdin = Object.assign(new PassThrough(), { isTTY: true, setRawMode: vi.fn(), ref: vi.fn(), unref: vi.fn() })
  const stdout = Object.assign(new PassThrough(), { columns, rows: 32, isTTY: false })
  let output = ''
  stdout.on('data', chunk => {
    output = chunk.toString()
  })
  const element = (
    <ActiveSessionSwitcher
      currentSessionId="current"
      gw={{ isCanonical: supported, sessionListPicker: supported, sessionListWorkspaceCwd: supported, request } as any}
      maxWidth={columns - 2}
      onCancel={vi.fn()}
      onClose={vi.fn()}
      onNew={vi.fn()}
      onNewPrompt={vi.fn()}
      onResume={vi.fn()}
      onSelect={vi.fn()}
      resumePicker={resumePicker}
      t={DEFAULT_THEME}
    />
  )
  const instance = renderSync(element, { stdin, stdout, stderr: new PassThrough(), patchConsole: false } as any)
  const frame = (text: string) =>
    vi.waitFor(() => {
      instance.rerender(element)
      expect(output).toContain(text)
    })

  return { request, stdin, frame, output: () => output, unmount: instance.unmount }
}

it.each([
  [{ cwd: '/gateway/pkg', git_repo_root: '/gateway' }, { workspace: '/gateway' }, 110],
  [{ cwd: '/gateway/plain' }, { workspace_cwd: '/gateway/plain' }, 48],
  [{ cwd: '/gateway/pkg', git_repo_root: '/gateway' }, { workspace: '/gateway' }, 34]
])('renders metadata and toggles both feeds using the gateway workspace (%j)', async (info, selector, columns) => {
  const picker = setup({ info, columns })
  try {
    await picker.frame('Other conversation')
    for (const value of ['/owner/pkg', '/owner', 'topic', 'yesterday', 'today', '3 msgs']) {
      expect(picker.output()).toContain(value)
    }
    expect(picker.output().match(/3 msgs/g)).toHaveLength(1)
    expect(picker.output().match(/yesterday/g)).toHaveLength(1)
    expect(picker.output().match(/today/g)).toHaveLength(1)
    expect(picker.output()).toMatch(/Other conversation\s+(?:—\s+){5}—/)
    picker.stdin.write('\u001b[B')
    picker.stdin.write('\u0014')
    await vi.waitFor(() => {
      expect(picker.request).toHaveBeenCalledWith('session.info', { session_id: 'current' })
      expect(picker.request).toHaveBeenCalledWith('session.list', { limit: 200, picker: true, ...selector })
      expect(picker.request).toHaveBeenCalledWith('session.list', {
        limit: 200,
        picker: true,
        scope: 'stored',
        ...selector
      })
    })
    await picker.frame('Workspace filter: on')
    expect(picker.output()).not.toContain('Other conversation')
    picker.request.mockClear()
    picker.stdin.write('\u0012')
    await vi.waitFor(() =>
      expect(picker.request).toHaveBeenCalledWith('session.list', {
        limit: 200,
        picker: true,
        scope: 'stored',
        ...selector
      })
    )
    picker.request.mockClear()
    picker.stdin.write('\u0014')
    await picker.frame('Other conversation')
    expect(picker.request).toHaveBeenCalledWith('session.list', { limit: 200, picker: true, scope: 'stored' })
  } finally {
    picker.unmount()
  }
})

it('never fetches an unrestricted feed while the workspace filter is unavailable', async () => {
  const picker = setup()
  try {
    await picker.frame('Other conversation')
    picker.request.mockClear()
    picker.stdin.write('\u0014')
    await picker.frame('Workspace filter: unavailable')
    expect(picker.request.mock.calls.map(([name]) => name)).toEqual(['session.info'])
    expect(picker.output()).not.toContain('Other conversation')
    picker.stdin.write('\u0014')
    await picker.frame('Other conversation')
  } finally {
    picker.unmount()
  }
})

it('ignores a late unfiltered load after entering filtered mode', async () => {
  const picker = setup({ info: { git_repo_root: '/gateway' } })
  let release!: () => void
  const pending = new Promise<void>(resolve => {
    release = resolve
  })
  const late = pending.then(() => ({ scope: 'stored', sessions: [{ id: 'late', title: 'Late unfiltered conversation' }] }))
  const list = picker.request.getMockImplementation()!
  try {
    await picker.frame('Other conversation')
    picker.request.mockImplementation((method, params) =>
      method === 'session.list' && params.scope === 'stored' && !params.workspace
        ? late
        : list(method, params)
    )
    picker.request.mockClear()
    picker.stdin.write('\u0012')
    await vi.waitFor(() =>
      expect(picker.request).toHaveBeenCalledWith('session.list', {
        limit: 200,
        picker: true,
        scope: 'stored'
      })
    )
    picker.request.mockClear()
    picker.stdin.write('\u0014')
    await picker.frame('Workspace filter: on')
    await vi.waitFor(() => expect(picker.output()).not.toContain('Other conversation'))
    release()
    await late
    await picker.frame('Current conversation')
    expect(picker.output()).not.toContain('Late unfiltered conversation')
    await vi.waitFor(
      () => {
        const calls = picker.request.mock.calls.filter(([method]) => method === 'session.list')
        expect(calls.length).toBeGreaterThanOrEqual(3) // initial live + stored, then a live poll
        expect(calls.every(([, params]) => params.workspace === '/gateway')).toBe(true)
      },
      { timeout: 2500 }
    )
  } finally {
    release()
    picker.unmount()
  }
})

it('reports unavailable without sending any filter or list RPC to a legacy gateway', async () => {
  const picker = setup({ supported: false })
  try {
    await picker.frame('Workspace filter: off')
    await picker.frame('Current conversation')
    picker.request.mockClear()
    picker.stdin.write('\u0014')
    await picker.frame('Workspace filter: unavailable')
    expect(picker.request).not.toHaveBeenCalled()
  } finally {
    picker.unmount()
  }
})

it('does not change the shared switcher outside /resume', async () => {
  const picker = setup({ resumePicker: false })
  try {
    await picker.frame('Other conversation')
    expect(picker.output()).toMatch(/current\s+✓ idle\s+model\?\s+Current conversation/)
    expect(picker.output()).not.toMatch(/Cwd|Branch|Started|Activity|Msgs/)
    expect(picker.output()).not.toContain('/owner/pkg')
    expect(picker.output()).not.toContain('Ctrl+T')
    expect(picker.request).toHaveBeenCalledWith('session.list', { limit: 200, scope: 'stored' })
    picker.request.mockClear()
    picker.stdin.write('\u0014')
    await picker.frame('Other conversation')
    expect(picker.request).not.toHaveBeenCalled()
  } finally {
    picker.unmount()
  }
})

it('shows the repository value without a Git root label', async () => {
  const picker = setup({ cwd: '/gateway/pkg' })
  try {
    await picker.frame('Other conversation')
    expect(picker.output()).not.toContain('Git root')
    expect(picker.output()).toContain('/owner')
    expect(picker.output()).toContain('/gateway/pkg')
  } finally {
    picker.unmount()
  }
})

it('keeps the tail of a long working directory on a narrow terminal', async () => {
  const cwd = '/very/long/path/to/project/that/should/be/truncated/from/beginning'
  const picker = setup({ cwd, columns: 80 })
  try {
    await picker.frame('Other conversation')
    expect(picker.output()).toContain('truncated/from/beginning')
    expect(picker.output()).not.toContain('/very/long/path')
  } finally {
    picker.unmount()
  }
})

it('replaces loading with the counts and contents of both feeds', async () => {
  const picker = setup()
  try {
    await picker.frame('1 live · 1 resumable')
    expect(picker.output()).toContain('Current conversation')
    expect(picker.output()).toContain('Other conversation')
    expect(picker.output()).not.toContain('loading sessions…')
  } finally {
    picker.unmount()
  }
})

it('shows all 80 working directory characters at 260 columns', async () => {
  const cwd = '/workspace/'.padEnd(80, 'x')
  const picker = setup({ cwd, columns: 260 })
  try {
    await picker.frame('Other conversation')
    expect(picker.output()).toContain(cwd)
  } finally {
    picker.unmount()
  }
})

it('shows the working directory at medium width', async () => {
  const picker = setup({ cwd: '/gateway/pkg', columns: 110 })
  try {
    await picker.frame('Other conversation')
    expect(picker.output()).toContain('/gateway/pkg')
  } finally {
    picker.unmount()
  }
})

it.each([48, 110, 260])('aligns the single resume header with its metadata at %i columns', async columns => {
  const picker = setup({ columns })
  try {
    await picker.frame('Other conversation')
    const lines = picker.output().split('\n')
    const header = lines.findIndex(line => line.includes('Cwd'))
    const values = lines.findIndex(line => line.includes('/owner/pkg'))
    expect(header).toBeGreaterThanOrEqual(0)
    expect(values).toBeGreaterThan(header)
    for (const [label, value] of [
      ['Cwd', '/owner/pkg'],
      ['Branch', 'topic'],
      ['Started', 'yesterday'],
      ['Activity', 'today'],
      ['Msgs', '3 msgs']
    ] as const) {
      expect(picker.output().split(label)).toHaveLength(2)
      const line = lines.findIndex(text => text.includes(label))
      const column = lines[line]!.indexOf(label)
      expect(lines[values + line - header]?.indexOf(value), label).toBe(column)
    }
    expect(picker.output()).not.toContain('Git root')
  } finally {
    picker.unmount()
  }
})
