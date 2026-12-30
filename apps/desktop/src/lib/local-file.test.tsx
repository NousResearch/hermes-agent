import { beforeEach, describe, expect, it, vi } from 'vitest'

import { calledOnUserDevice, type FileOrigin, findLocalFile } from '@/lib/local-file'
import { isBrowserHostedDesktop } from '@/lib/platform'
import type { ToolCallLike } from '@/lib/tool-media-renderers'
import { $connection } from '@/store/session'
import { $userDevice } from '@/store/user-device'

vi.mock('@/lib/platform', async importOriginal => ({
  ...(await importOriginal<object>()),
  isBrowserHostedDesktop: vi.fn(() => false)
}))

const call = (toolName: string, args: object, result: unknown = { success: true }): ToolCallLike => ({
  args,
  result: JSON.stringify(result),
  toolName,
  type: 'tool-call'
})

const terminal = (command: string, device?: string, exit_code = 0) =>
  call('terminal', { command, ...(device ? { device } : {}) }, { exit_code, output: '' })

const connect = (mode: 'local' | 'remote', connectionId: string) => $connection.set({ connectionId, mode } as never)

const chat = (calls: ToolCallLike[], extra: Partial<FileOrigin> = {}): FileOrigin => ({
  messages: () => [{ parts: calls }],
  ...extra
})

beforeEach(() => {
  vi.mocked(isBrowserHostedDesktop).mockReturnValue(false)
  $userDevice.set({ descriptor: { home: 'C:\\Users\\Tek', os: 'windows' } } as never)
  window.hermesDesktop = {
    normalizePreviewTarget: vi.fn(async (path: string) => ({ kind: 'file', path, previewKind: 'text' }))
  } as never
})

describe('which machine a remote agent put a file on', () => {
  const FILE = 'C:\\Users\\Tek\\Desktop\\report.html'

  it.each([
    ['a file it wrote here', [call('write_file', { device: 'user', path: FILE })], true],
    ['every spelling of the path', [call('write_file', { device: 'user', path: '~/Desktop/report.html' })], true],
    ['the shell spelling', [terminal('touch /c/Users/Tek/Desktop/report.html', 'user')], true],
    ['a command here that names only the file', [terminal('cd ~/Desktop && make report.html', 'user')], true],
    [
      'a call through the tool bridge',
      [call('tool_call', { calls: [{ arguments: { device: 'user', path: FILE }, name: 'write_file' }] })],
      true
    ],
    [
      'a note it wrote here that mentions its own file',
      [call('write_file', { content: FILE, device: 'user', path: '~/n.md' })],
      false
    ],
    [
      'a file it read here that mentions its own file',
      [call('read_file', { device: 'user', path: '~/n.md' }, { content: FILE })],
      false
    ],
    [
      'a patch to it here',
      [call('patch', { device: 'user', mode: 'patch', patch: `*** Begin Patch\n*** Update File: ${FILE}\n@@` })],
      true
    ],
    ['a file it wrote on its own machine', [call('write_file', { path: FILE })], false],
    ['its own SSH machine', [call('write_file', { device: 'build-box', path: FILE })], false],
    ['a command here that failed', [terminal(`type ${FILE}`, 'user', 1)], false],
    ['a longer file name', [terminal('touch ~/Desktop/old-report.html', 'user')], false],
    ['no call at all', [], false]
  ])('%s', (_name, calls, here) => {
    expect(calledOnUserDevice(calls, FILE)).toBe(here)
  })

  it('knows a file it links with a line number', () => {
    expect(calledOnUserDevice([call('write_file', { device: 'user', path: FILE })], `${FILE}:42`)).toBe(true)
  })

  it('follows the latest call when both machines have the same path', () => {
    const path = '/home/tek/report.html'
    const mine = call('write_file', { device: 'user', path })
    const its = call('write_file', { path })

    expect(calledOnUserDevice([its, mine], path)).toBe(true)
    expect(calledOnUserDevice([mine, its], path)).toBe(false)
    // A command here that names only the file never outranks a call that named the whole path.
    expect(calledOnUserDevice([its, terminal('ls report.html', 'user')], path)).toBe(false)
  })
})

describe('findLocalFile', () => {
  const FILE = 'C:/Users/Tek/report.html'
  const written = [call('write_file', { device: 'user', path: FILE })]

  it('judges the chat by its own agent, not by the machine the window is on', async () => {
    connect('local', 'local')
    expect(await findLocalFile(FILE, chat([]))).toEqual({ directory: false, path: FILE })
    expect(await findLocalFile(FILE, chat([], { connectionId: 'box' }))).toBeNull()

    connect('remote', 'box')
    expect(await findLocalFile(FILE, chat([]))).toBeNull()
    expect(await findLocalFile(FILE, chat([], { connectionId: 'local' }))).toEqual({ directory: false, path: FILE })
    expect(await findLocalFile(FILE, chat(written))).toEqual({ directory: false, path: FILE })

    // A `local` profile its own saved override sends to another gateway keeps its files there (#174620).
    $connection.set({ mode: 'remote', profile: 'second', source: 'profile' } as never)
    expect(await findLocalFile(FILE, chat([], { connectionId: 'local' }))).toBeNull()
  })

  it('never offers a file in the Webapp', async () => {
    vi.mocked(isBrowserHostedDesktop).mockReturnValue(true)

    for (const mode of ['local', 'remote'] as const) {
      connect(mode, 'local')
      expect(await findLocalFile(FILE, chat(written, { onUserDevice: true }))).toBeNull()
    }
  })

  it('needs the file to still be here, and never dials a network share', async () => {
    connect('local', 'local')
    expect(await findLocalFile('\\\\server\\share\\a.txt', chat([]))).toBeNull()
    expect(window.hermesDesktop!.normalizePreviewTarget).not.toHaveBeenCalled()

    vi.mocked(window.hermesDesktop!.normalizePreviewTarget!).mockResolvedValue({ previewKind: 'missing' } as never)
    expect(await findLocalFile(FILE, chat([]))).toBeNull()
  })
})
