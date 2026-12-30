/**
 * `hermes:fs:reveal` answers what it did (#115167). `shell.showItemInFolder`
 * selects an existing item and silently no-ops on a missing one, and a remote
 * backend's paths are missing on this computer by construction — a `true` for
 * them left the renderer nothing to say.
 */
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const electron = vi.hoisted(() => ({
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  showItemInFolder: vi.fn(),
  openPath: vi.fn(async (_target: string) => '')
}))

const dbus = vi.hoisted(() => ({
  createClient: vi.fn(),
  invokeDbus: vi.fn(),
  invoke: vi.fn(),
  destroy: vi.fn()
}))

vi.mock('dbus-native', () => ({ createClient: dbus.createClient }))

vi.mock('electron', () => ({
  app: { getPath: () => os.tmpdir() },
  BrowserWindow: { fromWebContents: () => null },
  dialog: { showOpenDialog: vi.fn() },
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => electron.handlers.set(channel, handler)
  },
  shell: {
    showItemInFolder: electron.showItemInFolder,
    openPath: electron.openPath
  }
}))

vi.mock('./desktop-plugin-install', () => ({ installDesktopPluginFromGit: vi.fn(), probePluginRepo: vi.fn() }))
vi.mock('./desktop-plugins-root', () => ({
  DESKTOP_PLUGINS_DIR: 'desktop-plugins',
  ensureDir: vi.fn(async (dir: string) => dir),
  migrateProfileScopedDesktopPlugins: vi.fn(),
  reconcileUnifiedDesktopHalves: vi.fn()
}))

import { registerFsIpc } from './fs-ipc'

const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-fs-ipc-'))

registerFsIpc({
  hermesHome: scratch,
  isLaunchedProfile: () => false,
  readActiveDesktopProfile: () => 'launch-profile',
  // `~/` resolves under the scratch dir so tilde paths can be exercised.
  expandUserPath: value => (value.startsWith('~/') ? path.join(scratch, value.slice(2)) : value),
  resolveRequestedPathForIpc: value => value,
  directoryExists: value => fs.existsSync(value),
  resolveGitBinary: async () => 'git'
})

const reveal = (target: string) => electron.handlers.get('hermes:fs:reveal')!({}, target)

beforeEach(() => {
  electron.openPath.mockReset().mockResolvedValue('')
  dbus.invokeDbus.mockReset().mockResolvedValue(':1.42')
  dbus.invoke.mockReset().mockResolvedValue(undefined)
  dbus.destroy.mockClear()
  dbus.createClient.mockReset().mockReturnValue({
    connection: Object.assign(new EventEmitter(), { stream: { destroy: dbus.destroy } }),
    invokeDbus: dbus.invokeDbus,
    invoke: dbus.invoke
  })
})

afterEach(() => {
  electron.showItemInFolder.mockClear()
})

function expectRevealed(target: string) {
  if (process.platform === 'linux') {
    expect(dbus.invoke).toHaveBeenCalledExactlyOnceWith(
      {
        destination: 'org.freedesktop.FileManager1',
        path: '/org/freedesktop/FileManager1',
        interface: 'org.freedesktop.FileManager1',
        member: 'ShowItems',
        signature: 'ass',
        body: [[pathToFileURL(target).href], '']
      },
      expect.objectContaining({ timeout: 2000, signal: expect.any(AbortSignal) })
    )
    expect(dbus.destroy).toHaveBeenCalledOnce()
    expect(electron.showItemInFolder).not.toHaveBeenCalled()
  } else {
    expect(electron.showItemInFolder).toHaveBeenCalledExactlyOnceWith(target)
    expect(dbus.createClient).not.toHaveBeenCalled()
  }

  expect(electron.openPath).not.toHaveBeenCalled()
}

describe('hermes:fs:reveal', () => {
  it('reveals a path that exists on this computer', async () => {
    const file = path.join(scratch, 'workspace')
    fs.mkdirSync(file)

    await expect(reveal(file)).resolves.toBe(true)
    expectRevealed(file)
  })

  // A remote backend's workspace is not on this machine: showItemInFolder
  // would silently no-op, so the door must report the miss instead of success.
  it('reports false without touching the file manager when the path is missing', async () => {
    await expect(reveal(path.join(scratch, 'not-here'))).resolves.toBe(false)
    expect(electron.showItemInFolder).not.toHaveBeenCalled()
    expect(electron.openPath).not.toHaveBeenCalled()
    expect(dbus.createClient).not.toHaveBeenCalled()
  })

  // The renderer may hand over a tilde path; the existence check runs on the
  // expanded path, and the expanded path is what the file manager is shown.
  it('expands a tilde path before checking and revealing it', async () => {
    const here = path.join(scratch, 'tilde.md')

    fs.writeFileSync(here, 'x')

    await expect(reveal('~/tilde.md')).resolves.toBe(true)
    expectRevealed(here)
  })
})

// #165880: a portal without OpenURI must not send Electron into its
// grandparent fallback. Exercise the Linux IPC against the native call boundary.
describe.runIf(process.platform === 'linux')('Linux file reveal', () => {
  it('selects a file with spaces, Unicode and URI metacharacters', async () => {
    const parent = fs.mkdtempSync(path.join(scratch, 'reveal-'))
    const file = path.join(parent, 'বাংলা #100%.docx')
    fs.writeFileSync(file, 'x')

    await expect(reveal(file)).resolves.toBe(true)
    expectRevealed(file)
    expect(dbus.invoke.mock.calls[0][0].body).toEqual([
      [`${pathToFileURL(parent).href}/%E0%A6%AC%E0%A6%BE%E0%A6%82%E0%A6%B2%E0%A6%BE%20%23100%25.docx`],
      ''
    ])
  })

  it.each(['Downloads', 'Downloads/nested'])('opens the exact parent in %s when ShowItems fails', async relative => {
    const parent = path.join(scratch, relative)
    fs.mkdirSync(parent, { recursive: true })
    const file = path.join(parent, 'report.docx')
    fs.writeFileSync(file, 'x')
    dbus.invoke.mockRejectedValue(new Error('FileManager1 unavailable'))

    await expect(reveal(file)).resolves.toBe(true)
    expect(electron.openPath).toHaveBeenCalledExactlyOnceWith(parent)
    expect(electron.showItemInFolder).not.toHaveBeenCalled()
    expect(dbus.destroy).toHaveBeenCalledOnce()
  })

  it('falls back when the session bus handshake fails and reports a failed directory open', async () => {
    const parent = fs.mkdtempSync(path.join(scratch, 'no-bus-'))
    const file = path.join(parent, 'report.docx')
    fs.writeFileSync(file, 'x')
    dbus.invokeDbus.mockRejectedValue(new Error('No session bus'))
    electron.openPath.mockResolvedValue('No file manager')

    await expect(reveal(file)).resolves.toBe(false)
    expect(dbus.invoke).not.toHaveBeenCalled()
    expect(dbus.destroy).toHaveBeenCalledOnce()
    expect(electron.openPath).toHaveBeenCalledExactlyOnceWith(parent)
    expect(electron.showItemInFolder).not.toHaveBeenCalled()
  })
})

// A pooled backend serves several profile homes; the active Desktop profile
// is the LAUNCH one, so the error card names the profile owning the failing
// session and the root resolves under THAT home (#119080).
describe('hermes:fs:logsRoot', () => {
  const logsRoot = (profile?: string) => electron.handlers.get('hermes:fs:logsRoot')!({}, profile)

  it('resolves the logs dir of the profile that owns the session', async () => {
    await expect(logsRoot('finex')).resolves.toBe(path.join(scratch, 'profiles', 'finex', 'logs'))
    await expect(logsRoot('default')).resolves.toBe(path.join(scratch, 'logs'))
  })

  it('falls back to the active Desktop profile when no owner is named', async () => {
    await expect(logsRoot()).resolves.toBe(path.join(scratch, 'profiles', 'launch-profile', 'logs'))
  })

  // The owner is renderer data (from a remote backend in remote mode): a
  // traversal or absolute value must never leave hermesHome, let alone be
  // created and revealed. Bad names route like an unnamed owner.
  it('never leaves hermesHome for an owner that is not a profile name', async () => {
    for (const bad of ['../../x', '/etc', 'a/b', 'Upper', '.hidden']) {
      const root = (await logsRoot(bad)) as string

      expect(path.relative(scratch, root).startsWith('..')).toBe(false)
      expect(root).toBe(path.join(scratch, 'profiles', 'launch-profile', 'logs'))
    }
  })
})

// The Files-pane editor saves through `hermes:fs:writeText`. A save that runs
// out of disk space must keep the file's old text: truncate-then-write left
// it empty.
describe('hermes:fs:writeText', () => {
  const save = (target: string, text: string) => electron.handlers.get('hermes:fs:writeText')!({}, target, text)

  const enospc = () => Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('keeps the old text and leaves no temp file when the disk fills mid-save', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'full-'))
    const file = path.join(dir, 'notes.md')
    fs.writeFileSync(file, 'the original notes\n')

    // Every write path runs out of space after part of the new text lands,
    // the way a real full disk fails: in-place writes truncate first.
    vi.spyOn(fs.promises, 'writeFile').mockImplementation(async target => {
      fs.writeFileSync(target as string, 'partial')
      throw enospc()
    })
    const realOpen = fs.promises.open.bind(fs.promises)
    vi.spyOn(fs.promises, 'open').mockImplementation(async (...args: Parameters<typeof fs.promises.open>) => {
      const handle = await realOpen(...args)
      handle.writeFile = async () => {
        await handle.write('partial')
        throw enospc()
      }

      return handle
    })

    await expect(save(file, 'x'.repeat(4096))).rejects.toMatchObject({ code: 'ENOSPC' })
    expect(fs.readFileSync(file, 'utf8')).toBe('the original notes\n')
    expect(fs.readdirSync(dir)).toEqual(['notes.md'])
  })

  it('saves through a symlink into the real file, keeping the link and its mode', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'link-'))
    const real = path.join(dir, 'real.sh')
    const link = path.join(dir, 'link.sh')
    fs.writeFileSync(real, 'old\n', { mode: 0o750 })
    fs.symlinkSync(real, link)

    await expect(save(link, 'new\n')).resolves.toEqual({ path: link })
    expect(fs.lstatSync(link).isSymbolicLink()).toBe(true)
    expect(fs.readFileSync(real, 'utf8')).toBe('new\n')

    if (process.platform !== 'win32') {
      expect(fs.statSync(real).mode & 0o777).toBe(0o750)
    }

    expect(fs.readdirSync(dir).sort()).toEqual(['link.sh', 'real.sh'])

    // A dangling link creates the file it names, and stays a link.
    const dangling = path.join(dir, 'next.md')
    fs.symlinkSync(path.join(dir, 'drafts', 'next.md'), dangling)
    fs.mkdirSync(path.join(dir, 'drafts'))

    await expect(save(dangling, 'draft\n')).resolves.toEqual({ path: dangling })
    expect(fs.lstatSync(dangling).isSymbolicLink()).toBe(true)
    expect(fs.readFileSync(path.join(dir, 'drafts', 'next.md'), 'utf8')).toBe('draft\n')
  })

  // A plain write keeps the file's inode, and with it every hard link, ACL and
  // extended attribute; a save must not swap in a new file.
  it('writes the existing file in place, so a hard-linked alias shows the new text', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'hardlink-'))
    const file = path.join(dir, 'notes.md')
    const alias = path.join(dir, 'alias.md')
    fs.writeFileSync(file, 'a much longer original text\n')
    fs.linkSync(file, alias)
    const inode = fs.statSync(file).ino

    await expect(save(file, 'short\n')).resolves.toEqual({ path: file })
    expect(fs.statSync(file).ino).toBe(inode)
    expect(fs.readFileSync(alias, 'utf8')).toBe('short\n')
    expect(fs.readdirSync(dir).sort()).toEqual(['alias.md', 'notes.md'])
  })

  it('saves a file whose name is already near the 255-byte limit', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'long-'))
    const file = path.join(dir, `${'n'.repeat(245)}.md`)
    fs.writeFileSync(file, 'old\n')

    await expect(save(file, 'new\n')).resolves.toEqual({ path: file })
    expect(fs.readFileSync(file, 'utf8')).toBe('new\n')
    expect(fs.readdirSync(dir)).toEqual([path.basename(file)])
  })
})

// File reads refuse key and secret-store names, so the editor never has one open; a save
// names the same files and is refused the same way, by the asked name and by a link's target.
describe('hermes:fs:writeText on names file reads refuse', () => {
  const save = (target: string, text: string) => electron.handlers.get('hermes:fs:writeText')!({}, target, text)

  it.each(['.env', 'id_ed25519', 'server.pem', path.join('.ssh', 'config')])(
    'refuses %s and writes nothing',
    async name => {
      const dir = fs.mkdtempSync(path.join(scratch, 'keys-'))
      const file = path.join(dir, name)
      fs.mkdirSync(path.dirname(file), { recursive: true })

      await expect(save(file, 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
      expect(fs.existsSync(file)).toBe(false)

      fs.writeFileSync(file, 'old\n')
      await expect(save(file, 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
      expect(fs.readFileSync(file, 'utf8')).toBe('old\n')
    }
  )

  it('refuses a plain name that links to such a file, and such a name that links to a plain file', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'links-'))
    const key = path.join(dir, 'id_ed25519')
    const plain = path.join(dir, 'plain.txt')
    fs.writeFileSync(key, 'old key\n')
    fs.writeFileSync(plain, 'old text\n')
    fs.symlinkSync(key, path.join(dir, 'notes.md'))
    fs.symlinkSync(plain, path.join(dir, '.env'))

    await expect(save(path.join(dir, 'notes.md'), 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
    await expect(save(path.join(dir, '.env'), 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
    expect(fs.readFileSync(key, 'utf8')).toBe('old key\n')
    expect(fs.readFileSync(plain, 'utf8')).toBe('old text\n')
  })

  it('refuses a new file under a folder link that leads into a key folder', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'folder-link-'))
    fs.mkdirSync(path.join(dir, '.ssh'))
    fs.symlinkSync(path.join(dir, '.ssh'), path.join(dir, 'notes'))

    await expect(save(path.join(dir, 'notes', 'todo.md'), 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
    expect(fs.readdirSync(path.join(dir, '.ssh'))).toEqual([])
  })

  // Windows opens `name.`, `name ` and `name::$DATA` as `name`; elsewhere each is a file of its own.
  describe.each([
    { platform: 'win32', refused: true },
    { platform: 'linux', refused: false }
  ] as const)('with a Windows spelling of such a name on $platform', ({ platform, refused }) => {
    const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform')!

    beforeEach(() => {
      Object.defineProperty(process, 'platform', { ...realPlatform, value: platform })
    })

    afterEach(() => {
      Object.defineProperty(process, 'platform', realPlatform)
    })

    // A Windows host opens these as the listed file whatever platform is passed in, so the
    // rows that save run only where the names are files of their own.
    it
      .runIf(refused || realPlatform.value !== 'win32')
      .each(['server.pem.', 'server.pem::$DATA', 'id_ed25519::$DATA', '.env::$DATA', '.npmrc .', '.ssh./config'])(
      `${refused ? 'refuses' : 'saves'} %s`,
      async name => {
        const dir = fs.mkdtempSync(path.join(scratch, 'spellings-'))
        const file = path.join(dir, name)
        fs.mkdirSync(path.dirname(file), { recursive: true })

        if (refused) {
          await expect(save(file, 'new\n')).rejects.toMatchObject({ code: 'sensitive-file' })
          expect(fs.existsSync(file)).toBe(false)
        } else {
          await expect(save(file, 'new\n')).resolves.toEqual({ path: file })
          expect(fs.readFileSync(file, 'utf8')).toBe('new\n')
        }
      }
    )
  })

  it('still saves an example env file and an ordinary dotfile', async () => {
    const dir = fs.mkdtempSync(path.join(scratch, 'plain-'))

    for (const name of ['.env.example', '.gitignore', 'id_ed25519.pub']) {
      const file = path.join(dir, name)

      await expect(save(file, 'text\n')).resolves.toEqual({ path: file })
      expect(fs.readFileSync(file, 'utf8')).toBe('text\n')
    }
  })
})

describe('hermes:fs:rename', () => {
  const rename = (target: string, name: string) => electron.handlers.get('hermes:fs:rename')!({}, target, name)

  const folder = (...names: string[]) => {
    const dir = fs.mkdtempSync(path.join(scratch, 'rename-'))
    names.forEach(name => fs.writeFileSync(path.join(dir, name), name))

    return dir
  }

  const ignoresCase = fs.existsSync(path.join(path.dirname(scratch), path.basename(scratch).toUpperCase()))

  // macOS and Windows disks: the new spelling "exists", but it is the file being renamed.
  it.runIf(ignoresCase)('changes only the letter case, for files and folders', async () => {
    const dir = folder('Readme.md')
    fs.mkdirSync(path.join(dir, 'Docs'))

    await rename(path.join(dir, 'Readme.md'), 'README.md')
    await rename(path.join(dir, 'Docs'), 'docs')

    expect(fs.readdirSync(dir).sort()).toEqual(['README.md', 'docs'])
  })

  it('still refuses a name another file has, in any letter case the disk treats as the same', async () => {
    const dir = folder('a.txt', 'b.txt')

    await expect(rename(path.join(dir, 'a.txt'), ignoresCase ? 'B.txt' : 'b.txt')).rejects.toThrow('already exists')
    expect(fs.readFileSync(path.join(dir, 'b.txt'), 'utf8')).toBe('b.txt')
  })

  // Same file id, different names: the id must not pass for "this is the file being renamed".
  it.runIf(ignoresCase)('refuses the name of a hard link to the same file, spelled in another case', async () => {
    const dir = folder('a.txt')
    fs.linkSync(path.join(dir, 'a.txt'), path.join(dir, 'b.txt'))

    await expect(rename(path.join(dir, 'a.txt'), 'B.txt')).rejects.toThrow('already exists')
    expect(fs.readdirSync(dir).sort()).toEqual(['a.txt', 'b.txt'])
  })

  // The same inode under both names is two entries here, so renaming would drop one.
  it.skipIf(ignoresCase)('refuses a hard link that differs only by case', async () => {
    const dir = folder('a.txt')
    fs.linkSync(path.join(dir, 'a.txt'), path.join(dir, 'A.txt'))

    await expect(rename(path.join(dir, 'a.txt'), 'A.txt')).rejects.toThrow('already exists')
    expect(fs.readdirSync(dir).sort()).toEqual(['A.txt', 'a.txt'])
  })
})
