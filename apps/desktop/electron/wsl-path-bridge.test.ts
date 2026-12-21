import assert from 'node:assert/strict'

import { afterEach, test, vi } from 'vitest'

import {
  isWslBridgeActive,
  parseDefaultDistro,
  resolveLocalReadPath,
  resolvePickerDefaultPath,
  setWslBridgeActive,
  shellDriveToNativePath,
  wslPosixToWindowsAccessible
} from './wsl-path-bridge'

// Pin a registered distribution so these tests do not depend on the host's
// WSL install; the no-WSL cases live in wsl-path-bridge-availability.test.ts.
vi.mock('node:child_process', () => ({
  execFile: (exe: string, args: string[], _options: unknown, done: (err: null, out: string) => void) => {
    done(
      null,
      exe === 'reg.exe' ? `${args[1]}\\{distribution-guid}\n    DistributionName    REG_SZ    Ubuntu\n` : 'Ubuntu\n'
    )
    return {}
  }
}))

// ── helpers ──────────────────────────────────────────────────────────

/** Reset the bridge to its default active state after every test so no test
 *  leaks global state into the next one. */
afterEach(() => {
  setWslBridgeActive(true)
})

// ── distro parsing (unchanged) ───────────────────────────────────────

test('parseDefaultDistro reads the first distro from clean utf-8 output', () => {
  assert.equal(parseDefaultDistro('Ubuntu\nDebian\n'), 'Ubuntu')
})

test('parseDefaultDistro survives UTF-16LE NUL bytes older wsl.exe leaves in (WSL#4607)', () => {
  // `wsl.exe -l -q` emits UTF-16LE without a BOM on builds that ignore
  // WSL_UTF8; decoded as utf8 that reads as NUL-interleaved text.
  const utf16ish = '\0U\0b\0u\0n\0t\0u\0\r\0\n\0D\0e\0b\0i\0a\0n\0'
  assert.equal(parseDefaultDistro(utf16ish), 'Ubuntu')
})

test('parseDefaultDistro strips the default-marker and blank lines', () => {
  assert.equal(parseDefaultDistro('\n* Ubuntu\nDebian\n'), 'Ubuntu')
  assert.equal(parseDefaultDistro('   \n\n'), null)
})

// ── wslPosixToWindowsAccessible ──────────────────────────────────────

test('wslPosixToWindowsAccessible resolves a distro only for paths that need a UNC share', async () => {
  let distroProbes = 0

  const resolveDistro = () => {
    distroProbes += 1

    return 'Ubuntu'
  }

  assert.equal(await wslPosixToWindowsAccessible('/mnt/c/Users/alex', undefined, resolveDistro), 'C:\\Users\\alex')
  assert.equal(distroProbes, 0)
  assert.equal(
    await wslPosixToWindowsAccessible('/home/alex/proj', undefined, resolveDistro),
    '\\\\wsl.localhost\\Ubuntu\\home\\alex\\proj'
  )
  assert.equal(distroProbes, 1)
})

test('wslPosixToWindowsAccessible leaves non-absolute / already-Windows paths alone', async () => {
  assert.equal(await wslPosixToWindowsAccessible('C:\\Users\\alex', 'Ubuntu'), 'C:\\Users\\alex')
  assert.equal(await wslPosixToWindowsAccessible('relative/dir', 'Ubuntu'), 'relative/dir')
})

// ── resolvePickerDefaultPath (bridge active) ─────────────────────────

test('resolvePickerDefaultPath bridges a WSL cwd but passes Windows paths and empties through', async () => {
  assert.equal(await resolvePickerDefaultPath('/home/alex', 'Ubuntu'), '\\\\wsl.localhost\\Ubuntu\\home\\alex')
  assert.equal(await resolvePickerDefaultPath('C:\\proj', 'Ubuntu'), 'C:\\proj')
  assert.equal(await resolvePickerDefaultPath(undefined, 'Ubuntu'), undefined)
})

// ── bridge active / inactive ─────────────────────────────────────────

test('bridge defaults to active', async () => {
  assert.equal(await isWslBridgeActive(), true)
})

test('setWslBridgeActive(false) → resolvePickerDefaultPath passes raw path through without bridging', async () => {
  setWslBridgeActive(false)
  // Even a clear WSL POSIX path must pass through unchanged when the bridge
  // is inactive — no distro probe, no wsl.exe, no install prompt.
  assert.equal(await resolvePickerDefaultPath('/home/alex'), '/home/alex')
  assert.equal(await resolvePickerDefaultPath('/mnt/c/Users/alex'), '/mnt/c/Users/alex')
  // Windows paths and empties are unaffected either way.
  assert.equal(await resolvePickerDefaultPath('C:\\proj'), 'C:\\proj')
  assert.equal(await resolvePickerDefaultPath(undefined), undefined)
})

test('setWslBridgeActive(false) → resolveLocalReadPath passes raw path through without bridging', async () => {
  setWslBridgeActive(false)
  // resolveLocalReadPath is used by fs-read-dir to make WSL paths readable
  // on the Windows host. When the bridge is inactive (remote gateway), the
  // raw POSIX path must be returned as-is — no UNC rewriting, no distro
  // resolution. The downstream fs call will fail gracefully on non-WSL
  // hosts, which is the desired behaviour.
  assert.equal(await resolveLocalReadPath('/home/alex/proj'), '/home/alex/proj')
  assert.equal(await resolveLocalReadPath('/mnt/c/Users/alex'), '/mnt/c/Users/alex')
  // Non-POSIX paths are never bridged regardless of state.
  assert.equal(await resolveLocalReadPath('C:\\Users\\alex'), 'C:\\Users\\alex')
  assert.equal(await resolveLocalReadPath(''), '')
})

test('setWslBridgeActive(true) restores picker bridging', async () => {
  setWslBridgeActive(false)
  assert.equal(await resolvePickerDefaultPath('/home/alex'), '/home/alex')

  setWslBridgeActive(true)
  assert.equal(await resolvePickerDefaultPath('/home/alex', 'Ubuntu'), '\\\\wsl.localhost\\Ubuntu\\home\\alex')
})

test('shellDriveToNativePath maps Git Bash/Cygwin/drvfs drive paths only when the native file exists', async () => {
  const existing = new Set(['C:/Users/alex/notes.txt', 'D:/x', 'C:/'])
  const exists = (path: string) => existing.has(path)

  assert.equal(await shellDriveToNativePath('/c/Users/alex/notes.txt', exists), 'C:/Users/alex/notes.txt')
  assert.equal(await shellDriveToNativePath('/C/Users/alex/notes.txt', exists), 'C:/Users/alex/notes.txt')
  assert.equal(await shellDriveToNativePath('/cygdrive/d/x', exists), 'D:/x')
  assert.equal(await shellDriveToNativePath('/mnt/c/Users/alex/notes.txt', exists), 'C:/Users/alex/notes.txt')
  assert.equal(await shellDriveToNativePath('/c', exists), 'C:/')
  // A real single-letter WSL directory with no native twin stays on the WSL bridge.
  assert.equal(await shellDriveToNativePath('/e/projects', exists), null)
  // Not drive spellings at all.
  assert.equal(await shellDriveToNativePath('/home/alex/proj', exists), null)
  assert.equal(await shellDriveToNativePath('/mnt/data/x', exists), null)
  assert.equal(await shellDriveToNativePath('C:\\Users\\alex', exists), null)
})

test('shellDriveToNativePath accepts the /E:/ drive spelling instead of bridging it to WSL', async () => {
  const existing = new Set(['E:/Users/alex/notes.txt', 'E:/', 'E:/Users/x.txt'])
  const exists = (path: string) => existing.has(path)

  // `/E:/...` (drive letter, colon, slash) used to miss the spelling above, so
  // the path fell through to the WSL bridge and became
  // `\\wsl.localhost\<distro>\E:\Users\...` — a stat that can never succeed.
  assert.equal(await shellDriveToNativePath('/E:/Users/alex/notes.txt', exists), 'E:/Users/alex/notes.txt')
  assert.equal(await shellDriveToNativePath('/e:/Users/alex/notes.txt', exists), 'E:/Users/alex/notes.txt')
  // Bare drive root, with and without the trailing slash.
  assert.equal(await shellDriveToNativePath('/E:', exists), 'E:/')
  assert.equal(await shellDriveToNativePath('/E:/', exists), 'E:/')
  // A colon without a separator is a POSIX filename, not a drive path.
  assert.equal(await shellDriveToNativePath('/E:Users/alex/notes.txt', exists), null)
  // Repeated separators still collapse into a single one.
  assert.equal(await shellDriveToNativePath('/E://Users/x.txt', exists), 'E:/Users/x.txt')
  // Still gated by existence: no native twin means the path stays on the bridge.
  assert.equal(await shellDriveToNativePath('/Z:/nope/x.txt', exists), null)
})

test('shellDriveToNativePath keeps a colon behind /mnt/ or /cygdrive/ on the POSIX side', async () => {
  // The colon form is a drive spelling only directly after the letter.
  // `/mnt/c:/notes.md` is a POSIX path whose directory is literally `c:`;
  // reading it as `C:/notes.md` silently opens an unrelated Windows file
  // whenever that twin exists, including on a remote profile.
  const existing = new Set(['C:/notes.md', 'C:/'])
  const exists = (path: string) => existing.has(path)

  assert.equal(await shellDriveToNativePath('/mnt/c:/notes.md', exists), null)
  assert.equal(await shellDriveToNativePath('/cygdrive/c:/notes.md', exists), null)
  assert.equal(await shellDriveToNativePath('/mnt/c:', exists), null)

  // The prefix-less colon form and the slash spelling still resolve.
  assert.equal(await shellDriveToNativePath('/c:/notes.md', exists), 'C:/notes.md')
  assert.equal(await shellDriveToNativePath('/mnt/c/notes.md', exists), 'C:/notes.md')
})
