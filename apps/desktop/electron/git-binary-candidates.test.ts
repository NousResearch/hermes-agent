import assert from 'node:assert/strict'
import path from 'node:path'

import { describe, test } from 'vitest'

import {
  type GitCandidateFs,
  managedGitBinaries,
  ugitGitBinaries,
  windowsGitCandidates,
  windowsGitEnv
} from './git-binary-candidates'

const LAD = path.join('C:', 'Users', 'suceru', 'AppData', 'Local')

function fakeFs(dirs: Record<string, string[]>, files: string[]): GitCandidateFs {
  return {
    existsSync: candidate => files.includes(candidate),
    readdirSync: dir => {
      const entries = dirs[dir]

      if (!entries) {
        throw Object.assign(new Error(`ENOENT: no such file or directory, scandir '${dir}'`), { code: 'ENOENT' })
      }

      return [...entries]
    }
  }
}

const ugitGitExe = (version: string): string =>
  path.join(LAD, 'UGit', `app-${version}`, 'resources', 'app', 'git', 'cmd', 'git.exe')

describe('ugitGitBinaries (#61494)', () => {
  test('enumerates the UGit app-* glob and returns each bundled git.exe, newest first', () => {
    const fs = fakeFs({ [path.join(LAD, 'UGit')]: ['app-5.50.1', 'app-5.51.0', 'Update.exe', 'tools'] }, [
      ugitGitExe('5.50.1'),
      ugitGitExe('5.51.0')
    ])

    assert.deepEqual(ugitGitBinaries(LAD, fs), [ugitGitExe('5.51.0'), ugitGitExe('5.50.1')])
  })

  test('sorts app dirs by version, not lexically (app-10.0.0 beats app-9.0.0)', () => {
    const fs = fakeFs({ [path.join(LAD, 'UGit')]: ['app-9.0.0', 'app-10.0.0'] }, [
      ugitGitExe('9.0.0'),
      ugitGitExe('10.0.0')
    ])

    assert.deepEqual(ugitGitBinaries(LAD, fs), [ugitGitExe('10.0.0'), ugitGitExe('9.0.0')])
  })

  test('returns [] when UGit is not installed (a missing dir must not throw)', () => {
    assert.deepEqual(ugitGitBinaries(LAD, fakeFs({}, [])), [])
  })

  test('skips app-* dirs whose bundled git.exe is missing', () => {
    const fs = fakeFs({ [path.join(LAD, 'UGit')]: ['app-5.50.1', 'app-6.0.0'] }, [])

    assert.deepEqual(ugitGitBinaries(LAD, fs), [])
  })
})

describe('managedGitBinaries', () => {
  test('finds the newest PM-managed Git under Hermes tools', () => {
    const managed = path.join(LAD, 'hermes', 'tools', 'git-2.53.0+3-win32-x64', 'cmd', 'git.exe')
    const fs = fakeFs(
      { [path.join(LAD, 'hermes', 'tools')]: ['git-2.52.0+2-win32-x64', 'git-2.53.0+3-win32-x64'] },
      [managed]
    )

    assert.deepEqual(managedGitBinaries(LAD, fs), [managed])
  })
})

describe('windowsGitCandidates (#61494)', () => {
  const env = {
    localAppData: LAD,
    programFiles: path.join('C:', 'Program Files'),
    programFilesX86: path.join('C:', 'Program Files (x86)')
  }

  test('includes the UGit candidate and the resolver selection finds it when nothing earlier exists', () => {
    // The reported machine (#61494): no hermes portable git, no Program Files
    // Git, nothing on PATH — only the UGit-bundled copy exists. An Electron
    // process launched from Explorer inherits the login-time environment
    // block, which lacks the PATH entry the UGit installer added later, so
    // the fixed candidate list must find it on disk.
    const ugitGit = ugitGitExe('5.50.1')
    const fs = fakeFs({ [path.join(LAD, 'UGit')]: ['app-5.50.1'] }, [ugitGit])

    const candidates = windowsGitCandidates(env, fs)

    assert.ok(candidates.includes(ugitGit))
    // Ordered after the hermes-bundled portable git (preferred), before the
    // system-wide defaults.
    assert.ok(
      candidates.indexOf(ugitGit) > candidates.indexOf(path.join(env.localAppData, 'hermes', 'git', 'cmd', 'git.exe'))
    )
    assert.ok(candidates.indexOf(ugitGit) < candidates.indexOf(path.join(env.programFiles, 'Git', 'cmd', 'git.exe')))

    // resolveGitBinary's selection rule: the first existing candidate wins.
    assert.equal(candidates.find(fs.existsSync), ugitGit)
  })

  test('selects PM-managed Git before the hermes-bundled portable git', () => {
    const managed = path.join(LAD, 'hermes', 'tools', 'git-2.53.0+3-win32-x64', 'cmd', 'git.exe')
    const portable = path.join(env.localAppData, 'hermes', 'git', 'cmd', 'git.exe')
    const fs = fakeFs(
      { [path.join(LAD, 'hermes', 'tools')]: ['git-2.53.0+3-win32-x64'] },
      [managed, portable]
    )

    const candidates = windowsGitCandidates(env, fs)

    assert.equal(candidates.find(fs.existsSync), managed)
  })

  test('still prefers the hermes-bundled portable git over UGit', () => {
    const ugitGit = ugitGitExe('5.50.1')
    const portable = path.join(env.localAppData, 'hermes', 'git', 'cmd', 'git.exe')
    const fs = fakeFs({ [path.join(LAD, 'UGit')]: ['app-5.50.1'] }, [portable, ugitGit])

    const candidates = windowsGitCandidates(env, fs)

    assert.equal(candidates.find(fs.existsSync), portable)
  })

  test('keeps the historical candidates when UGit is absent', () => {
    const candidates = windowsGitCandidates(env, fakeFs({}, []))

    assert.deepEqual(candidates, [
      path.join(env.localAppData, 'hermes', 'git', 'cmd', 'git.exe'),
      path.join(env.localAppData, 'hermes', 'git', 'bin', 'git.exe'),
      path.join(env.programFiles, 'Git', 'cmd', 'git.exe'),
      path.join(env.programFilesX86, 'Git', 'cmd', 'git.exe'),
      path.join(env.localAppData, 'Programs', 'Git', 'cmd', 'git.exe')
    ])
  })

  test('selects the bundled Store/MSIX payload Git when nothing else is installed', () => {
    // A fresh Store install: Git ships only inside the package's payload,
    // under a WindowsApps path with spaces and a `+` version suffix.
    const toolsDir = path.join(
      'C:',
      'Program Files',
      'WindowsApps',
      'Hermes_1.2.3.0_x64__abc',
      'resources',
      'agent-payload',
      'tools'
    )
    const bundled = path.join(toolsDir, 'git-2.56.1+1-win32-x64', 'cmd', 'git.exe')
    const fs = fakeFs({ [toolsDir]: ['git-2.56.1+1-win32-x64', 'python-3.13.1-win32-x64'] }, [bundled])

    const candidates = windowsGitCandidates({ ...env, bundledToolsDir: toolsDir }, fs)

    assert.equal(candidates[0], bundled)
    assert.equal(candidates.find(fs.existsSync), bundled)
  })

  test('prefers the bundled payload Git over PM-managed and system copies', () => {
    const toolsDir = path.join('C:', 'Program Files', 'WindowsApps', 'Hermes', 'resources', 'agent-payload', 'tools')
    const bundled = path.join(toolsDir, 'git-2.56.1+1-win32-x64', 'cmd', 'git.exe')
    const managed = path.join(LAD, 'hermes', 'tools', 'git-2.53.0+3-win32-x64', 'cmd', 'git.exe')
    const system = path.join(env.programFiles, 'Git', 'cmd', 'git.exe')
    const fs = fakeFs(
      { [toolsDir]: ['git-2.56.1+1-win32-x64'], [path.join(LAD, 'hermes', 'tools')]: ['git-2.53.0+3-win32-x64'] },
      [bundled, managed, system]
    )

    assert.equal(windowsGitCandidates({ ...env, bundledToolsDir: toolsDir }, fs).find(fs.existsSync), bundled)
  })

  test('an unreadable or Git-less bundled tools dir falls through to the historical list', () => {
    const toolsDir = path.join('C:', 'payload', 'tools')
    const withEmpty = windowsGitCandidates({ ...env, bundledToolsDir: toolsDir }, fakeFs({ [toolsDir]: [] }, []))
    const withMissing = windowsGitCandidates({ ...env, bundledToolsDir: toolsDir }, fakeFs({}, []))
    const without = windowsGitCandidates(env, fakeFs({}, []))

    assert.deepEqual(withEmpty, without)
    assert.deepEqual(withMissing, without)
  })
})

describe('windowsGitEnv', () => {
  test('reads the Windows env vars with defaults and carries the bundled tools dir', () => {
    assert.deepEqual(windowsGitEnv({ LOCALAPPDATA: LAD, ProgramFiles: 'D:\\PF' }, 'C:\\payload\\tools'), {
      localAppData: LAD,
      programFiles: 'D:\\PF',
      programFilesX86: 'C:\\Program Files (x86)',
      bundledToolsDir: 'C:\\payload\\tools'
    })
    assert.deepEqual(windowsGitEnv({}), {
      localAppData: '',
      programFiles: 'C:\\Program Files',
      programFilesX86: 'C:\\Program Files (x86)',
      bundledToolsDir: undefined
    })
  })
})
