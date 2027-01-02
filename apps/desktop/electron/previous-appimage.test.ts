import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { adoptUpdaterBackup } from './bundle-launch-handoff'
import { defaultReplaceAppImageFile } from './linux-appimage-guard'
import {
  copyAppImageStatus,
  linkOrCopyAppImage,
  previousAppImage,
  replaceAppImage,
  startAppImage
} from './previous-appimage'
import { APPIMAGE_ROLLBACK_BACKUP_ENV } from './relaunch-target'

let dir: string
const at = (...names: string[]) => path.join(dir, ...names)
const read = (file: string) => fs.readFileSync(file, 'utf8')

const images = () =>
  Object.fromEntries(
    fs
      .readdirSync(dir)
      .filter(name => name.includes('.AppImage'))
      .map(name => [name, read(at(name))])
  )

function put(name: string, content: string): string {
  fs.mkdirSync(path.dirname(at(name)), { recursive: true })
  fs.writeFileSync(at(name), content, { mode: 0o755 })

  return at(name)
}

/** `build` starts from a downloaded file and takes over from the installed one. */
function upgradeFromDownload(build: string, download: string, installed: string): string {
  return replaceAppImage({ userDataDir: dir, build, running: download }, installed, keep =>
    defaultReplaceAppImageFile(download, installed, keep)
  ).activeAppImage
}

/** The in-app updater replaces `current` with `build`, which passes its launch guards. */
function updateInApp(build: string, current: string, running = current, beforeRestart = () => undefined as void): void {
  const backup = `.${path.basename(current)}.hermes-rollback-12345678-1234-1234-1234-123456789abc`

  if (running === current) {
    linkOrCopyAppImage(current, at(backup))
    copyAppImageStatus(dir, current, at(backup))
    fs.rmSync(current)
  } else {
    fs.renameSync(current, at(backup))
  }

  fs.writeFileSync(running, build)
  beforeRestart()
  const mount = at('.mount_HermesNew')

  adoptUpdaterBackup(dir, build, path.join(mount, 'hermes'), {
    APPDIR: mount,
    APPIMAGE: running,
    [APPIMAGE_ROLLBACK_BACKUP_ENV]: backup
  })
}

/** Nothing more fits: writing the record leaves an empty file. */
function diskFillsUp() {
  const write = fs.writeFileSync

  return vi.spyOn(fs, 'writeFileSync').mockImplementation((file, data, options) => {
    if (String(file).includes('previous-appimage.json')) {
      write(file, '')
      throw Object.assign(new Error('ENOSPC'), { code: 'ENOSPC' })
    }

    write(file, data, options)
  })
}

/** The file `running` starts and passes its checks; what it returns is a window connecting. */
const starts = (running: string) =>
  startAppImage({ userDataDir: dir, build: read(at(running)), running: at(running) }, () => undefined)
const connects = (running: string) => starts(running)()

describe.skipIf(process.platform === 'win32')('the AppImage an update replaced', () => {
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-previous-'))
  })

  afterEach(() => {
    vi.restoreAllMocks()
    fs.rmSync(dir, { recursive: true, force: true })
  })

  it.each([
    ['replaced in place', 'Hermes.AppImage', 'Hermes-previous.AppImage', 'Hermes.AppImage'],
    ['superseded by a versioned file', 'H-0.24.0.AppImage', 'H-0.24.0-previous.AppImage', 'H-0.25.0.AppImage']
  ])('stays until the downloaded version connects: %s', (_case, installed, kept, active) => {
    upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put(installed, 'old'))
    expect(images()).toEqual({ [kept]: 'old', [active]: 'new' })

    // A first start that never got that far, then one that did.
    starts(active)
    expect(previousAppImage()).toBe(at(kept))
    connects(active)

    expect(images()).toEqual({ [active]: 'new' })
    expect(previousAppImage()).toBeNull()
  })

  it('stays until a version from the in-app updater connects', () => {
    updateInApp('new', put('Hermes.AppImage', 'old'))
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'new' })
  })

  it('is not removed by opening it, only by the version that replaced it', () => {
    upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put('Hermes.AppImage', 'old'))

    const connected = starts('Hermes-previous.AppImage')
    expect(previousAppImage()).toBeNull()
    connected()
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'new' })
  })

  it('stays when another version connects, which is then the one to go back to', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    connects(path.basename(put('H-0.26.0.AppImage', 'other')))
    updateInApp('next', at('H-0.26.0.AppImage'), at('H-0.27.0.AppImage'))

    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'works', 'H-0.26.0-previous.AppImage': 'other' })
    starts('H-0.27.0.AppImage')
    expect(previousAppImage()).toBe(at('H-0.26.0-previous.AppImage'))
  })

  it.each([
    ['worked', connects],
    ['is from before the record', () => undefined]
  ])(
    'stays when it is installed again over an even older version, which goes once it connects: that one %s',
    (_case, open) => {
      const older = put('H-0.24.0.AppImage', 'older')
      open('H-0.24.0.AppImage')
      connects(path.basename(put('Hermes.AppImage', 'works')))
      updateInApp('broken', at('Hermes.AppImage'))
      const active = upgradeFromDownload('works', at('Hermes-previous.AppImage'), older)
      const kept = { 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'broken' }
      expect(images()).toEqual({ ...kept, 'H-0.24.0-previous.AppImage': 'older' })

      connects(path.basename(active))
      expect(images()).toEqual(kept)
    }
  )

  it('is the version that connected last, also when it ran beside an installed one', () => {
    connects(path.basename(put('Hermes.AppImage', 'installed')))
    connects(path.basename(put('H-0.25.0.AppImage', 'newer')))
    updateInApp('broken', at('H-0.25.0.AppImage'), at('H-0.26.0.AppImage'))
    upgradeFromDownload('broken', at('H-0.26.0.AppImage'), at('Hermes.AppImage'))
    expect(images()).toEqual({ 'H-0.25.0-previous.AppImage': 'newer', 'Hermes.AppImage': 'broken' })

    starts('Hermes.AppImage')
    expect(previousAppImage()).toBe(at('H-0.25.0-previous.AppImage'))
  })

  it('is also a version from before the record, which leaves no trace of having worked', () => {
    const old = put('Hermes.AppImage', 'old')
    connects(path.basename(put('H-0.25.0.AppImage', 'ran beside it')))
    updateInApp('new', old)
    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'H-0.25.0.AppImage': 'ran beside it', 'Hermes.AppImage': 'new' })
  })

  it('is the installed one when a copy beside it never connected and updates itself', () => {
    connects(path.basename(put('Hermes.AppImage', 'works')))
    starts(path.basename(put('H-0.25.0.AppImage', 'never connected')))
    updateInApp('new', at('H-0.25.0.AppImage'), at('H-0.26.0.AppImage'))
    upgradeFromDownload('new', at('H-0.26.0.AppImage'), at('Hermes.AppImage'))

    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'new' })
  })

  it('is the installed one also when a copy that never connected updates itself while an even older one is still kept', () => {
    connects(path.basename(put('Hermes.AppImage', 'older')))
    connects(path.basename(put('H-0.25.0.AppImage', 'works')))
    upgradeFromDownload('works', at('H-0.25.0.AppImage'), at('Hermes.AppImage'))
    starts(path.basename(put('H-0.26.0.AppImage', 'never connected')))
    updateInApp('new', at('H-0.26.0.AppImage'), at('H-0.27.0.AppImage'))
    upgradeFromDownload('new', at('H-0.27.0.AppImage'), at('Hermes.AppImage'))

    starts('Hermes.AppImage')
    expect(read(previousAppImage()!)).toBe('works')
    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'new' })
  })

  it('is not dropped for an older one that the same build set aside before another update came between', () => {
    connects(path.basename(put('Side.AppImage', 'older')))
    connects(path.basename(put('Hermes.AppImage', 'works')))
    updateInApp('third', at('Side.AppImage'))
    updateInApp('fourth', at('Side.AppImage'))
    upgradeFromDownload('third', put('H-0.27.0.AppImage', 'third'), at('Hermes.AppImage'))

    expect(Object.values(images())).toContain('works')
  })

  it('is not dropped for one set aside earlier when neither build could be identified', () => {
    const replace = (running: string, old: string) =>
      replaceAppImage({ userDataDir: dir, build: null, running }, old, keep =>
        defaultReplaceAppImageFile(running, old, keep)
      )

    connects(path.basename(put('Hermes.AppImage', 'works')))
    replace(put('H-0.25.0.AppImage', 'broken'), at('Hermes.AppImage'))
    replace(put('H-0.26.0.AppImage', 'next'), put('Side.AppImage', 'unknown'))

    expect(Object.values(images())).toContain('unknown')
  })

  it('is not a copy that never connected, even when nothing else was known to work', () => {
    put('Hermes.AppImage', 'from before the record')
    starts(path.basename(put('H-0.25.0.AppImage', 'never connected')))
    updateInApp('new', at('H-0.25.0.AppImage'), at('H-0.26.0.AppImage'))
    upgradeFromDownload('new', at('H-0.26.0.AppImage'), at('Hermes.AppImage'))

    starts('Hermes.AppImage')
    expect(read(previousAppImage()!)).toBe('from before the record')
  })

  it('still counts as having connected after it was opened again', () => {
    connects(path.basename(put('Hermes.AppImage', 'works')))
    connects(path.basename(put('H-0.25.0.AppImage', 'works too')))
    starts('Hermes.AppImage')
    updateInApp('new', at('Hermes.AppImage'))

    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'new' })
  })

  it('is followed to where it is installed again', () => {
    const failed = put('Hermes.AppImage', 'never connected')
    starts('Hermes.AppImage')
    connects(path.basename(put('H-0.25.0.AppImage', 'works')))
    updateInApp('broken', at('H-0.25.0.AppImage'), at('H-0.26.0.AppImage'))
    upgradeFromDownload('works', at('H-0.25.0-previous.AppImage'), failed)
    expect(images()).toEqual({ 'H-0.26.0.AppImage': 'broken', 'Hermes.AppImage': 'works' })

    starts('Hermes.AppImage')
    expect(previousAppImage()).toBeNull()
    starts(path.basename(put('H-0.27.0.AppImage', 'broken too')))
    expect(previousAppImage()).toBe(failed)
  })

  it('is not removed by another copy of the same version once it is the installed one again', () => {
    const failed = put('H-0.24.0.AppImage', 'never connected')
    starts('H-0.24.0.AppImage')
    connects(path.basename(put('Hermes.AppImage', 'works')))
    updateInApp('broken', at('Hermes.AppImage'))
    // A file with a version in its name is not replaced: the kept one is installed where it is.
    expect(upgradeFromDownload('works', at('Hermes-previous.AppImage'), failed)).toBe(at('Hermes-previous.AppImage'))
    connects(path.basename(put('Copy.AppImage', 'works')))

    expect(images()).toEqual({
      'Copy.AppImage': 'works',
      'Hermes-previous.AppImage': 'works',
      'Hermes.AppImage': 'broken'
    })
  })

  it('is not taken for the file that replaced it while it was still running', () => {
    const installed = put('Hermes.AppImage', 'old')
    updateInApp('new', installed, installed, starts('Hermes.AppImage'))

    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })
  })

  it.each([
    ['downloaded', () => void upgradeFromDownload('third', put('H-0.26.0.AppImage', 'third'), at('Hermes.AppImage'))],
    ['in-app', () => updateInApp('third', at('Hermes.AppImage'))]
  ])('is still the version that last worked after a second one fails too: %s', (_case, update) => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    update()
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'third' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'third' })
  })

  it('survives going back to it and updating from there', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    connects('Hermes-previous.AppImage')
    updateInApp('fixed', at('Hermes-previous.AppImage'))
    upgradeFromDownload('fixed', at('Hermes-previous.AppImage'), at('Hermes.AppImage'))
    expect(images()).toEqual({ 'Hermes-previous-2.AppImage': 'works', 'Hermes.AppImage': 'fixed' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'fixed' })
  })

  it('survives a download replacing the kept file itself', () => {
    // Opened from there, the old version can be the one Hermes finds installed.
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    upgradeFromDownload('fixed', put('H-0.26.0.AppImage', 'fixed'), at('Hermes-previous.AppImage'))
    expect(images()).toMatchObject({ 'Hermes-previous-2.AppImage': 'works', 'Hermes-previous.AppImage': 'fixed' })

    connects('Hermes-previous.AppImage')
    expect(Object.values(images())).not.toContain('works')
  })

  it('survives the same failed download replacing the kept file itself', () => {
    connects(path.basename(put('Hermes.AppImage', 'works')))
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), at('Hermes.AppImage'))
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), at('Hermes-previous.AppImage'))

    expect(images()).toMatchObject({ 'Hermes-previous-2.AppImage': 'works', 'Hermes-previous.AppImage': 'broken' })
  })

  describe('on a disk without hard links', () => {
    beforeEach(() => {
      vi.spyOn(fs, 'linkSync').mockImplementation(() => {
        throw Object.assign(new Error('EPERM'), { code: 'EPERM' })
      })
    })

    it('is not a side copy that never connected', () => {
      connects(path.basename(put('Hermes.AppImage', 'works')))
      const copy = put('Side.AppImage', 'never connected')
      starts('Side.AppImage')
      updateInApp('new', copy)
      upgradeFromDownload('new', copy, at('Hermes.AppImage'))
      expect(images()).toEqual({ 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'new' })

      starts('Hermes.AppImage')
      expect(previousAppImage()).toBe(at('Hermes-previous.AppImage'))
    })

    it('is still the version that last worked after a second one fails too', () => {
      upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
      starts('Hermes.AppImage')
      updateInApp('third', at('Hermes.AppImage'))

      expect(images()).toEqual({ 'Hermes-previous.AppImage': 'works', 'Hermes.AppImage': 'third' })
    })

    it('still works when it is installed again from the copy that was kept', () => {
      connects(path.basename(put('Hermes.AppImage', 'works')))
      upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), at('Hermes.AppImage'))
      upgradeFromDownload('works', at('Hermes-previous.AppImage'), at('Hermes.AppImage'))
      expect(images()).toEqual({ 'Hermes.AppImage': 'works' })

      starts(path.basename(put('H-0.26.0.AppImage', 'broken too')))
      expect(previousAppImage()).toBe(at('Hermes.AppImage'))
    })

    it('is not taken for a failed one when an update follows before it connected again', () => {
      const older = put('Hermes.AppImage', 'older')
      connects(path.basename(put('Side.AppImage', 'works')))
      upgradeFromDownload('broken', put('H-0.26.0.AppImage', 'broken'), at('Side.AppImage'))
      upgradeFromDownload('works', at('Side-previous.AppImage'), older)
      updateInApp('next', at('Hermes.AppImage'))

      expect(Object.values(images())).toContain('works')
    })

    it('stays beside a copy Hermes knows nothing about', () => {
      connects(path.basename(put('Hermes.AppImage', 'works')))
      const copy = put('Side.AppImage', 'unknown')
      updateInApp('new', copy)
      upgradeFromDownload('new', copy, at('Hermes.AppImage'))
      expect(Object.values(images()).sort()).toEqual(['new', 'unknown', 'works'])

      connects('Hermes.AppImage')
      expect(images()).toEqual({ 'Hermes.AppImage': 'new' })
    })
  })

  it.each(['the update that replaced both', 'the one after it'])(
    'goes with a second copy that was replaced too: %s',
    connecting => {
      // Both are from before the record.
      updateInApp('new', put('Side.AppImage', 'side'))
      upgradeFromDownload('new', at('Side.AppImage'), put('Hermes.AppImage', 'old'))
      starts('Hermes.AppImage')
      expect(images()).toEqual({
        'Hermes-previous.AppImage': 'old',
        'Hermes.AppImage': 'new',
        'Side-previous.AppImage': 'side'
      })
      expect(previousAppImage()).toBe(at('Hermes-previous.AppImage'))

      if (connecting === 'the one after it') {
        updateInApp('next', at('Hermes.AppImage'))
      }

      connects('Hermes.AppImage')
      expect(Object.keys(images())).toEqual(['Hermes.AppImage'])
    }
  )

  it('goes with a second copy when the update is tried again from where it was kept', () => {
    updateInApp('new', put('Side.AppImage', 'side'))
    upgradeFromDownload('new', at('Side.AppImage'), put('Hermes.AppImage', 'old'))
    updateInApp('new', at('Hermes-previous.AppImage'))
    connects('Hermes-previous.AppImage')

    expect(images()).toEqual({ 'Hermes.AppImage': 'new', 'Hermes-previous.AppImage': 'new' })
  })

  it('goes even when a second copy cannot be looked at any more', () => {
    updateInApp('new', put('Side.AppImage', 'side'))
    upgradeFromDownload('new', at('Side.AppImage'), put('Hermes.AppImage', 'old'))
    const lstat = fs.lstatSync
    vi.spyOn(fs, 'lstatSync').mockImplementation(((file: fs.PathLike, options?: fs.StatSyncOptions) => {
      if (file === at('Side-previous.AppImage')) {
        throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
      }

      return lstat(file, options)
    }) as typeof fs.lstatSync)
    connects('Hermes.AppImage')

    expect(images()).toEqual({ 'Hermes.AppImage': 'new', 'Side-previous.AppImage': 'side' })
    starts(path.basename(put('H-0.27.0.AppImage', 'broken')))
    expect(previousAppImage()).toBe(at('Hermes.AppImage'))
  })

  it('stays when a later version replaces another copy, as only the version that replaced it may remove it', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    upgradeFromDownload('next', put('H-0.26.0.AppImage', 'next'), put('Side.AppImage', 'side'))
    connects('Side.AppImage')

    expect(images()).toEqual({
      'Hermes-previous.AppImage': 'works',
      'Hermes.AppImage': 'broken',
      'Side.AppImage': 'next'
    })
  })

  it('goes with every copy that was replaced by opening the same download again', () => {
    for (const name of ['A.AppImage', 'B.AppImage', 'C.AppImage']) {
      upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put(name, `old ${name}`))
    }

    connects('C.AppImage')
    expect(images()).toEqual({ 'A.AppImage': 'new', 'B.AppImage': 'new', 'C.AppImage': 'new' })
  })

  it('leaves a file put at the path of a second copy alone', () => {
    updateInApp('new', put('Side.AppImage', 'side'))
    upgradeFromDownload('new', at('Side.AppImage'), put('Hermes.AppImage', 'old'))
    fs.renameSync(at('Side-previous.AppImage'), at('saved'))
    put('Side-previous.AppImage', 'mine')
    connects('Hermes.AppImage')

    expect(images()).toEqual({ 'Hermes.AppImage': 'new', 'Side-previous.AppImage': 'mine' })
  })

  it('is not a second copy that was opened from where it was kept', () => {
    updateInApp('new', put('Side.AppImage', 'new'))
    upgradeFromDownload('new', at('Side.AppImage'), put('Hermes.AppImage', 'old'))
    connects('Side-previous.AppImage')

    expect(images()).toEqual({ 'Hermes.AppImage': 'new', 'Side-previous.AppImage': 'new' })
  })

  it('stays until a download that connected before connects from where it is installed', () => {
    connects(path.basename(put('H-0.25.0.AppImage', 'new')))
    upgradeFromDownload('new', at('H-0.25.0.AppImage'), put('Hermes.AppImage', 'old'))
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes.AppImage': 'new' })
  })

  it('stays when the build replacing it cannot be told from others', () => {
    const download = put('H-0.25.0.AppImage', 'new')
    const installed = put('Hermes.AppImage', 'old')
    connects('H-0.25.0.AppImage')
    replaceAppImage({ userDataDir: dir, build: null, running: download }, installed, keep =>
      defaultReplaceAppImageFile(download, installed, keep)
    )

    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })
  })

  it('stays when a later version finds nothing to replace', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    upgradeFromDownload('next', put('H-0.26.0.AppImage', 'next'), at('Moved away.AppImage'))
    connects('H-0.26.0.AppImage')

    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'works', 'H-0.26.0.AppImage': 'next' })
  })

  it.each([
    ['succeeds', 'can'],
    ['fails', 'can'],
    ['succeeds', 'cannot'],
    ['fails', 'cannot']
  ])(
    'leaves a file put at its path while the new version is copied alone: the copy %s, the kept file %s be inspected',
    (outcome, inspect) => {
      const [installed, download] = [put('Hermes.AppImage', 'old'), put('H-0.25.0.AppImage', 'new')]
      const lstat = fs.lstatSync
      let copied = false

      vi.spyOn(fs, 'lstatSync').mockImplementation(((file: fs.PathLike, options?: fs.StatSyncOptions) => {
        if (inspect === 'cannot' && !copied && file === at('Hermes-previous.AppImage') && fs.existsSync(file)) {
          throw Object.assign(new Error('EIO'), { code: 'EIO' })
        }

        return lstat(file, options)
      }) as typeof fs.lstatSync)
      const [rename, copy] = [fs.renameSync, fs.copyFileSync]
      vi.spyOn(fs, 'renameSync').mockImplementation((from, to) => {
        if (from === download) {
          throw Object.assign(new Error('EXDEV'), { code: 'EXDEV' })
        }

        rename(from, to)
      })
      vi.spyOn(fs, 'copyFileSync').mockImplementation((from, to, mode) => {
        if (from === download) {
          rename(at('Hermes-previous.AppImage'), at('saved'))
          put('Hermes-previous.AppImage', 'mine')
          copied = outcome === 'succeeds'
        }

        if (from === download && outcome === 'fails') {
          throw Object.assign(new Error('ENOSPC'), { code: 'ENOSPC' })
        }

        copy(from, to, mode)
      })

      if (outcome === 'fails') {
        expect(() => upgradeFromDownload('new', download, installed)).toThrow('ENOSPC')
        expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'mine', 'Hermes.AppImage': 'old' })

        return
      }

      upgradeFromDownload('new', download, installed)
      starts('Hermes.AppImage')
      expect(previousAppImage()).toBeNull()
      connects('Hermes.AppImage')
      expect(images()).toEqual({ 'Hermes-previous.AppImage': 'mine', 'Hermes.AppImage': 'new' })
    }
  )

  it('is still named when the disk fills up while the record is written', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    diskFillsUp()

    starts('Hermes.AppImage')
    starts('Hermes.AppImage')
    expect(previousAppImage()).toBe(at('Hermes-previous.AppImage'))
  })

  it('is kept by the next update although the disk was full when it connected', () => {
    connects(path.basename(put('Hermes.AppImage', 'installed')))
    put('Side.AppImage', 'works too')
    const windowConnects = starts('Side.AppImage')
    const full = diskFillsUp()
    windowConnects()
    full.mockRestore()

    updateInApp('broken', at('Side.AppImage'))
    expect(images()).toMatchObject({ 'Hermes.AppImage': 'installed', 'Side-previous.AppImage': 'works too' })
  })

  it('is kept by the next update although the disk was full when it was opened again and connected', () => {
    starts(path.basename(put('Side.AppImage', 'first')))
    updateInApp('second', at('Side.AppImage'))
    const windowConnects = starts('Side-previous.AppImage')
    const full = diskFillsUp()
    windowConnects()
    full.mockRestore()

    upgradeFromDownload('third', put('H-0.27.0.AppImage', 'third'), put('Hermes.AppImage', 'installed'))
    upgradeFromDownload('fourth', put('H-0.28.0.AppImage', 'fourth'), at('Side-previous.AppImage'))
    expect(Object.values(images())).toContain('first')
  })

  it('is still named when the disk was already full before another version started and connected', () => {
    upgradeFromDownload('broken', put('H-0.25.0.AppImage', 'broken'), put('Hermes.AppImage', 'works'))
    put('Side.AppImage', 'started on a full disk')
    const full = diskFillsUp()
    connects('Side.AppImage')
    full.mockRestore()

    starts('Hermes.AppImage')
    expect(previousAppImage()).toBe(at('Hermes-previous.AppImage'))
  })

  it('does not stop a window from connecting when the record can be neither written nor removed', () => {
    put('Side.AppImage', 'works')
    const windowConnects = starts('Side.AppImage')
    diskFillsUp()
    vi.spyOn(fs, 'rmSync').mockImplementation(() => {
      throw Object.assign(new Error('EROFS'), { code: 'EROFS' })
    })

    expect(windowConnects).not.toThrow()
    vi.restoreAllMocks()
  })

  it('stays when a version not known to work is installed again', () => {
    updateInApp('next', put('Side.AppImage', 'unknown'))
    upgradeFromDownload('unknown', at('Side-previous.AppImage'), put('Hermes.AppImage', 'installed'))

    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'installed', 'Hermes.AppImage': 'unknown' })
  })

  it('still counts as having connected after it was installed again', () => {
    const [works, installed] = [put('H-0.25.0.AppImage', 'works'), put('Hermes.AppImage', 'older')]
    connects('H-0.25.0.AppImage')
    upgradeFromDownload('works', works, installed)
    connects(path.basename(put('Side.AppImage', 'works too')))
    updateInApp('new', installed)

    expect(Object.values(images())).toContain('works')
    expect(images()).toMatchObject({ 'Hermes.AppImage': 'new' })
  })

  it('never goes back to the path it was updated from', () => {
    updateInApp('new', put('H-0.24.0-previous.AppImage', 'old'), at('H-0.25.0.AppImage'))
    expect(images()).toEqual({ 'H-0.24.0-previous-2.AppImage': 'old', 'H-0.25.0.AppImage': 'new' })
  })

  it("leaves someone's own file with that name alone", () => {
    put('Hermes-previous.AppImage', 'mine')
    upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put('Hermes.AppImage', 'old'))
    expect(images()).toEqual({
      'Hermes-previous.AppImage': 'mine',
      'Hermes-previous-2.AppImage': 'old',
      'Hermes.AppImage': 'new'
    })

    connects('Hermes.AppImage')
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'mine', 'Hermes.AppImage': 'new' })
  })

  it.each(['before Hermes starts', 'while Hermes starts'])('leaves a file put at its path alone: %s', when => {
    upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put('Hermes.AppImage', 'old'))

    const swapFiles = () => {
      fs.renameSync(at('Hermes-previous.AppImage'), at('saved'))
      put('Hermes-previous.AppImage', 'mine')
    }

    if (when === 'before Hermes starts') {
      swapFiles()
    }

    const connected = starts('Hermes.AppImage')

    if (when === 'while Hermes starts') {
      swapFiles()
    }

    connected()
    expect(images()).toEqual({ 'Hermes-previous.AppImage': 'mine', 'Hermes.AppImage': 'new' })
  })

  it('leaves the installed file alone and nothing behind when the swap fails', () => {
    const installed = put('Hermes.AppImage', 'old')
    const download = put('H-0.25.0.AppImage', 'new')
    vi.spyOn(fs, 'renameSync').mockImplementation(() => {
      throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
    })

    expect(() => defaultReplaceAppImageFile(download, installed)).toThrow('EACCES')
    expect(images()).toEqual({ 'H-0.25.0.AppImage': 'new', 'Hermes.AppImage': 'old' })
  })

  it('is still known when only tidying up after the swap fails', () => {
    const installed = put('Hermes.AppImage', 'old')
    const download = put('H-0.25.0.AppImage', 'new')
    const rename = fs.renameSync
    const rm = fs.rmSync
    vi.spyOn(fs, 'renameSync').mockImplementation((from, to) => {
      if (from === download) {
        throw Object.assign(new Error('EXDEV'), { code: 'EXDEV' })
      }

      rename(from, to)
    })
    vi.spyOn(fs, 'rmSync').mockImplementation((file, options) => {
      if (file === download) {
        throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
      }

      rm(file, options)
    })

    expect(defaultReplaceAppImageFile(download, installed)).toMatchObject({
      activeAppImage: installed,
      replaced: true,
      previous: at('Hermes-previous.AppImage')
    })
    expect(images()).toMatchObject({ 'Hermes-previous.AppImage': 'old', 'Hermes.AppImage': 'new' })
  })

  describe('when it cannot get a new name', () => {
    beforeEach(() => {
      const refuse = (code: string) => () => {
        throw Object.assign(new Error(code), { code })
      }

      vi.spyOn(fs, 'linkSync').mockImplementation(refuse('EPERM'))
      vi.spyOn(fs, 'copyFileSync').mockImplementation(refuse('ENOSPC'))
      const rename = fs.renameSync
      vi.spyOn(fs, 'renameSync').mockImplementation((from, to) =>
        path.basename(String(to)).includes('-previous') ? refuse('ENAMETOOLONG')() : rename(from, to)
      )
    })

    it.each(['Hermes.AppImage', 'H-0.24.0.AppImage'])('stays where it is: %s', installed => {
      expect(() => upgradeFromDownload('new', put('H-0.25.0.AppImage', 'new'), put(installed, 'old'))).toThrow()
      expect(images()).toEqual({ [installed]: 'old', 'H-0.25.0.AppImage': 'new' })
    })

    it("keeps the updater's hidden one until the new version connects", () => {
      updateInApp('new', put('H-0.24.0.AppImage', 'old'), at('H-0.25.0.AppImage'))
      expect(Object.values(images()).sort()).toEqual(['new', 'old'])

      connects('H-0.25.0.AppImage')
      expect(images()).toEqual({ 'H-0.25.0.AppImage': 'new' })
    })
  })
})
