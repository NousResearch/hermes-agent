import fs from 'node:fs'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  listCompletedAppImageBuilds,
  payloadCopyKey,
  type PayloadCopyPlan,
  preparePayloadCopy,
  releasePayloadCopy
} from './appimage-payload'
import { type PayloadStageHost, stageDownloadedPayload } from './appimage-payload-stage'

const roots: string[] = []

afterEach(() => {
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

function stampFor(version: string, tag = `v${version}`) {
  return {
    commit: '7b0a2cdbdffe3d547a35d647d52ebf5758d6c17d',
    builtAt: '2026-12-20T00:00:00.000Z',
    source: 'ci',
    payload: 'bundled',
    displayVersion: version,
    baseVersion: version,
    tag
  }
}

const keyFor = (version: string, tag?: string): string => payloadCopyKey(stampFor(version, tag) as never)!

function installed() {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(process.env.TMPDIR || '/tmp', 'appimage-stage-')))
  roots.push(root)
  const store = path.join(root, 'data', 'hermes', 'bundles')
  const cache = path.join(root, 'cache')
  const logs: string[] = []
  fs.mkdirSync(store, { recursive: true })
  fs.mkdirSync(cache)

  /** A copy some launch has run from; `ageMinutes` since it last did. */
  const usedCopy = (key: string, ageMinutes: number): void => {
    fs.mkdirSync(path.join(store, key, 'agent-payload'), { recursive: true })
    const marker = path.join(store, key, 'complete.json')
    fs.writeFileSync(marker, JSON.stringify({ key, appImagePath: `/apps/${key}.AppImage` }))
    const used = new Date(Date.now() - ageMinutes * 60_000)
    fs.utimesSync(marker, used, used)
  }

  /** A downloaded AppImage whose runtime mounts and unpacks the way the real one does. */
  const download = (version: string, opts: { tag?: string; mount?: string; extract?: string } = {}): string => {
    const mount = path.join(root, `mount-${version}`)
    const payload = path.join(mount, 'resources', 'agent-payload')
    fs.mkdirSync(path.join(payload, 'bin'), { recursive: true })
    fs.writeFileSync(path.join(payload, 'bin', 'hermes'), `#!/bin/sh\necho ${version}\n`, { mode: 0o755 })
    fs.writeFileSync(path.join(mount, 'resources', 'install-stamp.json'), JSON.stringify(stampFor(version, opts.tag)))
    const image = path.join(cache, `Hermes-${version}.AppImage`)
    fs.writeFileSync(
      image,
      [
        '#!/bin/sh',
        'case "$1" in',
        `--appimage-mount) echo $$ > '${root}/mounted'; ${opts.mount ?? `echo '${mount}'; exec sleep 600`} ;;`,
        `--appimage-extract) nice >> '${root}/extractions'; ${
          opts.extract ?? `mkdir -p squashfs-root/resources && cp -a '${payload}' squashfs-root/resources/`
        } ;;`,
        'esac'
      ].join('\n'),
      { mode: 0o755 }
    )

    return image
  }

  const host: PayloadStageHost = {
    env: { XDG_DATA_HOME: path.join(root, 'data'), XDG_CONFIG_HOME: path.join(root, 'config') },
    home: path.join(root, 'home'),
    resourcesPath: path.join(root, 'running', 'resources'),
    readMountinfo: async () => `640 22 0:77 / ${root} ro - fuse.Hermes.AppImage Hermes.AppImage ro`,
    log: line => logs.push(line),
    freeBytes: async () => Number.MAX_SAFE_INTEGER
  }

  return {
    root,
    store,
    logs,
    usedCopy,
    download,
    host,
    builds: () => fs.readdirSync(store).sort(),
    /** The priority each unpack ran at. */
    extractions: () => fs.readFileSync(path.join(root, 'extractions'), 'utf8').trim().split('\n'),
    mountAlive: () => fs.existsSync(`/proc/${fs.readFileSync(path.join(root, 'mounted'), 'utf8').trim()}`)
  }
}

describe.skipIf(process.platform !== 'linux')('unpacking a downloaded update ahead of its restart', () => {
  it('leaves a verified copy that the restarted version runs without unpacking', async () => {
    const { download, host, store, builds, usedCopy, extractions, mountAlive, root } = installed()
    usedCopy('running', 0)
    const image = download('0.25.0')

    await stageDownloadedPayload(image, host)

    const key = keyFor('0.25.0')
    expect(builds()).toEqual([key, 'running'])
    expect(await listCompletedAppImageBuilds(store)).toContainEqual(
      expect.objectContaining({ key, staged: true, version: '0.25.0', appImagePath: image })
    )
    expect(mountAlive()).toBe(false)

    // The updater moves the download into place, then its launch guard asks for the same copy.
    const active = path.join(root, 'Hermes.AppImage')
    fs.renameSync(image, active)
    const plan: PayloadCopyPlan = { appimage: active, source: '/unused', root: store, key, channel: 'stable' }
    const launch = { plan, binDir: path.join(root, 'bin'), log: () => undefined }

    expect(await preparePayloadCopy({ ...launch, staged: true })).toBe(path.join(store, key))
    expect(extractions()).toEqual(['19'])
    expect(await listCompletedAppImageBuilds(store)).toContainEqual(
      expect.objectContaining({ key, staged: true, appImagePath: active })
    )
  })

  it('counts as used once a Canary, which has no launch guard, runs from it', async () => {
    const { download, host, store, root } = installed()
    const tag = 'canary.20261220T000000Z-v0.25.0'
    await stageDownloadedPayload(download('0.25.0', { tag }), host)
    const key = keyFor('0.25.0', tag)
    const active = path.join(root, 'Hermes-Canary.AppImage')
    const plan: PayloadCopyPlan = { appimage: active, source: '/unused', root: store, key, channel: 'canary' }

    await preparePayloadCopy({ plan, binDir: path.join(root, 'bin'), log: () => undefined })

    expect(await listCompletedAppImageBuilds(store)).toEqual([
      expect.objectContaining({ key, staged: false, appImagePath: active })
    ])

    // `active` does not exist, as after the user moves their AppImage. The copy is still theirs.
    releasePayloadCopy(path.join(store, key))
    await stageDownloadedPayload(download('0.26.0'), host)
    expect(fs.existsSync(path.join(store, key))).toBe(true)
  })

  it('replaces an update that was never installed, and keeps every copy that was used', async () => {
    const { download, host, builds, usedCopy } = installed()
    usedCopy('running', 0)
    usedCopy('other-app', 90)
    usedCopy('older', 900)
    const first = download('0.25.0')
    await stageDownloadedPayload(first, host)

    // electron-updater empties its cache before it downloads the next one.
    fs.rmSync(first)
    await stageDownloadedPayload(download('0.26.0'), host)

    expect(builds()).toEqual([keyFor('0.26.0'), 'older', 'other-app', 'running'])
  })

  it.each([
    ['mounted', { mount: 'exit 1' }],
    ['unpacked', { extract: 'exit 9' }]
  ])('drops a replaced update even when the new one cannot be %s', async (_case, broken) => {
    const { download, host, builds } = installed()
    const first = download('0.25.0')
    await stageDownloadedPayload(first, host)
    fs.rmSync(first)

    await stageDownloadedPayload(download('0.26.0', broken), host)

    expect(builds()).toEqual([])
  })

  it('keeps a copy the CLI links point into', async () => {
    const { download, host, store } = installed()
    const first = download('0.25.0')
    await stageDownloadedPayload(first, host)
    const command = path.join(store, keyFor('0.25.0'), 'agent-payload', 'bin', 'hermes')
    const link = path.join(host.home!, '.local', 'bin', 'hermes')
    fs.mkdirSync(path.dirname(link), { recursive: true })
    fs.symlinkSync(command, link)
    fs.rmSync(first)

    await stageDownloadedPayload(download('0.26.0'), host)

    expect(fs.realpathSync(link)).toBe(command)
  })

  it('keeps a copy whose upgrade was started but cut short', async () => {
    const { download, host, store, builds, usedCopy } = installed()
    usedCopy('unfinished', 0)
    fs.writeFileSync(
      path.join(store, 'unfinished', 'complete.json'),
      JSON.stringify({
        key: 'unfinished',
        appImagePath: '/apps/removed.AppImage',
        staged: true,
        prestaged: true,
        stagedUpgrade: { previousBuildKey: 'older', previousPayloadDir: null }
      })
    )

    await stageDownloadedPayload(download('0.25.0'), host)

    expect(builds()).toEqual([keyFor('0.25.0'), 'unfinished'])
  })

  it('works before this version has unpacked its own payload', async () => {
    const { download, host, store, builds } = installed()
    fs.rmSync(store, { recursive: true })

    await stageDownloadedPayload(download('0.25.0'), host)

    expect(builds()).toEqual([keyFor('0.25.0')])
  })

  it('gives up without evicting anything when the disk is short', async () => {
    const { download, host, builds, usedCopy, logs } = installed()
    usedCopy('running', 0)
    usedCopy('older', 900)

    await stageDownloadedPayload(download('0.25.0'), { ...host, freeBytes: async () => 0 })

    expect(builds()).toEqual(['older', 'running'])
    expect(logs.join('\n')).toMatch(/could not unpack the update ahead of its restart: .*GiB free/)
  })

  it.each([
    ['the image cannot be mounted', { mount: 'exit 1' }, /could not be mounted/],
    ['unpacking fails', { extract: 'mkdir -p squashfs-root/resources; exit 9' }, /exited 9/]
  ])('leaves the work to the next launch when %s', async (_case, broken, reason) => {
    const { download, host, builds, logs } = installed()

    await stageDownloadedPayload(download('0.25.0', broken), host)

    expect(builds()).toEqual([])
    expect(logs.join('\n')).toMatch(reason)
  })

  it('does nothing for an app started without FUSE, whose update will not use a copy', async () => {
    const { download, host, builds, root, logs } = installed()

    await stageDownloadedPayload(download('0.25.0'), {
      ...host,
      readMountinfo: async () => '22 1 259:2 / / rw - ext4 /dev/sda rw'
    })

    expect(builds()).toEqual([])
    expect(fs.existsSync(path.join(root, 'mounted'))).toBe(false)
    expect(logs.join('\n')).toMatch(/without FUSE/)
  })

  it('drops a replaced update even when this launch has no FUSE', async () => {
    const { download, host, builds } = installed()
    const first = download('0.25.0')
    await stageDownloadedPayload(first, host)
    fs.rmSync(first)

    await stageDownloadedPayload(download('0.26.0'), {
      ...host,
      readMountinfo: async () => '22 1 259:2 / / rw - ext4 /dev/sda rw'
    })

    expect(builds()).toEqual([])
  })
})
