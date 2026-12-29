// Fresh-install admission is separate from the stricter OLD -> NEW update contract.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFileSync, spawnSync } from 'node:child_process'
import { parseArgs } from 'node:util'
import { fileURLToPath } from 'node:url'
import { payloadCopyKey } from '../../../apps/desktop/electron/appimage-payload-shared.mjs'
import { CANARY_TAG_RE, COMMIT_TAG_RE, OUT_OF_STORE_PUBLISHER, channelBuildRequest, releaseVersion } from '../../../scripts/msix-shared.mjs'
import { codesignTeam, channelStampAssertions } from './mac-bundled-manifest.cjs'

const identityModule = fileURLToPath(new URL('../../../apps/desktop/product-identity.cjs', import.meta.url))

function admitChannelRequest(request, commit, tag) {
  if (tag || request?.commit !== commit) throw new Error('Channel request conflicts with commit or tag')
  return channelBuildRequest({ ...process.env, HERMES_DESKTOP_VARIANT: 'bundled',
    HERMES_BUILD_COMMIT: '', HERMES_PAYLOAD_TAG: '', HERMES_PAYLOAD_VERSION: '',
    _HERMES_CHANNEL_REQUEST_JSON: JSON.stringify(request) })
}

export function bundleIdentity(commit, tag = '', channelRequest = null, variant = 'bundled') {
  if (!/^[a-f0-9]{40}$/.test(commit)) throw new Error('Expected exact full lowercase commit SHA')
  if (tag && !releaseVersion(tag)) throw new Error('Invalid release tag')
  if (!['bundled', 'light'].includes(variant)) throw new Error(`Unsupported desktop variant: ${variant}`)
  if (channelRequest !== null) {
    if (variant !== 'bundled') throw new Error('Channel builds are full Desktop only')
    const request = admitChannelRequest(channelRequest, commit, tag)
    return { appId: request.identity.appId, msixIdentity: request.identity.msixAppIdWithOrg,
      applicationId: request.identity.appNamePascal, publisher: OUT_OF_STORE_PUBLISHER,
      windowsVersion: request.windowsVersion }
  }
  // The production module reads build flags at require-time. A child avoids
  // mutating the driver's environment or returning a cached variant identity.
  const identity = JSON.parse(execFileSync(process.execPath, ['-e',
    'console.log(JSON.stringify(require(process.argv[1])))', identityModule], {
    encoding: 'utf8', env: { ...process.env, HERMES_DESKTOP_VARIANT: variant,
      HERMES_PAYLOAD_TAG: tag, HERMES_BUILD_COMMIT: !tag || COMMIT_TAG_RE.test(tag) ? commit : '', _HERMES_CHANNEL_REQUEST_JSON: '' },
  }))
  return { appId: identity.appId, msixIdentity: identity.msixAppIdWithOrg,
    applicationId: identity.appNamePascal, publisher: OUT_OF_STORE_PUBLISHER }
}

/** @param {object} stamp
 * @param {{commit: string, tag?: string, platform: string, variant?: string,
 * channelRequest?: import('../../../apps/desktop/electron/install-stamp.js').ChannelBuildRequest | null}} options */
export function verifyBundleStamp(stamp, { commit, tag = '', platform, channelRequest = null, variant = 'bundled' }) {
  if (!['darwin', 'win32', 'linux'].includes(platform)) throw new Error('Unsupported native platform')
  if (tag && !releaseVersion(tag)) throw new Error('Invalid release tag')
  const request = channelRequest === null ? null : admitChannelRequest(channelRequest, commit, tag)
  if (request && platform === 'linux') throw new Error('Channel builds are not supported on Linux')
  const commitBuild = !request && (!tag || COMMIT_TAG_RE.test(tag))
  const expected = { commit, tag: request?.receiverCandidate ? request.releaseTag : tag || null, payload: variant, distribution: 'desktop-app', dirty: false,
    updateMechanism: commitBuild ? 'external' : { darwin: 'electron-updater', win32: 'app-installer', linux: 'electron-updater' }[platform] }
  if (commitBuild) Object.assign(expected, { source: 'commit-build', branch: null })
  for (const [key, value] of Object.entries(expected)) {
    if (stamp?.[key] !== value) throw new Error(`stamp.${key}: ${JSON.stringify(stamp?.[key])} != ${JSON.stringify(value)}`)
  }
  if (request) {
    const problems = channelStampAssertions(stamp, request)
    if (problems.length) throw new Error(problems.join('; '))
    return platform === 'darwin' ? request.version : request.windowsVersion
  }
  return legacyBundleVersion(stamp, tag)
}

function legacyBundleVersion(stamp, tag) {
  if (stamp.channelBuild != null) throw new Error('Unexpected stamp.channelBuild without an admitted request')
  const version = tag ? releaseVersion(tag) : stamp.displayVersion
  if (!tag && !/^\d+\.\d+\.\d+$/.test(version)) throw new Error('stamp.displayVersion must be a commit-build semver')
  return version
}

function childPath(root, relative) {
  const full = fs.realpathSync(path.resolve(root, relative))
  if (!full.startsWith(`${fs.realpathSync(root)}${path.sep}`)) throw new Error(`Path escapes installed root: ${relative}`)
  return full
}

/** Full Desktop runs the agent it carries; Light must carry none. */
function payloadRoot(resources, variant) {
  if (variant === 'bundled') return childPath(resources, 'agent-payload')
  if (fs.existsSync(path.join(resources, 'agent-payload'))) throw new Error('Hermes Light must not carry an agent payload')
  return null
}

export function verifyMacMetadata(plist, stamp, { commit, tag, channelRequest, variant }) {
  const expected = bundleIdentity(commit, tag, channelRequest, variant)
  if (plist.CFBundleIdentifier !== expected.appId) throw new Error('CFBundleIdentifier disagrees with product identity')
  const version = verifyBundleStamp(stamp, { commit, tag, platform: 'darwin', channelRequest, variant })
  if (plist.CFBundleShortVersionString !== version) throw new Error('CFBundleShortVersionString disagrees with stamp/tag/request')
  if (channelRequest && plist.CFBundleVersion !== channelRequest.version) throw new Error('CFBundleVersion disagrees with channel request')
  if (!plist.CFBundleExecutable || /[/\\]/.test(plist.CFBundleExecutable)) throw new Error('Invalid CFBundleExecutable')
  return version
}

export function shouldVerifyMacDmg({ tag = '', channelRequest = null, stamp = null } = {}) {
  const isCommitBuild = channelRequest === null && (!tag || COMMIT_TAG_RE.test(tag))
  return isCommitBuild ? stamp?.signedDmg === true : true
}

export function verifyMacDmg(dmg, { exec = execFileSync, spawn = spawnSync } = {}) {
  if (!dmg || !dmg.endsWith('.dmg') || !fs.existsSync(dmg)) {
    throw new Error(`Expected an existing .dmg artifact: ${dmg || '(none)'}`)
  }
  exec('/usr/bin/codesign', ['--verify', '--verbose=2', dmg], { stdio: 'inherit' })
  const display = spawn('/usr/bin/codesign', ['-dv', '--verbose=4', dmg], { encoding: 'utf8' })
  if (display.error || display.status !== 0) {
    throw new Error(`codesign display failed: ${display.error || display.stderr}`)
  }
  const signedTeam = codesignTeam(display.stderr)
  if (!/^[A-Z0-9]{10}$/.test(signedTeam || '')) throw new Error('DMG has no valid signing team')
  exec('/usr/bin/xcrun', ['stapler', 'validate', dmg], { stdio: 'inherit' })
  exec('/usr/sbin/spctl', ['-a', '-vv', '-t', 'open', '--context', 'context:primary-signature', dmg], { stdio: 'inherit' })
  return { dmg, teamIdentifier: signedTeam }
}

export function shouldRequireStapledMacApp({ tag = '', channelRequest = null, source = '' } = {}) {
  // Canary uses single-pass DMG notarization: the outer DMG and the .zip's .app
  // are both stapled, while the .app inside the DMG is notarized in Apple's
  // CloudKit (verified online by spctl) without an embedded ticket.
  return !(source === 'dmg' && channelRequest === null && CANARY_TAG_RE.test(tag))
}

export function verifyMac(
  app,
  commit,
  tag,
  arch,
  channelRequest,
  { source = '', variant = 'bundled', exec = execFileSync, spawn = spawnSync } = {}
) {
  const expected = bundleIdentity(commit, tag, channelRequest, variant)

  exec('/usr/bin/codesign', ['--verify', '--deep', '--strict', '--verbose=2', app], { stdio: 'inherit' })
  const display = spawn('/usr/bin/codesign', ['-dv', '--verbose=4', app], { encoding: 'utf8' })
  if (display.error || display.status !== 0) throw new Error(`codesign display failed: ${display.error || display.stderr}`)
  const signedTeam = codesignTeam(display.stderr)
  // The admitted artifact digest pins the signed bytes. Require a real team,
  // not a new CI identity setting that could drift from the signing certificate.
  if (!/^[A-Z0-9]{10}$/.test(signedTeam || '')) throw new Error('Bundle has no valid signing team')
  if (/^Identifier=(.+)$/m.exec(display.stderr)?.[1] !== expected.appId) throw new Error('Signing identifier disagrees with product identity')
  const plist = JSON.parse(exec('/usr/bin/plutil', ['-convert', 'json', '-o', '-',
    path.join(app, 'Contents/Info.plist')], { encoding: 'utf8' }))
  const stamp = JSON.parse(fs.readFileSync(childPath(app, 'Contents/Resources/install-stamp.json'), 'utf8'))
  const version = verifyMacMetadata(plist, stamp, { commit, tag, channelRequest, variant })
  const exe = childPath(app, `Contents/MacOS/${plist.CFBundleExecutable}`)
  fs.accessSync(exe, fs.constants.X_OK)
  const archs = exec('/usr/bin/lipo', ['-archs', exe], { encoding: 'utf8' }).trim().split(/\s+/)
  const native = { arm64: 'arm64', x64: 'x86_64' }[arch]
  if (archs.length !== 1 || archs[0] !== native) throw new Error(`Expected native ${arch}, got ${archs}`)
  if (shouldRequireStapledMacApp({ tag, channelRequest: channelRequest ?? null, source })) {
    exec('/usr/bin/xcrun', ['stapler', 'validate', app], { stdio: 'inherit' })
  }
  exec('/usr/sbin/spctl', ['-a', '-vv', '-t', 'exec', app], { stdio: 'inherit' })
  const root = payloadRoot(path.join(app, 'Contents/Resources'), variant)
  return { app, exe, root, arch, version, bundleIdentifier: expected.appId, teamIdentifier: signedTeam, stamp }
}

const ELF_MACHINES = { x64: 0x3e, arm64: 0xb7 }

export function verifyLinuxHeader(header, arch) {
  const expected = ELF_MACHINES[arch]
  if (expected === undefined) throw new Error(`Unsupported Linux architecture: ${arch}`)
  if (!Buffer.isBuffer(header) || header.length < 64) throw new Error('AppImage header is truncated')
  if (!header.subarray(0, 6).equals(Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01]))
      || !header.subarray(8, 11).equals(Buffer.from('AI\x02'))) {
    throw new Error('Expected a type 2 64-bit ELF AppImage')
  }
  const actual = header.readUInt16LE(18)
  if (actual !== expected) {
    throw new Error(`Expected native ${arch} AppImage (0x${expected.toString(16)}), got 0x${actual.toString(16)}`)
  }
}

function parseDesktopEntry(text) {
  const entries = {}
  let inMain = false
  for (const rawLine of String(text).split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    if (line.startsWith('[') && line.endsWith(']')) {
      inMain = line === '[Desktop Entry]'
      continue
    }
    if (!inMain) continue
    const eq = line.indexOf('=')
    if (eq > 0) entries[line.slice(0, eq)] = line.slice(eq + 1)
  }
  return entries
}

export function verifyLinuxMetadata(desktopText, stamp, { commit, tag = '', channelRequest = null, variant = 'bundled' }) {
  const expected = bundleIdentity(commit, tag, channelRequest, variant)
  const version = verifyBundleStamp(stamp, { commit, tag, platform: 'linux', channelRequest, variant })
  const entry = parseDesktopEntry(desktopText)
  if (entry.StartupWMClass !== expected.appId) throw new Error('Desktop StartupWMClass disagrees with product identity')
  if (entry['X-AppImage-Version'] !== version) throw new Error('X-AppImage-Version disagrees with stamp/tag')
  if (!/^AppRun(?:\s|$)/.test(entry.Exec || '')) throw new Error('Desktop Exec does not invoke AppRun')
  if (variant === 'light') {
    if (stamp.runtime) throw new Error('Hermes Light must not name a bundled runtime')
    return { version, bundleIdentifier: expected.appId }
  }
  const hermesCommand = stamp?.runtime?.commands?.hermes
  if (typeof hermesCommand !== 'string' || !hermesCommand || hermesCommand.startsWith('/')
      || hermesCommand.split('/').includes('..')) {
    throw new Error('Invalid stamp.runtime.commands.hermes')
  }
  const payloadKey = payloadCopyKey(stamp)
  if (!payloadKey) throw new Error('Install stamp cannot produce a stable AppImage payload copy key')
  return { version, bundleIdentifier: expected.appId, cliName: path.posix.basename(hermesCommand), payloadKey }
}

function verifyLinux(appimage, commit, tag, arch, channelRequest, stampOut, variant) {
  if (!appimage || !fs.existsSync(appimage)) throw new Error(`Expected an existing AppImage: ${appimage || '(none)'}`)
  const stat = fs.lstatSync(appimage)
  if (!stat.isFile() || stat.isSymbolicLink()) throw new Error('Installed AppImage must be a regular file, not a link')
  const fd = fs.openSync(appimage, 'r')
  const header = Buffer.alloc(64)
  try {
    const bytes = fs.readSync(fd, header, 0, 64, 0)
    verifyLinuxHeader(header.subarray(0, bytes), arch)
  } finally {
    fs.closeSync(fd)
  }
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'linux-smoke-verify-'))
  try {
    for (const pattern of ['*.desktop', 'resources/install-stamp.json']) {
      execFileSync(appimage, ['--appimage-extract', pattern], { cwd: temp, stdio: ['ignore', 'ignore', 'pipe'] })
    }
    const root = childPath(temp, 'squashfs-root')
    const desktops = fs.readdirSync(root).filter(name => name.endsWith('.desktop'))
    if (desktops.length !== 1) throw new Error(`Expected exactly one top-level .desktop file, found ${desktops.length}`)
    const desktopText = fs.readFileSync(childPath(root, desktops[0]), 'utf8')
    const stampText = fs.readFileSync(childPath(root, 'resources/install-stamp.json'), 'utf8')
    const stamp = JSON.parse(stampText)
    const verified = verifyLinuxMetadata(desktopText, stamp, { commit, tag, channelRequest, variant })
    if (stampOut) fs.writeFileSync(stampOut, stampText)
    return { appimage, exe: appimage, arch, ...verified, stamp }
  } finally {
    fs.rmSync(temp, { recursive: true, force: true })
  }
}

function prepareDirectories(work, out) {
  const temp = fs.realpathSync(process.env.RUNNER_TEMP)
  const canonical = [work, out].map(dir => {
    if (!path.isAbsolute(dir)) throw new Error('Work and out must be absolute descendants of RUNNER_TEMP')
    dir = path.resolve(dir)
    let parent = dir
    while (!fs.existsSync(parent)) parent = path.dirname(parent)
    // macOS /var is itself an alias of /private/var; allow aliases only if
    // their actual destination is still beneath this runner's temporary root.
    const full = path.resolve(fs.realpathSync(parent), path.relative(parent, dir))
    const relative = path.relative(temp, full)
    if (!relative || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
      throw new Error('Work and out must stay beneath RUNNER_TEMP')
    }
    return full
  })
  if (canonical[0] === canonical[1] || canonical[0].startsWith(`${canonical[1]}${path.sep}`)) {
    throw new Error('Output must not contain the private work directory')
  }
  if (fs.existsSync(canonical[0])) throw new Error(`Refusing to reuse work directory: ${work}`)
  fs.mkdirSync(canonical[0], { recursive: true })
  fs.mkdirSync(canonical[1], { recursive: true })
}

function main() {
  const [command, ...args] = process.argv.slice(2)
  const { values } = parseArgs({ args, options: Object.fromEntries(
    ['commit', 'tag', 'platform', 'stamp', 'stamp-out', 'app', 'appimage', 'dmg', 'identity', 'arch', 'out', 'work', 'channel-request', 'source', 'variant'].map(key => [key, { type: 'string' }])) })
  if (values['channel-request'] !== undefined) {
    // Preserve the raw JSON for the protocol decoder's duplicate-key checks.
    const raw = fs.readFileSync(values['channel-request'], 'utf8')
    if (!raw) throw new Error('Empty channel request')
    values.channelRequest = channelBuildRequest({ ...process.env, HERMES_DESKTOP_VARIANT: 'bundled',
      HERMES_BUILD_COMMIT: '', HERMES_PAYLOAD_TAG: '', HERMES_PAYLOAD_VERSION: '', _HERMES_CHANNEL_REQUEST_JSON: raw })
  }
  const commands = {
    identity: () => bundleIdentity(values.commit, values.tag, values.channelRequest, values.variant),
    stamp: () => verifyBundleStamp(JSON.parse(fs.readFileSync(values.stamp, 'utf8')), values),
    'verify-mac': () => verifyMac(values.app, values.commit, values.tag, values.arch, values.channelRequest, { source: values.source || '', variant: values.variant }),
    'verify-mac-dmg': () => verifyMacDmg(values.dmg),
    'verify-linux': () => verifyLinux(values.appimage, values.commit, values.tag, values.arch, values.channelRequest, values['stamp-out'], values.variant),
    'should-verify-mac-dmg': () => {
      const installed = values.identity ? JSON.parse(fs.readFileSync(values.identity, 'utf8')) : null
      return { verifyMacDmg: shouldVerifyMacDmg({ tag: values.tag, channelRequest: values.channelRequest ?? null, stamp: installed?.stamp ?? null }) }
    },
    prepare: () => prepareDirectories(values.work, values.out),
  }
  if (!commands[command]) throw new Error(`Unknown command: ${command}`)
  const result = commands[command]()
  if (result !== undefined) {
    const text = JSON.stringify(result, null, 2) + '\n'
    if (values.out && command !== 'prepare') fs.writeFileSync(values.out, text)
    else process.stdout.write(text)
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main()