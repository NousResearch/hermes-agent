// THE electron-builder configuration — the whole thing, one file. There is
// no "build" field in package.json: run-electron-builder.mjs always passes
// --config for this file, so a stray package.json field would be silently
// ignored anyway, and splitting the config across JSON + this overlay is
// how the two halves drift.
//
// A .cjs module (not JSON) so the variant is decided at require time:
// HERMES_DESKTOP_VARIANT=light builds "OPEN-VERSE Light". The whole config
// derives from that one flag.
// @ts-check
'use strict'

const fs = require('node:fs')
const path = require('node:path')
const feedContract = require('./update-feed.cjs')
const { createMacSigner } = require('./scripts/mac-sign.mjs')

const {
  light,
  store,
  storeMsix,
  displayName,
  appId,
  appNamePascal,
  artifactNamePascal,
  windowsExecutableName,
  channel,
  msixAppIdWithOrg,
  token
} = require('./product-identity.cjs')

// `storeMsix` is optional on the identity type but guaranteed present when
// `store` is true (product-identity.cjs spreads it only in that branch).
// The `store` flag is typed `boolean` in the identity, so checkJs cannot
// correlate the two; `mustStoreMsix` is the single assertion point and the
// invariant lives in product-identity.cjs:33-34/58-68.
/** @type {NonNullable<typeof storeMsix> | undefined} */
const storeMsixWhenStore = storeMsix
const releaseBuild = Boolean(process.env.HERMES_PAYLOAD_TAG)

/**
 * The store MSIX packaging identity. Callers must only invoke this when
 * `store` is true (see the invariant note above).
 * @param {NonNullable<typeof storeMsix> | undefined} value
 * @returns {NonNullable<typeof storeMsix>}
 */
function mustStoreMsix(value) {
  return /** @type {NonNullable<typeof storeMsix>} */ (value)
}

// The out-of-store MSIX publisher (ATS cert subject) — single source, shared
// with the .appinstaller generator so the manifest and the App Installer can
// never drift (see scripts/msix-shared.mjs).
const {
  OUT_OF_STORE_PUBLISHER,
  artifactFileVersion,
  channelBuildRequest,
  releaseVersion,
  sideloadAutoUpdateFeed,
  stageChannelManifest
} = require('../../scripts/msix-shared.mjs')
const { macIconResource } = require('./scripts/mac-icon.cjs')
const channelRequest = channelBuildRequest()

// SemVer build metadata (`+canary.<stamp>`, `+commit.<stamp>`) stays intact in
// package/feed `version`, while emitted filenames replace `+` with `_` so R2
// object keys never carry `+` through CDN layers.
const payloadTagVersion = releaseVersion(process.env.HERMES_PAYLOAD_TAG || '')
const payloadEnvVersion =
  !channelRequest &&
  typeof process.env.HERMES_PAYLOAD_VERSION === 'string' &&
  /^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\+[0-9A-Za-z.-]+$/.test(process.env.HERMES_PAYLOAD_VERSION)
    ? process.env.HERMES_PAYLOAD_VERSION
    : null
const artifactVersionSource = payloadTagVersion ?? payloadEnvVersion
const artifactVersionPattern =
  artifactVersionSource && artifactVersionSource.includes('+')
    ? artifactFileVersion(artifactVersionSource)
    : '${version}'

// OPEN-VERSE ships its installers and its electron-updater feed from the
// cn2-dev/open-verse-releases GitHub release. electron-updater's generic
// provider resolves the feed file against this base — `stable.yml` (Windows),
// `stable-mac.yml` (macOS) and `stable-linux.yml` (Linux). The base is
// deliberately VERSION-INDEPENDENT (`releases/latest/download`): an installed
// build bakes this URL into app-update.yml for life, so a versioned base
// would pin every install to its own release directory forever and it could
// never see a newer one (that is what froze v2.0.1 on "You're running the
// latest version" after v2.0.2 shipped). The feed files themselves carry
// ABSOLUTE asset URLs (see .github/scripts/generate-update-feeds.mjs), so the
// actual download always lands in the release that owns the bytes no matter
// which release directory the feed was served from. The channel is the ONE
// name both sides use: electron-builder writes the feed files under it, and
// the runtime asks for the same name (electron/updater/*-client.ts).
const OPEN_VERSE_RELEASE_BASE = feedContract.stableReleaseBase(
  process.env.OPEN_VERSE_RELEASE_BASE_URL || feedContract.STABLE_GITHUB_RELEASE_BASE
)

/**
 * The generic publish configuration for every platform: one flat release
 * directory, one feed file per platform, no provider-specific API.
 * @returns {{ provider: 'generic', url: string, channel: string }[]}
 */
function openVersePublish() {
  return [{ provider: 'generic', url: OPEN_VERSE_RELEASE_BASE, channel: feedContract.STABLE_CHANNEL }]
}

// Installer filenames are brand-literal — `OPEN-VERSE-2.0.0-win64-setup.exe`,
// `OPEN-VERSE-2.0.0-arm64.dmg`, `OPEN-VERSE-2.0.0.AppImage` — because
// `artifactNamePascal` is a channel-safe identifier ([A-Za-z0-9], no hyphen)
// and cannot carry the brand. The Store prefix still keeps a Store archive
// from colliding with the out-of-store artifact of the same tag and arch.
const artifactBase = store ? 'Store-OPEN-VERSE' : light ? 'OPEN-VERSE-Light' : 'OPEN-VERSE'

/** @typedef {import("app-builder-lib").Configuration} Configuration */

const electronVersion = require('./package.json').devDependencies.electron
if (!/^\d+\.\d+\.\d+$/.test(electronVersion)) {
  throw new Error(`invalid electron version ${electronVersion} in package.json`)
}

const publicUrl = feedContract.feedBaseUrl(process.env.CLOUDFLARE_R2_PUBLIC_URL)
const autoUpdateFeed = sideloadAutoUpdateFeed({
  tag: process.env.HERMES_PAYLOAD_TAG,
  store,
  light,
  channelRequest,
  publicUrl,
  variant: process.env.HERMES_DESKTOP_VARIANT || ''
})

/** @satisfies {Configuration} */
module.exports = {
  electronVersion,
  appId,
  productName: displayName,
  executableName: displayName,
  protocols: [
    {
      name: `${displayName} Protocol`,
      schemes: ['hermes']
    }
  ],
  // A store build is archived, never served to a feed — prefix its artifact
  // so it can't collide with the out-of-store MSIX of the same tag/arch, and
  // the release pipeline can keep the two apart.
  artifactName: `${artifactBase}-${artifactVersionPattern}-\${os}-\${arch}.\${ext}`,
  icon: 'assets/icon',
  // The electron-updater feed. Every OPEN-VERSE build publishes to the flat
  // cn2-dev/open-verse-releases release directory: the feed yml, the blockmaps
  // and the installers all live side by side, and electron-updater resolves the
  // yml's relative artifact paths against that base. The store build has no
  // feed at all (the Store owns its distribution and updates).
  publish: channelRequest ? null : !channel ? null : openVersePublish(),
  extraMetadata: {
    name: appNamePascal,
    // Electron bootstrap reads package.productName before main.ts. Keep the
    // shipped stable default, but isolate nonstable userData from first access.
    // A stable-branded channel has no token and keeps stable's userData.
    ...((channelRequest && token) || appNamePascal !== artifactNamePascal ? { productName: displayName } : {}),
    desktopName: appId
  },
  directories: {
    output: 'release'
  },
  // Vite copies public/** into dist/** during the renderer build, extraResources
  // ships assets/icon.ico to resources/icon.ico, and all other assets/ files
  // are read from the source tree at packaging time, never from app.asar.
  // product-identity.cjs is the runtime fallback for the bundled
  // __OPENVERSE_PRODUCT_IDENTITY__ define (product-identity.ts) and is also
  // required by build/packaging tooling; keep it inside app.asar so the
  // fallback never resolves to a missing file.
  files: ['dist/**', 'package.json', 'product-identity.cjs'],
  beforeBuild: channelRequest ? async () => {
    await require(path.join(__dirname, 'scripts/before-build.mjs')).default()
    stageChannelManifest(__dirname, channelRequest)
    return false
  } : 'scripts/before-build.mjs',
  beforePack: 'scripts/before-pack.mjs',
  // The exe identity stamp runs here, on the pristine electron.exe, because
  // ASAR integrity rewrites the PE later and rcedit cannot commit to that
  // rewritten file (#105629). afterPack keeps the signing/payload work.
  afterExtract: 'scripts/after-extract.mjs',
  afterPack: 'scripts/after-pack.mjs',
  // dmg-builder's dmg.sign omits --timestamp and pre-dates stapling; artifactBuildCompleted signs, notarizes, staples, and refreshes blockmap/feed bytes before artifactCreated fires.
  ...(process.platform === 'darwin'
    ? { afterSign: 'scripts/notarize.mjs', artifactBuildCompleted: 'scripts/notarize-dmg.mjs' }
    : {}),
  extraResources: [
    {
      from: 'build/install-stamp.json',
      to: 'install-stamp.json'
    },
    ...(['bundled', 'store'].includes(process.env.HERMES_DESKTOP_VARIANT || '')
      ? [{
        from: 'build/agent-payload',
        to: 'agent-payload',
        filter: [
          'bin/**',
          'hermes-agent/**',
          'pm-runtime/**',
          '.hermes-baked-pycache',
          'manifest.json',
          'enabled-features.json',
          // EVERY tool, not a hand-written list of them: the staged payload is
          // the truth (the payload verifier demands the packaged tree match it
          // exactly), and a tool the list forgot — iron-proxy on Linux, for
          // one — silently vanished from the shipped app.
          'tools/**',
          'venv/**',
          '!.git/**',
          '!**/uv-cache.hpkg',
          '!**/uv-cache/**',
          '!**/pip-cache/**',
          '!*.whl',
          '!.github/**',
          '!.cache/**',
          '!.pytest_cache/**',
          '!.mypy_cache/**',
          '!.ruff_cache/**',
        ]
      }]
      : []),
    {
      from: 'assets/icon.ico',
      to: 'icon.ico'
    }
  ],
  asar: {
    unpack: ['**/*.node', '**/prebuilds/**', 'dist/**']
  },
  mac: {
    // macOS 26 masks every icon into its own squircle: the layered Icon
    // Composer package lets the system do that with the ring following the
    // outline, while `assets/icon.icns` stays the artwork for macOS <= 15.
    // OPEN-VERSE ships the .icns alone (see scripts/mac-icon.cjs), so no
    // OPEN-VERSE artwork can reach a macOS 26 bundle.
    icon: macIconResource(__dirname),
    // OPEN-VERSE-2.0.0-arm64.dmg / OPEN-VERSE-2.0.0-arm64.zip
    artifactName: `${artifactBase}-\${version}-\${arch}.\${ext}`,
    // The afterSign hook owns notarization, including keychain-profile builds.
    notarize: false,
    // Electron 44 no longer supports macOS 11 or 12.
    minimumSystemVersion: '13.0',
    // The packaged client reads this generated app-update.yml by default.
    publish: channelRequest?.receiverCandidate
      ? [{ provider: 'generic', url: `${channelRequest.publicBase}/releases/darwin/stable/`, channel: 'stable' }]
      : channelRequest
      ? [{ provider: 'generic', url: `${channelRequest.publicBase}/releases/channel-builds/${channelRequest.buildId}/darwin/`, channel: 'latest' }]
      : channel
      ? openVersePublish()
      : null,
    category: 'public.app-category.developer-tools',
    extendInfo: {
      CFBundleDisplayName: displayName,
      CFBundleExecutable: displayName,
      CFBundleName: displayName,
      LSRequiresNativeExecution: true,
      NSAudioCaptureUsageDescription: `${displayName} uses audio capture for voice conversations.`,
      NSCameraUsageDescription: `${displayName} uses the camera when a plugin or feature you enable requests it.`,
      NSMicrophoneUsageDescription: `${displayName} uses the microphone for voice input and voice conversations.`,
      NSCalendarsUsageDescription: `${displayName} needs access to Calendar to provide requested meeting and scheduling support.`,
      NSCalendarsFullAccessUsageDescription: `${displayName} needs full access to Calendar to read and manage events when explicitly requested.`,
      NSRemindersUsageDescription: `${displayName} needs access to Reminders to provide requested personal-assistant and scheduling support.`,
      NSRemindersFullAccessUsageDescription: `${displayName} needs full access to Reminders to read and manage reminders when explicitly requested.`,
      NSScreenCaptureUsageDescription: `${displayName} captures the screen when you ask the agent to screenshot or record it.`,
      NSLocalNetworkUsageDescription: `${displayName} connects to devices on your local network when a plugin or feature you enable requests it.`,
      NSAppleMusicUsageDescription: `${displayName} accesses your music library when a plugin or feature you enable requests it.`,
      NSContactsUsageDescription: `${displayName} uses Contacts access when you ask it to read or update your address book.`,
      NSAppleEventsUsageDescription: `${displayName} uses Apple Events to automate apps you explicitly ask it to control.`
    },
    target: ['dmg', 'zip'],
    sign: createMacSigner({
      entitlements: path.join(__dirname, 'electron/entitlements.mac.plist'),
      entitlementsInherit: path.join(__dirname, 'electron/entitlements.mac.inherit.plist'),
      hardenedRuntime: true,
      ignore: (/** @type {string} */ file) => {
        try {
          if (fs.lstatSync(file).isDirectory()) {
            return false
          }
          return !isMachO(file)
        } catch {
          return true
        }
      }
    })
  },
  dmg: {
    // Avoid the failing optional APFS shrink pass; keep compressed conversion.
    shrink: false,
    // The volume icon defaults to the packager's icns, which is actool's 256px
    // fallback whenever `mac.icon` is the Icon Composer package. Ship our own
    // plate artwork instead (dmgbuild's badge option can only
    // paste onto the stock removable-drive icon). It lives in packaging/ with
    // the background so the `files` whitelist keeps it out of the app bundle.
    icon: 'packaging/dmg-volume.icns',
    title: 'OPEN-VERSE Installer',
    // A prebuilt .tiff on purpose, not a PNG plus a @2x sibling: dmg-builder's
    // PNG path runs `tiffutil -cathidpicheck`, which on macOS 26 rewrites both
    // frames to 72 dpi and silently drops the 2x representation. A .tiff is
    // handed to dmgbuild untouched (dmg-builder/dist/dmgUtil.js), and living
    // outside assets/ keeps it out of the app bundle via the `files` whitelist.
    background: 'packaging/openverse-dmg.tiff',
    iconSize: 96,
    iconTextSize: 11,
    window: {
      width: 660,
      height: 400
    },
    contents: [
      {
        x: 253,
        y: 238,
        type: 'file'
      },
      {
        x: 512,
        y: 235,
        type: 'link',
        path: '/Applications'
      }
    ]
  },
  win: {
    executableName: windowsExecutableName,
    legalTrademarks: displayName,
    // The Windows icon, named explicitly rather than left to electron-builder's
    // extension guessing. `assets/icon.ico` is the artwork the app ships (the
    // same file is copied to resources/icon.ico by extraResources below), and
    // assertWindowsIcon below refuses to package without a valid multi-size
    // one: a blank Start menu entry is a support call, not a cosmetic detail.
    icon: 'assets/icon.ico',
    // NSIS, not MSIX: the shipped installer is a classic per-user setup
    // executable that installs to a writable directory and can upgrade over an
    // existing install in place.
    target: ['nsis'],
    // OPEN-VERSE-2.0.0-win64-setup.exe
    artifactName: `${artifactBase}-\${version}-win64-setup.\${ext}`,
    // The updaters' relaunch waiter is PowerShell run outside the package. The
    // sealed payload's snapshot omits scripts/, so it ships as a resource
    // (RELAUNCH_WAITER_SCRIPT in electron/updater/relaunch-waiter.ts).
    // The asar.unpacked directory contains dist/electron-main.mjs which is
    // load-bearing: the main process cannot start without it. Include it so
    // the NSIS installer extracts it alongside app.asar.
    extraResources: [
      { from: 'scripts/update-relaunch-waiter.ps1', to: 'update-relaunch-waiter.ps1' },
      ...(autoUpdateFeed ? [{ from: 'build/Update.appinstaller', to: 'Update.appinstaller' }] : []),
      { from: 'release/win-unpacked/resources/app.asar.unpacked', to: 'app.asar.unpacked' }
    ],
    ...windowsSigning()
  },
  nsis: {
    // A SILENT installer: the update that replaces an installed copy must not
    // stop to ask questions. electron-updater drives the NSIS installer in
    // its silent mode, and a oneClick installer is the one that takes that
    // path without a user in front of it — so an auto-update installs over
    // the running app and restarts it, with no dialog, no directory picker
    // and no admin prompt.
    //
    // perMachine stays off and allowToChangeInstallationDirectory stays off
    // (a oneClick installer has no directory page to change): an install
    // needs no administrator rights and lands in the per-user location the
    // updater already knows how to replace.
    oneClick: true,
    perMachine: false,
    allowToChangeInstallationDirectory: false,
    createDesktopShortcut: true,
    createStartMenuShortcut: true,
    shortcutName: displayName,
    uninstallDisplayName: displayName,
    installerIcon: 'assets/icon.ico',
    // Guarded stale-leftover cleanup (see packaging/installer.nsh): only an
    // install that really wrote an unpacked resources/app folder removes a
    // surviving app.asar, or Electron keeps booting the old main process out
    // of it. This build ships app.asar with dist/** unpacked, so the cleanup
    // must never touch its own app.asar.unpacked - dist/electron-main.mjs
    // lives there and deleting it crashes the app with ENOENT on launch.
    include: 'packaging/installer.nsh'
  },
  msix: {
    // A store build uses the Partner Center packaging identity (the Store
    // re-signs + rewrites the publisher on submission); everything else uses
    // the out-of-store ATS-cert identity.
    identityName: store ? mustStoreMsix(storeMsixWhenStore).identityName : msixAppIdWithOrg,
    applicationId: appNamePascal,
    displayName,
    publisher: store ? mustStoreMsix(storeMsixWhenStore).publisher : OUT_OF_STORE_PUBLISHER,
    publisherDisplayName: store ? mustStoreMsix(storeMsixWhenStore).publisherDisplayName : 'CN2 Inc.',
    // The native quad is the build time (scripts/msix-shared.mjs::nativeQuad),
    // baked into the manifest template, so the builder's own build-number
    // override would stamp a second, conflicting version.
    setBuildNumber: false,
    // Store versions are baked into a build-time template. App semver and
    // artifact filenames stay unchanged; the Store reserves revision zero.
    // Floor Windows 11 22H2. Below build 18307 the manifest schema caps
    // AppExtension Name at 39 chars and Microsoft's own
    // "com.microsoft.windows.copilotkeyprovider" is 40 (makeappx
    // 0x80080204 — A/B-verified against the 26100 kit; 18307 exactly
    // still failed on it, 22621 passes), and 22621 is the documented
    // Copilot hardware key floor anyway.
    minVersion: '10.0.22621.0',
    maxVersionTested: '10.0.26100.0',
    // Static path: the file itself is written by scripts/before-build.mjs at
    // build time (see the comment on the hook) — never at config require
    // time, so typecheck/test imports don't touch the filesystem.
    customExtensionsPath: 'build/msix-extensions.xml',
    customManifestPath: store ? 'build/store-msix-manifest.xml'
      : releaseBuild || channelRequest || appNamePascal !== artifactNamePascal
        ? 'build/msix-manifest.xml' : 'assets/msix-manifest.xml',
    // OPEN-VERSE state is deliberately shared with unpackaged CLI/gateway
    // processes. Pair the manifest's disabled virtualization properties with
    // the restricted capability that permits unvirtualized AppData/HKCU writes.
    capabilities: ['unvirtualizedResources'],
    showNameOnTiles: true
  },
  linux: {
    category: 'Development',
    maintainer: 'CN2 Inc. <support@cn2.dev>',
    synopsis: light
      ? 'Remote-only desktop client for OPEN-VERSE.'
      : 'Native desktop shell for OPEN-VERSE.',
    target: ['AppImage'],
    // OPEN-VERSE-2.0.0.AppImage
    artifactName: `${artifactBase}-\${version}.AppImage`,
    // The brand-literal binary name, the same one the Windows and macOS
    // bundles use and the one the lifecycle harness and the e2e fixtures
    // launch: release/linux-unpacked/OPEN-VERSE.
    executableName: 'OPEN-VERSE',
    // The packaged AppImage updater reads the app-update.yml generated from this.
    // The OPEN-VERSE release directory is a flat GitHub release: the installer,
    // its blockmap and stable-linux.yml sit next to each other, so the yml's
    // relative artifact paths resolve against the same base.
    publish: channel
      ? openVersePublish()
      : null
  }
}

if (channelRequest) {
  Object.assign(module.exports, { buildVersion: channelRequest.version })
  Object.assign(module.exports.extraMetadata, {
    version: channelRequest.version,
    shortVersion: channelRequest.windowsVersion,
    shortVersionWindows: channelRequest.windowsVersion
  })
  Object.assign(module.exports.mac, {
    bundleVersion: channelRequest.version,
    bundleShortVersion: channelRequest.version
  })
}

// The Windows package must carry the OPEN-VERSE identity in every name the
// user sees — the installer, the executable, the Start menu entry — and the
// artwork that goes with it. A package that names itself "Electron" produces
// a Start menu entry under E with the stock Electron icon; that is a support
// call, and it is cheap to refuse at build time instead.
assertShippedWindowsIdentity(module.exports)
assertWindowsIcon(path.join(__dirname, 'assets/icon.ico'))

/**
 * The stable bundled build's Windows identity, checked against the values the
 * release contract names. Canary/commit/channel builds rename themselves on
 * purpose (see product-identity.cjs), so the check applies to the stable
 * release only.
 *
 * @param {{ productName?: string | null, appId?: string | null, win?: { executableName?: string | null } | null, nsis?: { shortcutName?: string | null, createStartMenuShortcut?: boolean, createDesktopShortcut?: boolean } | null }} config
 * @returns {void}
 */
function assertShippedWindowsIdentity(config) {
  const tag = process.env.HERMES_PAYLOAD_TAG || ''
  const stableRelease = !tag || /^v\d+\.\d+\.\d+$/.test(tag)
  if (process.env.HERMES_DESKTOP_VARIANT !== 'bundled' || !stableRelease) {
    return
  }
  /** @type {Record<string, unknown>} */
  const actual = {
    productName: config.productName,
    appId: config.appId,
    executableName: config.win?.executableName,
    shortcutName: config.nsis?.shortcutName,
    createStartMenuShortcut: config.nsis?.createStartMenuShortcut,
    createDesktopShortcut: config.nsis?.createDesktopShortcut
  }
  /** @type {Record<string, unknown>} */
  const expected = {
    productName: 'OPEN-VERSE',
    appId: 'dev.cn2.openverse',
    executableName: 'OPEN-VERSE',
    shortcutName: 'OPEN-VERSE',
    createStartMenuShortcut: true,
    createDesktopShortcut: true
  }
  const wrong = Object.keys(expected).filter(key => actual[key] !== expected[key])
  if (wrong.length > 0) {
    const detail = wrong.map(key => `${key}: expected ${expected[key]}, got ${actual[key]}`).join('; ')
    throw new Error(`the Windows package identity is wrong — ${detail}`)
  }
}

/**
 * A Windows icon is an ICO container: a header plus one image per size. A
 * single-size or truncated icon renders as a blank square in the Start menu
 * and the taskbar, so the package refuses to build without a real one.
 *
 * @param {string} file
 * @returns {void}
 */
function assertWindowsIcon(file) {
  let buffer
  try {
    buffer = fs.readFileSync(file)
  } catch {
    throw new Error(`the Windows icon is missing: ${file}`)
  }
  if (buffer.length < 6 || buffer.readUInt16LE(0) !== 0 || buffer.readUInt16LE(2) !== 1) {
    throw new Error(`${file} is not an ICO container`)
  }
  const count = buffer.readUInt16LE(4)
  if (count < 3) {
    throw new Error(`${file} carries ${count} icon frame(s); a Windows icon needs several sizes`)
  }
  const sizes = []
  for (let index = 0; index < count; index++) {
    const entry = 6 + index * 16
    if (entry + 16 > buffer.length) {
      throw new Error(`${file} is truncated: frame ${index} has no directory entry`)
    }
    const width = buffer.readUInt8(entry) || 256
    const height = buffer.readUInt8(entry + 1) || 256
    const size = buffer.readUInt32LE(entry + 8)
    const offset = buffer.readUInt32LE(entry + 12)
    if (offset + size > buffer.length) {
      throw new Error(`${file} is truncated: the ${width}x${height} frame points past the end of the file`)
    }
    sizes.push(`${width}x${height}`)
  }
  if (!sizes.includes('32x32') || !sizes.includes('256x256')) {
    throw new Error(`${file} must carry 32x32 and 256x256 frames; it has ${sizes.join(', ')}`)
  }
}

// MSIX build-time staging (build/appx icons + build/msix-extensions.xml)
// lives in scripts/before-build.mjs — an electron-builder lifecycle hook —
// NOT here at require time, so importing this config for typecheck/tests
// never writes to the filesystem.

// Azure Trusted Signing. The hook signs the .msix package itself and the
// product exe (after electron-builder's rcedit — the batch in afterPack runs
// too early for the exe); every other payload binary is batch-signed in
// afterPack via scripts/batch-sign-binaries.mjs, which this hook acknowledges
// with `true` so electron-builder never re-signs one-by-one. The package
// signature is all Windows install validation checks; inner Authenticode
// covers SmartScreen/WDAC tree scans. See batch-sign-binaries.mjs for the
// ordering contract.
const MACHO_MAGICS = new Set([
  0xfeedface,
  0xcefaedfe,
  0xfeedfacf,
  0xcffaedfe,
  0xcafebabe,
  0xbebafeca
])

/** @param {string} file */
function isMachO(file) {
  const buf = Buffer.alloc(4)
  const fd = fs.openSync(file, 'r')
  try {
    if (fs.readSync(fd, buf, 0, 4, 0) !== 4) {
      return false
    }
  } finally {
    fs.closeSync(fd)
  }
  return MACHO_MAGICS.has(buf.readUInt32BE(0))
}

/** @returns {Pick<import("app-builder-lib").WindowsConfiguration, 'sign'>} */
function windowsSigning() {
  if (!process.env.AZURE_SIGN_ENDPOINT || !process.env.AZURE_CLIENT_ID) {
    return {}
  }
  return {
    sign: {
      type: 'signtool',
      sign: './scripts/batch-sign-binaries.mjs',
      signingHashAlgorithms: ['sha256'],
      publisherName: process.env.AZURE_SIGN_PUBLISHER
    }
  }
}
