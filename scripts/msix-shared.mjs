// Native MSIX identity/version derivation and artifact content types.
// App Installer XML and feed publication belong to scripts.bundles.release_artifacts.

import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)

// Exact request bytes (per interpreter) the authoritative validator accepted in
// this process. A build and its smoke verifier admit one request many times;
// each spawn starts a Python interpreter, so re-validating identical bytes
// multiplies cost without adding a check. Rejections are never cached.
const admittedChannelRequests = new Set()

/** Build-only structured bridge; never read by the installed runtime.
 * @param {NodeJS.ProcessEnv} [env]
 * @returns {import('../apps/desktop/electron/install-stamp.js').ChannelBuildRequest | null}
 */
export function channelBuildRequest(env = process.env) {
  if (!env._HERMES_CHANNEL_REQUEST_JSON) return null
  const value = JSON.parse(env._HERMES_CHANNEL_REQUEST_JSON)
  if (env.HERMES_DESKTOP_VARIANT !== 'bundled') throw new Error('Channel builds support only bundled packaging')
  if (env.HERMES_BUILD_COMMIT || env.HERMES_PAYLOAD_TAG) throw new Error('Channel request conflicts with commit or tag identity')
  // The bundled toolchain already supplies Python. Reuse the authoritative
  // validator rather than maintaining a third protocol decoder for packaging.
  const validator = [
    'import sys',
    'sys.path.insert(0, sys.argv[1])',
    'from hermes_cli.release_channels import decode_json',
    'from scripts.bundles.desktop_prepare import validate_channel_request',
    'validate_channel_request(decode_json(sys.stdin.buffer.read()))'
  ].join('; ')
  const python = env.HERMES_PYTHON || 'python'
  const admitted = JSON.stringify([python, env._HERMES_CHANNEL_REQUEST_JSON])
  if (!admittedChannelRequests.has(admitted)) {
    execFileSync(python, ['-I', '-S', '-c', validator, path.resolve(import.meta.dirname, '..')], {
      env, input: env._HERMES_CHANNEL_REQUEST_JSON, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'], timeout: 30_000
    })
    admittedChannelRequests.add(admitted)
  }
  if (env.HERMES_PAYLOAD_VERSION && env.HERMES_PAYLOAD_VERSION !== value.version) throw new Error('Channel package version conflicts with prepared request')
  Object.freeze(value.identity)
  Object.freeze(value.bundleEnv)
  return Object.freeze(value)
}


// The out-of-store MSIX publisher — the ATS signing cert subject, which is
// what Windows compares against the package manifest publisher at install.
// Mirrored from electron-builder.config.cjs so the .appinstaller and the
// manifest can never drift.
export const OUT_OF_STORE_PUBLISHER =
  'CN=Nous Research Inc., O=Nous Research Inc., L=Austin, S=Texas, C=US'

// Content-Type for MSIX / App Installer artifacts. Without the right MIME the
// browser cannot hand a clicked .appinstaller / .msixbundle to the OS App
// Installer (it would download as octet-stream instead). Everything else
// stays octet-stream (R2's default) unchanged. Keys match by filename suffix,
// case-insensitively.
const CONTENT_TYPES = require('./release-content-types.json')

/**
 * The Content-Type to store for a staged release artifact, if any.
 *
 * Keys starting with '.' (or containing one, like 'release.gpg') match by
 * filename suffix. Extensionless keys (inrelease/release/packages — the apt
 * repo metadata) match by exact basename only, so 'foo-release' or
 * 'xrelease' never collide with the apt 'Release' file.
 * @param {string} filename
 * @returns {string | undefined}
 */
export function contentTypeFor(filename) {
  const lower = String(filename).toLowerCase()
  const base = lower.slice(lower.lastIndexOf('/') + 1)
  for (const [key, mime] of Object.entries(CONTENT_TYPES)) {
    if (key.includes('.')) {
      if (lower.endsWith(key)) return mime
    } else if (base === key) {
      return mime
    }
  }
  return undefined
}

const VERSION_CORE = '(?:0|[1-9]\\d{0,2})\\.(?:0|[1-9]\\d*)\\.(?:0|[1-9]\\d*)'
// canary.<stamp>-v<stable> (hermes_cli/update_channel.py _CANARY_TAG_RE): group 1 is the stamp,
// group 2 the stable core. A canary's version is <stable>+canary.<stamp> (releaseVersion).
export const CANARY_TAG_RE = new RegExp(`^canary\\.(20\\d{6}T\\d{6}Z)-v(${VERSION_CORE})$`)
// commit.<stamp>-v<core> (update_channel._COMMIT_TAG_RE): a commit build's claim tag, same groups.
export const COMMIT_TAG_RE = new RegExp(`^commit\\.(20\\d{6}T\\d{6}Z)-v(${VERSION_CORE})$`)
export const STABLE_TAG_RE = new RegExp(`^v${VERSION_CORE}$`)

/** The version a release identity tag carries (update_channel.release_version): X.Y.Z, or
 * X.Y.Z+canary.<stamp> / X.Y.Z+commit.<stamp>. Never strip a leading `v`: canary and commit tags
 * start with their kind.
 * @param {string} tag @returns {string | null}
 */
export function releaseVersion(tag) {
  const value = String(tag || '')
  if (STABLE_TAG_RE.test(value)) return value.slice(1)
  const canary = CANARY_TAG_RE.exec(value)
  if (canary) return `${canary[2]}+canary.${canary[1]}`
  const commit = COMMIT_TAG_RE.exec(value)
  return commit ? `${commit[2]}+commit.${commit[1]}` : null
}

/** releaseVersion for a tag already admitted as a release tag; throws on anything else.
 * @param {string} tag @returns {string}
 */
export function requireReleaseVersion(tag) {
  const version = releaseVersion(tag)
  if (version === null) throw new Error(`Invalid release tag: ${tag}`)
  return version
}

/** Filename-safe version token for release artifacts and R2 object keys
 * (hermes_cli/update_channel.py artifact_version): replaces SemVer `+` with `_`
 * while app metadata and update feeds keep the SemVer `+` version intact.
 * @param {string} version @returns {string}
 */
export function artifactFileVersion(version) {
  return String(version || '').replace(/\+/g, '_')
}

/**
 * @param {string} stamp YYYYMMDDTHHMMSSZ
 * @returns {number} epoch seconds
 */
function stampToEpoch(stamp) {
  const compact = stamp.replace('T', '').replace(/Z$/, '')
  const parts = /^(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?$/.exec(compact)
  if (!parts) return 0
  const [, y, mo, d, h, mi, s] = parts
  return Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h ?? 0), Number(mi ?? 0), Number(s ?? 0)) / 1000
}

/** Store reserves revision for itself. Keep its package sequence separate
 * from the app's displayed semver and the sideload update sequence.
 * Calendar fields retain second precision without an epoch offset.
 * @param {number} epochSeconds immutable release time in UTC
 * @returns {string}
 */
export function storePackageVersionAt(epochSeconds) {
  const date = new Date(epochSeconds * 1000)
  const year = date.getUTCFullYear()
  if (!Number.isInteger(epochSeconds) || !Number.isFinite(date.getTime()) || year < 1000 || year > 65535) {
    throw new Error('Store package version needs a valid immutable release timestamp')
  }
  const hourOfYear = Math.floor((date.getTime() - Date.UTC(year, 0, 1)) / 3_600_000)
  const secondOfHour = date.getUTCMinutes() * 60 + date.getUTCSeconds()
  return `${year}.${hourOfYear}.${secondOfHour}.0`
}

/** Canary package quad: ``yy.mmdd.hh.mmss`` in UTC.
 * @param {number} epochSeconds immutable build time in UTC
 * @returns {string}
 */
export function canaryPackageVersionAt(epochSeconds) {
  const date = new Date(epochSeconds * 1000)
  if (!Number.isInteger(epochSeconds) || !Number.isFinite(date.getTime())) {
    throw new Error('Canary package version needs a valid immutable build timestamp')
  }
  const yy = date.getUTCFullYear() % 100
  const mmdd = (date.getUTCMonth() + 1) * 100 + date.getUTCDate()
  const hh = date.getUTCHours()
  const mmss = date.getUTCMinutes() * 100 + date.getUTCSeconds()
  return `${yy}.${mmdd}.${hh}.${mmss}`
}

/** The native quad for a release.

Stable Store packages retain ``year.hourOfYear.secondOfHour.0``. Canary uses
``yy.mmdd.hh.mmss`` so its four numeric fields show the UTC build time directly
while remaining monotonic across month boundaries.
@param {string} ref the release ref whose native package is being stamped
@param {number} epochSeconds the build time, UTC
@returns {string}
*/
export function nativeQuad(ref, epochSeconds) {
  // A commit build's claim carries its build time exactly as a canary's does.
  if (CANARY_TAG_RE.test(ref) || COMMIT_TAG_RE.test(ref)) return canaryPackageVersionAt(epochSeconds)
  if (STABLE_TAG_RE.test(ref)) return storePackageVersionAt(epochSeconds)
  throw new Error('Native package version requires a current release tag')
}

/** The build time of a release tag: the stamp embedded in a canary tag, or
 * the tag's own creation time for a stable tag.
 * @param {string} tag @param {string} gitRoot @returns {number} epoch seconds
 */
function releaseEpoch(tag, gitRoot) {
  const canary = CANARY_TAG_RE.exec(tag) || COMMIT_TAG_RE.exec(tag)
  if (canary) {
    const stamp = canary[1]
    const epoch = stampToEpoch(stamp)
    const compact = new Date(epoch * 1000).toISOString().replace(/[-:T]/g, '').replace(/\.000Z$/, '')
    const expected = `${compact.slice(0, 8)}T${compact.slice(8)}Z`
    if (expected !== stamp) throw new Error('Invalid canary calendar timestamp')
    const supplied = process.env.HERMES_RELEASE_EPOCH
    if (supplied !== undefined && Number(supplied) !== epoch) throw new Error('Canary release epoch differs from its tag')
    return epoch
  }
  const supplied = process.env.HERMES_RELEASE_EPOCH
  if (supplied !== undefined) {
    if (!/^\d+$/.test(supplied)) throw new Error('Invalid immutable release epoch')
    return Number(supplied)
  }
  const claim = process.env.RELEASE_CLAIM_TAG
  // Attempt refs read `rc.<N>-vX.Y.Z` (scripts/releases/versioning.py::parse_attempt_ref).
  if (claim && !new RegExp(`^rc\\.[1-9]\\d*-${tag.replaceAll('.', '\\.')}$`).test(claim)) throw new Error('Stable claim tag differs from its payload tag')
  const claimObject = process.env.RELEASE_CLAIM_OBJECT
  let timestamp
  let timestampTag = tag
  if (claim) {
    timestampTag = claim
    if (!/^[a-f0-9]{40}$/.test(claimObject || '')) throw new Error('Stable claim object is missing')
    const actual = execFileSync('git', ['rev-parse', `refs/tags/${claim}`], { cwd: gitRoot, encoding: 'utf8' }).trim()
    if (actual !== claimObject) throw new Error('Stable claim object differs from its tag')
    const metadata = execFileSync('git', ['cat-file', '-p', claimObject], { cwd: gitRoot, encoding: 'utf8' })
    timestamp = /^tagger .* (\d+) [+-]\d{4}$/m.exec(metadata)?.[1]
  } else {
    timestamp = execFileSync('git', ['for-each-ref', '--format=%(creatordate:unix)', `refs/tags/${tag}`], {
      cwd: gitRoot, encoding: 'utf8'
    }).trim()
  }
  if (!/^\d+$/.test(timestamp || '')) throw new Error(`No immutable release timestamp for ${timestampTag}`)
  return Number(timestamp)
}

/** The Store package version: the Store reserves revision zero, so every Store package uses the
 * stable ``year.hourOfYear.secondOfHour.0`` scheme of its build time. A canary's Store bundle is
 * built and staged to prove its packaging but never submitted; it still carries a Store-valid quad.
 * @param {string} tag @param {string} gitRoot */
export function storePackageVersion(tag, gitRoot) {
  if (!CANARY_TAG_RE.test(tag) && !STABLE_TAG_RE.test(tag)) throw new Error('A Store build requires an exact release tag')
  return storePackageVersionAt(releaseEpoch(tag, gitRoot))
}

/** The custom template controls package identity, not executable VERSIONINFO.
 * @param {string} template @param {string} version
 */
export function storeManifestTemplate(template, version) {
  if (!/^[1-9]\d*\.\d+\.\d+\.0$/.test(version) || version.split('.').some(part => Number(part) > 65535)) {
    throw new Error('Store package version must have a nonzero major, 16-bit fields and zero revision')
  }
  return nativeManifestTemplate(template, version)
}

/** @param {string} template @param {string} version */
export function nativeManifestTemplate(template, version) {
  if (!/^[1-9]\d*\.\d+\.\d+\.\d+$/.test(version) || version.split('.').some(part => Number(part) > 65535)) {
    throw new Error('Native package version must contain four 16-bit numeric fields')
  }
  if (template.split('${version}').length !== 2) throw new Error('MSIX template must contain exactly one version macro')
  return template.replace('${version}', version)
}

const UAP13_XMLNS = 'http://schemas.microsoft.com/appx/manifest/uap/windows10/13'
export const EMBEDDED_APPINSTALLER_PATH = 'app\\resources\\Update.appinstaller'

/**
 * Resolve the authoritative sideload Windows App Installer feed for uap13:AutoUpdate.
 * Strictly returns null for Store, commit, dev/local (no release tag or no HTTPS
 * R2 base), and unqualified channelRequest builds so only official stable/canary sideload
 * release packages embed AutoUpdate. Light has a feed on canary only.
 *
 * @param {{ tag?: string, store?: boolean, light?: boolean, channelRequest?: unknown, publicUrl?: string | null, variant?: string }} params
 * @returns {{ channel: 'stable' | 'canary', publicBase: string } | null}
 */
export function sideloadAutoUpdateFeed({ tag, store, light, channelRequest, publicUrl, variant }) {
  if (store || channelRequest || variant !== (light ? 'light' : 'bundled')) return null
  const value = String(tag || '')
  /** @type {'stable' | 'canary' | null} */
  let channel = null
  if (STABLE_TAG_RE.test(value) && !light) channel = 'stable'
  else if (CANARY_TAG_RE.test(value)) channel = 'canary'
  else return null

  const base = String(publicUrl || '').trim().replace(/\/+$/, '')
  if (!/^https:\/\/[^/\s]+/i.test(base)) return null
  return { channel, publicBase: base }
}

/** The universal bundle stage-msixbundle.mjs builds and the release archive keys.
 * @param {string} name
 * @param {string} version
 */
export function msixBundleName(name, version) {
  return `${name}-${version}-win.msixbundle`
}

/**
 * Inject uap13:AutoUpdate into a sideload MSIX manifest template (inside <Properties>)
 * and declare uap13 in <Package> + IgnorableNamespaces. The closing </Properties> line
 * that is checked is the one written to, so a template it cannot place the element in
 * is refused, never shipped without it.
 *
 * @param {string} xml
 */
export function embedAutoUpdateManifest(xml) {
  const closing = /^([ \t]*)<\/Properties>/m
  if (!closing.test(xml)) throw new Error('MSIX manifest has no </Properties> line to insert uap13:AutoUpdate before')
  if (!/IgnorableNamespaces="[^"]*"/.test(xml)) throw new Error('MSIX manifest missing IgnorableNamespaces')
  let out = xml
  if (!out.includes(`xmlns:uap13="${UAP13_XMLNS}"`)) {
    out = out.replace(
      /(IgnorableNamespaces="[^"]*")/,
      `xmlns:uap13="${UAP13_XMLNS}"\n   $1`
    )
  }
  out = out.replace(/IgnorableNamespaces="([^"]*)"/, (_, list) => {
    const tokens = list.split(/\s+/).filter(Boolean)
    if (!tokens.includes('uap13')) tokens.push('uap13')
    return `IgnorableNamespaces="${tokens.join(' ')}"`
  })
  return out.replace(closing, (_, indent) =>
    `${indent}  <uap13:AutoUpdate>\n${indent}    <uap13:AppInstaller File="${EMBEDDED_APPINSTALLER_PATH}" />\n${indent}  </uap13:AutoUpdate>\n${indent}</Properties>`)
}

/**
 * Write the Update.appinstaller a sideload MSIX embeds through the one App Installer writer
 * (scripts.bundles.release_artifacts.write_embedded_appinstaller), which also owns the feed
 * and bundle URLs promotion publishes. The bundled toolchain supplies Python, as for
 * channelBuildRequest.
 *
 * @param {string} out
 * @param {{ tag: string, archive: string, bundle: string, identity: string, publisher: string, version: string, publicBase: string, light: boolean }} facts
 * @param {NodeJS.ProcessEnv} [env]
 */
export function writeEmbeddedAppInstaller(out, { tag, archive, bundle, identity, publisher, version, publicBase, light }, env = process.env) {
  const writer = [
    'import json, sys',
    'from pathlib import Path',
    'sys.path.insert(0, sys.argv[1])',
    'from scripts.bundles.release_artifacts import write_embedded_appinstaller',
    'write_embedded_appinstaller(Path(sys.argv[2]), **json.loads(sys.stdin.read()))'
  ].join('; ')
  const facts = { tag, archive, bundle, identity, publisher, version, public_base: publicBase, light }
  execFileSync(env.HERMES_PYTHON || 'python', ['-I', '-S', '-c', writer, path.resolve(import.meta.dirname, '..'), out], {
    env, input: JSON.stringify(facts), encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'], timeout: 30_000
  })
}

/** MsixTarget derives its quad from app semver even when shortVersion is set.
 * Bake the admitted quad into the already staged nonstable template instead.
 * @param {string} desktopDir
 * @param {import('../apps/desktop/electron/install-stamp.js').ChannelBuildRequest} request
 */
export function stageChannelManifest(desktopDir, request) {
  const file = path.join(desktopDir, 'build/msix-manifest.xml')
  const template = fs.readFileSync(path.join(desktopDir, 'assets/msix-manifest.xml'), 'utf8')
  const payload = JSON.parse(fs.readFileSync(path.join(desktopDir, 'build/agent-payload/manifest.json'), 'utf8'))
  const { appExecutionAliasApplications, appendGuiAliasApplications } = require(path.join(desktopDir, 'scripts/before-build.mjs'))
  const applications = appExecutionAliasApplications(payload.launchers, request.identity)
  if (template.split('${version}').length !== 2) throw new Error('Channel MSIX template must have one version macro')
  const withCli = template.replace('${version}', request.windowsVersion)
    .replace('</Applications>', `${applications}\n  </Applications>`)
  fs.writeFileSync(file, appendGuiAliasApplications(withCli, payload.guiLaunchers || [], request.identity), 'utf8')
  // The legacy hook emits one multi-alias extension when artifact/app names agree.
  // Channels always use separate applications for distinct CLI entrypoints.
  const extensions = path.join(desktopDir, 'build/msix-extensions.xml')
  const xml = fs.readFileSync(extensions, 'utf8')
  fs.writeFileSync(extensions, xml.replace(/<uap5:Extension\b[^>]*Category="windows\.appExecutionAlias"[^>]*>[\s\S]*?<\/uap5:Extension>/g, ''), 'utf8')
}

/**
 * Resolve the app identity for a desktop build from the app dir: the product
 * identity + package version. Pure-ish (reads product-identity.cjs and
 * package.json from the app dir) so callers on any runner can derive the
 * exact feed filename/identity without duplicating the derivation.
 *
 * @param {string} desktopDir absolute apps/desktop path
 * @param {string} [tag] the release tag (defaults to HERMES_PAYLOAD_TAG)
 * @returns {{ identity: object, version: string, name: string, fileVersion: string }}
 */
export function appIdentity(desktopDir, tag = process.env.HERMES_PAYLOAD_TAG || '') {
  const identity = require(path.join(desktopDir, 'product-identity.cjs'))
  const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, 'package.json'), 'utf8'))
  const repoRoot = path.resolve(desktopDir, '..', '..')
  const request = channelBuildRequest()
  if (request) {
    if (tag) throw new Error('Channel builds must not select a release tag')
    return { identity, version: request.windowsVersion, fileVersion: request.version, name: identity.artifactNamePascal }
  }
  // Commit artifacts retain app semver but do not advance an update channel. A commit build that
  // runs the release pipeline carries its claim tag (commit.<stamp>-vX.Y.Z) and is versioned from
  // it below, exactly like a canary; a tagless commit build keeps X.Y.Z.
  if (process.env.HERMES_BUILD_COMMIT && !(tag && COMMIT_TAG_RE.test(String(tag)))) {
    if (tag) throw new Error('Commit-only builds must not set HERMES_PAYLOAD_TAG')
    const commit = process.env.HERMES_BUILD_COMMIT
    if (!/^[a-f0-9]{40}$/.test(commit)) throw new Error('Commit builds require an exact full SHA')
    const version = String(process.env.HERMES_PAYLOAD_VERSION || '')
    if (!/^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/.test(version)
        || version.split('.').some(part => Number(part) > 65535)) {
      throw new Error('Commit builds require HERMES_PAYLOAD_VERSION=X.Y.Z with 16-bit fields')
    }
    if (identity.store) throw new Error('Store packaging requires a stable release tag')
    return { identity, version: `${version}.0`, fileVersion: version, name: identity.artifactNamePascal }
  }
  if (identity.store) {
    return { identity, version: storePackageVersion(String(tag), repoRoot),
      fileVersion: artifactFileVersion(requireReleaseVersion(String(tag))), name: identity.artifactNamePascal }
  }
  if (COMMIT_TAG_RE.test(String(tag)) && !process.env.HERMES_BUILD_COMMIT) {
    throw new Error('A commit build tag requires HERMES_BUILD_COMMIT (the commit identity)')
  }
  if (CANARY_TAG_RE.test(String(tag)) || COMMIT_TAG_RE.test(String(tag)) || (tag && STABLE_TAG_RE.test(tag))) {
    return {
      identity,
      version: nativeQuad(String(tag), releaseEpoch(String(tag), repoRoot)),
      fileVersion: artifactFileVersion(requireReleaseVersion(String(tag))),
      name: identity.artifactNamePascal,
    }
  }
  if (tag) throw new Error(`Invalid release tag: ${tag}`)
  // Release builds override Electron's version without rewriting package.json.
  const version = pkg.version
  return {
    identity,
    version: `${version}.0`,
    fileVersion: version,
    name: identity.artifactNamePascal,
  }
}
