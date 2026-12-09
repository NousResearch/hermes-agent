#!/usr/bin/env node
// Native Windows adapter: bundle x64 + arm64 MSIX packages and sign the
// envelope. Every mode stops at the artifact; CI stages it for native smoke
// before the separate release Python publisher can write an App Installer feed.
// Usage: node scripts/stage-msixbundle.mjs --tag vX.Y.Z --candidate
//        node scripts/stage-msixbundle.mjs --tag canary.YYYYMMDDTHHMMSSZ-vX.Y.Z
import { execFile as execFileCb, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs, promisify } from 'node:util'

const execFileAsyncDefault = promisify(execFileCb)

import {
  appIdentity,
  CANARY_TAG_RE,
  channelBuildRequest,
  COMMIT_TAG_RE,
  msixBundleName,
  requireReleaseVersion,
} from './msix-shared.mjs'
import { ensureWindowsBundleTools } from '../apps/desktop/scripts/windows-bundle-tools.mjs'


const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

function resolveInputMsix(releaseDir, name, arch, fileVersion, legacyFileVersion) {
  const canonical = path.join(releaseDir, `${name}-${fileVersion}-win-${arch}.msix`)
  if (fs.existsSync(canonical) || !legacyFileVersion || legacyFileVersion === fileVersion) {
    return canonical
  }
  const legacy = path.join(releaseDir, `${name}-${legacyFileVersion}-win-${arch}.msix`)
  return fs.existsSync(legacy) ? legacy : canonical
}

/**
 * Plan the universal + per-architecture out-of-store MSIX bundle outputs.
 *
 * The universal bundle uses the 4-part Windows version (`-win.msixbundle`, the
 * `<MainBundle>` feed target), while single-arch bundles use the release file
 * version (`-win-x64.msixbundle`, `-win-arm64.msixbundle`) matching direct
 * download naming. All three share the same 4-part `/bv` version, package
 * family, and publisher so in-place `.msixbundle -> .msixbundle` upgrades work.
 *
 * Controller-side commit claims (`commit.<stamp>-vX.Y.Z`) may assemble per-arch
 * `.msix` packages produced by pre-`_` commits that still carry `+commit.`, so
 * `tag` unlocks a `+` input fallback strictly for commit claims while keeping
 * canary/stable inputs strict and all newly emitted `.msixbundle` outputs on `_`.
 *
 * @param {{ releaseDir: string, name: string, version: string, fileVersion: string, tag?: string }} params
 */
export function buildBundlePlan({ releaseDir, name, version, fileVersion, tag = '' }) {
  const legacyFileVersion = COMMIT_TAG_RE.test(String(tag || '')) ? requireReleaseVersion(String(tag)) : null
  const x64 = resolveInputMsix(releaseDir, name, 'x64', fileVersion, legacyFileVersion)
  const arm64 = resolveInputMsix(releaseDir, name, 'arm64', fileVersion, legacyFileVersion)
  return [
    {
      out: path.join(releaseDir, msixBundleName(name, version)),
      inputs: [x64, arm64],
      stagingDir: path.join(releaseDir, '__bundle-staging-universal'),
    },
    {
      out: path.join(releaseDir, `${name}-${fileVersion}-win-x64.msixbundle`),
      inputs: [x64],
      stagingDir: path.join(releaseDir, '__bundle-staging-x64'),
    },
    {
      out: path.join(releaseDir, `${name}-${fileVersion}-win-arm64.msixbundle`),
      inputs: [arm64],
      stagingDir: path.join(releaseDir, '__bundle-staging-arm64'),
    },
  ]
}

function stageFile(src, dst) {
  try {
    fs.linkSync(src, dst)
  } catch {
    fs.copyFileSync(src, dst)
  }
}

function signBundle({ bundle, signtool, dlib, metaPath, signEnv, execFile }) {
  // MSIX/appx packages REQUIRE a timestamp — signtool silently exits 3 on
  // a .msixbundle sign without /tr (untimestamped appx is invalid). And
  // the /tr URL must be one the ATS dlib can speak: the dlib handles the
  // RFC3161 exchange itself (@url: form) and cannot parse a third-party
  // server's response ("no content extracted" with digicert). The only
  // known-working timestamp server for the dlib is Microsoft's own
  // timestamp.acs.microsoft.com (electron-builder's default, and what the
  // build legs' .msix sign uses). acs is intermittently flaky, so retry
  // the whole sign — a retried sign beats a failed bundle, and signtool
  // replaces the signature on re-sign so a retry is safe.
  const sign = () =>
    execFile(signtool, [
      'sign', '/fd', 'SHA256', '/td', 'SHA256', '/tr', 'http://timestamp.acs.microsoft.com',
      '/dlib', dlib, '/dmdf', metaPath, bundle,
    ], { stdio: 'inherit', env: signEnv })
  let attempt = 0
  for (;;) {
    try {
      sign()
      break
    } catch (err) {
      attempt += 1
      if (attempt >= 3) throw err
      console.warn(`[stage-msixbundle] sign attempt ${attempt} failed for ${path.basename(bundle)}, retrying…`)
    }
  }
  execFile(signtool, ['verify', '/pa', bundle], { stdio: 'inherit' })
}

async function runProcessAsync(execFile, command, args, options) {
  const result = await execFile(command, args, options)
  if (result?.stdout) process.stdout.write(result.stdout)
  if (result?.stderr) process.stderr.write(result.stderr)
}

async function signBundleAsync({ bundle, signtool, dlib, metaPath, signEnv, execFile }) {
  const sign = () =>
    runProcessAsync(execFile, signtool, [
      'sign', '/fd', 'SHA256', '/td', 'SHA256', '/tr', 'http://timestamp.acs.microsoft.com',
      '/dlib', dlib, '/dmdf', metaPath, bundle,
    ], { env: signEnv, maxBuffer: 16 * 1024 * 1024 })
  let attempt = 0
  for (;;) {
    try {
      await sign()
      break
    } catch (err) {
      attempt += 1
      if (attempt >= 3) throw err
      console.warn(`[stage-msixbundle] sign attempt ${attempt} failed for ${path.basename(bundle)}, retrying…`)
    }
  }
  await runProcessAsync(execFile, signtool, ['verify', '/pa', bundle], { env: signEnv, maxBuffer: 16 * 1024 * 1024 })
}

/**
 * Assemble and optionally sign every planned .msixbundle concurrently from
 * isolated staging directories (Store-*.msix must never ride inside out-of-store bundles).
 */
export async function stageAndSignBundlesAsync({
  plan,
  version,
  makeappx,
  signtool,
  dlib,
  metaPath,
  signing,
  signEnv = process.env,
  execFile = execFileAsyncDefault,
}) {
  const uniqueInputs = [...new Set(plan.flatMap(spec => spec.inputs))]
  const missing = uniqueInputs.filter(file => !fs.existsSync(file))
  if (missing.length > 0) {
    throw new Error(`[stage-msixbundle] need both per-arch msix to bundle, missing:\n  ${missing.join('\n  ')}`)
  }

  return Promise.all(plan.map(async spec => {
    fs.rmSync(spec.stagingDir, { recursive: true, force: true })
    fs.mkdirSync(spec.stagingDir, { recursive: true })
    try {
      for (const input of spec.inputs) {
        stageFile(input, path.join(spec.stagingDir, path.basename(input)))
      }
      if (fs.existsSync(spec.out)) fs.rmSync(spec.out, { force: true })
      await runProcessAsync(
        execFile,
        makeappx,
        ['bundle', '/o', '/bv', version, '/d', spec.stagingDir, '/p', spec.out],
        { env: signEnv, maxBuffer: 16 * 1024 * 1024 },
      )
    } finally {
      fs.rmSync(spec.stagingDir, { recursive: true, force: true })
    }
    if (signing) {
      await signBundleAsync({ bundle: spec.out, signtool, dlib, metaPath, signEnv, execFile })
    }
    return spec.out
  }))
}

/**
 * Assemble and optionally sign every planned .msixbundle from isolated staging
 * directories (Store-*.msix must never ride inside out-of-store bundles).
 */
export function stageAndSignBundles({
  plan,
  version,
  makeappx,
  signtool,
  dlib,
  metaPath,
  signing,
  signEnv = process.env,
  execFile = execFileSync,
}) {
  const uniqueInputs = [...new Set(plan.flatMap(spec => spec.inputs))]
  const missing = uniqueInputs.filter(file => !fs.existsSync(file))
  if (missing.length > 0) {
    throw new Error(`[stage-msixbundle] need both per-arch msix to bundle, missing:\n  ${missing.join('\n  ')}`)
  }

  const outputs = []
  for (const spec of plan) {
    fs.rmSync(spec.stagingDir, { recursive: true, force: true })
    fs.mkdirSync(spec.stagingDir, { recursive: true })
    try {
      for (const input of spec.inputs) {
        stageFile(input, path.join(spec.stagingDir, path.basename(input)))
      }
      if (fs.existsSync(spec.out)) fs.rmSync(spec.out, { force: true })
      execFile(makeappx, ['bundle', '/o', '/bv', version, '/d', spec.stagingDir, '/p', spec.out], { stdio: 'inherit' })
    } finally {
      fs.rmSync(spec.stagingDir, { recursive: true, force: true })
    }
    if (signing) {
      signBundle({ bundle: spec.out, signtool, dlib, metaPath, signEnv, execFile })
    }
    outputs.push(spec.out)
  }
  return outputs
}

async function main() {
  const { values } = parseArgs({ options: {
    tag: { type: 'string' }, commit: { type: 'string' }, version: { type: 'string' },
    variant: { type: 'string' }, 'no-upload': { type: 'boolean' }, candidate: { type: 'boolean' },
    'channel-request': { type: 'string' },
  } })
  const channelRequest = values['channel-request']
    ? channelBuildRequest({ ...process.env, HERMES_DESKTOP_VARIANT: values.variant || 'bundled',
      _HERMES_CHANNEL_REQUEST_JSON: fs.readFileSync(values['channel-request'], 'utf8') }) : null
  const tag = values.tag
  const commitBuild = values.commit || ''
  const commitVersion = values.version || ''
  const noUpload = values['no-upload'] === true
  const candidate = values.candidate === true
  const variant = values.variant || process.env.HERMES_DESKTOP_VARIANT || 'bundled'

  if (channelRequest && (tag || commitBuild || values.version || candidate || variant !== 'bundled'
      || process.env.HERMES_PAYLOAD_TAG || process.env.HERMES_BUILD_COMMIT)) {
    throw new Error('Channel requests cannot select tag, commit, Store or candidate inputs')
  }
  if (commitBuild && (tag || process.env.HERMES_PAYLOAD_TAG || candidate)) {
    throw new Error('Commit builds cannot select a release tag or candidate mode')
  }
  if (!commitBuild && !channelRequest && (values.version !== undefined || noUpload)) {
    throw new Error('--version and --no-upload require --commit')
  }

  // product-identity.cjs keys the app name off HERMES_DESKTOP_VARIANT — the
  // artifact filenames (HermesBundled-*-win-x64.msix) carry the bundled
  // identity, so the env var MUST match the variant or the msix lookup
  // fails. Set it before anything requires the identity.
  process.env.HERMES_DESKTOP_VARIANT = variant
  if (tag) process.env.HERMES_PAYLOAD_TAG = tag

  if (commitBuild) {
    if (!/^[a-f0-9]{40}$/.test(commitBuild)) {
      console.error('[stage-msixbundle] --commit must be an exact full 40-hex SHA')
      process.exit(1)
    }
    if (!/^\d+\.\d+\.\d+$/.test(commitVersion)) {
      console.error('[stage-msixbundle] --version=X.Y.Z is required with --commit (the target pyproject version)')
      process.exit(1)
    }
    if (!noUpload) {
      console.error('[stage-msixbundle] commit mode must pass --no-upload (commit builds never write a feed)')
      process.exit(1)
    }
    if (tag) {
      console.error('[stage-msixbundle] --commit and --tag are mutually exclusive')
      process.exit(1)
    }
    process.env.HERMES_BUILD_COMMIT = commitBuild
    process.env.HERMES_PAYLOAD_VERSION = commitVersion
  } else if (!tag && !channelRequest) {
    console.error('[stage-msixbundle] --tag=<vX.Y.Z> is required')
    process.exit(1)
  }
  if (!['bundled', 'light'].includes(variant)) {
    console.error(`[stage-msixbundle] --variant must be 'bundled' or 'light', got '${variant}'`)
    process.exit(1)
  }
  if (process.platform !== 'win32') {
    console.error('[stage-msixbundle] this job must run on a Windows runner (makeappx + signtool)')
    process.exit(1)
  }

  const canary = CANARY_TAG_RE.test(tag || '')
  if (!commitBuild && !channelRequest && !canary && !candidate) throw new Error('Stable bundles must use the staged stable-release workflow')

  const desktop = path.join(REPO_ROOT, 'apps', 'desktop')
  const releaseDir = path.join(desktop, 'release')
  const { version, name, fileVersion } = channelRequest
    ? { version: channelRequest.windowsVersion, name: channelRequest.identity.artifactNamePascal, fileVersion: channelRequest.version }
    : appIdentity(desktop, tag)

  const signing = Boolean(process.env.AZURE_SIGN_ENDPOINT && process.env.AZURE_SIGN_ACCOUNT && process.env.AZURE_SIGN_PROFILE)
  const { makeappx, signtool, dlib, dotnetRoot } = await ensureWindowsBundleTools({ signing })

  const plan = buildBundlePlan({ releaseDir, name, version, fileVersion, tag })
  const metaPath = path.join(releaseDir, 'msixbundle-sign.json')
  const signEnv = { ...process.env }
  if (signing) {
    fs.writeFileSync(metaPath, JSON.stringify({
      Endpoint: process.env.AZURE_SIGN_ENDPOINT,
      CodeSigningAccountName: process.env.AZURE_SIGN_ACCOUNT,
      CertificateProfileName: process.env.AZURE_SIGN_PROFILE,
    }))
    if (dotnetRoot) signEnv.DOTNET_ROOT = dotnetRoot
  } else {
    console.warn('[stage-msixbundle] AZURE_SIGN_* not set — bundles will be UNSIGNED')
  }

  const outputs = await stageAndSignBundlesAsync({
    plan,
    version,
    makeappx,
    signtool,
    dlib,
    metaPath,
    signing,
    signEnv,
  })

  // Local assembly may be unsigned. CI's native smoke requires a valid signature
  // on the receipt-bound download before any release publication can proceed.
  for (const out of outputs) {
    console.log(`[stage-msixbundle] bundle ready (no upload): ${out}`)
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main()
}
