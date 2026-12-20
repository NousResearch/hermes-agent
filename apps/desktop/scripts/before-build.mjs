/**
 * Desktop bundles ship precompiled renderer assets. Returning false here tells
 * electron-builder to skip the node_modules collector/install step, which
 * avoids workspace dependency graph explosions and keeps packaging
 * deterministic across environments.
 *
 * Payload assembly belongs to scripts/bundles. This hook never creates it.
 *
 * Also stages the MSIX build-time assets (the build/appx icon set and the
 * build/msix-extensions.xml fragment the config points customExtensionsPath
 * at). These MUST happen here, in the hook electron-builder calls at build
 * time — not in electron-builder.config.cjs at require time, or every
 * typecheck/test import of the config would write files.
 */
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { createRequire } from 'node:module'
import {
  appIdentity,
  channelBuildRequest,
  embedAutoUpdateManifest,
  msixBundleName,
  nativeManifestTemplate,
  OUT_OF_STORE_PUBLISHER,
  sideloadAutoUpdateFeed,
  storeManifestTemplate,
  writeEmbeddedAppInstaller
} from '../../../scripts/msix-shared.mjs'


const require = createRequire(import.meta.url)
const {
  light,
  store,
  displayName,
  appNamePascal,
  artifactNamePascal
} = require('../product-identity.cjs')

/** @param {{ platform?: { nodeName: string }, arch?: string }} [context] */
export default async function beforeBuild(context) {
  const desktop = path.join(import.meta.dirname, '..')
  if (light && context?.platform?.nodeName === 'win32') assertLightGit(desktop, `win32-${context.arch}`)
  stageMsixAssets()
  writeMsixExtensions()
  if (store) stageStoreManifest(desktop, process.env.HERMES_PAYLOAD_TAG)
  else if (process.env.HERMES_PAYLOAD_TAG) {
    stageReleaseManifest(desktop, process.env.HERMES_PAYLOAD_TAG)
  } else {
    fs.rmSync(path.join(desktop, 'build/Update.appinstaller'), { force: true })
  }

  return false
}

/**
 * electron-builder only warns about a missing resource, which would ship a Light that cannot run commands.
 * @param {string} desktop @param {string} target
 */
export function assertLightGit(desktop, target) {
  const file = path.join(desktop, 'build', 'portable-git.sfx')
  const { sha256 } = JSON.parse(fs.readFileSync(path.join(desktop, '../../pm/lock.json'), 'utf8')).packages.git.artifacts[target]
  if (!fs.existsSync(file) || createHash('sha256').update(fs.readFileSync(file)).digest('hex') !== sha256) {
    throw new Error(`${file} is not the pinned Git for ${target}. Build Light with scripts/bundles/desktop.py --variant light`)
  }
}

function stageMsixAssets() {
  const desktop = path.join(import.meta.dirname, '..')
  const sourceDir = path.join(desktop, 'assets', 'appx')
  const stageDir = path.join(desktop, 'build', 'appx')
  // Every generated logo goes in: the qualified siblings (*.scale-N,
  // *.targetsize-N_altform-*) are what make Windows draw an exact bitmap per
  // taskbar/Start slot instead of upscaling the 44px base, and app-builder-lib
  // only runs makepri when it sees them staged.
  const names = fs.readdirSync(sourceDir).filter((name) => name.endsWith('.png'))
  for (const required of ['Square44x44Logo.png', 'Square150x150Logo.png', 'StoreLogo.png', 'Wide310x150Logo.png']) {
    if (!names.includes(required)) {
      throw new Error(`missing MSIX asset ${path.join(sourceDir, required)}`)
    }
  }

  fs.mkdirSync(stageDir, { recursive: true })
  for (const name of names) {
    fs.copyFileSync(path.join(sourceDir, name), path.join(stageDir, name))
  }
}

export function shipsAgentPayload(env = process.env) {
  return ['bundled', 'store'].includes(env.HERMES_DESKTOP_VARIANT || '')
}

export function readGuiLaunchers(desktop) {
  const manifest = path.join(desktop, 'build', 'agent-payload', 'manifest.json')
  if (!fs.existsSync(manifest)) return []
  const data = JSON.parse(fs.readFileSync(manifest, 'utf8'))
  return Array.isArray(data.guiLaunchers) ? data.guiLaunchers : []
}

export function appendGuiAliasApplications(template, guiLaunchers, identity) {
  if (!Array.isArray(guiLaunchers) || guiLaunchers.length === 0) return template
  const firstId = `Id="${xmlAttribute(identity.appNamePascal)}Gw0"`
  if (template.includes(firstId)) return template
  const applications = appExecutionAliasApplications(guiLaunchers, identity, {
    idSuffix: 'Gw',
    descriptionSuffix: 'Gateway'
  })
  return template.replace('</Applications>', `${applications}\n  </Applications>`)
}

export function stageStoreManifest(desktop, tag) {
  const { identity, version } = appIdentity(desktop, tag)
  const template = appendGuiAliasApplications(
    fs.readFileSync(path.join(desktop, 'assets/msix-manifest.xml'), 'utf8'),
    readGuiLaunchers(desktop),
    identity
  )
  const output = path.join(desktop, 'build/store-msix-manifest.xml')
  fs.mkdirSync(path.dirname(output), { recursive: true })
  fs.rmSync(path.join(desktop, 'build/Update.appinstaller'), { force: true })
  fs.writeFileSync(output, storeManifestTemplate(template, version), 'utf8')
  return output
}

export function stageReleaseManifest(desktop, tag, env = process.env) {
  const generated = path.join(desktop, 'build/msix-manifest.xml')
  const embeddedAi = path.join(desktop, 'build/Update.appinstaller')
  const { identity, version, name } = appIdentity(desktop, tag)
  const source = identity.appNamePascal === identity.artifactNamePascal || !fs.existsSync(generated)
    ? path.join(desktop, 'assets/msix-manifest.xml')
    : generated
  const template = appendGuiAliasApplications(
    fs.readFileSync(source, 'utf8'),
    shipsAgentPayload(env) && !identity.light ? readGuiLaunchers(desktop) : [],
    identity
  )
  let xml = nativeManifestTemplate(template, version)
  const feed = sideloadAutoUpdateFeed({
    tag,
    store: identity.store,
    light: identity.light,
    channelRequest: env._HERMES_CHANNEL_REQUEST_JSON ? channelBuildRequest(env) : null,
    publicUrl: env.CLOUDFLARE_R2_PUBLIC_URL,
    variant: env.HERMES_DESKTOP_VARIANT || ''
  })
  fs.mkdirSync(path.dirname(generated), { recursive: true })
  if (feed) {
    xml = embedAutoUpdateManifest(xml)
    // The archive the bundle is staged under, as the workflow's handoff stage resolves it.
    writeEmbeddedAppInstaller(embeddedAi, {
      tag,
      archive: env.HERMES_ARCHIVE_TAG || tag,
      bundle: msixBundleName(name, version),
      identity: identity.msixAppIdWithOrg,
      publisher: OUT_OF_STORE_PUBLISHER,
      version,
      publicBase: feed.publicBase,
      light: identity.light
    }, env)
  } else {
    fs.rmSync(embeddedAi, { force: true })
  }
  fs.writeFileSync(generated, xml, 'utf8')
  return generated
}

function writeMsixExtensions() {
  const desktop = path.join(import.meta.dirname, '..')
  const output = path.join('build', 'msix-extensions.xml')
  const file = path.join(desktop, output)
  const manifest = path.join(desktop, 'build', 'agent-payload', 'manifest.json')
  const bundled = shipsAgentPayload(process.env)
  const payload = bundled ? JSON.parse(fs.readFileSync(manifest, 'utf8')) : null
  const launchers = payload ? payload.launchers : []
  const guiLaunchers = payload && Array.isArray(payload.guiLaunchers) ? payload.guiLaunchers : []
  if (!Array.isArray(launchers)) throw new Error('Bundled payload has no declared launchers')
  const nonstable = appNamePascal !== artifactNamePascal
  const aliases = nonstable ? '' : appExecutionAliasExtensions(launchers)
  if (nonstable || (bundled && !store)) {
    const template = fs.readFileSync(path.join(desktop, 'assets/msix-manifest.xml'), 'utf8')
    let xml = nonstable
      ? template.replace('</Applications>', `${appExecutionAliasApplications(launchers, { appNamePascal, displayName })}\n  </Applications>`)
      : template
    xml = appendGuiAliasApplications(xml, guiLaunchers, { appNamePascal, displayName })
    fs.mkdirSync(path.join(desktop, 'build'), { recursive: true })
    fs.writeFileSync(path.join(desktop, 'build/msix-manifest.xml'), xml)
  }
  // The uap3:AppExtension fragment that registers the app as a Windows
  // Copilot hardware key provider. The press activates hermes://copilot-key/start.
  //
  // Content rules (violations are an opaque makeappx 0x80080204):
  //   * xmlns:uap3 rides on the fragment root — the stock manifest template
  //     declares no uap3 prefix. A/B-verified fine.
  //   * children of uap3:Properties are UNPREFIXED (xs:any content, per
  //     Microsoft's copilot-key-state sample).
  //   * Id caps at 39 chars (opaque makeappx maxLength violation otherwise) —
  //     it only discriminates within the package, so it stays a fixed short
  //     literal and DisplayName carries the variant name.
  const copilot = light
    ? ''
    : `<uap3:Extension
    xmlns:uap3="http://schemas.microsoft.com/appx/manifest/uap/windows10/3"
    Category="windows.appExtension">
  <uap3:AppExtension
      Name="com.microsoft.windows.copilotkeyprovider"
      Id="CopilotKeyProvider"
      DisplayName="${xmlAttribute(displayName)}"
      Description="Launch ${xmlAttribute(displayName)} with the Copilot key"
      PublicFolder="Public">
    <uap3:Properties>
      <SingleTap>hermes://copilot-key/start?state=Tap</SingleTap>
      <PressAndHoldStart>hermes://copilot-key/start?state=Down</PressAndHoldStart>
      <PressAndHoldStop>hermes://copilot-key/stop?state=Up</PressAndHoldStop>
    </uap3:Properties>
  </uap3:AppExtension>
</uap3:Extension>
${aliases}`

  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, copilot)
}

// The manifest fragments above are string templates; a display name or a
// payload-declared launcher stem carrying `&`, `<` or `"` would otherwise
// corrupt the XML makeappx reads (an opaque 0x80080204 at best, a different
// alias at worst).
/** @param {string} value */
export function xmlAttribute(value) {
  return String(value).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}

/**
 * One uap5:Extension carries the aliases declared by the payload.
 * Exported pure for tests.
 * @param {string[]} launchers exe stems under bin/
 */
export function appExecutionAliasApplications(launchers, identity, { idSuffix = 'Cli', descriptionSuffix = 'CLI' } = {}) {
  // Each distlib launcher has a different embedded Python entrypoint. A single
  // multi-alias extension executes only its first launcher (including for ACP).
  // Give each launcher its own hidden application, with one extension per app.
  return launchers.map((name, index) => {
    const executable = ['app', 'resources', 'agent-payload', 'bin', `${name}.exe`].join(String.fromCharCode(92))
    return `<Application Id="${xmlAttribute(identity.appNamePascal)}${xmlAttribute(idSuffix)}${index}" Executable="${xmlAttribute(executable)}" EntryPoint="Windows.FullTrustApplication">
      <uap:VisualElements DisplayName="${xmlAttribute(identity.displayName)}" Description="${xmlAttribute(identity.displayName)} ${xmlAttribute(descriptionSuffix)}"
        Square150x150Logo="assets\\Square150x150Logo.png" Square44x44Logo="assets\\Square44x44Logo.png"
        BackgroundColor="transparent" AppListEntry="none" />
      <Extensions>${appExecutionAliasExtensions([name])}</Extensions>
    </Application>`
  }).join('\n')
}

export function appExecutionAliasExtensions(launchers) {
  if (launchers.length === 0) return ''
  const bs = String.fromCharCode(92)
  const executable = (name) => ['app', 'resources', 'agent-payload', 'bin', `${name}.exe`].join(bs)
  // One windows.appExecutionAlias extension per application. The Executable
  // attribute serves every alias in that extension. Separate distlib entrypoints
  // use separate hidden applications (validated with Windows SDK 26100).
  return `<uap5:Extension
    xmlns:uap5="http://schemas.microsoft.com/appx/manifest/uap/windows10/5"
    Category="windows.appExecutionAlias"
    Executable="${xmlAttribute(executable(launchers[0]))}"
    EntryPoint="Windows.FullTrustApplication">
  <uap5:AppExecutionAlias>
${launchers
  .map((name) => `    <uap5:ExecutionAlias Alias="${xmlAttribute(name)}.exe" />`)
  .join('\n')}
  </uap5:AppExecutionAlias>
</uap5:Extension>`
}
