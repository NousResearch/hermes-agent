import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { AppInfo, MacPackager, Packager, PublishManager } from 'app-builder-lib'
import { vi } from 'vitest'

import { createMacSigner } from './mac-sign.mjs'

export const IDENTITY_HASH = '0123456789ABCDEF0123456789ABCDEF01234567'
export const DMG_SUBMISSION_ID = '00000000-0000-4000-8000-000000000043'

export async function createBuilderFixture(
  roots,
  {
    keychainFile,
    platformOptions = { sign: () => {} },
    preStapleBytes = Buffer.from('udif-dmg-unsigned-payload-'.repeat(600))
  } = {}
) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-dmg-notarize-'))
  roots.push(root)
  const effectiveKeychain = keychainFile === undefined ? path.join(root, 'builder.keychain') : keychainFile
  const outDir = path.join(root, 'release')
  fs.mkdirSync(outDir, { recursive: true })
  fs.writeFileSync(
    path.join(root, 'package.json'),
    JSON.stringify({ name: 'hermes-fixture', version: '1.2.3', description: 'fixture', author: 'Test' })
  )

  const info = new Packager({
    projectDir: root,
    config: {
      appId: 'ai.hermes.fixture',
      productName: 'Hermes Fixture',
      directories: { output: outDir },
      mac: {
        publish: [{ provider: 'generic', url: 'https://updates.example/releases/darwin/stable/', channel: 'stable' }]
      }
    }
  })
  await info.validateConfig()
  info._appInfo = new AppInfo(info, null)

  const publishManager = new PublishManager(info, { publish: 'never' })
  const packager = new MacPackager(info)
  Object.assign(packager.platformSpecificBuildOptions, platformOptions)
  packager.codeSigningInfo = { value: Promise.resolve({ keychainFile: effectiveKeychain }) }

  const dmgPath = path.join(outDir, 'HermesBundled-1.2.3-mac-arm64.dmg')
  const zipPath = path.join(outDir, 'HermesBundled-1.2.3-mac-arm64.zip')
  fs.writeFileSync(dmgPath, preStapleBytes)
  fs.writeFileSync(zipPath, Buffer.from('signed-app-zip-bytes'))

  const dmgTarget = { name: 'dmg', outDir, options: {} }
  const zipTarget = { name: 'zip', outDir, options: {} }
  const keyFile = path.join(root, 'api-key.p8')
  fs.writeFileSync(keyFile, 'test-key-file')

  return {
    root,
    outDir,
    keychainFile: effectiveKeychain,
    info,
    publishManager,
    packager,
    dmgPath,
    zipPath,
    dmgTarget,
    zipTarget,
    preStapleBytes,
    signedEnv: {
      APPLE_API_KEY: keyFile,
      APPLE_API_KEY_ID: 'KEY123',
      APPLE_API_ISSUER: 'ISSUER456'
    }
  }
}

/** Sign the fixture's app through createMacSigner, as electron-builder does before afterSign and the DMG hook. */
export async function signAppWith(f, identity = IDENTITY_HASH) {
  const appPath = path.join(f.outDir, 'Hermes Fixture.app')
  fs.mkdirSync(path.join(appPath, 'Contents', 'Resources', 'agent-payload'), { recursive: true })
  const signer = createMacSigner(
    { hardenedRuntime: true, entitlements: 'ent.plist', entitlementsInherit: 'ent.plist', ignore: () => false },
    { env: {}, sign: vi.fn(async () => {}) }
  )
  await signer(
    { app: appPath, platform: 'darwin', type: 'distribution', identity, keychain: f.keychainFile },
    Object.assign(f.packager, { helper: { getOptionsForFile: async () => () => ({}) } })
  )
}
