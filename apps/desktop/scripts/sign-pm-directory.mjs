// Sanitize, Authenticode-sign, and verify every PE binary under an extracted PM archive directory.
import path from 'node:path'

import { azureSigningConfigured, batchSignBinaries, getBinaries } from './batch-sign-binaries.mjs'
import { verifySignedPayloads } from './payload-sign-cache.mjs'
import { sanitizeTree } from './sanitize-pe-signatures.mjs'
import { isMain } from './utils.mjs'
import { ensureWindowsBundleTools } from './windows-bundle-tools.mjs'

/**
 * @param {string} dir
 * @param {{
 *   env?: NodeJS.ProcessEnv,
 *   sanitize?: typeof sanitizeTree,
 *   collectBinaries?: typeof getBinaries,
 *   ensureTools?: typeof ensureWindowsBundleTools,
 *   batchSign?: typeof batchSignBinaries,
 *   verify?: typeof verifySignedPayloads
 * }} [opts]
 */
export async function signDirectory(dir, opts = {}) {
  const env = opts.env ?? process.env
  const publisher = env.AZURE_SIGN_PUBLISHER
  if (!azureSigningConfigured(env) || !publisher) {
    throw new Error('AZURE_SIGN_ENDPOINT, AZURE_SIGN_ACCOUNT, AZURE_SIGN_PROFILE and AZURE_SIGN_PUBLISHER are required')
  }
  const { scanned, repaired } = (opts.sanitize ?? sanitizeTree)(dir)
  const binaries = (opts.collectBinaries ?? getBinaries)(dir)
  if (binaries.length === 0) {
    throw new Error(`No signable binaries found under ${dir}`)
  }
  const tools = await (opts.ensureTools ?? (() => ensureWindowsBundleTools({ signing: true })))()
  const result = await (opts.batchSign ?? batchSignBinaries)(binaries, {
    env,
    cache: null,
    signtool: tools.signtool,
    dlib: tools.dlib ?? undefined,
    dotnetRoot: tools.dotnetRoot ?? undefined
  })
  if (result.skipped) {
    throw new Error(`Signing was skipped for ${dir}`)
  }
  const valid = await (opts.verify ?? verifySignedPayloads)(binaries, publisher, tools.signtool)
  const invalid = binaries.filter(file => !valid.has(file))
  if (invalid.length > 0) {
    const names = invalid.map(file => path.relative(dir, file) || file).join(', ')
    throw new Error(`Authenticode verification failed for: ${names}`)
  }
  return { scanned, repaired: repaired.length, signed: result.signed }
}

async function main() {
  const target = process.argv[2]
  if (!target) {
    console.error('usage: sign-pm-directory.mjs <dir>')
    process.exit(2)
  }
  const summary = await signDirectory(path.resolve(target))
  console.log(`[sign-pm-directory] scanned=${summary.scanned} repaired=${summary.repaired} signed=${summary.signed}`)
}

if (isMain(import.meta.url)) {
  main().catch(error => {
    console.error(error instanceof Error ? error.message : String(error))
    process.exit(1)
  })
}
