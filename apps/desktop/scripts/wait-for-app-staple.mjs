import path from 'node:path'

import { waitForDeferredAppNotarization } from './notarize.mjs'

export default async function waitForAppStaple(event, { log = console.log } = {}) {
  if (!event || typeof event.file !== 'string' || !event.file.endsWith('.zip')) {
    return
  }
  const gate = waitForDeferredAppNotarization(path.dirname(event.file))
  if (!gate) {
    return
  }
  log(`[notarize] holding ${event.targetPresentableName || 'macOS zip'} until single-pass DMG notarization staples the app`)
  await gate
}
