// TCC usage strings live in electron-builder.config.cjs's mac.extendInfo —
// without them a hardened-runtime (signed) build is denied Contacts / Apple
// Events access silently: macOS requires the usage description BEFORE it will
// even show the permission prompt (#59482). These tests hold that contract at
// the packaging seam so the strings can't silently disappear in a config move
// again (they were lost once already when the builder config moved out of
// package.json).
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'

import { test } from 'vitest'

const require: NodeJS.Require = createRequire(import.meta.url)

const MAC_USAGE_STRINGS: readonly [string, string][] = [
  ['NSContactsUsageDescription', 'Contacts'],
  ['NSAppleEventsUsageDescription', 'Apple Events']
]

test('mac extendInfo declares a usage string for every TCC-gated desktop service', () => {
  const config = require('../electron-builder.config.cjs')
  const extendInfo = config?.mac?.extendInfo

  assert.ok(extendInfo, 'electron-builder.config.cjs must define mac.extendInfo')

  for (const [key, service] of MAC_USAGE_STRINGS) {
    const value = extendInfo[key]

    assert.ok(
      typeof value === 'string' && value.trim().length > 0,
      `mac.extendInfo.${key} must be a non-empty usage string; without it macOS denies ${service} access without showing a TCC prompt (#59482)`
    )
  }
})

// A usage string without its entitlement is just as silent a failure under the
// hardened runtime: tccd denies the request instantly, shows no prompt, and the
// app never appears under Privacy & Security (#163425).
const MAC_TCC_ENTITLEMENTS: readonly [string, string, string][] = [
  ['NSContactsUsageDescription', 'com.apple.security.personal-information.addressbook', 'Contacts'],
  ['NSCalendarsFullAccessUsageDescription', 'com.apple.security.personal-information.calendars', 'Calendars'],
  ['NSRemindersFullAccessUsageDescription', 'com.apple.security.personal-information.reminders', 'Reminders'],
  ['NSAppleEventsUsageDescription', 'com.apple.security.automation.apple-events', 'Apple Events'],
  ['NSCameraUsageDescription', 'com.apple.security.device.camera', 'Camera'],
  ['NSMicrophoneUsageDescription', 'com.apple.security.device.audio-input', 'Microphone']
]

test('every declared TCC usage string has its hardened-runtime entitlement', () => {
  const extendInfo = require('../electron-builder.config.cjs')?.mac?.extendInfo
  const plist = readFileSync(new URL('./entitlements.mac.plist', import.meta.url), 'utf8')

  for (const [usageKey, entitlement, service] of MAC_TCC_ENTITLEMENTS) {
    assert.ok(extendInfo?.[usageKey], `mac.extendInfo.${usageKey} must stay declared`)
    assert.match(
      plist,
      new RegExp(`<key>${entitlement.replaceAll('.', '\\.')}</key>\\s*<true/>`),
      `entitlements.mac.plist must grant ${entitlement}; without it a signed build is denied ${service} access with no prompt (#163425)`
    )
  }
})
