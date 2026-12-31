/** Tests for electron/browser-apps.ts — installed-browser detection with an
 *  injected filesystem probe, so no real /Applications is read. */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { detectBrowserApps } from './browser-apps'

function deps(found: string[], platform: NodeJS.Platform = 'darwin') {
  const set = new Set(found)

  return {
    env: { PATH: '/usr/bin' },
    exists: (path: string) => set.has(path),
    homedir: '/Users/tester',
    platform
  }
}

test('macOS reports only the installed application bundles, in list order', () => {
  const apps = detectBrowserApps(
    deps(['/Applications/Safari.app', '/Applications/Google Chrome.app', '/Users/tester/Applications/Arc.app'])
  )

  assert.deepEqual(apps, [
    { app: 'Safari', id: 'safari', name: 'Safari' },
    { app: 'Google Chrome', id: 'google-chrome', name: 'Google Chrome' },
    { app: 'Arc', id: 'arc', name: 'Arc' }
  ])
})

test('macOS reports nothing when no candidate bundle exists', () => {
  assert.deepEqual(detectBrowserApps(deps([])), [])
})

test('linux resolves a binary to an absolute launcher path', () => {
  const apps = detectBrowserApps(
    deps(['/usr/bin/google-chrome-stable', '/usr/bin/firefox', '/snap/bin/brave'], 'linux')
  )

  assert.deepEqual(apps, [
    { app: '/usr/bin/google-chrome-stable', id: 'google-chrome', name: 'Google Chrome' },
    { app: '/usr/bin/firefox', id: 'firefox', name: 'Firefox' }
  ])
})

test('windows finds executables under the program roots', () => {
  const apps = detectBrowserApps({
    env: { LOCALAPPDATA: 'C:\\Users\\tester\\AppData\\Local', ProgramFiles: 'C:\\Program Files' },
    exists: path => path === 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    homedir: 'C:\\Users\\tester',
    platform: 'win32'
  })

  assert.deepEqual(apps, [
    {
      app: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      id: 'google-chrome',
      name: 'Google Chrome'
    }
  ])
})
