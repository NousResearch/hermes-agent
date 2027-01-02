import { expect, it } from 'vitest'

import { type AppPackDependency, appPackPlugin, withDesktopState } from './app-pack-dependencies'

const owner = { connectionId: 'studio', profile: 'game-2', remote: true }
const ref = 'a'.repeat(40)
const plugin: AppPackDependency = {
  kind: 'plugin',
  name: 'art',
  identifier: 'org/kit#art',
  title: 'Art tools',
  description: 'Draw sprites',
  required: false,
  scope: 'agent',
  ref,
  status: 'missing',
  action: 'install',
  cost: 'Credits per image'
}

it.each([
  ['not_found', 'blocked'],
  ['incompatible', 'blocked'],
  ['unverified', 'unknown']
])('shows a %s plugin that has no ref as %s', (status, shown) => {
  const report = {
    profile: owner.profile,
    name: plugin.name,
    required: false,
    ref: '',
    catalog_ref: '',
    identifier: '',
    status,
    action: null,
    ready: false,
    installed: false,
    enabled: false
  }
  const item = appPackPlugin(owner, report, report)
  expect(item.status).toBe(shown)
  expect(item.action).toBeUndefined()
})

it.each([
  ['ready', null, undefined, 'ready'],
  ['disabled', 'review_enable', 'restart_required', 'ready'],
  ['version_conflict', null, undefined, 'blocked'],
  ['conflict', null, 'uncertain', 'blocked'],
  ['unverified', null, undefined, 'blocked']
])(
  'accepts a shared copy at an earlier installed commit only if the backend did: %s',
  (status, action, attempt, shared) => {
    const earlier = 'b'.repeat(40)
    const records = {
      art: {
        id: 'art',
        name: 'Art',
        kind: 'disk' as const,
        status: 'loaded' as const,
        packageOrigin: { catalogName: 'art', sha: earlier }
      }
    }
    const item = appPackPlugin(owner, plugin, {
      profile: owner.profile,
      name: plugin.name,
      required: false,
      ref,
      catalog_ref: ref,
      identifier: 'org/kit#art',
      status,
      action,
      attempt,
      ready: status === 'ready',
      installed: true,
      enabled: status === 'ready',
      installed_ref: earlier,
      has_desktop: true
    })
    expect(withDesktopState(item, records).desktopStatus).toBe(shared)
  }
)
