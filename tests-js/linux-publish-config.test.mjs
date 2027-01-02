import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { expect, it } from 'vitest'
import feedContract from '../apps/desktop/update-feed.cjs'

const root = fileURLToPath(new URL('../', import.meta.url))

// electron-builder's resolution: the platform's publish, or the top-level one when the platform sets none.
const linuxPublish = (env) => JSON.parse(execFileSync(process.execPath, ['-e',
  "const c=require('./apps/desktop/electron-builder.config.cjs'); console.log(JSON.stringify(c.linux.publish === undefined ? c.publish : c.linux.publish))"], {
  cwd: root,
  encoding: 'utf8',
  env: { ...process.env, CLOUDFLARE_R2_PUBLIC_URL: 'https://updates.example', ...env }
}))

it.each([
  ['bundled', 'v0.28.0', 'stable', false],
  ['bundled', 'canary.20260906T000000Z-v0.29.0', 'canary', false],
  ['light', 'canary.20260906T000000Z-v0.29.0', 'canary', true],
  ['light', 'v0.28.0', 'stable', true]
])('the %s AppImage of %s bakes the %s feed the client reads', (variant, tag, channel, light) => {
  const baked = linuxPublish({ HERMES_DESKTOP_VARIANT: variant, HERMES_PAYLOAD_TAG: tag })
  // R2 answers a multipart Range request with 400, which turns every delta into a full download.
  const singleRange = { useMultipleRangeRequest: false }
  const directory = `releases/linux/${light ? 'light/' : ''}${channel}`
  expect(baked).toEqual([{ provider: 'generic', url: `https://updates.example/${directory}/`, channel, ...singleRange }])
  const feed = feedContract.linuxFeed(channel, 'arm64', light)
  expect(baked[0]).toEqual({ provider: 'generic', url: `https://updates.example/${feed.directory}/`, channel: feed.channel, ...singleRange })
})

it('bakes no feed where nothing publishes one', () => {
  expect(linuxPublish({ HERMES_DESKTOP_VARIANT: 'light', HERMES_BUILD_COMMIT: 'a'.repeat(40) })).toBeNull()
  expect(linuxPublish({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_PAYLOAD_TAG: 'v0.28.0', CLOUDFLARE_R2_PUBLIC_URL: '' }))
    .toBeNull()
  expect(linuxPublish({ HERMES_DESKTOP_VARIANT: 'bundled', HERMES_BUILD_COMMIT: 'a'.repeat(40) })).toBeNull()
})
