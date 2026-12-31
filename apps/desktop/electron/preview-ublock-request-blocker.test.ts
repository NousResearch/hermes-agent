import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { Session } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { installPreviewFileScope } from './preview-file-scope'
import {
  compilePreviewUblockRules,
  createPreviewUblockRequestBlocker,
  shouldBlockPreviewUblockRequest
} from './preview-ublock-request-blocker'

const temporaryPaths: string[] = []

afterEach(() => {
  for (const temporaryPath of temporaryPaths.splice(0)) {
    fs.rmSync(temporaryPath, { force: true, recursive: true })
  }
})

describe('preview uBlock request blocker', () => {
  it('blocks matching static rules and keeps non-matching requests', () => {
    const rules = compilePreviewUblockRules([
      {
        action: { type: 'block' },
        condition: { resourceTypes: ['image'], urlFilter: '||ads.example^' }
      }
    ])

    expect(
      shouldBlockPreviewUblockRequest(rules, {
        resourceType: 'image',
        url: 'https://cdn.ads.example/banner.png'
      })
    ).toBe(true)
    expect(
      shouldBlockPreviewUblockRequest(rules, {
        resourceType: 'script',
        url: 'https://cdn.ads.example/ad.js'
      })
    ).toBe(false)
  })

  it('leaves out a block rule it cannot judge before the request is sent', () => {
    const rules = compilePreviewUblockRules([
      { action: { type: 'block' }, condition: { responseHeaders: [{ header: 'x-ad' }], urlFilter: '||cdn.example^' } }
    ])

    expect(shouldBlockPreviewUblockRequest(rules, { url: 'https://cdn.example/app.min.js' })).toBe(false)
  })

  it('honors an equal-priority allow exception over a blocking rule', () => {
    const rules = compilePreviewUblockRules([
      { action: { type: 'block' }, condition: { urlFilter: '||ads.example^' } },
      { action: { type: 'allow' }, condition: { urlFilter: '||ads.example/safe^' } }
    ])

    expect(shouldBlockPreviewUblockRequest(rules, { url: 'https://ads.example/safe/image.png' })).toBe(false)
  })

  it('leaves page loads alone unless a rule names resource types, as Chrome does', () => {
    const load = { resourceType: 'mainFrame', url: 'https://ads.example/' }
    const blocks = (condition: object) =>
      shouldBlockPreviewUblockRequest(
        compilePreviewUblockRules([{ action: { type: 'block' }, condition: { urlFilter: '||ads.example^', ...condition } }]),
        load
      )

    expect(blocks({})).toBe(false)
    expect(blocks({ resourceTypes: ['main_frame'] })).toBe(true)
    expect(blocks({ excludedResourceTypes: ['image'] })).toBe(true)
  })

  it('tells first from third party by the requesting frame when no referrer is sent', () => {
    const blocks = (resourceType: string, url: string, origin: string) =>
      shouldBlockPreviewUblockRequest(
        compilePreviewUblockRules([
          {
            action: { type: 'block' },
            condition: { domainType: 'thirdParty', resourceTypes: ['image', 'main_frame'], urlFilter: '/pixel' }
          }
        ]),
        { frame: { origin }, referrer: '', resourceType, url }
      )

    expect(blocks('image', 'https://site.example/pixel', 'https://site.example')).toBe(false)
    expect(blocks('image', 'https://tracker.test/pixel', 'https://site.example')).toBe(true)
    // A page load's frame still shows the page being left, so it does not count.
    expect(blocks('mainFrame', 'https://site.example/pixel', 'https://site.example')).toBe(true)
  })

})

interface FakeRequest {
  id?: number
  resourceType?: string
  url: string
  webContents?: unknown
  webContentsId?: number
}

/** A session as Electron behaves: one `onBeforeRequest` listener, the last one registered wins. */
function fakeSession() {
  let filter: string[] = []
  let listener: ((details: FakeRequest, callback: (response: { cancel?: boolean }) => void) => void) | undefined

  const session = {
    webRequest: {
      onBeforeRequest(next: { urls: string[] }, handler: typeof listener) {
        filter = next.urls
        listener = handler
      },
      onHeadersReceived: vi.fn()
    }
  } as unknown as Session

  /** True when the request is cancelled. A URL outside the filter never reaches the listener. */
  const cancels = (url: string, type = 'webview'): boolean => {
    const scheme = url.slice(0, url.indexOf(':') + 1)

    if (!filter.some(pattern => pattern.startsWith(scheme))) {
      return false
    }

    const callback = vi.fn()
    // A file request here has no tab behind it, which the file gate refuses.
    const owner = scheme === 'file:' ? {} : { webContents: { getType: () => type }, webContentsId: 12 }
    listener?.({ resourceType: 'image', url, ...owner }, callback)

    return callback.mock.calls[0][0].cancel === true
  }

  return { cancels, filter: () => filter, session }
}

function rulesetFixture(): string {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-blocker-'))
  temporaryPaths.push(directory)
  fs.writeFileSync(
    path.join(directory, 'manifest.json'),
    JSON.stringify({ declarative_net_request: { rule_resources: [{ enabled: true, id: 'ads', path: 'ads.json' }] } })
  )
  fs.writeFileSync(
    path.join(directory, 'ads.json'),
    JSON.stringify([{ action: { type: 'block' }, condition: { urlFilter: '||ads.example^' } }])
  )

  return directory
}

const AD = 'https://ads.example/banner.png'
// No tab owns this request, so the file gate refuses it.
const UNOWNED_FILE = 'file:///etc/hosts'

describe('preview uBlock request blocker on a session', () => {
  it('blocks a webview from its first request, never an app window, and stops when disabled', () => {
    const { cancels, session } = fakeSession()
    const blocker = createPreviewUblockRequestBlocker({ session })
    expect(blocker.loadRules(rulesetFixture())).toBe(true)

    expect(cancels(AD)).toBe(false)
    blocker.setActive(true)
    expect(cancels(AD)).toBe(true)
    expect(cancels(AD, 'window')).toBe(false)
    expect(cancels('https://example.com/logo.png')).toBe(false)
    blocker.setActive(false)
    expect(cancels(AD)).toBe(false)
    expect(blocker.getBlockedRequestCount()).toBe(1)
  })

  it.each(['file gate first', 'blocker first'])('keeps the file gate across enable and disable: %s', order => {
    const { cancels, filter, session } = fakeSession()

    if (order === 'file gate first') {
      installPreviewFileScope(session)
    }

    const blocker = createPreviewUblockRequestBlocker({ session })
    blocker.loadRules(rulesetFixture())
    blocker.setActive(true)
    installPreviewFileScope(session)

    expect(cancels(UNOWNED_FILE)).toBe(true)
    expect(cancels(AD)).toBe(true)

    blocker.setActive(false)
    expect(cancels(UNOWNED_FILE)).toBe(true)
    expect(filter()).toEqual(['file://*/*'])

    blocker.setActive(true)
    blocker.dispose()
    expect(cancels(UNOWNED_FILE)).toBe(true)
    expect(cancels(AD)).toBe(false)
  })
})
