/**
 * A chat keeps working in its own in-app Browser while the user is in another tab.
 *
 * Real Electron, a real gateway and a real `<webview>` guest; only the model is
 * scripted. A click counts when the PAGE received it: the button fetches the
 * local server, so a tool that merely reports success cannot pass.
 */

import { createHash } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { gate, type ScriptedProvider, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-${nonce}`
const A = (n: number) => `A${n}-${nonce}`

interface Archive {
  close: () => Promise<void>
  /** Trusted clicks the page received, in order. */
  clicks: string[]
  /** Files the page was given and sent on, in order. */
  files: { name: string; sha256: string }[]
  /** Times the page itself was fetched. */
  loads: () => number
  /** What the page's field held after its last input event. */
  typed: () => string
  url: string
}

function startArchive(): Promise<Archive> {
  const clicks: string[] = []
  const files: Archive['files'] = []
  let loads = 0
  let typed = ''

  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://localhost')

    if (url.pathname === '/click') {
      clicks.push(url.searchParams.get('issue') ?? '')
      res.writeHead(204).end()

      return
    }

    if (url.pathname === '/typed') {
      typed = url.searchParams.get('text') ?? ''
      res.writeHead(204).end()

      return
    }

    if (url.pathname === '/file') {
      const hash = createHash('sha256')
      req.on('data', chunk => hash.update(chunk))
      req.on('end', () => {
        files.push({ name: url.searchParams.get('name') ?? '', sha256: hash.digest('hex') })
        res.writeHead(204).end()
      })

      return
    }

    loads += url.pathname === '/' ? 1 : 0
    res.writeHead(200, { 'Content-Type': 'text/html' })
    res.end(`<!doctype html><title>Archive</title><h1>Archive</h1>
<button id="get">Download issue</button>
<input id="q" aria-label="Search">
<button id="upload" onclick="document.getElementById('files').click()">Upload</button>
<input id="files" type="file" multiple hidden>
<script>
  let issue = 0
  document.getElementById('get').onclick = event => {
    if (event.isTrusted) fetch('/click?issue=' + ++issue)
  }
  document.getElementById('files').onchange = async event => {
    for (const file of [...event.target.files])
      await fetch('/file?name=' + file.name, { method: 'POST', body: file })
  }
  document.getElementById('q').oninput = event => {
    if (event.isTrusted) fetch('/typed?text=' + encodeURIComponent(event.target.value))
  }
</script>`)
  })

  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => {
      resolve({
        clicks,
        files,
        close: () =>
          new Promise(done => {
            server.closeAllConnections()
            server.close(() => done())
          }),
        loads: () => loads,
        typed: () => typed,
        url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/`
      })
    })
  })
}

/** The result the model was handed for `marker`'s tool call at `step`. */
function toolResult(provider: ScriptedProvider, marker: string, step: number): string {
  const next = provider.completions.find(c => c.marker === marker && c.step === step + 1)
  const results = (next?.body.messages ?? []).filter((m: { role?: string }) => m.role === 'tool')

  return JSON.stringify(results.at(-1)?.content ?? null)
}

const tab = (page: Page, marker: string) =>
  page.locator('[data-tree-tab]').filter({ hasText: marker }).filter({ visible: true }).first()

const open = (url: string) => ({ toolCalls: [{ args: { action: 'open', url }, name: 'desktop_preview' }] })
const drive = (args: Record<string, string | string[]>) => ({ toolCalls: [{ args, name: 'drive_preview' }] })
const click = drive({ action: 'click', selector: '#get' })

async function withTwoChats(
  label: string,
  body: (ctx: {
    archive: Archive
    page: Page
    provider: ScriptedProvider
    say: (n: number) => Promise<void>
    /** A folder the user listed for uploads. */
    uploads: string
  }) => Promise<void>
) {
  const provider = await startScriptedProvider()
  const archive = await startArchive()
  const sandbox = createCoreSandbox(label)
  writeProviderHome(sandbox.hermesHome, provider.url)
  // The scripted model calls the preview tools directly instead of searching for them first.
  const uploads = path.join(sandbox.root, 'uploads')
  fs.mkdirSync(uploads)
  fs.appendFileSync(
    path.join(sandbox.hermesHome, 'config.yaml'),
    `\ntools:\n  tool_search:\n    defer: []\ndesktop:\n  preview_upload_dirs: [${JSON.stringify(uploads)}]\n`
  )
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  try {
    await waitForInteractive(app, page)
    provider.script(U(1), [{ text: [`${A(1)} first`] }])
    await send(page, `${U(1)} hello`, 'Enter', ws)
    await expect.poll(() => provider.completions.some(c => c.marker === U(1) && c.finished)).toBe(true)

    // The user's way to a second chat: it opens as a tab beside the first.
    await page.keyboard.press('Control+t')
    await expect(page.locator('[data-tree-tab^="session-tile:"]').filter({ visible: true })).toHaveCount(1)
    await body({ archive, page, provider, say: n => send(page, `${U(n)} fetch the paper`, 'Enter', ws), uploads })
  } finally {
    await app.close().catch(() => undefined)
    await archive.close()
    await provider.close()
    sandbox.cleanup()
  }
}

test('a chat tab clicks through its own page, in front and after the user moves to another tab', async () => {
  await withTwoChats('bgtab', async ({ archive, page, provider, say }) => {
    const away = gate()
    provider.script(U(2), [
      open(archive.url),
      click,
      { ...click, holdBeforeFinish: away, text: ['one down'] },
      { text: [`${A(2)} done`] }
    ])
    await say(2)

    await provider.streamStarted(U(2), 2)
    expect(toolResult(provider, U(2), 1)).toContain('clicked')
    await expect.poll(() => archive.clicks).toEqual(['1'])

    await tab(page, U(1)).click()
    const draft = composer(page)
    await draft.click()
    await page.keyboard.type('still my')
    away.open()

    await expect.poll(() => provider.completions.some(c => c.marker === U(2) && c.step === 3)).toBe(true)
    expect(toolResult(provider, U(2), 2)).toContain('clicked')
    await expect.poll(() => archive.clicks).toEqual(['1', '2'])

    // The other chat was left alone: same tab in front, no page opened over it, typing intact.
    await page.keyboard.type(' keyboard')
    await expect(draft).toContainText('still my keyboard')
    await expect(page.locator('[data-tree-tab^="preview"]').filter({ visible: true })).toHaveCount(0)
  })
})

test('a chat tab opens and works its first page while the user is already in another tab', async () => {
  await withTwoChats('bgopen', async ({ archive, page, provider, say }) => {
    const away = gate()
    provider.script(U(2), [
      // Both calls in one step: the click arrives before the page has mounted.
      { holdBeforeFinish: away, text: ['on it'], toolCalls: [...open(archive.url).toolCalls, ...click.toolCalls] },
      { text: [`${A(2)} done`] }
    ])
    await say(2)
    await provider.streamStarted(U(2), 0)

    await tab(page, U(1)).click()
    await composer(page).click()
    await page.keyboard.type('still my')
    away.open()

    await expect.poll(() => provider.completions.some(c => c.marker === U(2) && c.step === 1)).toBe(true)
    expect(toolResult(provider, U(2), 0)).toContain('clicked')
    await expect.poll(() => archive.clicks).toEqual(['1'])

    await page.keyboard.type(' keyboard')
    await expect(composer(page)).toContainText('still my keyboard')
    await expect(page.locator('[data-tree-tab^="preview"]').filter({ visible: true })).toHaveCount(0)

    // Going back shows the page the chat worked in, not a fresh load of it.
    await tab(page, U(2)).click()
    await expect(page.locator('webview').filter({ visible: true })).toHaveCount(1)
    expect(archive.loads()).toBe(1)
  })
})

test('a chat working in its own pinned page leaves the keyboard to the user in another tab', async () => {
  await withTwoChats('bgpin', async ({ archive, page, provider, say }) => {
    const away = gate()
    provider.script(U(2), [
      open(archive.url),
      { ...click, holdBeforeFinish: away, text: ['on it'] },
      drive({ action: 'type', selector: '#q', text: 'harbor' }),
      drive({ action: 'press', key: 'End', selector: '#q' }),
      { text: [`${A(2)} done`] }
    ])
    await say(2)
    await provider.streamStarted(U(2), 1)

    // A pinned page stays on screen in every chat, so here the page IS visible.
    await page.locator('[data-tree-tab^="preview"]').filter({ visible: true }).first().click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Pin to workspace' }).click()
    await tab(page, U(1)).click()
    await expect(page.locator('webview').filter({ visible: true })).toHaveCount(1)

    const draft = composer(page)
    await draft.click()
    let expected = ''

    const typeOne = async () => {
      expected += 'k'
      await page.keyboard.press('k', { delay: 15 })
    }

    await typeOne()
    away.open()

    while (!provider.completions.some(c => c.marker === U(2) && c.step === 4)) {
      await typeOne()
    }

    expect([1, 2, 3].map(step => toolResult(provider, U(2), step))).toEqual([
      expect.stringContaining('clicked'),
      expect.stringContaining('typed'),
      expect.stringContaining('pressed')
    ])
    await expect.poll(() => archive.clicks).toEqual(['1'])
    await expect.poll(() => archive.typed()).toBe('harbor')
    await expect(draft).toHaveText(expected)
  })
})

test('a chat uploads files to its page while the user writes in another tab', async () => {
  await withTwoChats('bgupload', async ({ archive, page, provider, say, uploads }) => {
    const given = (name: string, size: number) => {
      const bytes = Buffer.alloc(size, name)

      if (name.endsWith('.png')) {
        bytes.write('89504e470d0a1a0a', 'hex')
      }

      fs.writeFileSync(path.join(uploads, name), bytes)

      return { name, sha256: createHash('sha256').update(bytes).digest('hex') }
    }

    const release = given('release.aab', 40 * 1024 * 1024)
    const pictures = [3, 1, 8, 2, 7, 5, 4, 6].map(n => given(`${n}.png`, 1000 * n))

    const upload = (...files: { name: string }[]) =>
      drive({ action: 'upload', paths: files.map(file => path.join(uploads, file.name)), selector: '#upload' })

    const away = gate()
    provider.script(U(2), [
      open(archive.url),
      { ...upload(release), holdBeforeFinish: away, text: ['on it'] },
      upload(...pictures),
      { text: [`${A(2)} done`] }
    ])
    await say(2)
    await provider.streamStarted(U(2), 1)

    await tab(page, U(1)).click()
    const draft = composer(page)
    await draft.click()
    await page.keyboard.type('still my')
    away.open()

    await expect.poll(() => archive.files, { timeout: 30_000 }).toEqual([release, ...pictures])
    expect(toolResult(provider, U(2), 1)).toContain('gave the page 1 file')
    expect(toolResult(provider, U(2), 2)).toContain('gave the page 8 files')

    await page.keyboard.type(' keyboard')
    await expect(draft).toHaveText('still my keyboard')
    await expect(page.locator('[data-tree-tab^="preview"]').filter({ visible: true })).toHaveCount(0)
  })
})
