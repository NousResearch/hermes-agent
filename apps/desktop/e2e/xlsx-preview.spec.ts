/**
 * Real-UI acceptance for the native XLSX preview.
 *
 * A loopback fake gateway answers the setup RPCs (so the first-run onboarding
 * overlay stays out of the way) and serves the two attachments back through the
 * REAL remote desktop-fs route (/api/fs/read-data-url). The workbook preview
 * itself — target classification, XlsxPreview component, worker, ExcelJS
 * parser, virtualized renderer — is the production code path.
 */

import * as fs from 'node:fs'
import * as http from 'node:http'
import { createRequire } from 'node:module'
import type { AddressInfo } from 'node:net'
import * as os from 'node:os'
import * as path from 'node:path'

import type { Page } from '@playwright/test'

import { buildAppEnv, createSandbox, launchDesktop } from './fixtures'
import { allowErrorBanners, expect, test } from './test'

const ATTACHMENTS = path.join(os.homedir(), '.hermes', 'attachments')
const WORKBOOK_1 = path.join(ATTACHMENTS, 'График сотрудников.xlsx')
const WORKBOOK_2 = path.join(ATTACHMENTS, 'График сотрудников — читабельный.xlsx')
const SHOT_DIR = path.join(os.homedir(), 'AI-Workspace', 'xlsx-preview-check')

interface FakeSocket {
  send: (data: string) => void
  on: (event: 'message', listener: (raw: unknown) => void) => void
  terminate: () => void
}

interface FakeSocketServer {
  clients: Set<FakeSocket>
  on: (event: 'connection', listener: (ws: FakeSocket) => void) => void
  close: () => void
}

const { WebSocketServer } = createRequire(import.meta.url)('ws') as {
  WebSocketServer: new (options: { server: http.Server }) => FakeSocketServer
}

const MIME_BY_EXT: Record<string, string> = {
  '.md': 'text/markdown',
  '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
}

/** Fake gateway: setup RPCs answered "configured", file reads proxied from disk. */
async function startFakeGateway(): Promise<{ url: string; close: () => Promise<void> }> {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://x')
    const pathname = url.pathname
    res.setHeader('Content-Type', 'application/json')

    if (pathname === '/api/health') {
      return res.end(JSON.stringify({ ok: true, status: 'ok', version: '0.0.0-e2e' }))
    }

    if (pathname === '/api/status') {
      return res.end(JSON.stringify({ auth_required: false, version: '0.0.0-e2e' }))
    }

    if (pathname === '/api/profiles') {
      return res.end(JSON.stringify({ profiles: [{ name: 'default', is_default: true, active: true }], active: 'default' }))
    }

    if (pathname === '/api/profiles/active') {
      return res.end(JSON.stringify({ name: 'default', profile: 'default' }))
    }

    if (pathname.startsWith('/api/config')) {
      return res.end(JSON.stringify({}))
    }

    if (pathname === '/api/sessions') {
      return res.end(JSON.stringify({ sessions: [], total: 0 }))
    }

    if (pathname === '/api/fs/read-data-url') {
      const target = decodeURIComponent(url.searchParams.get('path') ?? '')

      try {
        const data = fs.readFileSync(target)
        const mime = MIME_BY_EXT[path.extname(target).toLowerCase()] ?? 'application/octet-stream'

        return res.end(JSON.stringify({ dataUrl: `data:${mime};base64,${data.toString('base64')}` }))
      } catch {
        res.statusCode = 404

        return res.end(JSON.stringify({ detail: 'File not found' }))
      }
    }

    if (pathname === '/api/fs/read-text') {
      const target = decodeURIComponent(url.searchParams.get('path') ?? '')

      try {
        const text = fs.readFileSync(target, 'utf8')

        return res.end(JSON.stringify({
          binary: false,
          byteSize: Buffer.byteLength(text),
          language: 'markdown',
          mimeType: MIME_BY_EXT[path.extname(target).toLowerCase()] ?? 'text/plain',
          path: target,
          text,
          truncated: false
        }))
      } catch {
        res.statusCode = 404

        return res.end(JSON.stringify({ detail: 'File not found' }))
      }
    }

    res.statusCode = 404
    res.end(JSON.stringify({ error: 'not_found' }))
  })

  const wss = new WebSocketServer({ server })
  wss.on('connection', ws => {
    ws.send(
      JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: { type: 'gateway.ready', payload: { change_events: true, heartbeat: false, replay_epoch: 'xlsx' } }
      })
    )
    ws.on('message', raw => {
      let msg: { id?: unknown; method?: string } = {}

      try {
        msg = JSON.parse(String(raw))
      } catch {
        return
      }

      if (msg.id !== undefined) {
        const result =
          msg.method === 'setup.status'
            ? { provider_configured: true, ready: true }
            : msg.method === 'setup.runtime_check'
              ? { ok: true, provider: 'fake', model: 'fake-model' }
              : msg.method === 'onboarding.state'
                ? { active: false, completed: true }
                : {}

        ws.send(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }))
      }
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))

  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    close: async () => {
      for (const client of wss.clients) {
        client.terminate()
      }

      wss.close()
      server.closeAllConnections()
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
}

function fileTab(p: string, previewKind: string) {
  return {
    id: `file:file://${p}`,
    pinned: true,
    target: {
      kind: 'file',
      label: path.basename(p),
      path: p,
      previewKind,
      source: p,
      url: `file://${p}`
    }
  }
}

async function seedTabs(page: Page, tabs: unknown[]) {
  await page.evaluate(list => {
    // The rail persists a per-profile bucket map, not a bare array.
    localStorage.setItem('hermes.desktop.previewTabs.v2', JSON.stringify({ default: list }))
    localStorage.setItem('hermes.desktop.rightRailActiveTab', (list[0] as { id: string }).id)
  }, tabs)
  await page.reload()
  await page.waitForLoadState('domcontentloaded')
}

/** Scroll the ACTIVE sheet viewport fully right with real wheel input;
 *  returns its scroll metrics. */
async function scrollSheetRight(page: Page) {
  const viewport = page.locator('[data-xlsx-viewport]').locator('visible=true').first()
  const box = await viewport.boundingBox()

  if (!box) {
    return null
  }

  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)

  for (let step = 0; step < 5; step++) {
    await page.mouse.wheel(600, 0)
    await page.waitForTimeout(200)
  }

  return page.evaluate(() => {
    const scroller = Array.from(document.querySelectorAll<HTMLElement>('[data-xlsx-viewport]')).find(
      element => element.clientWidth > 0 && element.offsetParent !== null
    )

    if (!scroller) {
      return null
    }

    return {
      scrollWidth: scroller.scrollWidth,
      clientWidth: scroller.clientWidth,
      scrolled: scroller.scrollLeft
    }
  })
}

test('native XLSX preview renders real workbooks with styling, merges, sheets and scrolling', async (_args, testInfo) => {
  testInfo.setTimeout(300_000)
  allowErrorBanners()
  fs.mkdirSync(SHOT_DIR, { recursive: true })

  const gateway = await startFakeGateway()
  const sandbox = createSandbox('xlsx-preview')
  fs.writeFileSync(
    path.join(sandbox.userDataDir, 'connections.json'),
    JSON.stringify({
      version: 2,
      primary: 'gw-xlsx',
      launchMode: 'primary',
      lastUsed: 'gw-xlsx',
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: 'gw-xlsx',
          kind: 'remote',
          label: 'Gateway XLSX',
          url: gateway.url,
          authMode: 'token',
          token: { encoding: 'plain', value: 'tok-xlsx' }
        }
      ]
    }),
    { encoding: 'utf8', mode: 0o600 }
  )

  const notes = path.join(sandbox.root, 'notes.md')
  fs.writeFileSync(notes, '# Заметка\n\nТекстовый предпросмотр работает.\n')

  const { app, page } = await launchDesktop(buildAppEnv(sandbox))

  try {
    await seedTabs(page, [
      fileTab(WORKBOOK_1, 'xlsx'),
      fileTab(WORKBOOK_2, 'xlsx'),
      fileTab(notes, 'text')
    ])

    // Other preview tabs stay mounted (hidden), so workbook-content assertions
    // must be scoped to the ACTIVE sheet viewport.
    const pane = page.locator('[data-xlsx-viewport]').locator('visible=true').first()

    // Workbook 1: sheet 'График' — control data from the task brief. The
    // viewport virtualizes, so left columns first…
    await expect(pane.getByText('Гужова Ольга Дмитриевна').first()).toBeVisible({ timeout: 60_000 })
    await expect(pane.getByText('Волкова Татьяна Александровна').first()).toBeVisible()
    await expect(pane.getByText('Сб', { exact: true }).first()).toBeVisible()
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook1-grafik-left.png') })

    // …then scroll right for the totals block.
    await scrollSheetRight(page)
    await expect(pane.getByText('Будни').first()).toBeVisible({ timeout: 30_000 })
    await expect(pane.getByText('Всего смен').first()).toBeVisible()
    await expect(pane.getByText('Часов', { exact: true }).first()).toBeVisible()
    await expect(pane.getByText('150', { exact: true }).first()).toBeVisible()
    await expect(pane.getByText('158', { exact: true }).first()).toBeVisible()
    await expect(page.getByRole('tab', { name: /^График$/ })).toBeVisible()
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook1-grafik-right.png') })

    // Switch preview tab to the multi-sheet workbook.
    await page.getByRole('tab', { name: /читабельный/ }).click()

    await expect(page.getByRole('tab', { name: 'По дням' })).toBeVisible()
    await expect(page.getByRole('tab', { name: 'Итоги' })).toBeVisible()
    await expect(page.getByRole('tab', { name: 'Месяц целиком' })).toBeVisible()
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook2-by-days-left.png') })

    // The 'Изменение' column sits right of the viewport: scroll to it.
    await scrollSheetRight(page)
    await expect(pane.getByText('Без изменений').first()).toBeVisible({ timeout: 45_000 })
    await expect(pane.getByText('Перестановка').first()).toBeVisible()
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook2-by-days-right.png') })

    // Switch sheets and verify content renders per sheet.
    await page.getByRole('tab', { name: 'Итоги' }).click()
    await expect(pane.getByText('Нагрузка сотрудников').first()).toBeVisible({ timeout: 45_000 })
    await scrollSheetRight(page)
    await expect(pane.getByText('308', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook2-itogi.png') })

    await page.getByRole('tab', { name: 'Месяц целиком' }).click()
    await expect(pane.getByText('Гужова Ольга Дмитриевна').first()).toBeVisible({ timeout: 45_000 })
    await scrollSheetRight(page)
    await expect(pane.getByText('158', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await page.screenshot({ path: path.join(SHOT_DIR, 'workbook2-month.png') })

    // Two-axis scrolling: the wide workbook's viewport scrolls horizontally.
    // Its scroll position persisted from the earlier right-scroll, so assert
    // the totals block stays mounted rather than the leftmost name column.
    await page.getByRole('tab', { name: /График сотрудников\.xlsx$/ }).click()
    await expect(pane.getByText('Часов', { exact: true }).first()).toBeVisible({ timeout: 45_000 })
    const scrollInfo = await scrollSheetRight(page)
    expect(scrollInfo, 'a horizontally scrollable sheet viewport exists').not.toBeNull()
    expect(scrollInfo!.scrollWidth).toBeGreaterThan(scrollInfo!.clientWidth)
    expect(scrollInfo!.scrolled).toBeGreaterThan(0)

    // Regression: the plain text preview still renders its file.
    await page.getByRole('tab', { name: 'notes.md' }).click()
    await expect(page.getByText('Текстовый предпросмотр работает.')).toBeVisible({ timeout: 45_000 })
    await page.screenshot({ path: path.join(SHOT_DIR, 'regression-text.png') })
  } finally {
    await app.close().catch(() => undefined)
    await gateway.close()
    sandbox.cleanup()
  }
})
