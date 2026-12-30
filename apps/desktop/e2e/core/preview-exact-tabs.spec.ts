/**
 * Isolated core Desktop E2E verifying sequential `desktop_preview` `open_tab`
 * calls return distinct acknowledged tab IDs and subsequent exact `read` calls in
 * reverse order return each tab's own model-visible fixture text.
 */

import { spawn } from 'node:child_process'
import * as fs from 'node:fs'
import * as http from 'node:http'
import type { AddressInfo } from 'node:net'
import * as path from 'node:path'

import { _electron, type ElectronApplication, expect, type Page, test } from '@playwright/test'

import {
  appLogTail,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  REPO_ROOT,
  sandboxProcesses,
  send,
  stopSandboxGateway,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')
const U = (n: number) => `U${n}-preview${nonce}`
const A = (n: number) => `A${n}-preview${nonce}`

const PACKAGED_EXE = process.env.HERMES_E2E_PACKAGED_EXE || ''

const ALPHA_TEXT = `ALPHA_FIXTURE_${nonce}`
const BETA_TEXT = `BETA_FIXTURE_${nonce}`

interface FixtureServer {
  url: string
  close: () => Promise<void>
}

function startFixtureServer(): Promise<FixtureServer> {
  const server = http.createServer((req, res) => {
    if (req.url === '/alpha') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
      res.end(`<!doctype html><html><head><title>Alpha</title></head><body><main>${ALPHA_TEXT}</main></body></html>`)

      return
    }

    if (req.url === '/beta') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
      res.end(`<!doctype html><html><head><title>Beta</title></head><body><main>${BETA_TEXT}</main></body></html>`)

      return
    }

    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' })
    res.end('not found')
  })

  return new Promise((resolve, reject) => {
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as AddressInfo
      resolve({
        url: `http://127.0.0.1:${port}`,
        close: () =>
          new Promise<void>(done => {
            server.closeAllConnections?.()
            server.close(() => done())
          })
      })
    })
  })
}

function sandboxEnv(sandbox: CoreSandbox) {
  const appData = path.join(sandbox.home, 'AppData', 'Roaming')
  const localAppData = path.join(sandbox.home, 'AppData', 'Local')
  fs.mkdirSync(appData, { recursive: true })
  fs.mkdirSync(localAppData, { recursive: true })
  return coreAppEnv(sandbox, {
    USERPROFILE: sandbox.home,
    APPDATA: appData,
    LOCALAPPDATA: localAppData,
    HERMES_DISABLE_LAZY_INSTALLS: '1'
  })
}

async function startSandboxGateway(sandbox: CoreSandbox, env: Record<string, string>) {
  const python = process.env.HERMES_E2E_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
  const child = spawn(python, ['-m', 'hermes_cli.main', 'gateway', 'run'], {
    cwd: REPO_ROOT,
    env,
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe']
  })
  let log = ''
  for (const stream of [child.stdout, child.stderr]) {
    stream?.on('data', data => {
      log = (log + String(data)).slice(-4000)
    })
  }
  let startupError = ''
  child.on('error', error => {
    startupError = error.message
  })
  const statusFile = path.join(sandbox.hermesHome, 'gateway_state.json')
  try {
    await expect
      .poll(
        () => {
          if (startupError || child.exitCode !== null) {
            return `failed: ${startupError || child.exitCode}`
          }
          if (!fs.existsSync(statusFile)) {
            return 'starting'
          }
          const state = JSON.parse(fs.readFileSync(statusFile, 'utf8').replace(/^\uFEFF/, ''))
          // Windows venv launchers can forward to a child interpreter with a different PID.
          const ours =
            state.pid === child.pid ||
            sandboxProcesses(sandbox).some(proc => proc.pid === state.pid && proc.ppid === child.pid)
          return ours ? state.gateway_state : 'wrong owner'
        },
        { timeout: 95_000 }
      )
      .toBe('running')
  } catch (error) {
    throw new Error(`Disposable gateway failed to start: ${log}`, { cause: error })
  }
}

async function launchApp(
  sandbox: CoreSandbox,
  env: Record<string, string>
): Promise<{ app: ElectronApplication; page: Page }> {
  if (!PACKAGED_EXE) {
    return launchCoreApp(env)
  }

  const app = await _electron.launch({
    executablePath: PACKAGED_EXE,
    args: ['--disable-gpu', '--no-sandbox'],
    env,
    timeout: 60_000,
    cwd: sandbox.root
  })

  return { app, page: await app.firstWindow() }
}

function messageText(content: unknown): string {
  if (typeof content === 'string') {
    return content
  }

  if (Array.isArray(content)) {
    return content.map(part => (typeof part?.text === 'string' ? part.text : '')).join('')
  }

  return ''
}

function toolResultForCall(messages: any[], toolCallId: string): string {
  const msg = messages.find(entry => entry?.role === 'tool' && entry?.tool_call_id === toolCallId)

  return msg ? messageText(msg.content) : ''
}

function extractTabId(toolOutput: string, url: string): string {
  const result = JSON.parse(toolOutput)
  expect(result).toMatchObject({ success: true, tab_id: expect.any(String), url })
  expect(result.tab_id).not.toBe('')
  return result.tab_id
}

test(`Desktop${PACKAGED_EXE ? ' (packaged)' : ''} desktop_preview open_tab and reverse-order exact reads`, async () => {
  const fixtureServer = await startFixtureServer()
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('preview-exact-tabs')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const cache = path.join(sandbox.hermesHome, 'cache')
  fs.mkdirSync(cache, { recursive: true })
  fs.writeFileSync(path.join(cache, 'plugin-catalog.json'), JSON.stringify({ entries: [], removed: [] }))
  fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), '\ntools:\n  tool_search:\n    defer: []\n')

  let live: null | { app: ElectronApplication; page: Page } = null

  try {
    const env = sandboxEnv(sandbox)
    await startSandboxGateway(sandbox, env)
    live = await launchApp(sandbox, env)
    const { app, page } = live
    const ws = recordWebSockets(page)
    await waitForInteractive(app, page, 90_000)

    provider.script(U(1), [
      { toolCalls: [{ name: 'desktop_preview', args: { action: 'open_tab', url: `${fixtureServer.url}/alpha` } }] },
      { toolCalls: [{ name: 'desktop_preview', args: { action: 'open_tab', url: `${fixtureServer.url}/beta` } }] },
      { text: [`${A(1)} opened both preview tabs`] }
    ])

    await send(page, `${U(1)} open two preview tabs`, 'Enter', ws)
    await expect
      .poll(() => provider.completions.some(c => c.marker === U(1) && c.step === 2 && c.finished), {
        timeout: 120_000,
        message: `provider finished ${U(1)}\n${appLogTail(app)}`
      })
      .toBe(true)

    const turn1Final = provider.completions.find(c => c.marker === U(1) && c.step === 2 && c.finished)!
    const openMessages: any[] = Array.isArray(turn1Final.body?.messages) ? turn1Final.body.messages : []
    const tabId1 = extractTabId(toolResultForCall(openMessages, `call_core_${U(1)}_0_0`), `${fixtureServer.url}/alpha`)
    const tabId2 = extractTabId(toolResultForCall(openMessages, `call_core_${U(1)}_1_0`), `${fixtureServer.url}/beta`)
    expect(tabId1, 'two open_tab calls return distinct tab IDs').not.toBe(tabId2)

    await expect
      .poll(
        async () =>
          page.evaluate((expectedPath: string) => {
            const webviews = Array.from(document.querySelectorAll('webview')) as Array<
              HTMLElement & { src?: string; isLoading?: () => boolean }
            >

            if (webviews.length === 0) {
              return false
            }

            const hasSecond = webviews.some(wv => (wv.getAttribute('src') || wv.src || '').includes(expectedPath))

            if (!hasSecond) {
              return false
            }

            return webviews.every(wv => {
              try {
                return typeof wv.isLoading === 'function' ? !wv.isLoading() : true
              } catch {
                return false
              }
            })
          }, '/beta'),
        { timeout: 60_000, intervals: [250], message: 'preview webviews finished loading before second turn' }
      )
      .toBe(true)

    provider.script(U(2), [
      { toolCalls: [{ name: 'desktop_preview', args: { action: 'read', tab_id: tabId2 } }] },
      { toolCalls: [{ name: 'desktop_preview', args: { action: 'read', tab_id: tabId1 } }] },
      { text: [`${A(2)} read both preview tabs in reverse order`] }
    ])

    await send(page, `${U(2)} read both tabs in reverse order`, 'Enter', ws)
    await expect
      .poll(() => provider.completions.some(c => c.marker === U(2) && c.step === 2 && c.finished), {
        timeout: 120_000,
        message: `provider finished ${U(2)}\n${appLogTail(app)}`
      })
      .toBe(true)

    const turn2Final = provider.completions.find(c => c.marker === U(2) && c.step === 2 && c.finished)!
    const readMessages: any[] = Array.isArray(turn2Final.body?.messages) ? turn2Final.body.messages : []
    const betaReadResult = toolResultForCall(readMessages, `call_core_${U(2)}_0_0`)
    const alphaReadResult = toolResultForCall(readMessages, `call_core_${U(2)}_1_0`)

    expect(betaReadResult, 'first reverse-order read returns beta fixture text').toContain(BETA_TEXT)
    expect(betaReadResult, 'beta read does not return alpha fixture text').not.toContain(ALPHA_TEXT)
    expect(alphaReadResult, 'second reverse-order read returns alpha fixture text').toContain(ALPHA_TEXT)
    expect(alphaReadResult, 'alpha read does not return beta fixture text').not.toContain(BETA_TEXT)
  } finally {
    if (live) {
      await live.app.close().catch(() => undefined)
    }

    if (sandboxProcesses(sandbox).length > 0) {
      stopSandboxGateway(sandbox, { interrupt: true })
    }
    await provider.close()
    await fixtureServer.close()
    await expect.poll(() => sandboxProcesses(sandbox), { timeout: 30_000 }).toEqual([])
    if (!process.env.HERMES_E2E_CORE_KEEP) {
      fs.rmSync(sandbox.root, { recursive: true, force: true })
    }
  }
})
