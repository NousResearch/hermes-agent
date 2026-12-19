import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  createCoreSandbox,
  currentSessionId,
  DESKTOP_ROOT,
  freePort,
  providerConfigYaml,
  recordWebSockets,
  sandboxProcesses,
  send,
  webappLaunchLink,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

/** The harness's provider home, on its own default model, plus a second endpoint (`Mock Two`, a
 *  second fake provider) for the picker to switch to. The fake providers list only `mock-model`, so
 *  that is what the picker applies; each agent starts elsewhere so a misdirected write shows. */
function agentConfig(providerUrl: string, secondUrl: string, model: string, extra = '') {
  const second = `  mock2:
    api: ${secondUrl}/v1
    name: Mock Two
    api_mode: chat_completions
    key_env: MOCK_API_KEY
    models:
      mock-model: {}
    context_length: 64000
`

  return providerConfigYaml(providerUrl, extra)
    .replace('  default: mock-model\n', `  default: ${model}\n`)
    .replace('auxiliary:\n', `${second}auxiliary:\n`)
}

const sha = (file: string) => createHash('sha256').update(fs.readFileSync(file)).digest('hex')

/** The file as the backend reads it: parsed YAML, so a rewrite that only reformats is not a change. */
function readYaml(file: string): any {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'

  const result = spawnSync(
    python,
    [
      '-c',
      'import json, sys; from ruamel.yaml import YAML; print(json.dumps(YAML(typ="safe").load(open(sys.argv[1])) or {}))',
      file
    ],
    { encoding: 'utf8', timeout: 30_000 }
  )

  expect(result.status, `parse ${file}: ${result.stderr}`).toBe(0)

  return JSON.parse(result.stdout)
}

/** Every leaf path whose value differs between two parsed configs. */
function changedPaths(before: any, after: any, prefix = ''): string[] {
  const isObject = (value: unknown) => value !== null && typeof value === 'object' && !Array.isArray(value)

  // A section that appears or disappears counts by its leaves, like one that changes.
  const was = before === undefined && isObject(after) ? {} : before
  const now = after === undefined && isObject(before) ? {} : after

  if (!isObject(was) || !isObject(now)) {
    return JSON.stringify(was) === JSON.stringify(now) ? [] : [prefix]
  }

  const keys = new Set([...Object.keys(was), ...Object.keys(now)])

  return [...keys].flatMap(key => changedPaths(was[key], now[key], prefix ? `${prefix}.${key}` : key))
}

async function openAgentsPage(page: Page) {
  await page.evaluate(() => {
    location.hash = '#/profiles'
  })
  await expect(page.getByRole('button', { name: /^analyst · / })).toBeVisible({ timeout: 60_000 })
}

test('Agents page: each card shows its agent model, and the pill opens that agent’s Settings → Model picker', async () => {
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const provider = await startScriptedProvider()
  // The picker lists one row per endpoint, so the second provider needs its own address.
  const provider2 = await startScriptedProvider()
  const sandbox = createCoreSandbox('agent-model-pill')
  // A = the launch (default) profile, B = `analyst`: a write that lands in the launch home instead of
  // the named profile (#118894) shows up as A changing.
  writeProviderHome(sandbox.hermesHome, provider.url)
  const analystHome = path.join(sandbox.hermesHome, 'profiles', 'analyst')
  writeProviderHome(analystHome, provider.url)
  const aConfig = path.join(sandbox.hermesHome, 'config.yaml')
  const bConfig = path.join(analystHome, 'config.yaml')
  fs.writeFileSync(
    aConfig,
    agentConfig(provider.url, provider2.url, 'mock-other', `webapp:\n  enabled: true\n  port: ${await freePort()}\n`)
  )
  fs.writeFileSync(bConfig, agentConfig(provider.url, provider2.url, 'mock-alt'))
  // C = `writer`, saved on a built-in provider with no key anywhere in the sandbox: the catalog keeps
  // that provider as its current row, unauthenticated.
  const writerHome = path.join(sandbox.hermesHome, 'profiles', 'writer')
  writeProviderHome(writerHome, provider.url)
  fs.writeFileSync(
    path.join(writerHome, 'config.yaml'),
    agentConfig(provider.url, provider2.url, 'mock-writer').replace('  provider: mock\n', '  provider: openrouter\n')
  )
  let browser: Browser | null = null

  try {
    webappLaunchLink(sandbox)
    // The tab works on B, so B is also the window's active agent: its edit must not repaint the chat.
    const link = webappLaunchLink(sandbox, 'analyst')
    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const page = await (await browser.newContext({ viewport: { width: 1280, height: 860 } })).newPage()
    const ws = recordWebSockets(page)
    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 180_000 })

    // P07 setup: a chat already open on B, on B's current model.
    const u1 = `U1-pill${nonce}`
    provider.script(u1, [{ text: [`A1-pill${nonce} `, 'done'] }])
    await send(page, `${u1} hello`, 'Enter', ws)
    await expect(page.getByText(`A1-pill${nonce}`).first()).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => currentSessionId(page)).not.toBe('')
    const chatHash = await page.evaluate(() => location.hash)
    const chatSession = await currentSessionId(page)
    expect(provider.completions.find(entry => entry.marker === u1)?.body?.model).toBe('mock-alt')

    // ── Each card shows its agent's model ───────────────────────────────
    await openAgentsPage(page)
    const analystMain = page.getByRole('button', { name: /^analyst · /i })
    const cards = page.locator('.agent-directory-card[data-model]')
    const bPill = cards.filter({ has: analystMain }).getByRole('button', { name: /default model$/ })
    const writerMain = page.getByRole('button', { name: /^writer · /i })
    const aPill = cards
      .filter({ hasNot: analystMain })
      .filter({ hasNot: writerMain })
      .getByRole('button', { name: /default model$/ })
    await expect(aPill).toHaveCount(1, { timeout: 60_000 })
    await expect(aPill).toHaveText(/^mock.?other$/i)
    await expect(bPill).toHaveText(/^mock.?alt$/i)
    // The pill names the model only; its accessible name says whose default it is.
    await expect(bPill).toHaveAccessibleName(/^mock.?alt, analyst's default model$/i)

    // A narrow window keeps two cards per row: the pill moves under the name instead of
    // shrinking to a letter.
    await page.setViewportSize({ height: 860, width: 760 })
    await expect
      .poll(async () => {
        const [pill, name] = await Promise.all([
          bPill.boundingBox(),
          cards.filter({ has: analystMain }).locator('.agent-directory-card-name').boundingBox()
        ])

        return Boolean(pill && name && pill.width >= 60 && pill.y >= name.y + name.height)
      })
      .toBe(true)
    await page.setViewportSize({ height: 860, width: 1280 })

    // B's own page has read its config once: the pill's write must not leave that copy stale.
    await analystMain.click({ timeout: 30_000 })
    await expect(page.getByText('mock-alt', { exact: true })).toBeVisible()
    await openAgentsPage(page)

    // ── The pill opens B's Settings → Model picker: Provider, Model, defaults, then Apply ──
    const aBefore = sha(aConfig)
    const bBefore = readYaml(bConfig)
    await bPill.click({ timeout: 30_000 })
    const picker = page.getByRole('dialog', { name: /analyst's default model$/i })
    await expect(picker).toBeVisible()
    const providerSelect = picker.getByRole('combobox', { name: 'Provider' })
    const modelSelect = picker.getByRole('combobox', { name: 'Model' })
    await expect(providerSelect).toHaveText('Mock', { timeout: 60_000 })
    await expect(modelSelect).toHaveText('mock-alt')
    await expect(picker.getByRole('combobox', { name: 'Reasoning' })).toBeVisible()

    // ── Pick another provider and its model, and stage reasoning; only B's file changes ──
    await providerSelect.click()
    await page.getByRole('option', { name: 'Mock Two' }).click()
    await expect(providerSelect).toHaveText('Mock Two')
    await modelSelect.click()
    await page.getByRole('option', { name: 'mock-model', exact: true }).click()
    await expect(modelSelect).toHaveText('mock-model')
    const reasoning = picker.getByRole('combobox', { name: 'Reasoning' })
    await reasoning.click()
    await page.getByRole('option', { name: 'High', exact: true }).click()
    await expect(reasoning).toHaveText('High')
    // Nothing is written before Apply, as in Settings.
    expect(readYaml(bConfig)).toEqual(bBefore)
    // Apply, and close the picker at once: the save still lands and the card follows.
    await picker.getByRole('button', { name: 'Apply' }).click()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 10_000 })
    await expect(bPill).toHaveText(/^mock.?model$/i, { timeout: 60_000 })
    await expect.poll(() => readYaml(bConfig).model?.default, { timeout: 30_000 }).toBe('mock-model')
    await expect.poll(() => readYaml(bConfig).agent?.reasoning_effort, { timeout: 30_000 }).toBe('high')
    const bAfter = readYaml(bConfig)
    expect(bAfter.model?.provider).toMatch(/mock2$/)
    expect(sha(aConfig), "A's config.yaml is byte-identical").toBe(aBefore)
    await expect(aPill).toHaveText(/^mock.?other$/i)
    // Any backend config write stamps `_config_version`; the only other edit is the staged default.
    expect(changedPaths(bBefore, bAfter).filter(key => !key.startsWith('model.')).sort()).toEqual([
      '_config_version',
      'agent.reasoning_effort'
    ])

    // Reopen to verify both values round-trip through the owning agent's API.
    await bPill.click({ timeout: 30_000 })
    await expect(providerSelect).toHaveText('Mock Two', { timeout: 60_000 })
    await expect(modelSelect).toHaveText('mock-model')
    await expect(reasoning).toHaveText('High')

    // One Escape, at once, closes the picker, and focus goes back to the pill.
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 10_000 })
    await expect(bPill).toBeFocused()
    await analystMain.click({ timeout: 30_000 })
    await expect(page.getByText('mock-model', { exact: true })).toBeVisible()
    await expect(page.getByText('mock-alt', { exact: true })).toHaveCount(0)

    // ── P07: the open chat keeps its model; a new session on B starts on the new default ──
    await page.evaluate(hash => {
      location.hash = hash
    }, chatHash)
    await expect(page.getByText(`A1-pill${nonce}`).first()).toBeVisible({ timeout: 60_000 })
    const u2 = `U2-pill${nonce}`
    provider.script(u2, [{ text: [`A2-pill${nonce} `, 'done'] }])
    await send(page, `${u2} again`, 'Enter', ws)
    await expect(page.getByText(`A2-pill${nonce}`).first()).toBeVisible({ timeout: 120_000 })
    expect(provider.completions.find(entry => entry.marker === u2)?.body?.model).toBe('mock-alt')

    // A new chat with B, from the same window: it starts on B's new default.
    await page.evaluate(() => {
      location.hash = '#/'
    })
    await expect(page.getByText(`A1-pill${nonce}`)).toHaveCount(0, { timeout: 60_000 })
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })
    const u3 = `U3-pill${nonce}`
    provider2.script(u3, [{ text: [`A3-pill${nonce} `, 'done'] }])
    await send(page, `${u3} fresh`, 'Enter', ws)
    await expect(page.getByText(`A3-pill${nonce}`).first()).toBeVisible({ timeout: 120_000 })
    // ...on the provider and model the picker applied.
    expect(provider2.completions.find(entry => entry.marker === u3)?.body?.model).toBe('mock-model')
    expect(provider.completions.find(entry => entry.marker === u3)).toBeUndefined()
    await expect.poll(() => currentSessionId(page)).not.toBe(chatSession)

    // ── C's provider isn't signed in: the picker says so, and its button lands on C's Settings → Model ──
    const cConfig = path.join(writerHome, 'config.yaml')
    const cBefore = sha(cConfig)
    await openAgentsPage(page)
    // On the wire: the catalog the picker reads for C lists OpenRouter as its current row, unauthenticated.
    const cCatalog = page.waitForResponse(response => response.url().includes('/api/model/options'), {
      timeout: 60_000
    })
    await cards
      .filter({ has: writerMain })
      .getByRole('button', { name: /default model$/ })
      .click({ timeout: 30_000 })
    const cRows = ((await (await cCatalog).json()) as { providers?: { authenticated?: boolean; slug: string }[] })
      .providers
    expect(cRows?.find(row => row.slug === 'openrouter')?.authenticated).toBe(false)
    const cPicker = page.getByRole('dialog', { name: /writer's default model$/i })
    await expect(cPicker.getByText(/^OpenRouter isn't signed in for this agent\./)).toBeVisible({ timeout: 60_000 })
    await expect(cPicker.getByRole('button', { name: 'Apply' })).toHaveCount(0)
    await cPicker.getByRole('button', { name: 'Open agent settings' }).click()
    await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 10_000 })
    await expect(page.getByRole('heading', { level: 1, name: 'writer' })).toBeVisible({ timeout: 60_000 })
    await expect(
      page.getByRole('region', { name: 'Settings' }).getByRole('heading', { level: 2, name: 'Model' })
    ).toBeVisible()
    const landed = new URLSearchParams((await page.evaluate(() => location.hash)).split('?')[1] ?? '')
    expect([landed.get('agentProfile'), landed.get('tab')]).toEqual(['writer', 'config:model'])
    expect(sha(cConfig), "C's config.yaml is untouched").toBe(cBefore)
  } finally {
    await browser?.close().catch(() => undefined)

    for (const proc of sandboxProcesses(sandbox)) {
      try {
        process.kill(proc.pid, 'SIGKILL')
      } catch {
        /* already gone */
      }
    }

    await provider.close()
    await provider2.close()
    sandbox.cleanup()
  }
})
