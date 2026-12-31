import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const PLUGIN_ID = 'approval-focus-probe'

function writePlugin(home: string): void {
  const dir = path.join(home, 'desktop-plugins', PLUGIN_ID)
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(
    path.join(dir, 'plugin.js'),
    `
import { host, ROUTES_AREA } from '@hermes/plugin-sdk'
import { jsx } from 'react/jsx-runtime'
let target
export default {
  id: '${PLUGIN_ID}', name: 'Approval focus probe',
  register(ctx) {
    ctx.register({ id: 'page', area: ROUTES_AREA, data: { path: '/${PLUGIN_ID}' }, render: () =>
      jsx('div', { children: [
        jsx('button', { children: 'Remember approval', onClick: async event => {
          const sessionId = host.state.focusedSessionId.get()
          const storedId = host.state.focusedStoredSessionId.get()
          const result = await host.request('approval.pending', { session_id: sessionId })
          target = { storedId, requestId: result.approvals[0].request_id }
          event.target.setAttribute('data-remembered-request', target.requestId)
        }}),
        jsx('button', { children: 'Open remembered approval', onClick: () =>
          host.openSession(target.storedId, { focus: 'approval', requestId: target.requestId }) })
      ] })
    })
  }
}
`
  )
}

test('plugin openSession focuses a pending approval, but a settled hint never focuses the next request', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('plugin-approval-focus')
  writeProviderHome(sandbox.hermesHome, provider.url, '', 'manual')
  writePlugin(sandbox.hermesHome)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)
  const nonce = path
    .basename(sandbox.root)
    .replace(/[^a-zA-Z0-9]/g, '')
    .toLowerCase()
  const card = page.locator('[data-slot="tool-approval-card"]').filter({ visible: true })

  try {
    await waitForInteractive(app, page)
    for (const n of [1, 2]) {
      provider.script(`U${n}-${nonce}`, [
        { toolCalls: [{ name: 'terminal', args: { command: `rm -rf approval-focus-probe-${nonce}-${n}` } }] },
        { text: [`DONE${n}-${nonce}`] }
      ])
    }
    await send(page, `U1-${nonce} request a command approval`, 'Enter', ws)
    await expect(card).toHaveCount(1, { timeout: 120_000 })
    const requestId = await card.getAttribute('data-request-id')
    expect(requestId).toBeTruthy()
    const storedId = await currentSessionId(page)

    await page.evaluate(id => {
      window.location.hash = `#/${id}`
    }, PLUGIN_ID)
    const remember = page.getByRole('button', { name: 'Remember approval', exact: true })
    await remember.click()
    await expect(remember).toHaveAttribute('data-remembered-request', requestId!)
    await page.getByRole('button', { name: 'Open remembered approval', exact: true }).click()
    await expect.poll(() => currentSessionId(page)).toBe(storedId)
    await expect(card).toHaveAttribute('data-request-id', requestId!)
    await expect(card).toBeFocused({ timeout: 10_000 })
    await expect(card).toBeInViewport()
    // Opening is navigation only: the real backend is still blocked on this card.
    expect(provider.completions.some(c => c.marker === `U1-${nonce}` && c.step === 1)).toBe(false)

    await card.locator('[data-approval-deny]').click()
    await expect(page.getByText(`DONE1-${nonce}`, { exact: true })).toBeVisible()
    await expect(card).toHaveCount(0)

    await send(page, `U2-${nonce} request another command approval`, 'Enter', ws)
    await expect(card).toHaveCount(1)
    const nextRequestId = await card.getAttribute('data-request-id')
    expect(nextRequestId).not.toBe(requestId)
    await page.evaluate(id => {
      window.location.hash = `#/${id}`
    }, PLUGIN_ID)
    // Deliberately reuse the plugin's remembered (now settled) request, without refreshing it.
    await page.getByRole('button', { name: 'Open remembered approval', exact: true }).click()
    await expect.poll(() => currentSessionId(page)).toBe(storedId)
    await expect(card).toHaveAttribute('data-request-id', nextRequestId!)
    await page.evaluate(
      () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    )
    await expect(card).not.toBeFocused()
    expect(provider.completions.some(c => c.marker === `U2-${nonce}` && c.step === 1)).toBe(false)
    await card.locator('[data-approval-deny]').click()
    await expect(page.getByText(`DONE2-${nonce}`, { exact: true })).toBeVisible()
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
