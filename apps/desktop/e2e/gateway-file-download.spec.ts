/**
 * E2E regression for the gateway file download bridge (upstream #90580
 * family). The main-process handler behind `hermes:saveGatewayFile` must
 * ALWAYS reply: any failure resolves with a legible {saved: false, error}
 * carrying the real cause (404 from the backend, missing path, timeout) —
 * never Electron's opaque "reply was never sent", which is what an
 * uncloneable rejection or an unresolved handler produced.
 *
 * Deterministic IPC-level repro inside the running app: the bridge is called
 * with a path that cannot exist on the backend, so the gateway answers 404
 * and the normalized outcome must reach the renderer.
 *
 * Prerequisite: `npm run build` must have been run so dist/ exists.
 */
import { expect, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './core/harness'
import { startScriptedProvider } from './core/provider'

test.describe('gateway file download bridge always replies', () => {
  test('the main-process handler settles with a legible result instead of rejecting', async () => {
    test.setTimeout(360_000)
    const provider = await startScriptedProvider()
    const sandbox = createCoreSandbox('gateway-file-download')
    writeProviderHome(sandbox.hermesHome, provider.url)

    const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

    try {
      await waitForInteractive(app, page)

      const settlement = await page.evaluate(async () => {
        try {
          return {
            fulfilled: true as const,
            outcome: await (window as any).hermesDesktop.saveGatewayFile({
              path: '/definitively/missing/informe final ñandú.md',
              suggestedName: 'informe final ñandú.md'
            })
          }
        } catch (error) {
          return { fulfilled: false as const, rejection: (error as Error)?.message ?? String(error) }
        }
      })

      // A rejection is the pre-fix failure mode (uncloneable rejection surfaced
      // as "reply was never sent"): the bridge must settle with a result object,
      // so fail on the discriminator instead of letting a rejection match the
      // assertions below.
      expect(settlement.fulfilled).toBe(true)
      if (!settlement.fulfilled) {
        throw new Error(`window.hermesDesktop.saveGatewayFile rejected: ${settlement.rejection}`)
      }

      const outcome = settlement.outcome
      expect(outcome.saved).toBe(false)
      expect(outcome.canceled).toBeFalsy()
      const reason = String(outcome.error ?? '')
      expect(reason.toLowerCase()).not.toContain('reply was never sent')
      expect(reason.toLowerCase()).toMatch(/404|not found|no file data|missing/)

      const blank: any = await page.evaluate(() =>
        (window as any).hermesDesktop.saveGatewayFile({ path: '   ', suggestedName: 'x.md' })
      )
      expect(blank.saved).toBe(false)
      expect(blank.canceled).toBeFalsy()
      expect(blank.error).toBe('Missing gateway file path')
    } finally {
      await app.close().catch(() => undefined)
      await provider.close()
      sandbox.cleanup()
    }
  })
})
