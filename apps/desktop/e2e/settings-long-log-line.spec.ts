import fs from 'node:fs'
import path from 'node:path'

import { type NoProviderFixture, setupNoProvider } from './fixtures'
import { expect, test } from './test'

// Settings › System › Logs › errors with a traceback line that has no break opportunity.
const LONG_LINE = `Traceback_${'segment'.repeat(260)}`

// Every built stylesheet: the Settings page styles live in a lazily loaded chunk, not index-*.css.
function rendererCss(): string {
  const assetsDir = path.resolve(import.meta.dirname, '..', 'dist', 'assets')
  const sheets = fs
    .readdirSync(assetsDir)
    .filter(file => file.endsWith('.css'))
    .sort()

  if (!sheets.some(file => fs.readFileSync(path.join(assetsDir, file), 'utf8').includes('.global-settings-overview'))) {
    throw new Error(`Settings stylesheet not found in ${assetsDir}`)
  }

  return sheets.map(file => fs.readFileSync(path.join(assetsDir, file), 'utf8')).join('\n')
}

let fixture: NoProviderFixture | null = null

test.beforeAll(async () => {
  fixture = await setupNoProvider()
})

test.afterAll(async () => {
  await fixture?.cleanup()
  fixture = null
})

// The redesigned Settings page stacks its sections in one-column grids. A long unbroken log line
// once sized that column to its own width, so every card on the page stretched past the window.
test('a long log line wraps inside the log box and never widens the Settings page', async () => {
  const page = fixture!.page

  await page.setContent(`
    <style>${rendererCss()}</style>
    <div data-testid="page" style="width: 480px">
      <div class="global-settings-overview">
        <section class="global-settings-section">
          <div class="global-settings-card" data-testid="card">Status</div>
        </section>
        <div class="system-logs-section">
          <details class="global-settings-disclosure system-logs-disclosure" open>
            <summary>Logs</summary>
            <div class="global-settings-disclosure-body">
              <div class="flex min-h-64 flex-col gap-2">
                <div class="relative h-full min-h-56 flex-1 rounded-lg border" data-testid="log-box">
                  <div class="h-full min-h-0 overflow-y-auto">
                    <div class="font-mono">
                      <pre class="whitespace-pre-wrap break-words" data-testid="line">${LONG_LINE}</pre>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </details>
        </div>
      </div>
    </div>
  `)

  const metrics = await page.getByTestId('page').evaluate(async element => {
    await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))

    const right = (testId: string) =>
      Math.round((element.querySelector(`[data-testid="${testId}"]`) as HTMLElement).getBoundingClientRect().right)

    return {
      cardRight: right('card'),
      lineRight: right('line'),
      logBoxRight: right('log-box'),
      pageRight: Math.round(element.getBoundingClientRect().right)
    }
  })

  expect(metrics.cardRight).toBeLessThanOrEqual(metrics.pageRight)
  expect(metrics.logBoxRight).toBeLessThanOrEqual(metrics.pageRight)
  expect(metrics.lineRight).toBeLessThanOrEqual(metrics.logBoxRight)
})
