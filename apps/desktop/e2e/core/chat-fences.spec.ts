import { expect, type Locator, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, send, waitForInteractive, writeProviderHome } from './harness'
import { gate, startScriptedProvider } from './provider'

const PROMPT = 'U1-chatfences'
const TOKEN = 'x'.repeat(180)
const SOURCE = [
  'function example() {',
  `  const value = "${TOKEN}"`,
  ...Array.from({ length: 24 }, (_, index) => `  // line ${index}`),
  '  return value',
  '}'
].join('\n')
const PLAIN = `Reference ${TOKEN}  @url:\`https://example.com/item\`  `
const REPLY = [
  '```ts', SOURCE, '```', '',
  '```text', PLAIN, '```', '',
  '```', `Identifier ${TOKEN}`, '```', '',
  'End of fence example.'
].join('\n')

function fenceLayout(card: Locator) {
  return card.evaluate(element => {
    const code = element.querySelector('code')!
    const range = document.createRange()
    range.selectNodeContents(code)
    const rects = Array.from(range.getClientRects())
    const ancestors: Element[] = []
    for (let node: Element | null = code; node && element.contains(node); node = node.parentElement) {
      ancestors.push(node)
    }
    const horizontal = ancestors.filter(node =>
      /^(auto|scroll)$/.test(getComputedStyle(node).overflowX) && node.scrollWidth > node.clientWidth + 1
    )
    const vertical = ancestors.filter(node =>
      /^(auto|scroll)$/.test(getComputedStyle(node).overflowY) && node.scrollHeight > node.clientHeight + 1
    )
    return {
      horizontal: horizontal.length,
      vertical: vertical.length,
      contained: rects.every(rect => rect.right <= element.getBoundingClientRect().right + 1),
      selectable: getComputedStyle(code).userSelect === 'text',
      lines: new Set(rects.filter(rect => rect.width > 0).map(rect => rect.top)).size
    }
  })
}

test('ordinary fences scroll with chat and only source lines pan sideways', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('chat-fences')
  const finish = gate()
  writeProviderHome(sandbox.hermesHome, provider.url)
  provider.script(PROMPT, [{ text: [REPLY], holdBeforeFinish: finish }])
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  try {
    await waitForInteractive(app, page)
    const viewport = page.locator('[data-slot="aui_thread-viewport"]').first()
    await page.addStyleTag({ content: '[data-slot="aui_assistant-message-content"] .aui-md { max-width: 300px }' })
    await send(page, PROMPT)

    const source = viewport.locator('[data-slot="code-card"]').filter({ hasText: 'function example()' })
    const tagged = viewport.locator('[data-slot="code-card"]').filter({ hasText: 'Reference ' })
    const untagged = viewport.locator('[data-slot="code-card"]').filter({ hasText: 'Identifier ' })
    await expect(source).toHaveAttribute('data-streaming', 'true')
    await expect(tagged).toBeAttached()
    await expect(untagged).toBeAttached()

    for (const phase of ['streaming', 'highlighted']) {
      if (phase === 'highlighted') {
        finish.open()
        await expect(source.getByTestId('shiki-container')).toBeAttached()
      }
      const layout = await fenceLayout(source)
      expect.soft(layout, phase).toMatchObject({ horizontal: 1, vertical: 0, selectable: true, lines: 28 })
      for (const card of [tagged, untagged]) {
        const plain = await fenceLayout(card)
        expect.soft(plain, phase).toMatchObject({ horizontal: 0, vertical: 0, contained: true, selectable: true })
        expect.soft(plain.lines, phase).toBeGreaterThan(1)
      }
    }

    await viewport.evaluate(element => { element.scrollTop = 0 })
    const scroller = source.locator('[data-slot="code-card-body"]')
    await scroller.hover({ position: { x: 20, y: 30 } })
    await page.mouse.wheel(160, 0)
    await expect.poll(() => scroller.evaluate(element => element.scrollLeft), { timeout: 5_000 }).toBeGreaterThan(0)
    const top = await viewport.evaluate(element => element.scrollTop)
    await page.mouse.wheel(0, 160)
    await expect.poll(() => viewport.evaluate(element => element.scrollTop), { timeout: 5_000 }).toBeGreaterThan(top)

    const copy = source.getByRole('button')
    await copy.click()
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toBe(SOURCE)

    await tagged.getByRole('button').click()
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toBe(
      `Reference ${TOKEN}  https://example.com/item  `
    )
  } finally {
    finish.open()
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
