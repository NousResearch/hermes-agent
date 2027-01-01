/**
 * The composer's model name shows in full up to 32 letters. A longer one is held to about that width,
 * so the message keeps the room. A name that is cut is cut once, in the middle, and its last characters
 * stay painted, so two versions of one model never look the same (#172952).
 *
 * Real Chromium against the composer fixture, no gateway: what is painted needs a real layout, and
 * the full text is in the DOM either way.
 */

import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const PILL = '[data-testid="model-pill"]'

/** Pairs that differ only at the end. */
const PAIRS = [
  ['DeepSeek-V4-Flash-Preview-Long-Context-256k-Rev2', 'DeepSeek-V4-Flash-Preview-Long-Context-256k-Rev3'],
  [
    'NemoChonk-Nano-95B-A7B-Preview-OO4e-Mtp-Instruct-Long-Context-256k-Reasoning-v2',
    'NemoChonk-Nano-95B-A7B-Preview-OO4e-Mtp-Instruct-Long-Context-256k-Reasoning-v3'
  ],
  [
    'openrouter/nemochonk/NemoChonk-Nano-95B-A7B-Preview-256k-Reasoning-v2',
    'openrouter/nemochonk/NemoChonk-Nano-95B-A7B-Preview-256k-Reasoning-v3'
  ],
  ['a'.repeat(40) + '2', 'a'.repeat(40) + '3'],
  ['W'.repeat(40) + '-v2', 'W'.repeat(40) + '-v3'],
  ['通义千问大规模语言模型超长上下文推理增强预览版本第二版', '通义千问大规模语言模型超长上下文推理增强预览版本第三版'],
  ['نموذج-لغوي-كبير-للسياق-الطويل-والاستدلال-المتقدم-الثاني', 'نموذج-لغوي-كبير-للسياق-الطويل-والاستدلال-المتقدم-الثالث'],
  ['hermes-4-405b', 'hermes-4-405c']
]

/** What may follow a name: a tag of the id's own, a speed, an account; or a plugin's own label. */
type Extra = { label?: string; listed?: string[]; speed?: 'priority' | 'ultrafast' }

const LONG = 'DeepSeek-V4-Preview-Long-Context-256k'

const TAGGED: ReadonlyArray<readonly [models: readonly [string, string], extra?: Extra]> = [
  ...['Thinking', 'Preview', 'Latest', 'Flash', 'Fast'].map(
    tag => [[`${LONG}-Rev102-${tag}`, `${LONG}-Rev103-${tag}`]] as const
  ),
  [[`${LONG}-Rev2`, `${LONG}-Rev3`], { speed: 'ultrafast' }],
  [[`${LONG}-Rev102`, `${LONG}-Rev103`], { speed: 'priority' }],
  [
    [`${LONG}-Rev2/Work Buddy`, `${LONG}-Rev3/Work Buddy`],
    { listed: ['Rev2', 'Rev3'].flatMap(rev => [`${LONG}-${rev}`, `${LONG}-${rev}/Work Buddy`]) }
  ],
  [
    [`${LONG}-Rev2-Flash/Trae CN`, `${LONG}-Rev3-Flash/Trae CN`],
    { listed: ['Rev2', 'Rev3'].flatMap(rev => [`${LONG}-${rev}-Flash`, `${LONG}-${rev}-Flash/Trae CN`]) }
  ]
]

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/composer-model-name`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'composer-model-name-fixture',
        configureServer(vite) {
          vite.middlewares.use('/composer-model-name-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/composer-model-name-test',
                  `<!doctype html><html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-composer-alignment.fixture.tsx"></script></body></html>`
                )
              )
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}composer-model-name-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Shows `model` and reads the pill's layout; null where the composer shows no name at all. */
function show(page: Page, model: string, extra: Extra = {}) {
  return page.evaluate(
    async ([name, selector, more]) => {
      ;(window as unknown as { setFixtureModel: (model: string, extra: Extra) => void }).setFixtureModel(name, more)
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))

      const visible = (el: Element | null | undefined) => (el?.getBoundingClientRect().width ? el : null)
      const pill = visible(document.querySelector(selector))
      const label = visible(pill?.querySelector('.portal-composer-model-name'))

      if (!pill || !label) {
        return null
      }

      // The width the whole text would take, from a copy outside the row.
      const copy = document.createElement('span')
      copy.style.cssText = `position:fixed;top:0;left:0;visibility:hidden;white-space:pre;font:${getComputedStyle(label).font};letter-spacing:${getComputedStyle(label).letterSpacing}`
      copy.textContent = label.textContent
      document.body.append(copy)
      const full = copy.getBoundingClientRect().width
      copy.remove()

      // The last character's own box, against the label that clips it.
      const texts = document.createTreeWalker(label, NodeFilter.SHOW_TEXT)
      let last = texts.nextNode()!

      for (let next = texts.nextNode(); next; next = texts.nextNode()) {
        last = next
      }

      const range = document.createRange()
      range.setStart(last, last.textContent!.length - 1)
      range.setEnd(last, last.textContent!.length)

      const surface = document.querySelector('[data-slot="composer-surface"]')!.getBoundingClientRect()
      const box = label.getBoundingClientRect()
      const end = range.getBoundingClientRect()

      const cut = [label, ...label.querySelectorAll('span')].filter(el => {
        const style = getComputedStyle(el)
        const inner = document.createRange()
        inner.selectNodeContents(el)

        // Fractions count: a box short by 0.06px still paints an ellipsis.
        return (
          style.textOverflow === 'ellipsis' &&
          !style.display.includes('flex') &&
          inner.getBoundingClientRect().width > el.getBoundingClientRect().width + 0.01
        )
      }).length

      return {
        controls: [...document.querySelectorAll('[data-slot="composer-surface"] button')]
          .map(el => el.getBoundingClientRect())
          .filter(at => at.width)
          .every(at => at.left >= surface.left - 0.5 && at.right <= surface.right + 0.5),
        cut,
        endPainted: end.left >= box.left - 0.5 && end.right <= box.right + 0.5,
        full,
        text: label.textContent,
        width: box.width
      }
    },
    [model, PILL, extra] as const
  )
}

for (const { hasTouch, shell, widths } of [
  { hasTouch: false, shell: 'portal', widths: [360, 420, 480, 560, 640, 800, 960] },
  { hasTouch: true, shell: 'portal', widths: [360, 420, 480, 560, 640, 800, 960] },
  { hasTouch: false, shell: 'classic', widths: [560, 640, 800, 960, 1440] }
]) {
  test(`the ending of a model name is always painted (${shell}, ${hasTouch ? 'touch' : 'mouse'})`, async () => {
    test.setTimeout(240_000)
    const context = await browser.newContext({ hasTouch, isMobile: hasTouch, viewport: { height: 840, width: 960 } })

    try {
      const page = await context.newPage()

      await page.goto(`${url}?stage=full&shell=${shell}`)
      await expect(page.locator(PILL)).toBeVisible({ timeout: 120_000 })
      await page.addStyleTag({ content: '*{caret-color:transparent!important;animation:none!important;transition:none!important}' })

      let named = 0

      for (const width of widths) {
        await page.setViewportSize({ height: 840, width })

        for (const pair of PAIRS) {
          const pictures: string[] = []

          for (const model of pair) {
            const seen = await show(page, model)

            if (!seen) {
              continue
            }

            const note = `${width}px ${model}: ${JSON.stringify(seen)}`
            const fits = seen.width >= seen.full - 1

            named += 1
            expect(seen.endPainted, note).toBe(true)
            expect(seen.controls, note).toBe(true)
            // One cut when it does not fit, none when it does.
            expect(seen.cut, note).toBe(fits ? 0 : 1)
            pictures.push((await page.locator(PILL).screenshot()).toString('base64'))
          }

          if (pictures.length === 2) {
            expect(pictures[0] === pictures[1], `${width}px: ${pair.join(' and ')} look the same`).toBe(false)
          }
        }
      }

      expect(named).toBeGreaterThan(PAIRS.length * 4)

      // The widest composer of each shell has room for any of these names.
      const latin = (await show(page, PAIRS[1][1]))!
      const average = latin.full / PAIRS[1][1].length

      for (const long of [PAIRS[0][0], PAIRS[1][1], PAIRS[5][0]]) {
        const seen = (await show(page, long))!
        const note = `${long}: ${JSON.stringify(seen)}`

        // A Chinese name is held to the same width as a Latin one.
        expect(Math.abs(seen.width - latin.width), note).toBeLessThanOrEqual(1)
        expect(seen.width, note).toBeGreaterThan(average * 30)
        expect(seen.width, note).toBeLessThan(average * 36)
        expect(seen.cut, note).toBe(1)
        expect(seen.endPainted, note).toBe(true)
      }

      // Up to 32 letters, a name is as wide as its text: 32 Latin ones, 16 Chinese ones.
      for (const free of ['DeepSeek-V4-Flash-Preview-256kv2', 'W'.repeat(32), '通义千问大模型超长上下文第二版本']) {
        const seen = (await show(page, free))!
        const note = `${free}: ${JSON.stringify(seen)}`

        expect(Math.abs(seen.width - seen.full), note).toBeLessThanOrEqual(1)
        expect(seen.cut, note).toBe(0)
      }
    } finally {
      await context.close()
    }
  })
}

/** Shows `model` with a tag and reads the end of its name and the tag's own box. */
async function showTagged(page: Page, model: string, extra?: Extra) {
  const seen = await show(page, model, extra)

  if (seen) {
    expect(seen.text, `${model} ${JSON.stringify(extra)}`).toContain(' · ')
  }

  return (
    seen &&
    page.evaluate(
      ([selector, text]) => {
        const label = document.querySelector(`${selector} .portal-composer-model-name`)!
        const nameEnd = text.indexOf(' · ')
        const texts = document.createTreeWalker(label, NodeFilter.SHOW_TEXT)
        let at = 0

        // The box a character is painted in: its own, inside every box that clips it.
        const painted = (index: number) => {
          texts.currentNode = label
          at = 0

          for (let node = texts.nextNode(); node; node = texts.nextNode()) {
            if (index < at + node.textContent!.length) {
              const range = document.createRange()
              range.setStart(node, index - at)
              range.setEnd(node, index - at + 1)
              const own = range.getBoundingClientRect()
              let [left, right] = [own.left, own.right]

              for (let box = node.parentElement!; label.contains(box); box = box.parentElement!) {
                left = Math.max(left, box.getBoundingClientRect().left)
                right = Math.min(right, box.getBoundingClientRect().right)
              }

              return Math.max(0, right - left) / own.width
            }

            at += node.textContent!.length
          }

          return 0
        }

        return {
          name: [painted(0), painted(nameEnd - 1), painted(nameEnd - 2), painted(nameEnd - 3)],
          tagEnd: painted(text.length - 1),
          text,
          width: label.getBoundingClientRect().width
        }
      },
      [PILL, seen.text!] as const
    )
  )
}

for (const shell of ['portal', 'classic']) {
  test(`a tag gives way before the end of the name does (${shell})`, async () => {
    test.setTimeout(240_000)
    const page = await browser.newPage({ viewport: { height: 840, width: 960 } })

    try {
      await page.goto(`${url}?stage=full&shell=${shell}`)
      await expect(page.locator(PILL)).toBeVisible({ timeout: 120_000 })
      await page.addStyleTag({ content: '*{caret-color:transparent!important;animation:none!important;transition:none!important}' })

      let compared = 0

      for (const width of [420, 560, 640, 960, 1440]) {
        await page.setViewportSize({ height: 840, width })

        for (const [models, extra] of TAGGED) {
          const pictures: string[] = []

          for (const model of models) {
            const seen = await showTagged(page, model, extra)

            if (!seen) {
              continue
            }

            const note = `${width}px ${model}: ${JSON.stringify(seen)}`

            expect(Math.min(...seen.name), note).toBeGreaterThan(0.9)
            pictures.push((await page.locator(PILL).screenshot()).toString('base64'))
          }

          if (pictures.length === 2) {
            compared += 1
            expect(pictures[0] === pictures[1], `${width}px: ${models.join(' and ')} look the same`).toBe(false)
          }
        }
      }

      expect(compared).toBeGreaterThan(TAGGED.length)

      // With the room for both, a name and its tag show whole.
      for (const model of ['gpt-6', 'claude-fable-5-1', 'hermes-4-405b']) {
        const seen = (await showTagged(page, model, { speed: 'ultrafast' }))!
        const whole = (await show(page, model, { speed: 'ultrafast' }))!
        const note = `${JSON.stringify(seen)} ${JSON.stringify(whole)}`

        expect(seen.text, note).toMatch(/ · Ultrafast$/)
        expect(Math.min(...seen.name, seen.tagEnd), note).toBeGreaterThan(0.9)
        expect(Math.abs(whole.width - whole.full), note).toBeLessThanOrEqual(1)
        expect(whole.cut, note).toBe(0)
      }

      // A plugin's label is one text, whatever it holds: its own ending stays.
      const label = `${'A plugin label · that goes on '.repeat(3)}· effort 7`
      const own = (await show(page, LONG, { label }))!

      expect(own.text).toBe(label)
      expect(own.endPainted, JSON.stringify(own)).toBe(true)
      expect(own.cut, JSON.stringify(own)).toBe(1)
    } finally {
      await page.close()
    }
  })
}
