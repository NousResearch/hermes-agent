/**
 * HADESK-133: generated and inline transcript images must fit inside the visible
 * chat viewport between the user prompt and the composer dock across desktop,
 * short, split-pane, and compact viewports, while preserving #74564's 40rem
 * landscape preview width and meaningful click-to-expand ImageLightbox zoom.
 */

import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SESSION_ID = 'e2e-generated-image-sizing'
const SESSION_TITLE = 'Generated image sizing E2E'

interface ViewportSpec {
  height: number
  name: string
  width: number
}

interface ImageFrameMetric {
  bottom: number
  height: number
  label: string
  overflowsColumnRight: boolean
  top: number
  width: number
}

interface ViewportGeometry {
  bottomBound: number
  horizontalOverflow: boolean
  items: ImageFrameMetric[]
  promptBottom: number
  usableHeight: number
}

interface ScrolledFrameBounds {
  bottom: number
  bottomBound: number
  label: string
  promptBottom: number
  top: number
}

const VIEWPORTS: readonly ViewportSpec[] = [
  { height: 800, name: '1280x800', width: 1280 },
  { height: 680, name: '1024x680', width: 1024 },
  { height: 600, name: '1280x600', width: 1280 },
  { height: 700, name: '640x700', width: 640 },
  { height: 700, name: '390x700', width: 390 }
]

const ITEM_LABELS = ['gen-square', 'gen-portrait', 'gen-landscape', 'md-square'] as const

function svgMarkup(width: number, height: number, fill: string, stroke: string, label: string): string {
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<rect width="${width}" height="${height}" fill="${fill}" />`,
    `<rect x="12" y="12" width="${width - 24}" height="${height - 24}" fill="none" stroke="${stroke}" stroke-width="20" />`,
    `<text x="50%" y="50%" text-anchor="middle" fill="#ffffff" font-family="sans-serif" font-size="48">${label}</text>`,
    '</svg>'
  ].join('')
}

function seedGeneratedImageSession(hermesHome: string, sandboxRoot: string, env: Record<string, string>): void {
  const files = {
    landscape: path.join(sandboxRoot, 'landscape.svg'),
    mdSquare: path.join(sandboxRoot, 'md-square.svg'),
    portrait: path.join(sandboxRoot, 'portrait.svg'),
    square: path.join(sandboxRoot, 'square.svg')
  }

  fs.writeFileSync(files.square, svgMarkup(1024, 1024, '#143866', '#88ccff', 'GEN 1:1'))
  fs.writeFileSync(files.portrait, svgMarkup(1080, 1920, '#4a1b5c', '#e099ff', 'GEN 9:16'))
  fs.writeFileSync(files.landscape, svgMarkup(1600, 900, '#164d3b', '#7ef0c2', 'GEN 16:9'))
  fs.writeFileSync(files.mdSquare, svgMarkup(1024, 1024, '#1d3c52', '#a8d8ff', 'MD 1:1'))

  const python = process.env.HERMES_E2E_PYTHON || 'python3'

  const script = `
import json, sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

home = Path(sys.argv[1])
sid = sys.argv[2]
title = sys.argv[3]
files = json.loads(sys.argv[4])

with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
    db.sessions.set_title(sid, title)
    db.messages.append_batch(sid, [NewMessage.from_live(m) for m in [
        {
            "role": "user",
            "content": "Compare generated images across shapes.\\nPrompt: cyanotype cupped hand cradling a glowing orb\\nwith Prussian blue light rays.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "img-sq", "type": "function", "function": {"name": "image_generate", "arguments": json.dumps({"prompt": "square", "aspect_ratio": "square"})}},
                {"id": "img-pt", "type": "function", "function": {"name": "image_generate", "arguments": json.dumps({"prompt": "portrait", "aspect_ratio": "portrait"})}},
                {"id": "img-ls", "type": "function", "function": {"name": "image_generate", "arguments": json.dumps({"prompt": "landscape", "aspect_ratio": "landscape"})}},
            ],
        },
        {"role": "tool", "content": json.dumps({"success": True, "image": files["square"], "modality": "text", "upscaled": False}), "tool_call_id": "img-sq", "tool_name": "image_generate"},
        {"role": "tool", "content": json.dumps({"success": True, "image": files["portrait"], "modality": "text", "upscaled": False}), "tool_call_id": "img-pt", "tool_name": "image_generate"},
        {"role": "tool", "content": json.dumps({"success": True, "image": files["landscape"], "modality": "text", "upscaled": False}), "tool_call_id": "img-ls", "tool_name": "image_generate"},
        {
            "role": "assistant",
            "content": f"Inline comparison image:\\n\\nMEDIA:{files['mdSquare']}\\n\\nDone comparing generated images.",
        },
    ]])
`

  execFileSync(python, ['-c', script, hermesHome, SESSION_ID, SESSION_TITLE, JSON.stringify(files)], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })
}

async function waitForDecodedImages(page: Page, expectedCount: number): Promise<void> {
  await page.waitForFunction(
    count => {
      const imgs = [
        ...document.querySelectorAll<HTMLImageElement>(
          '[data-slot="aui_generated-image"] img, [data-slot="aui_markdown-image"] img'
        )
      ]

      return imgs.length === count && imgs.every(img => img.complete && img.naturalWidth > 0)
    },
    expectedCount,
    { timeout: 30_000 }
  )
}

async function scrollViewportToTop(page: Page): Promise<void> {
  // Let ResizeObserver (use-stick-to-bottom) settle from any viewport change,
  // then escape follow mode with an upward wheel before snapping to top so a
  // delayed follow-bottom tick never pulls scrollTop back to the end.
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))

  const box = await page.locator('[data-slot="aui_thread-viewport"]').boundingBox()

  if (box) {
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    await page.mouse.wheel(0, -200)
  }

  await page.evaluate(() => {
    const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!

    viewport.scrollTop = 0
  })

  await expect
    .poll(async () => {
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))

      return page.evaluate(() => {
        const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!

        if (viewport.scrollTop > 0) {
          viewport.scrollTop = 0

          return -1
        }

        return viewport.scrollTop
      })
    })
    .toBe(0)
}

async function measureViewportGeometry(page: Page, vp: ViewportSpec): Promise<ViewportGeometry> {
  await page.setViewportSize({ height: vp.height, width: vp.width })
  await scrollViewportToTop(page)

  return page.evaluate((labels: readonly string[]) => {
    const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
    const content = document.querySelector<HTMLElement>('[data-slot="aui_thread-content"]')!
    const prompt = document.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
    const dock = document.querySelector<HTMLElement>('[data-slot="composer-dock"]')!

    const vRect = viewport.getBoundingClientRect()
    const cRect = content.getBoundingClientRect()
    const promptRect = prompt.getBoundingClientRect()
    const dockRect = dock.getBoundingClientRect()

    const bottomBound = Math.min(vRect.bottom, dockRect.top)
    const usableHeight = bottomBound - promptRect.bottom

    const frames = [
      ...document.querySelectorAll<HTMLElement>('[data-slot="aui_generated-image"], [data-slot="aui_markdown-image"]')
    ]

    const items = frames.map((el, idx) => {
      const rect = el.getBoundingClientRect()

      return {
        bottom: rect.bottom,
        height: rect.height,
        label: labels[idx] ?? `item-${idx}`,
        overflowsColumnRight: rect.right > cRect.right + 1,
        top: rect.top,
        width: rect.width
      }
    })

    return {
      bottomBound,
      horizontalOverflow: viewport.scrollWidth > viewport.clientWidth + 1,
      items,
      promptBottom: promptRect.bottom,
      usableHeight
    }
  }, ITEM_LABELS)
}

async function scrollFrameIntoViewAndMeasure(page: Page, index: number, label: string): Promise<ScrolledFrameBounds> {
  // Align twice across animation frames: moving off scrollTop=0 can engage the
  // sticky prompt clamp and change prompt.bottom on the first scroll.
  for (let pass = 0; pass < 2; pass++) {
    await page.evaluate(idx => {
      const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
      const prompt = document.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
      const frames = [
        ...document.querySelectorAll<HTMLElement>('[data-slot="aui_generated-image"], [data-slot="aui_markdown-image"]')
      ]
      const target = frames[idx]!
      const delta = target.getBoundingClientRect().top - prompt.getBoundingClientRect().bottom

      viewport.scrollTop = Math.max(0, viewport.scrollTop + delta)
    }, index)

    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  }

  return page.evaluate(
    ({ idx, itemLabel }) => {
      const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
      const prompt = document.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
      const dock = document.querySelector<HTMLElement>('[data-slot="composer-dock"]')!
      const frames = [
        ...document.querySelectorAll<HTMLElement>('[data-slot="aui_generated-image"], [data-slot="aui_markdown-image"]')
      ]

      const vRect = viewport.getBoundingClientRect()
      const promptRect = prompt.getBoundingClientRect()
      const dockRect = dock.getBoundingClientRect()
      const rect = frames[idx]!.getBoundingClientRect()

      return {
        bottom: rect.bottom,
        bottomBound: Math.min(vRect.bottom, dockRect.top),
        label: itemLabel,
        promptBottom: promptRect.bottom,
        top: rect.top
      }
    },
    { idx: index, itemLabel: label }
  )
}

function assertFrameBetweenPromptAndComposer(
  vpName: string,
  label: string,
  top: number,
  bottom: number,
  promptBottom: number,
  bottomBound: number
): void {
  expect(
    top,
    `${vpName} ${label}: frame top (${Math.round(top)}px) starts below prompt (${Math.round(promptBottom)}px)`
  ).toBeGreaterThanOrEqual(promptBottom - 1)
  expect(
    bottom,
    `${vpName} ${label}: frame bottom (${Math.round(bottom)}px) clears composer dock (${Math.round(bottomBound)}px)`
  ).toBeLessThanOrEqual(bottomBound + 1)
}

async function assertViewportContainment(page: Page, vp: ViewportSpec, geometry: ViewportGeometry): Promise<void> {
  expect(geometry.horizontalOverflow, `${vp.name}: thread viewport has no horizontal scroll overflow`).toBe(false)
  expect(geometry.items).toHaveLength(ITEM_LABELS.length)

  for (const item of geometry.items) {
    expect(item.overflowsColumnRight, `${vp.name} ${item.label}: stays inside thread column`).toBe(false)
    expect(
      item.height,
      `${vp.name} ${item.label}: frame height (${Math.round(item.height)}px) fits inside usable chat height (${Math.round(geometry.usableHeight)}px)`
    ).toBeLessThanOrEqual(geometry.usableHeight + 1)
  }

  // First frame must sit wholly between prompt and composer at scrollTop=0 (including any top gap).
  const first = geometry.items[0]!
  assertFrameBetweenPromptAndComposer(
    vp.name,
    first.label,
    first.top,
    first.bottom,
    geometry.promptBottom,
    geometry.bottomBound
  )

  // Every later frame must fit wholly between the sticky prompt and composer when scrolled into place.
  for (let idx = 1; idx < geometry.items.length; idx++) {
    const scrolled = await scrollFrameIntoViewAndMeasure(page, idx, geometry.items[idx]!.label)
    assertFrameBetweenPromptAndComposer(
      vp.name,
      scrolled.label,
      scrolled.top,
      scrolled.bottom,
      scrolled.promptBottom,
      scrolled.bottomBound
    )
  }
}

async function assertDesktopFitAndLightbox(page: Page, geometry: ViewportGeometry): Promise<void> {
  const square = geometry.items.find(item => item.label === 'gen-square')!
  const landscape = geometry.items.find(item => item.label === 'gen-landscape')!

  // Preserves #74564 landscape preview size (40rem = 640x360 at 16px root font-size).
  expect(landscape.width, '1280x800 16:9 landscape spans full 40rem preview width').toBeGreaterThanOrEqual(638)
  expect(landscape.width).toBeLessThanOrEqual(642)
  expect(landscape.height, '1280x800 16:9 landscape preserves 360px height').toBeGreaterThanOrEqual(358)
  expect(landscape.height).toBeLessThanOrEqual(362)

  // Clicking opens ImageLightbox meaningfully larger than the inline preview.
  await page.locator('[data-slot="aui_generated-image"] button').first().click()
  const dialog = page.locator('[data-slot="dialog-content"][data-variant="media-lightbox"]')
  await expect(dialog).toBeVisible({ timeout: 5_000 })

  const lightboxHeight = await dialog.locator('img').evaluate(el => el.getBoundingClientRect().height)

  expect(
    lightboxHeight,
    `lightbox (${Math.round(lightboxHeight)}px) expands visibly beyond inline square (${Math.round(square.height)}px)`
  ).toBeGreaterThan(square.height * 1.25)

  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden({ timeout: 5_000 })
}

test('switching dark themes during a generated image fade releases the placeholder canvas', async () => {
  await withWebapp('generated-image-theme', async (sandbox, _provider, browser) => {
    seedGeneratedImageSession(sandbox.hermesHome, sandbox.root, coreAppEnv(sandbox))
    const page = await browser.newPage({ colorScheme: 'dark', reducedMotion: 'no-preference' })

    try {
      await page.goto(webappLaunchLink(sandbox))
      const session = page.getByRole('button', { name: SESSION_TITLE }).first()
      await expect(session).toBeVisible({ timeout: 120_000 })

      // Deliver a peer window's theme pick when the placeholder starts fading, not on a timer.
      await page.evaluate(() => {
        const switchSkin = (event: TransitionEvent) => {
          const target = event.target
          if (!(target instanceof Element) || !target.matches('[data-slot="aui_generated-image"] > div:has(canvas)')) {
            return
          }
          document.removeEventListener('transitionrun', switchSkin)
          const key = 'hermes-desktop-theme-v2'
          localStorage.setItem(key, 'noir')
          window.dispatchEvent(new StorageEvent('storage', { key, newValue: 'noir' }))
        }
        document.addEventListener('transitionrun', switchSkin)
      })
      await session.click()
      await waitForDecodedImages(page, ITEM_LABELS.length)
      await expect(page.locator('html')).toHaveAttribute('data-hermes-theme', 'noir', { timeout: 5000 })
      await expect(page.locator('[data-slot="aui_generated-image"] canvas')).toHaveCount(0, { timeout: 5000 })
    } finally {
      await page.close()
    }
  })
})

test('generated and inline images fit inside the chat viewport across viewports and expand in the lightbox', async () => {
  await withWebapp('generated-image-sizing', async (sandbox, _provider, browser) => {
    seedGeneratedImageSession(sandbox.hermesHome, sandbox.root, coreAppEnv(sandbox))
    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { height: 800, width: 1280 } })

    try {
      const page = await context.newPage()
      // Pin prompts so the compact 390x700 viewport keeps a sticky prompt to bound the frames below.
      await page.addInitScript(() => localStorage.setItem('hermes.desktop.promptPinned', 'true'))
      await page.goto(webappLaunchLink(sandbox))

      const sessionButton = page.getByRole('button', { name: new RegExp(SESSION_TITLE) }).first()
      await expect(sessionButton).toBeVisible({ timeout: 120_000 })
      await sessionButton.click()

      await expect(page.getByText('Done comparing generated images.')).toBeVisible({ timeout: 30_000 })
      await waitForDecodedImages(page, ITEM_LABELS.length)

      for (const vp of VIEWPORTS) {
        const geometry = await measureViewportGeometry(page, vp)
        await assertViewportContainment(page, vp, geometry)
      }

      // Restore 1280x800 before verifying desktop landscape width + click-to-expand lightbox.
      const desktopGeometry = await measureViewportGeometry(page, VIEWPORTS[0]!)
      await assertDesktopFitAndLightbox(page, desktopGeometry)
    } finally {
      await context.close()
    }
  })
})
