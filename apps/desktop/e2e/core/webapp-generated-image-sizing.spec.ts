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
  composerDockTop: number
  horizontalOverflow: boolean
  items: ImageFrameMetric[]
  promptBottom: number
  usableHeight: number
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

async function measureViewportGeometry(page: Page, vp: ViewportSpec): Promise<ViewportGeometry> {
  await page.setViewportSize({ height: vp.height, width: vp.width })

  await page.evaluate(() => {
    const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')

    if (viewport) {
      viewport.scrollTop = 0
    }
  })

  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))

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
      composerDockTop: dockRect.top,
      horizontalOverflow: viewport.scrollWidth > viewport.clientWidth + 1,
      items,
      promptBottom: promptRect.bottom,
      usableHeight
    }
  }, ITEM_LABELS)
}

function assertViewportContainment(vp: ViewportSpec, geometry: ViewportGeometry): void {
  expect(geometry.horizontalOverflow, `${vp.name}: thread viewport has no horizontal scroll overflow`).toBe(false)
  expect(geometry.items).toHaveLength(ITEM_LABELS.length)

  for (const item of geometry.items) {
    expect(item.overflowsColumnRight, `${vp.name} ${item.label}: stays inside thread column`).toBe(false)
    expect(
      item.height,
      `${vp.name} ${item.label}: frame height (${Math.round(item.height)}px) fits inside usable chat height (${Math.round(geometry.usableHeight)}px)`
    ).toBeLessThanOrEqual(geometry.usableHeight + 1)
  }
}

async function assertDesktopFitAndLightbox(page: Page, geometry: ViewportGeometry): Promise<void> {
  const square = geometry.items.find(item => item.label === 'gen-square')!
  const landscape = geometry.items.find(item => item.label === 'gen-landscape')!

  // First generated 1:1 image is wholly visible between prompt and composer without scrolling.
  expect(square.top, '1280x800 gen-square starts below prompt').toBeGreaterThanOrEqual(geometry.promptBottom - 1)
  expect(square.bottom, '1280x800 gen-square clears composer dock').toBeLessThanOrEqual(geometry.composerDockTop + 1)

  // Preserves #74564 landscape preview width (40rem = 640px at 16px root font-size).
  expect(landscape.width, '1280x800 16:9 landscape spans full 40rem preview width').toBeGreaterThanOrEqual(638)
  expect(landscape.width).toBeLessThanOrEqual(642)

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

test('generated and inline images fit inside the chat viewport across viewports and expand in the lightbox', async () => {
  await withWebapp('generated-image-sizing', async (sandbox, _provider, browser) => {
    seedGeneratedImageSession(sandbox.hermesHome, sandbox.root, coreAppEnv(sandbox))
    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { height: 800, width: 1280 } })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))

      const sessionButton = page.getByRole('button', { name: new RegExp(SESSION_TITLE) }).first()
      await expect(sessionButton).toBeVisible({ timeout: 120_000 })
      await sessionButton.click()

      await expect(page.getByText('Done comparing generated images.')).toBeVisible({ timeout: 30_000 })
      await waitForDecodedImages(page, ITEM_LABELS.length)

      let desktopGeometry: ViewportGeometry | null = null

      for (const vp of VIEWPORTS) {
        const geometry = await measureViewportGeometry(page, vp)
        assertViewportContainment(vp, geometry)

        if (vp.name === '1280x800') {
          desktopGeometry = geometry
        }
      }

      // Restore 1280x800 before verifying initial fit + click-to-expand lightbox.
      desktopGeometry = await measureViewportGeometry(page, VIEWPORTS[0]!)
      await assertDesktopFitAndLightbox(page, desktopGeometry)
    } finally {
      await context.close()
    }
  })
})
