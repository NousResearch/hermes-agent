import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'
import { deflateSync } from 'node:zlib'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, currentSessionId, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'
import { openWorkFolds } from './oracle'

const SESSION_ID = 'e2e-agent-screenshot-display'
const SESSION_TITLE = 'Staging dashboard capture'

function crc32(buf: Buffer): number {
  let c = 0xffffffff

  for (let i = 0; i < buf.length; i += 1) {
    c ^= buf[i]!

    for (let bit = 0; bit < 8; bit += 1) {
      c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0)
    }
  }

  return (c ^ 0xffffffff) >>> 0
}

function pngChunk(type: string, data: Buffer): Buffer {
  const head = Buffer.alloc(8)
  head.writeUInt32BE(data.length, 0)
  head.write(type, 4, 4, 'ascii')
  const tail = Buffer.alloc(4)
  tail.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])), 0)

  return Buffer.concat([head, data, tail])
}

/** Valid solid-color RGB PNG large enough that ZoomableImage's hover download
 *  button (32x32) sits cleanly in the corner without covering the click target. */
function makeSolidPng(width: number, height: number, r: number, g: number, b: number): Buffer {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8
  ihdr[9] = 2

  const stride = 1 + width * 3
  const raw = Buffer.alloc(stride * height)

  for (let y = 0; y < height; y += 1) {
    const row = y * stride
    raw[row] = 0

    for (let x = 0; x < width; x += 1) {
      raw[row + 1 + x * 3] = r
      raw[row + 2 + x * 3] = g
      raw[row + 3 + x * 3] = b
    }
  }

  return Buffer.concat([sig, pngChunk('IHDR', ihdr), pngChunk('IDAT', deflateSync(raw)), pngChunk('IEND', Buffer.alloc(0))])
}

const PNG_TEAL = makeSolidPng(240, 140, 14, 148, 136)
const PNG_AMBER = makeSolidPng(240, 140, 217, 119, 6)
const PNG_INDIGO = makeSolidPng(240, 140, 79, 70, 229)

function seedScreenshotSession(
  sandboxHome: string,
  hermesHome: string,
  env: Record<string, string>
): { browserShot: string; homeShot: string; spacedShot: string } {
  const capturesDir = path.join(sandboxHome, 'captures')
  const cacheImagesDir = path.join(hermesHome, 'cache', 'images')
  fs.mkdirSync(capturesDir, { recursive: true })
  fs.mkdirSync(cacheImagesDir, { recursive: true })

  const browserShot = path.join(capturesDir, 'browser-shot.png')
  const homeShot = path.join(cacheImagesDir, 'desktop-shot.png')
  const spacedShot = path.join(capturesDir, 'Screenshot 2026-12-07.png')

  fs.writeFileSync(browserShot, PNG_TEAL)
  fs.writeFileSync(homeShot, PNG_AMBER)
  fs.writeFileSync(spacedShot, PNG_INDIGO)

  const assistantMarkdown = [
    'Captured the staging dashboard views:',
    '',
    `![Browser capture](file://${browserShot})`,
    '',
    '![Home cache capture](~/.hermes/cache/images/desktop-shot.png)',
    '',
    `![Spaced capture](<${spacedShot}>)`
  ].join('\n')

  const python = process.env.HERMES_E2E_PYTHON || 'python3'

  const script = `
import json, sys
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

home = Path(sys.argv[1])
sid = sys.argv[2]
title = sys.argv[3]
shot_path = sys.argv[4]
reply_md = sys.argv[5]

tool_result = json.dumps({
    "success": True,
    "exit_code": 0,
    "output": "Captured staging dashboard viewport.",
    "screenshot_path": shot_path,
})

with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(
        NewSession(
            session_id=sid,
            source="desktop",
            model="mock-model",
            user_id=host_owner_subject(),
            profile_name="default",
        )
    )
    db.sessions.set_title(sid, title)
    db.messages.append_batch(sid, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "Capture the staging dashboard and show me the screenshots."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-browser-shot-1",
                    "type": "function",
                    "function": {
                        "name": "browser_exec",
                        "arguments": json.dumps({"code": "# Capturing staging dashboard\\ncapture_screenshot()"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": tool_result,
            "tool_call_id": "call-browser-shot-1",
            "tool_name": "browser_exec",
        },
        {"role": "assistant", "content": reply_md},
    ]])
`

  execFileSync(python, ['-c', script, hermesHome, SESSION_ID, SESSION_TITLE, browserShot, assistantMarkdown], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })

  return { browserShot, homeShot, spacedShot }
}

test('Webapp renders file://, ~/, spaced-path markdown screenshots and tool screenshot_path inline without blocking', async () => {
  await withWebapp('agent-screenshot-display', async (sandbox, _provider, browser) => {
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-theme-v2': 'portal',
        'hermes-desktop-tips-enabled-v1': 'false',
        'hermes.desktop.guidance.v1': JSON.stringify({
          ...(JSON.parse(DISCOVERY_SPLASHES_SEEN['hermes.desktop.guidance.v1']) as Record<string, string>),
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )
    seedScreenshotSession(sandbox.home, sandbox.hermesHome, coreAppEnv(sandbox))

    const context = await browser.newContext({ viewport: { width: 1280, height: 800 } })

    try {
      const page = await context.newPage()
      const consoleErrors: string[] = []
      const pageErrors: string[] = []
      const resumeIds = new Set<string>()
      let wsConnected = false
      let resumeSettled = false
      page.on('console', msg => {
        if (msg.type() === 'error') {
          consoleErrors.push(msg.text())
        }
      })
      page.on('pageerror', error => pageErrors.push(error.message))
      page.on('websocket', socket => {
        if (!socket.url().includes('/api/ws')) {
          return
        }

        wsConnected = true
        socket.on('framesent', frame => {
          try {
            const msg = JSON.parse(String(frame.payload))
            const targetSession = msg?.params?.session_id ?? msg?.params?.sessionId

            if (
              (msg?.method === 'session.resume' || msg?.method === 'session.open') &&
              msg.id != null &&
              targetSession === SESSION_ID
            ) {
              resumeIds.add(String(msg.id))
            }
          } catch {
            /* ignore non-JSON frames */
          }
        })
        socket.on('framereceived', frame => {
          try {
            const msg = JSON.parse(String(frame.payload))

            if (msg?.id != null && resumeIds.has(String(msg.id))) {
              resumeSettled = true
            }
          } catch {
            /* ignore non-JSON frames */
          }
        })
      })

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      // Wait for the WebSocket session channel and session.resume RPC to finish
      // before opening the lightbox, so a late $activeSessionId update cannot
      // reset the lightbox immediately after the click.
      await expect.poll(() => wsConnected, { timeout: 30_000 }).toBe(true)

      const sessionButton = page.getByRole('button', { name: new RegExp(SESSION_TITLE) }).first()
      await expect(sessionButton).toBeVisible({ timeout: 30_000 })
      await sessionButton.click()

      await expect.poll(() => currentSessionId(page), { timeout: 30_000 }).toBe(SESSION_ID)
      await expect.poll(() => resumeSettled, { timeout: 30_000 }).toBe(true)
      await expect(page.getByText('Captured the staging dashboard views:')).toBeVisible({ timeout: 30_000 })

      // None of the filesystem-path markdown screenshots should be blocked by Streamdown hardening.
      await expect(page.getByText(/Image blocked/)).toHaveCount(0)

      for (const alt of ['Browser capture', 'Home cache capture', 'Spaced capture']) {
        const img = page.getByRole('img', { name: alt })
        await expect(img).toBeVisible({ timeout: 15_000 })
        await expect
          .poll(() =>
            img.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth === 240 && el.naturalHeight === 140)
          )
          .toBe(true)
      }

      // Scroll away from the live edge before clicking content above it.
      const transcript = page.locator('[data-slot="aui_thread-viewport"]').first()
      await transcript.hover()
      await page.mouse.wheel(0, -600)
      await expect.poll(() => transcript.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop)).toBeGreaterThan(0)

      // Clicking a rendered screenshot opens the zoomable lightbox dialog.
      await page.getByRole('img', { name: 'Browser capture' }).click()
      const dialog = page.getByRole('dialog')
      await expect(dialog.locator('img')).toBeVisible({ timeout: 10_000 })
      await page.keyboard.press('Escape')
      await expect(dialog).toHaveCount(0)

      // Expanding the browser_exec tool row previews its screenshot_path image inline. The settled
      // turn's calls sit in its "Worked for" fold (532a8133ae01); open it first, as a user would.
      await openWorkFolds(page)
      const toolToggle = page.getByRole('button', { name: /browser_exec|Capturing staging dashboard/i }).first()
      await expect(toolToggle).toBeVisible({ timeout: 15_000 })
      await toolToggle.click()
      const toolBody = page.locator('[data-slot="tool-entry-body"]').first()
      await expect(toolBody).toBeVisible({ timeout: 15_000 })
      const toolImage = toolBody.locator('[data-slot="aui_markdown-image"] img').first()
      await expect(toolImage).toBeVisible({ timeout: 15_000 })
      await expect
        .poll(() =>
          toolImage.evaluate(
            (el: HTMLImageElement) => el.complete && el.naturalWidth === 240 && el.naturalHeight === 140
          )
        )
        .toBe(true)

      expect(pageErrors).toEqual([])
      expect(consoleErrors).toEqual([])
    } finally {
      await context.close().catch(() => undefined)
    }
  })
})
