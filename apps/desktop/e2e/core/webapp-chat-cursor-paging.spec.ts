import { execFileSync } from 'node:child_process'

import { expect, type Locator, type Page, test } from '@playwright/test'

import { coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const SEG1_ID = 'e2e-cursor-seg-1'
const SEG2_ID = 'e2e-cursor-seg-2'
const SEG3_ID = 'e2e-cursor-seg-3'
const SESSION_TITLE = 'Cursor paging E2E lineage'
const OLDER_TERMINAL_TAIL = 'E2E_CURSOR_OLDER_TERMINAL_TAIL_4242'

function runPython(script: string, args: string[], env: Record<string, string>): string {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'

  return execFileSync(python, ['-c', script, ...args], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })
}

function seedCompactedLineageSession(
  hermesHome: string,
  env: Record<string, string>
): { oldestToolRowId: number; totalDisplayRows: number } {
  const script = `
import json, sys
from pathlib import Path
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(sys.argv[1])
s1, s2, s3 = SessionId(sys.argv[2]), SessionId(sys.argv[3]), SessionId(sys.argv[4])
title = sys.argv[5]
term_tail = sys.argv[6]

term_body = json.dumps({
    "output": ("older cursor page line ok\\n" * 1600) + term_tail,
    "exit_code": 0,
})

with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(NewSession(session_id=s1, source="desktop", model="mock-model"))
    seg1_msgs = [
        NewMessage.from_live({"role": "user", "content": "SEG1_MSG_000 first prompt"}),
        NewMessage.from_live({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "call-old-term", "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": "echo older-page-check"})
            }}],
        }),
        NewMessage.from_live({"role": "tool", "content": term_body, "tool_call_id": "call-old-term", "tool_name": "terminal"}),
        NewMessage.from_live({"role": "assistant", "content": "SEG1_MSG_003 older tool done"}),
    ]
    for i in range(4, 100):
        seg1_msgs.append(NewMessage.from_live({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"SEG1_MSG_{i:03d} historical body",
        }))
    db.messages.append_batch(s1, seg1_msgs)

    carried_1 = db.messages.read_transcript(s1)[-2:]
    db.lineage.publish_compression_child(
        s1, CompressionChild(session_id=s2, source="desktop", model="mock-model"),
        [NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in carried_1],
        require_compression_lease=False,
    )
    db.messages.append_batch(s2, [
        NewMessage.from_live({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"SEG2_MSG_{i:03d} middle segment",
        })
        for i in range(100)
    ])

    carried_2 = db.messages.read_transcript(s2)[-2:]
    db.lineage.publish_compression_child(
        s2, CompressionChild(session_id=s3, source="desktop", model="mock-model"),
        [NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in carried_2],
        require_compression_lease=False,
    )
    db.sessions.set_title(s3, title)
    db.messages.append_batch(s3, [
        NewMessage.from_live({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"SEG3_MSG_{i:03d} latest segment",
        })
        for i in range(100)
    ])

    full = db.messages.read_transcript(s3, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    tool_row = next(r for r in full if r.tool_call_id == "call-old-term")
    print(json.dumps({"oldestToolRowId": int(tool_row.id), "totalDisplayRows": len(full)}))
`

  const raw = runPython(script, [hermesHome, SEG1_ID, SEG2_ID, SEG3_ID, SESSION_TITLE, OLDER_TERMINAL_TAIL], env)

  return JSON.parse(raw.trim()) as { oldestToolRowId: number; totalDisplayRows: number }
}

function appendLiveTurns(hermesHome: string, env: Record<string, string>, tag: string, count: number): void {
  const script = `
import sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home, sid, tag, count = Path(sys.argv[1]), SessionId(sys.argv[2]), sys.argv[3], int(sys.argv[4])
with open_persistence(profile_scope(home=home)) as db:
    db.messages.append_batch(sid, [
        NewMessage.from_live({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"LIVE_{tag}_{i:02d} appended mid-scroll",
        })
        for i in range(count)
    ])
`
  runPython(script, [hermesHome, SEG3_ID, tag, String(count)], env)
}

function isBeforeCursorMessageUrl(url: string): boolean {
  return url.includes(`/api/sessions/${SEG3_ID}/messages?`) && url.includes('before_cursor=')
}

/**
 * Wheel up like a reader, until the transcript's start or `done`. Only reader input moves a transcript
 * that follows its live end: the scroll a Playwright click does by itself is layout to the app, which
 * may put the view back while the click is still aiming, for as long as the click retries.
 */
async function wheelUp(page: Page, transcript: Locator, done: () => boolean = () => false): Promise<void> {
  await transcript.hover()

  for (let notch = 0; notch < 200 && !done(); notch += 1) {
    if ((await transcript.evaluate(el => el.scrollTop)) === 0) {
      return
    }

    await page.mouse.wheel(0, -1200)
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  }
}

async function pageBackToCursorCount(
  page: Page,
  transcript: Locator,
  showEarlier: Locator,
  targetCount: number,
  getStartedCount: () => number,
  getCompletedCount: () => number
): Promise<void> {
  for (let attempt = 0; attempt < 10 && getCompletedCount() < targetCount; attempt += 1) {
    // Reaching the top can page by itself; stop there, so the next page waits for its own step.
    await wheelUp(page, transcript, () => getStartedCount() >= targetCount)

    // Once a before_cursor request for this page is already in flight (or awaiting body parse),
    // wait for its response instead of clicking Show earlier again while the landing page may
    // retire and detach the button mid-click.
    if (getStartedCount() >= targetCount) {
      await expect.poll(getCompletedCount, { timeout: 15_000 }).toBeGreaterThanOrEqual(targetCount)

      return
    }

    await expect(showEarlier).toBeVisible({ timeout: 15_000 })
    const startedBeforeClick = getStartedCount()

    // Bounded click timeout: reaching Show earlier can trigger top-edge auto-paging and retire
    // the button before the pointer click finishes; if a cursor request fired, that detachment
    // is the expected completion, not a hang.
    await showEarlier.click({ timeout: 5_000 }).catch(() => false)

    if (getStartedCount() > startedBeforeClick || getStartedCount() >= targetCount) {
      await expect.poll(getCompletedCount, { timeout: 15_000 }).toBeGreaterThanOrEqual(targetCount)

      return
    }

    // Wait briefly AFTER the click completes for a REST request to be dispatched (distinguishing
    // a slower async dispatch from a synchronous in-memory DOM-window reveal).
    const dispatched = await page
      .waitForRequest(req => isBeforeCursorMessageUrl(req.url()), { timeout: 500 })
      .catch(() => null)

    if (dispatched || getStartedCount() >= targetCount) {
      await expect.poll(getCompletedCount, { timeout: 15_000 }).toBeGreaterThanOrEqual(targetCount)

      return
    }
  }

  await expect.poll(getCompletedCount, { timeout: 15_000 }).toBeGreaterThanOrEqual(targetCount)
}

async function revealMessageByText(page: Page, transcript: Locator, showEarlier: Locator, text: string): Promise<void> {
  const target = page.getByText(text)

  for (let clicks = 0; clicks < 10; clicks += 1) {
    await wheelUp(page, transcript)
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))

    if (await target.isVisible().catch(() => false)) {
      return
    }

    if (await showEarlier.isVisible().catch(() => false)) {
      await showEarlier.click({ timeout: 3_000 }).catch(() => false)
    }
  }
}

test('Webapp pages older messages by before_cursor without drift under live appends across compacted segments and preserves C1 previews', async () => {
  await withWebapp('chat-cursor-paging', async (sandbox, _provider, browser) => {
    const env = coreAppEnv(sandbox)
    const seeded = seedCompactedLineageSession(sandbox.hermesHome, env)
    expect(seeded.totalDisplayRows).toBe(300)

    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()

      let cursorRequestsStarted = 0
      const messagePages: Array<{ body: any; url: string }> = []
      const expandedToolRows: Array<{ body: any; url: string }> = []

      page.on('request', request => {
        if (isBeforeCursorMessageUrl(request.url())) {
          cursorRequestsStarted += 1
        }
      })

      page.on('response', async response => {
        const url = response.url()

        if (response.status() !== 200) {
          return
        }

        if (url.includes(`/api/sessions/${SEG3_ID}/messages?`) && url.includes('order=latest')) {
          const text = await response.text().catch(() => '')

          if (text) {
            messagePages.push({ body: JSON.parse(text), url })
          }
        } else if (url.includes(`/api/sessions/${SEG3_ID}/messages/${seeded.oldestToolRowId}`)) {
          const text = await response.text().catch(() => '')

          if (text) {
            expandedToolRows.push({ body: JSON.parse(text), url })
          }
        }
      })

      await page.goto(webappLaunchLink(sandbox))

      const sessionButton = page.getByRole('button', { name: new RegExp(SESSION_TITLE) }).first()
      await expect(sessionButton).toBeVisible({ timeout: 120_000 })
      await sessionButton.click()

      // Page 1 (latest 120 of 300: SEG2_MSG_080..SEG2_MSG_099 + SEG3_MSG_000..SEG3_MSG_099)
      await expect(page.getByText('SEG3_MSG_099 latest segment')).toBeVisible({ timeout: 30_000 })
      await expect.poll(() => messagePages.length, { timeout: 15_000 }).toBeGreaterThan(0)

      const firstPage = messagePages[0]!
      expect(firstPage.url).toContain('order=latest')
      expect(firstPage.url).toContain('include_compacted=true')
      expect(firstPage.url).toContain('tool_preview_chars=2048')
      expect(firstPage.body.pagination?.has_more).toBe(true)
      const cursor1: string = firstPage.body.pagination?.next_cursor
      expect(typeof cursor1).toBe('string')
      expect(cursor1.length).toBeGreaterThan(0)

      // Scroll away from the live edge before clicking content above it.
      const transcript = page.locator('[data-slot="aui_thread-viewport"]').first()
      await transcript.hover()
      await page.mouse.wheel(0, -600)
      await expect.poll(() => transcript.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop)).toBeGreaterThan(0)

      // Live append 15 rows to the tip segment BEFORE the user pages back.
      appendLiveTurns(sandbox.hermesHome, env, 'BATCH1', 15)

      const showEarlier = page.getByRole('button', { name: 'Show earlier messages' })

      // Click "Show earlier messages" until the first REST cursor backfill fires (the first click(s) may reveal the DOM window).
      const beforeCursorPages = () => messagePages.filter(p => p.url.includes('before_cursor='))

      await pageBackToCursorCount(
        page,
        transcript,
        showEarlier,
        1,
        () => cursorRequestsStarted,
        () => beforeCursorPages().length
      )
      const cursorPage1 = beforeCursorPages()[0]!
      expect(cursorPage1.url).toContain(`before_cursor=${encodeURIComponent(cursor1)}`)
      expect(cursorPage1.url).not.toContain('offset=')
      expect(cursorPage1.url).toContain('tool_preview_chars=2048')
      expect(cursorPage1.body.pagination?.has_more).toBe(true)

      const page1Ids = new Set<number>((firstPage.body.messages ?? []).map((m: any) => m.id))
      const page2Ids: number[] = (cursorPage1.body.messages ?? []).map((m: any) => m.id)
      // Zero overlap with Page 1 and exact boundary right before SEG2_MSG_080.
      expect(page2Ids.every(id => !page1Ids.has(id))).toBe(true)
      expect(cursorPage1.body.messages.at(-1)?.content).toBe('SEG2_MSG_079 middle segment')

      const cursor2: string = cursorPage1.body.pagination?.next_cursor
      expect(typeof cursor2).toBe('string')

      // Live append another 15 rows BEFORE paging back into segment 1.
      appendLiveTurns(sandbox.hermesHome, env, 'BATCH2', 15)

      await pageBackToCursorCount(
        page,
        transcript,
        showEarlier,
        2,
        () => cursorRequestsStarted,
        () => beforeCursorPages().length
      )
      const cursorPage2 = beforeCursorPages()[1]!
      expect(cursorPage2.url).toContain(`before_cursor=${encodeURIComponent(cursor2)}`)
      expect(cursorPage2.url).not.toContain('offset=')
      expect(cursorPage2.url).toContain('tool_preview_chars=2048')
      expect(cursorPage2.body.pagination?.has_more).toBe(false)
      expect(cursorPage2.body.pagination?.next_cursor).toBeNull()

      // Verify exact reconstruction across all 3 pages (300 unique messages, zero duplicates, zero skips).
      const allReturnedIds = [
        ...cursorPage2.body.messages.map((m: any) => m.id),
        ...cursorPage1.body.messages.map((m: any) => m.id),
        ...firstPage.body.messages.map((m: any) => m.id)
      ]
      expect(allReturnedIds).toHaveLength(300)
      expect(new Set(allReturnedIds).size).toBe(300)
      expect(cursorPage2.body.messages[0]?.content).toBe('SEG1_MSG_000 first prompt')

      // Older page preserved C1 2 KB tool output preview.
      const olderToolMsg = (cursorPage2.body.messages ?? []).find((m: any) => m.tool_call_id === 'call-old-term')
      expect(olderToolMsg?.content_truncated).toBe(true)
      expect(String(olderToolMsg?.content ?? '')).not.toContain(OLDER_TERMINAL_TAIL)

      // Reveal remaining in-memory DOM window slices until SEG1_MSG_000 is mounted and Show earlier retires.
      await revealMessageByText(page, transcript, showEarlier, 'SEG1_MSG_000 first prompt')

      await expect(page.getByText('SEG1_MSG_000 first prompt')).toBeVisible({ timeout: 15_000 })
      // Once has_more: false landed and DOM window reached the start, Show earlier is retired with no 3rd cursor call.
      await expect(showEarlier).toHaveCount(0)
      expect(beforeCursorPages()).toHaveLength(2)
      expect(cursorRequestsStarted).toBe(2)

      // Expand the older terminal tool preview drawer and click "Show all" to prove C1 full-row expansion still works.
      const terminalToggle = page
        .locator('[data-slot="disclosure-row-toggle"]')
        .filter({ hasText: 'older-page-check' })
        .first()

      await wheelUp(page, transcript)

      if (!(await terminalToggle.isVisible().catch(() => false))) {
        const runToggle = page
          .locator('[data-slot="tool-run-summary"] button, [data-slot="disclosure-row-toggle"]')
          .first()
        await runToggle.click()
      }

      await expect(terminalToggle).toBeVisible({ timeout: 15_000 })
      await terminalToggle.click()

      const previewBar = page.locator('[data-slot="tool-output-preview-bar"]').first()
      await expect(previewBar).toBeVisible({ timeout: 15_000 })
      await expect(page.getByText(OLDER_TERMINAL_TAIL)).toHaveCount(0)

      await previewBar.getByRole('button', { name: 'Show all', exact: true }).click()
      await expect.poll(() => expandedToolRows.length, { timeout: 15_000 }).toBeGreaterThan(0)
      await expect(page.getByText(new RegExp(OLDER_TERMINAL_TAIL))).toBeVisible({ timeout: 15_000 })
    } finally {
      await context.close()
    }
  })
})

test('an open chat keeps both parallel tool outputs when a refresh starts at the last result', async () => {
  await withWebapp('chat-parallel-results', async (sandbox, _provider, browser) => {
    const seed = (phase: string) =>
      runPython(
        `
import json, sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

sid = SessionId("e2e-parallel-results")
def call(key):
    return {"id": key, "type": "function", "function": {
        "name": "terminal", "arguments": json.dumps({"command": "echo " + key})}}

def result(key, output="ok"):
    return NewMessage(role="tool", tool_name="terminal", tool_call_id=key,
                      content=json.dumps({"output": output, "exit_code": 0}))

with open_persistence(profile_scope(home=Path(sys.argv[1]))) as db:
    if sys.argv[2] == "start":
        db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
        db.sessions.set_title(sid, "Parallel history")
        db.messages.append_batch(sid, [
            NewMessage(role="user", content="Run both"),
            NewMessage(role="assistant", content="", tool_calls=(call("alpha"), call("beta"))),
            result("beta", "beta line\\n" * 400 + "END OF BETA"), result("alpha"),
            NewMessage(role="assistant", content="Both finished"),
            NewMessage(role="user", content="Check status"), NewMessage(role="assistant", content="All clear")])
    else:
        summary = NewMessage(role="assistant", content="[CONTEXT COMPACTION] Summary", compressed_summary=True)
        db.messages.compact(sid, [summary], carried_tail_count=0)
        rows = [NewMessage(role="user", content="Run more")]
        for i in range(56):
            keys = [str(i)] if i else ["first", "second"]
            rows.append(NewMessage(role="assistant", content="", tool_calls=tuple(map(call, keys))))
            rows.extend(map(result, keys))
        db.messages.append_batch(sid, [*rows, NewMessage(role="assistant", content="More finished")])
`,
        [sandbox.hermesHome, phase],
        coreAppEnv(sandbox)
      )

    seed('start')
    const page = await browser.newPage()
    try {
      await page.goto(webappLaunchLink(sandbox))
      await page
        .getByRole('button', { name: /Parallel history/ })
        .first()
        .click()
      const transcript = page.locator('[data-slot="aui_thread-viewport"]').first()
      await expect(transcript.getByText('All clear')).toBeVisible()
      const beta = transcript.locator('[data-slot="disclosure-row-toggle"]').filter({ hasText: 'echo beta' })
      const run = transcript.getByRole('button', { name: /Worked for|Ran \d+ command/ }).first()
      await run.click()
      await expect(beta).toBeVisible({ timeout: 5000 })
      await run.click()
      seed('compact')
      const refreshed = page.waitForResponse(
        async r =>
          r.url().includes('/e2e-parallel-results/messages?') &&
          r.url().includes('order=latest') &&
          (await r.json()).messages.at(-1)?.content === 'More finished'
      )
      await expect
        .poll(
          async () => {
            await page.evaluate(() => window.dispatchEvent(new Event('focus')))
            return transcript.getByText('More finished').isVisible()
          },
          { timeout: 15000 }
        )
        .toBe(true)
      expect((await (await refreshed).json()).messages[0].tool_call_id).toBe('alpha')
      await wheelUp(page, transcript)
      await run.click()
      const commands = transcript
        .locator('[data-slot="disclosure-row-toggle"]')
        .filter({ hasText: /echo (alpha|beta)/ })
      await expect(commands).toHaveText([/echo alpha/, /echo beta/], { timeout: 5000 })
      await beta.click()
      const previewBar = transcript.locator('[data-slot="tool-output-preview-bar"]').first()
      await expect(previewBar).toBeVisible()
      await expect(
        previewBar.locator('xpath=ancestor::*[@data-drawer-phase and @data-drawer-phase!="open"]')
      ).toHaveCount(0)
      await previewBar.getByRole('button', { name: 'Show all', exact: true }).click()
      await expect(transcript.getByText(/END OF BETA/)).toBeVisible()
    } finally {
      await page.close()
    }
  })
})
