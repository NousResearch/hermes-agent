import * as path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, test } from '@playwright/test'

import {
  appLogTail,
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  renderedTranscript,
  send,
  storedSessionForMarker,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { gate, startScriptedProvider } from './provider'

test('Desktop /continue rotates a pinned chat and receives its pending delegation', async ({}, testInfo) => {
  const sandbox = createCoreSandbox('desktop-rollover')
  const provider = await startScriptedProvider()
  const completeChild = gate()
  const title = 'Field · Weekly field report form'
  const decision = 'Do not send the form until I approve it.'
  const resultText = 'ROLLOVER_CHILD_RESULT: the scratch form was checked.'
  const summary = `## Goal\nPrepare the field report.\n\n## Key Decisions\n“${decision}”\n\n## In Progress\nInspect /scratch/field-report.md; helper still running; board scratch card t_example.`
  writeProviderHome(sandbox.hermesHome, provider.url, `
compression:
  in_place: true
  protect_first_n: 1
  protect_last_n: 2
  min_tail_user_messages: 1
  aggressive_threshold: 0.98
gateway:
  managed_workers: false
delegation:
  gateway_mode: background
tools:
  tool_search:
    defer: []
`)
  for (let i = 1; i <= 5; i++) {
    provider.script(`U${i}-rollover`, [{ text: [`Scratch reply ${i}. ` + 'Historical notes. '.repeat(250)] }])
  }
  provider.script('U6-rollover', [
    { toolCalls: [{ name: 'delegate_task', args: { goal: 'CHECK_SCRATCH_ROLLOVER_FORM' } }] },
    { text: ['Scratch helper started.'] }
  ])
  provider.scriptPrompt('scratch-helper', 'CHECK_SCRATCH_ROLLOVER_FORM', [
    { text: [resultText], holdBeforeFinish: completeChild }
  ])
  provider.scriptPrompt('scratch-summary', 'TURNS TO SUMMARIZE:', [{ text: [summary] }])
  provider.script('U7-rollover', [{ text: ['Scratch continuation confirmed.'] }])
  let app: Awaited<ReturnType<typeof launchCoreApp>>['app'] | undefined
  const read = <T>(query: string, ...args: string[]): T[] => {
    const db = new DatabaseSync(path.join(sandbox.hermesHome, 'state.db'), { readOnly: true })
    try {
      return db.prepare(query).all(...args) as T[]
    } finally {
      db.close()
    }
  }

  try {
    const launched = await launchCoreApp(coreAppEnv(sandbox))
    app = launched.app
    const { page } = launched
    const ws = recordWebSockets(page)
    const thread = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
    await waitForInteractive(app, page)
    for (let i = 1; i <= 5; i++) {
      await send(page, `U${i}-rollover ${i === 1 ? decision : 'Historical scratch context.'}`, 'Enter', ws)
      await expect(thread).toContainText(`Scratch reply ${i}.`)
    }
    const before = storedSessionForMarker(sandbox, 'default', 'U1-rollover')!
    expect(before).toBeTruthy()
    await send(page, `/title ${title}`, 'Enter', ws)
    const sidebarTitle = page.locator('[data-slot="session-title"]').getByText(title, { exact: true }).or(
      page.locator('[data-slot="session-title"]').filter({ hasText: title })
    ).first()
    await sidebarTitle.click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Pin', exact: true }).click()
    await expect.poll(() => read<{ pinned: number }>('SELECT pinned FROM sessions WHERE id = ?', before)[0]?.pinned).toBe(1)
    const active = await currentSessionId(page)
    await send(page, 'U6-rollover Start the scratch helper.', 'Enter', ws)
    await expect(thread).toContainText('Scratch helper started.')
    await expect.poll(() => provider.completions.some(x => x.marker === 'scratch-helper' && !x.finished)).toBe(true)
    await send(page, '/continue', 'Enter', ws)
    const child = () => read<{ id: string; pinned: number; title: string }>(
      'SELECT id, pinned, title FROM sessions WHERE parent_session_id = ? AND title = ?', before, title
    )[0]
    await expect.poll(() => child()?.title).toBe(title)
    const target = child()!
    expect(target.id).not.toBe(before)
    expect(target.pinned).toBe(1)
    expect(read('SELECT end_reason, title FROM sessions WHERE id = ?', before)).toEqual([{ end_reason: 'compression', title: null }])
    expect(provider.completions.find(x => x.marker === 'scratch-summary')?.body.messages[0].content).toContain('Kanban board/card IDs')
    expect((await renderedTranscript(page)).bubbles.filter(b => b.role === 'user').every(b => !b.text.includes('## Key Decisions'))).toBe(true)
    await expect(sidebarTitle).toBeVisible()
    expect(await currentSessionId(page)).toBe(active)

    completeChild.open()
    await expect.poll(() => read<{ session_id: string }>(
      "SELECT session_id FROM messages WHERE display_kind = 'async_delegation_complete' AND content LIKE ?", `%${resultText}%`
    ).map(r => r.session_id)).toEqual([target.id])
    await expect(thread).toContainText('ROLLOVER_CHILD_RESULT')
    await send(page, 'U7-rollover Continue the scratch conversation.', 'Enter', ws)
    await expect(thread).toContainText('Scratch continuation confirmed.')
    expect(storedSessionForMarker(sandbox, 'default', 'U7-rollover')).toBe(target.id)
    expect(JSON.stringify(provider.completions.find(x => x.marker === 'U7-rollover')?.body.messages)).toContain('t_example')
    await testInfo.attach('rollover-receipt', {
      body: JSON.stringify({ before, after: target.id, title, pinned: target.pinned, delegateResultTarget: target.id }),
      contentType: 'application/json'
    })
  } finally {
    completeChild.open()
    if (app) {
      await testInfo.attach('desktop-log', { body: appLogTail(app), contentType: 'text/plain' })
      await app.close().catch(() => undefined)
    }
    sandbox.cleanup()
    await provider.close()
  }
})
