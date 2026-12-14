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

test('the agent continues a pinned Desktop chat itself and the chat receives its pending delegation', async ({}, testInfo) => {
  const sandbox = createCoreSandbox('desktop-agent-rollover')
  const provider = await startScriptedProvider()
  const completeChild = gate()
  const title = 'Field · Weekly field report form'
  const decision = 'Do not send the form until I approve it.'
  const resultText = 'AGENT_ROLLOVER_CHILD_RESULT: the scratch form was checked.'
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
    provider.script(`U${i}-agentroll`, [{ text: [`Scratch reply ${i}. ` + 'Historical notes. '.repeat(250)] }])
  }
  provider.script('U6-agentroll', [
    { toolCalls: [{ name: 'delegate_task', args: { goal: 'CHECK_SCRATCH_AGENT_ROLLOVER_FORM' } }] },
    { text: ['Scratch helper started.'] }
  ])
  provider.scriptPrompt('scratch-helper', 'CHECK_SCRATCH_AGENT_ROLLOVER_FORM', [
    { text: [resultText], holdBeforeFinish: completeChild }
  ])
  provider.scriptPrompt('scratch-summary', 'TURNS TO SUMMARIZE:', [{ text: [summary] }])
  // An ordinary message: the model decides to continue the chat, then finishes its reply.
  provider.script('U7-agentroll', [
    { toolCalls: [{ name: 'continue_chat', args: {} }] },
    { text: ['Continuing in a fresh context.'] }
  ])
  provider.script('U8-agentroll', [{ text: ['Scratch continuation confirmed.'] }])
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
      await send(page, `U${i}-agentroll ${i === 1 ? decision : 'Historical scratch context.'}`, 'Enter', ws)
      await expect(thread).toContainText(`Scratch reply ${i}.`)
    }
    const before = storedSessionForMarker(sandbox, 'default', 'U1-agentroll')!
    expect(before).toBeTruthy()
    await send(page, `/title ${title}`, 'Enter', ws)
    const titles = page.locator('[data-slot="session-title"]').filter({ hasText: title })
    const sidebarTitle = titles.first()
    await sidebarTitle.click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Pin', exact: true }).click()
    await expect.poll(() => read<{ pinned: number }>('SELECT pinned FROM sessions WHERE id = ?', before)[0]?.pinned).toBe(1)
    const active = await currentSessionId(page)
    await send(page, 'U6-agentroll Start the scratch helper.', 'Enter', ws)
    await expect(thread).toContainText('Scratch helper started.')
    await expect.poll(() => provider.completions.some(x => x.marker === 'scratch-helper' && !x.finished)).toBe(true)

    await send(page, 'U7-agentroll The context is long; carry on in a fresh one.', 'Enter', ws)
    await expect(thread).toContainText('Continuing in a fresh context.')
    expect(provider.completions.find(x => x.marker === 'U7-agentroll')?.toolCalls).toContain('continue_chat')
    const child = () => read<{ id: string; pinned: number; title: string }>(
      'SELECT id, pinned, title FROM sessions WHERE parent_session_id = ? AND title = ?', before, title
    )[0]
    await expect.poll(() => child()?.title).toBe(title)
    const target = child()!
    expect(target.id).not.toBe(before)
    expect(target.pinned).toBe(1)
    // One successor (the background helper's own child session also names `before` as its parent).
    expect(read('SELECT count(*) AS n FROM sessions WHERE parent_session_id = ? AND title = ?', before, title)).toEqual([{ n: 1 }])
    expect(read('SELECT end_reason, title FROM sessions WHERE id = ?', before)).toEqual([{ end_reason: 'compression', title: null }])
    expect(provider.completions.find(x => x.marker === 'scratch-summary')?.body.messages[0].content).toContain('Kanban board/card IDs')
    // No /continue was typed: the only user rows are the ordinary messages.
    expect(read("SELECT 1 FROM messages WHERE role = 'user' AND content LIKE '/continue%'")).toEqual([])
    expect((await renderedTranscript(page)).bubbles.filter(b => b.role === 'user').every(b => !b.text.includes('## Key Decisions'))).toBe(true)
    await expect(sidebarTitle).toBeVisible()
    await expect(titles).toHaveCount(1)
    expect(await currentSessionId(page)).toBe(active)

    completeChild.open()
    await expect.poll(() => read<{ session_id: string }>(
      "SELECT session_id FROM messages WHERE display_kind = 'async_delegation_complete' AND content LIKE ?", `%${resultText}%`
    ).map(r => r.session_id)).toEqual([target.id])
    await expect(thread).toContainText('AGENT_ROLLOVER_CHILD_RESULT')
    await send(page, 'U8-agentroll Continue the scratch conversation.', 'Enter', ws)
    await expect(thread).toContainText('Scratch continuation confirmed.')
    expect(storedSessionForMarker(sandbox, 'default', 'U8-agentroll')).toBe(target.id)
    expect(JSON.stringify(provider.completions.find(x => x.marker === 'U8-agentroll')?.body.messages)).toContain('t_example')
    // Exactly one rotation: the follow-up stayed in the successor.
    expect(read('SELECT id FROM sessions WHERE parent_session_id = ?', target.id)).toEqual([])
    expect(provider.completions.filter(x => x.marker === 'scratch-summary')).toHaveLength(1)
    await expect(titles).toHaveCount(1)
    await testInfo.attach('agent-rollover-receipt', {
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
