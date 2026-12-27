import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  currentSessionId,
  recordWebSockets,
  send,
  startTcpProxy,
  webappLaunchLink,
  withWebapp
} from './harness'
import { gate } from './provider'

function watchRecovery(page: Page, sessionId: string) {
  let recovered = false
  page.on('websocket', socket => {
    if (!socket.url().includes('/api/ws')) {
      return
    }
    const requests = new Set<string>()
    socket.on('framesent', frame => {
      const request = JSON.parse(String(frame.payload))
      if (request.method === 'session.active_list') {
        requests.add(request.id)
      }
    })
    socket.on('framereceived', frame => {
      const response = JSON.parse(String(frame.payload))
      if (requests.delete(response.id)) {
        recovered ||= response.result?.sessions?.some(
          (row: { id: string; status: string }) => row.id === sessionId && row.status === 'working'
        )
      }
    })
  })
  return () => recovered
}

test('a background chat stays Working through tool events after reconnect and goes unread only at completion', async () => {
  await withWebapp('sidebar-live-status', async (sandbox, provider, browser) => {
    const url = new URL(webappLaunchLink(sandbox))
    const proxy = await startTcpProxy(Number(url.port))
    const tool = gate()
    const finish = gate()
    try {
      url.port = String(proxy.port)
      const page = await browser.newPage({ viewport: { width: 1280, height: 860 } })
      const ws = recordWebSockets(page)
      await page.goto(url.href)
      await expect(composer(page)).toBeVisible()
      const marker = 'U1-livestatus'
      provider.script(marker, [
        {
          holdBeforeFinish: tool,
          toolCalls: [
            { name: 'todo_list', args: { todos: [{ id: 'one', content: 'Check status', status: 'pending' }] } }
          ]
        },
        { text: ['Still ', 'here.'], holdAfterFirstChunk: finish }
      ])
      await send(page, `${marker} check the task list`, 'Enter', ws)
      const row = page.locator('.portal-session-row', { hasText: marker })
      const mark = row.locator('.portal-row-mark')
      await expect(mark).toHaveAttribute('data-state', 'working')
      await expect.poll(() => currentSessionId(page)).not.toBe('')
      const id = await currentSessionId(page)
      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect.poll(() => currentSessionId(page)).toBe('')
      await expect(row).toBeVisible()
      // A window that saw no event of the turn before the drop does not follow it after.
      const events = () => ws.events.filter(event => event.sessionId === id).map(event => event.type)
      await expect.poll(events).toContain('message.start')
      const recovered = watchRecovery(page, id)
      expect(proxy.dropAll()).toBeGreaterThan(0)
      await expect.poll(recovered).toBe(true)
      await expect(mark).toHaveAttribute('data-state', 'working')

      // Do not let a later active_list poll hide even a brief unread transition.
      const watch = await page.evaluateHandle(title => {
        const states = new Set<string>()
        const observer = new MutationObserver(() => {
          const chat = Array.from(document.querySelectorAll('.portal-session-row')).find(el =>
            el.textContent?.includes(title)
          )
          const state = chat?.querySelector('.portal-row-mark')?.getAttribute('data-state')
          if (state) {
            states.add(state)
          }
        })
        observer.observe(document.body, { attributeFilter: ['data-state'], childList: true, subtree: true })
        return { observer, states }
      }, marker)
      tool.open()
      await provider.streamStarted(marker, 1)
      await expect.poll(events).toContain('tool.complete')
      expect(events()).toContain('tool.start')
      expect(events()).not.toContain('message.complete')
      expect(await mark.getAttribute('data-state')).toBe('working')
      expect(
        await watch.evaluate(({ observer, states }) => {
          observer.disconnect()
          return [...states].filter(state => state !== 'working')
        })
      ).toEqual([])
      finish.open()
      await expect.poll(events).toContain('message.complete')
      await expect(mark).toHaveAttribute('data-state', 'unread')
    } finally {
      tool.open()
      finish.open()
      await proxy.close()
    }
  })
})
