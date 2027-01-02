import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { $displayTimestamps } from '@/store/display-timestamps'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

const timestampSeconds = Math.floor(new Date('2026-12-09T00:00:00.000Z').getTime() / 1000)
const threadDir = dirname(fileURLToPath(import.meta.url))
const redesignStylesheet = readFileSync(resolve(threadDir, './redesign.css'), 'utf8')
const appStylesheet = readFileSync(resolve(threadDir, '../../../styles.css'), 'utf8')

stubThreadEnvironment()

function Harness({ rows }: { rows: SessionMessage[] }) {
  const messages: ThreadMessage[] = toChatMessages(rows).map(toRuntimeMessage)

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

const compactedRows: SessionMessage[] = [
  { role: 'user', id: 41, content: 'early user prompt', timestamp: timestampSeconds - 60 },
  {
    role: 'user',
    id: 42,
    content: '[CONTEXT COMPACTION — REFERENCE ONLY] secret summary',
    display_kind: 'hidden',
    display_metadata: { compaction_boundary: true },
    timestamp: timestampSeconds
  },
  { role: 'user', id: 43, content: 'post-compaction prompt', timestamp: timestampSeconds + 60 }
]

afterEach(() => {
  cleanup()
  delete window.document.documentElement.dataset.shell
  $displayTimestamps.set(false)
})

it('renders a hydrated compaction boundary through systemRuntimeMessage with accessible, selectable text and timestamp', () => {
  $displayTimestamps.set(true)

  const { container } = render(<Harness rows={compactedRows} />)

  const marker = container.querySelector('[data-slot="aui_compaction-boundary"]')
  expect(marker).toBeTruthy()
  expect(marker?.getAttribute('role')).toBe('note')
  expect(marker?.getAttribute('aria-label')).toBe(en.assistant.thread.compactionBoundaryLabel)
  expect(marker?.querySelector('[data-selectable-text="true"]')).toBeTruthy()
  expect(marker?.querySelector('button, a')).toBeNull()

  const label = marker?.querySelector('[data-slot="aui_compaction-boundary-label"]')
  expect(label?.textContent).toBe(en.assistant.thread.compactionBoundaryLabel)
  expect(label?.getAttribute('dir')).toBe('auto')

  const stamp = marker?.querySelector('[data-slot="timeline-timestamp"]')?.textContent
  expect(stamp).toBeTruthy()
  expect(marker?.textContent).toContain(`${en.assistant.thread.compactionBoundaryLabel} ${stamp}`)

  expect(container.textContent).toContain('early user prompt')
  expect(container.textContent).toContain('post-compaction prompt')
  expect(container.textContent).not.toContain('[CONTEXT COMPACTION')
})

it('scales the compaction boundary with portal conversation meta typography', () => {
  window.document.documentElement.dataset.shell = 'portal'
  const { container } = render(
    <>
      <style>{redesignStylesheet}</style>
      <Harness rows={compactedRows} />
    </>
  )

  const marker = container.querySelector('[data-slot="aui_compaction-boundary"]')
  expect(marker).toBeTruthy()
  expect(getComputedStyle(marker as Element).fontSize).toBe('var(--portal-conversation-meta-size)')
})

it('hides the compaction boundary inside the floating HUD shell', () => {
  const { container } = render(
    <div data-hud-shell="">
      <style>{appStylesheet}</style>
      <Harness rows={compactedRows} />
    </div>
  )

  const marker = container.querySelector('[data-slot="aui_compaction-boundary"]')
  expect(marker).toBeTruthy()
  expect(getComputedStyle(marker as Element).display).toBe('none')
})

it('renders no compaction boundary label when a session has never compacted', () => {
  const rows: SessionMessage[] = [{ role: 'user', id: 1, content: 'plain message', timestamp: timestampSeconds }]

  const { container } = render(<Harness rows={rows} />)
  expect(container.querySelector('[data-slot="aui_compaction-boundary"]')).toBeNull()
})
