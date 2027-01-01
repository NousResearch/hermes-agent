import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { MAX_AUTO_DRAIN_ATTEMPTS, type QueuedPromptEntry } from '@/store/composer-queue'

import { QueuePanel } from './queue-panel'

const entry = (id: string, text: string): QueuedPromptEntry => ({
  attachments: [],
  id,
  queuedAt: Date.now(),
  text
})

function renderPanel(entries: QueuedPromptEntry[], onDiscardLost?: (id: string) => void, offline = false) {
  return render(
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      <QueuePanel
        busy={false}
        editingId={null}
        entries={entries}
        offline={offline}
        onDelete={vi.fn()}
        onDiscardLost={onDiscardLost}
        onEdit={vi.fn()}
        onResume={vi.fn()}
        onSendNow={vi.fn()}
        parked={false}
      />
    </I18nProvider>
  )
}

afterEach(cleanup)

// The panel's StatusSection starts collapsed; tests read the entries, so open it.
async function renderExpandedPanel(entries: QueuedPromptEntry[]) {
  const view = renderPanel(entries)

  fireEvent.click(await view.findByRole('button', { name: /queued/i }))

  return view
}

// #45664: a long queued prompt was only ever readable as one truncated line
// (or by loading it back into the composer). Long and multiline previews now
// carry an expand/collapse toggle that reveals the full text in place.
describe('QueuePanel expandable previews', () => {
  it('offers expansion for long and multiline entries but not short ones', async () => {
    await renderExpandedPanel([
      entry('short', 'Quick note'),
      entry('long', 'A'.repeat(200)),
      entry('multiline', 'First line\nSecond line')
    ])

    await screen.findByText('Quick note')

    // Exactly the two long/multiline entries get a toggle, not the short one.
    expect(screen.getAllByRole('button', { name: /expand/i })).toHaveLength(2)
  })

  it('expands an entry to its full text and collapses it back', async () => {
    const text = `${'A'.repeat(200)}\nlast line`
    await renderExpandedPanel([entry('long', text)])

    // The DOM keeps the newline in textContent; findByText normalizes
    // whitespace, so locate the <p> by exact textContent instead.
    expect(
      await screen.findByText((_, element) => element?.tagName === 'P' && element.textContent === text)
    ).toBeTruthy()

    const toggle = screen.getByRole('button', { name: /expand/i })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)

    const collapse = screen.getByRole('button', { name: /collapse/i })
    expect(collapse.getAttribute('aria-expanded')).toBe('true')

    fireEvent.click(collapse)
    expect(screen.getByRole('button', { name: /expand/i }).getAttribute('aria-expanded')).toBe('false')
  })
})

describe('QueuePanel automatic rows', () => {
  it('marks what the gateway queued itself, in the row and in the collapsed header', async () => {
    renderPanel([
      entry('mine', 'my follow-up'),
      { ...entry('wake', '[Background process proc_1 heartbeat]'), automatic: true }
    ])

    fireEvent.click(await screen.findByRole('button', { name: '2 Queued · 1 automatic' }))

    const row = (text: string) => screen.getByText(text).closest('[data-slot="status-row"]')
    expect(row('[Background process proc_1 heartbeat]')?.textContent).toContain('Automatic, not from you')
    expect(row('my follow-up')?.textContent).not.toContain('Automatic')
  })
})

// #134889 NF2: after the gateway is killed mid-turn, owner recovery fences the turn `unknown` and
// pauses the FIFO behind it. The Discard choice lived inside the collapsed queue section, so the
// chat showed only "1 Queued" (then "2 Queued" for a follow-up) with no reason and no action.
describe('QueuePanel lost turn', () => {
  it('shows the lost turn and its Discard without expanding, and names the pause', async () => {
    const onDiscardLost = vi.fn()
    renderPanel(
      [{ ...entry('lost', 'doomed turn'), serverStatus: 'unknown' }, entry('next', 'follow up')],
      onDiscardLost
    )

    expect(await screen.findByText('Turn lost during restart')).toBeTruthy()
    expect(screen.getByRole('button', { name: /2 queued — paused/i })).toBeTruthy()
    // Only the lost row is previewed while collapsed; the healthy follow-up stays inside the section.
    expect(screen.queryByText('follow up')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Discard' }))
    expect(onDiscardLost).toHaveBeenCalledWith('lost')
  })

  it('opens when a queued row turns lost after the panel mounted', async () => {
    const view = renderPanel([entry('a', 'first')])
    expect(view.queryByText('Turn lost during restart')).toBeNull()
    view.rerender(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <QueuePanel
          busy={false}
          editingId={null}
          entries={[{ ...entry('a', 'first'), serverStatus: 'unknown' }]}
          onDelete={vi.fn()}
          onDiscardLost={vi.fn()}
          onEdit={vi.fn()}
          onResume={vi.fn()}
          onSendNow={vi.fn()}
          parked={false}
        />
      </I18nProvider>
    )
    expect(await screen.findByText('Turn lost during restart')).toBeTruthy()
  })
})

describe('QueuePanel says why a message is not going (#178324)', () => {
  it('names the lost connection for messages this app holds, not for ones the gateway holds', async () => {
    renderPanel([entry('local', 'Quick note')], undefined, true)
    await screen.findByText('1 Queued — waiting to reconnect')
    cleanup()

    renderPanel([{ ...entry('server', 'Quick note'), serverStatus: 'queued' }], undefined, true)
    await screen.findByText('1 Queued')
  })

  it('shows a message that may already have run without expanding, and one that could not be sent', async () => {
    renderPanel([
      { ...entry('maybe', 'Lentil soup'), deliveryUnknown: true },
      { ...entry('refused', 'Apple cake'), drainFailures: MAX_AUTO_DRAIN_ATTEMPTS }
    ])

    await screen.findByText('Lentil soup')
    expect(screen.getByText('May already have run. Check the chat before you send it again.')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /queued/i }))
    expect(await screen.findByText('Could not be sent. Send it again.')).toBeTruthy()
  })
})

// A queued screenshot showed only "1 attachment", or nothing at all on a card the gateway owns.
describe('QueuePanel pictures', () => {
  it('shows each queued picture that can be read, and counts every attachment', async () => {
    const shot = 'data:image/png;base64,iVBORw0KGgo='

    await renderExpandedPanel([
      {
        ...entry('imgs', 'Look at these'),
        attachments: [
          { id: 'a', kind: 'image', label: 'shot.png', thumbnailUrl: shot },
          { id: 'b', kind: 'image', label: 'stale.png', previewUrl: 'blob:dead' },
          { id: 'c', kind: 'file', label: 'notes.md', thumbnailUrl: shot }
        ]
      }
    ])

    const row = (await screen.findByText('Look at these')).closest('[data-slot="status-row"]')!
    const thumbs = row.querySelectorAll('[data-slot="queue-thumbs"] img')

    expect(Array.from(thumbs, img => img.getAttribute('alt'))).toEqual(['shot.png'])
    expect(screen.getByText('3 attachments')).toBeTruthy()
  })
})
