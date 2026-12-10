import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import type { QueuedPromptEntry } from '@/store/composer-queue'

import { QueuePanel } from './queue-panel'

// Tip is a passthrough that records its props: placement (e.g. Remove's `align="end"`) is a prop
// contract, and Radix only mounts the content once a real pointer hovers.
const { tipProps } = vi.hoisted(() => ({ tipProps: vi.fn() }))

vi.mock('@/components/ui/tooltip', () => ({
  Tip: ({ children, ...props }: { children: ReactNode; label: ReactNode }) => {
    tipProps(props)

    return children
  }
}))

const entry = (id: string, text: string): QueuedPromptEntry => ({
  attachments: [],
  id,
  queuedAt: Date.now(),
  text
})

function renderPanel(entries: QueuedPromptEntry[], onDiscardLost?: (id: string) => void) {
  return render(
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      <QueuePanel
        busy={false}
        editingId={null}
        entries={entries}
        getEditText={() => ''}
        onDelete={vi.fn()}
        onDiscardLost={onDiscardLost}
        onEdit={vi.fn()}
        onEditExit={vi.fn()}
        onEditTextChange={vi.fn()}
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

// #134889 NF2: after the gateway is killed mid-turn, owner recovery fences the turn `unknown` and
// pauses the FIFO behind it. The Discard choice lived inside the collapsed queue section, so the
// chat showed only "1 Queued" (then "2 Queued" for a follow-up) with no reason and no action.
describe('QueuePanel lost turn', () => {
  it('shows the lost turn and its Discard without expanding, and names the pause', async () => {
    const onDiscardLost = vi.fn()
    renderPanel([{ ...entry('lost', 'doomed turn'), serverStatus: 'unknown' }, entry('next', 'follow up')], onDiscardLost)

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
          getEditText={() => ''}
          onDelete={vi.fn()}
          onDiscardLost={vi.fn()}
          onEdit={vi.fn()}
          onEditExit={vi.fn()}
          onEditTextChange={vi.fn()}
          onResume={vi.fn()}
          onSendNow={vi.fn()}
          parked={false}
        />
      </I18nProvider>
    )
    expect(await screen.findByText('Turn lost during restart')).toBeTruthy()
  })
})

type PanelProps = ComponentProps<typeof QueuePanel>

function renderWith(overrides: Partial<PanelProps> = {}, outer?: () => void) {
  const props: PanelProps = {
    busy: true,
    editingId: null,
    entries: [entry('a', 'Refactor the queue panel')],
    getEditText: () => '',
    onDelete: vi.fn(),
    onEdit: vi.fn(),
    onEditExit: vi.fn(),
    onEditTextChange: vi.fn(),
    onResume: vi.fn(),
    onSendNow: vi.fn(),
    onSteerNow: vi.fn(),
    parked: false,
    ...overrides
  }

  const view = render(
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      <div data-slot="composer-status-stack" onClick={outer} onKeyDown={outer} role="presentation">
        <QueuePanel {...props} />
      </div>
    </I18nProvider>
  )

  return { props, view }
}

const c = en.composer
const header = async () => screen.findByRole('button', { name: /queued/i })

// HADESK-651: a single queued turn is acted on straight from the collapsed bar; actions fade in on
// hover/focus and never toggle the section underneath them.
describe('QueuePanel collapsed header', () => {
  it('offers Edit, Steer, Stop & send and Remove for one queued turn without expanding', async () => {
    const { props, view } = renderWith()
    const trigger = await header()

    expect(trigger.getAttribute('aria-expanded')).toBe('false')
    const actions = view.container.querySelector('[data-slot="status-section-collapsed-actions"]') as HTMLElement
    expect(actions).toBeTruthy()
    expect(
      within(actions)
        .getAllByRole('button')
        .map(button => button.getAttribute('aria-label'))
    ).toEqual([c.queueEdit, c.queueSteer, c.queueSendNext, c.queueDelete])

    fireEvent.click(within(actions).getByRole('button', { name: c.queueEdit }))
    fireEvent.click(within(actions).getByRole('button', { name: c.queueSteer }))
    fireEvent.click(within(actions).getByRole('button', { name: c.queueSendNext }))
    fireEvent.click(within(actions).getByRole('button', { name: c.queueDelete }))

    expect(props.onEdit).toHaveBeenCalledWith(expect.objectContaining({ id: 'a' }))
    expect(props.onSteerNow).toHaveBeenCalledWith('a')
    expect(props.onSendNow).toHaveBeenCalledWith('a')
    expect(props.onDelete).toHaveBeenCalledWith('a')
    // No click reached the toggle: the section is still collapsed and no row rendered.
    expect(trigger.getAttribute('aria-expanded')).toBe('false')
    expect(view.container.querySelector('[data-slot="queue-row"]')).toBeNull()
  })

  it('stops action clicks and Enter/Space at the button', async () => {
    // A React handler above the panel stands in for the section toggle and any row activator.
    const outer = vi.fn()
    renderWith({}, outer)
    await header()

    const remove = screen.getByRole('button', { name: c.queueDelete })
    fireEvent.click(remove)
    fireEvent.keyDown(remove, { key: 'Enter' })
    fireEvent.keyDown(remove, { key: ' ' })

    expect(outer).not.toHaveBeenCalled()
  })

  it('previews the single turn inline as one line, kept out of the toggle name', async () => {
    const { view } = renderWith({ entries: [entry('a', 'First line\nsecond line')] })
    const trigger = await header()
    const hint = view.container.querySelector('[data-slot="status-section-collapsed-hint"]') as HTMLElement

    expect(hint.textContent).toBe('— First line second line')
    expect(hint.getAttribute('aria-hidden')).toBe('true')
    expect(trigger.contains(hint)).toBe(true)
  })

  it('hides Steer when idle and labels the send action Send now', async () => {
    renderWith({ busy: false })
    await header()

    expect(screen.queryByRole('button', { name: c.queueSteer })).toBeNull()
    expect(screen.queryByRole('button', { name: c.queueSendNext })).toBeNull()
    expect(screen.getByRole('button', { name: c.queueSend })).toBeTruthy()
  })

  it('hides Steer for a turn the redirect cannot carry', async () => {
    renderWith({ entries: [entry('a', '/compact')] })
    await header()

    expect(screen.queryByRole('button', { name: c.queueSteer })).toBeNull()
    expect(screen.getByRole('button', { name: c.queueSendNext })).toBeTruthy()
  })

  it('end-aligns the Remove tooltip so it never clips past the composer edge', async () => {
    tipProps.mockClear()
    renderWith()
    await header()

    const removeTips = tipProps.mock.calls.map(([props]) => props).filter(props => props.label === c.queueDelete)
    expect(removeTips.length).toBeGreaterThan(0)
    expect(removeTips.every(props => props.align === 'end')).toBe(true)
    // The other actions keep the default placement.
    expect(tipProps.mock.calls.some(([props]) => props.label === c.queueEdit && props.align === undefined)).toBe(true)
  })

  it('hints only the next turn for 2+ queued and keeps per-item actions off the header', async () => {
    const { view } = renderWith({ entries: [entry('a', 'first up'), entry('b', 'second')] })
    await header()

    const hint = view.container.querySelector('[data-slot="status-section-collapsed-hint"]')
    expect(hint?.textContent).toBe(`— ${c.queueNextPreview('first up')}`)
    expect(view.container.querySelector('[data-slot="status-section-collapsed-actions"]')).toBeNull()
    expect(screen.queryByRole('button', { name: c.queueEdit })).toBeNull()
    expect(screen.queryByRole('button', { name: c.queueDelete })).toBeNull()
  })

  it('keeps a parked queue to its Resume accessory, with no hover actions', async () => {
    const { props, view } = renderWith({ parked: true })
    await header()

    expect(view.container.querySelector('[data-slot="status-section-collapsed-actions"]')).toBeNull()
    expect(view.container.querySelector('[data-slot="status-section-collapsed-hint"]')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: c.queueResume }))
    expect(props.onResume).toHaveBeenCalled()
  })
})

const rowsOf = (container: HTMLElement) => container.querySelectorAll<HTMLElement>('[data-slot="queue-row"]')
const editorOf = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-slot="queue-edit"]')
const inputOf = (container: HTMLElement) =>
  container.querySelector<HTMLTextAreaElement>('[data-slot="queue-edit-input"]') as HTMLTextAreaElement

describe('QueuePanel expanded rows', () => {
  it('numbers rows in FIFO order with the four actions on the right, no dismiss or bubble', async () => {
    const { view } = renderWith({ entries: [entry('a', 'first up'), entry('b', 'second')] })
    fireEvent.click(await header())

    expect(view.container.querySelector('[data-slot="status-section-collapsed-hint"]')).toBeNull()
    expect(view.container.querySelector('[data-slot="status-section-collapsed-actions"]')).toBeNull()

    const rows = rowsOf(view.container)
    expect(rows).toHaveLength(2)
    expect([...rows].map(row => row.querySelector('[data-slot="queue-row-index"]')?.textContent)).toEqual(['1', '2'])
    expect(rows[0].querySelector('[data-slot="queue-row-index"]')?.className).toContain('tabular-nums')
    // The shared row chrome (leading dismiss, comment glyph) is not used for queued turns.
    expect(view.container.querySelector('[data-slot="status-row"]')).toBeNull()
    expect(view.container.querySelector('.status-row-dismiss')).toBeNull()

    for (const row of rows) {
      expect(
        within(row.querySelector('[data-slot="queue-row-actions"]') as HTMLElement)
          .getAllByRole('button')
          .map(button => button.getAttribute('aria-label'))
      ).toEqual([c.queueEdit, c.queueSteer, c.queueSendNext, c.queueDelete])
    }
  })

  it('removes the clicked row', async () => {
    const { props, view } = renderWith({ entries: [entry('a', 'first up'), entry('b', 'second')] })
    fireEvent.click(await header())

    fireEvent.click(within(rowsOf(view.container)[1]).getByRole('button', { name: c.queueDelete }))
    expect(props.onDelete).toHaveBeenCalledWith('b')
  })
})

// HADESK-651: a queued turn is edited in its own row. The composer is not part of it.
describe('QueuePanel inline edit', () => {
  const two = [entry('a', 'first up'), entry('b', 'second')]

  it('opens the collapsed section and turns the row into a focused textarea holding its text', async () => {
    const { props, view } = renderWith({ entries: two })
    const trigger = await header()
    expect(trigger.getAttribute('aria-expanded')).toBe('false')

    view.rerender(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <div data-slot="composer-status-stack">
          <QueuePanel {...props} editingId="a" getEditText={() => 'first up'} />
        </div>
      </I18nProvider>
    )

    expect(trigger.getAttribute('aria-expanded')).toBe('true')
    const editor = editorOf(view.container) as HTMLElement
    const input = inputOf(view.container)
    expect(editor.querySelector('[data-slot="queue-row-index"]')?.textContent).toBe('1')
    expect(input.value).toBe('first up')
    expect(input.rows).toBe(1)
    expect(input.ownerDocument.activeElement).toBe(input)
    expect(input.selectionStart).toBe('first up'.length)
    // The other row stays a plain row, and only one row is edited at a time.
    const [sibling] = rowsOf(view.container)
    expect(rowsOf(view.container)).toHaveLength(1)
    expect(within(sibling).getByRole('button', { name: c.queueEdit }).hasAttribute('disabled')).toBe(true)
    // The header never names the queue paused for an edit.
    expect(trigger.textContent).toContain(c.queued(2))
  })

  it('shows the key hint with Cancel and Save while the run is working', async () => {
    const { view } = renderWith({ editingId: 'a', entries: two, getEditText: () => 'first up' })
    await header()

    const editor = editorOf(view.container) as HTMLElement
    expect(editor.querySelector('[data-slot="queue-edit-cue"]')?.textContent).toBe(c.queueEditHint)
    expect(editor.hasAttribute('data-ready')).toBe(false)
    expect(within(editor).getByRole('button', { name: en.common.cancel })).toBeTruthy()
    expect(within(editor).getByRole('button', { name: en.common.save })).toBeTruthy()
  })

  it('reports typing, saves on Enter, keeps Shift+Enter and IME Enter, cancels on Escape', async () => {
    const outer = vi.fn()
    const { props, view } = renderWith({ editingId: 'a', entries: two, getEditText: () => 'first up' }, outer)
    await header()
    const input = inputOf(view.container)

    fireEvent.change(input, { target: { value: 'first up, edited' } })
    expect(props.onEditTextChange).toHaveBeenCalledWith('first up, edited')

    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })
    fireEvent.keyDown(input, { isComposing: true, key: 'Enter' })
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 })
    fireEvent.keyDown(input, { isComposing: true, key: 'Escape' })
    fireEvent.keyDown(input, { key: 'Escape', keyCode: 229 })
    expect(props.onEditExit).not.toHaveBeenCalled()

    fireEvent.keyDown(input, { key: 'Enter' })
    expect(props.onEditExit).toHaveBeenLastCalledWith('save')
    fireEvent.keyDown(input, { key: 'Escape' })
    expect(props.onEditExit).toHaveBeenLastCalledWith('cancel')
    // Neither key reaches a handler above the panel (Escape there would halt the running turn).
    expect(outer.mock.calls.filter(([event]) => event.type === 'keydown' && event.key !== 'Enter').length).toBe(0)
    expect(outer.mock.calls.filter(([event]) => event.key === 'Escape').length).toBe(0)
  })

  it('refuses to save an emptied text-only row', async () => {
    const { props, view } = renderWith({ editingId: 'a', entries: two, getEditText: () => 'first up' })
    await header()
    const input = inputOf(view.container)

    fireEvent.change(input, { target: { value: '   ' } })
    expect(within(editorOf(view.container) as HTMLElement).getByRole('button', { name: en.common.save })).toHaveProperty(
      'disabled',
      true
    )
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(props.onEditExit).not.toHaveBeenCalled()
  })

  it('names the paused queue and offers Save & send once the run finished on the edited head', async () => {
    const { props, view } = renderWith({
      busy: false,
      editReadyToSend: true,
      editingId: 'a',
      entries: two,
      getEditText: () => 'first up'
    })

    const trigger = await header()
    const editor = editorOf(view.container) as HTMLElement

    expect(editor.querySelector('[data-slot="queue-edit-cue"]')?.textContent).toBe(c.queueEditPausedReady)
    expect(editor.hasAttribute('data-ready')).toBe(true)
    // Same header, same card: only the cue and the primary action change.
    expect(trigger.textContent).toContain(c.queued(2))
    expect(trigger.textContent).not.toContain('paused')
    fireEvent.click(within(editor).getByRole('button', { name: c.queueSaveAndSend }))
    expect(props.onEditExit).toHaveBeenCalledWith('save')
  })

  it('keeps the editor, its text and focus when the row ahead is sent and it becomes #1', async () => {
    const { props, view } = renderWith({ editingId: 'b', entries: two, getEditText: () => 'second' })
    await header()
    const input = inputOf(view.container)

    fireEvent.change(input, { target: { value: 'second, half typed' } })
    input.setSelectionRange(3, 3)
    expect(editorOf(view.container)?.querySelector('[data-slot="queue-row-index"]')?.textContent).toBe('2')

    view.rerender(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <div data-slot="composer-status-stack">
          <QueuePanel {...props} entries={[two[1]]} />
        </div>
      </I18nProvider>
    )

    expect(inputOf(view.container)).toBe(input)
    expect(input.value).toBe('second, half typed')
    expect(input.ownerDocument.activeElement).toBe(input)
    expect(input.selectionStart).toBe(3)
    expect(editorOf(view.container)?.querySelector('[data-slot="queue-row-index"]')?.textContent).toBe('1')
  })

  it('keeps the editor on screen when its row left the queue with a save still unconfirmed', async () => {
    const { view } = renderWith({ editingId: 'gone', entries: [], getEditText: () => 'new words' })

    expect(inputOf(view.container).value).toBe('new words')
  })
})

// HADESK-651 review: an unconfirmed save can outlive its server row. The editor then moves below
// the remaining rows, and that move must not remount it: a remount re-runs its focus-on-open and
// pulls focus (and the caret) back from wherever the user has gone since.
describe('QueuePanel detached editor', () => {
  it('keeps the same textarea mounted and leaves focus alone when its server row is retired', async () => {
    const server: QueuedPromptEntry = { ...entry('adm', 'old words'), serverControls: ['replace'], serverStatus: 'queued' }
    const { props, view } = renderWith({ editingId: 'adm', entries: [server, entry('b', 'second')], getEditText: () => 'new words' })
    await header()

    const input = inputOf(view.container)
    fireEvent.change(input, { target: { value: 'new words, still typing' } })
    input.setSelectionRange(4, 4)

    // The user has moved on to another control (the main composer, say).
    const elsewhere = input.ownerDocument.createElement('input')
    input.ownerDocument.body.append(elsewhere)
    elsewhere.focus()
    expect(input.ownerDocument.activeElement).toBe(elsewhere)

    try {
      // The owner's snapshot retires the row; the edit stays open for its retry.
      view.rerender(
        <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
          <div data-slot="composer-status-stack">
            <QueuePanel {...props} entries={[entry('b', 'second')]} />
          </div>
        </I18nProvider>
      )

      expect(inputOf(view.container)).toBe(input)
      expect(input.value).toBe('new words, still typing')
      expect(input.selectionStart).toBe(4)
      expect(input.ownerDocument.activeElement).toBe(elsewhere)
      // It now sits below the remaining row, with no FIFO numeral of its own.
      expect(rowsOf(view.container)).toHaveLength(1)
      expect(editorOf(view.container)?.querySelector('[data-slot="queue-row-index"]')?.textContent).toBe('')
    } finally {
      elsewhere.remove()
    }
  })
})

// HADESK-651 review: Remove moved into the hover-revealed group, so on a touch screen (no hover)
// the group must simply be visible, or a queued turn could not be acted on at all.
describe('queue actions on touch devices', () => {
  const css = readFileSync(resolve(process.cwd(), 'src/components/chat/status-stack.css'), 'utf8')

  /** The bodies of every `@media` block with this exact query. */
  const mediaBlocks = (query: string) => {
    const blocks: string[] = []
    const opener = `@media ${query} {`

    for (let at = css.indexOf(opener); at !== -1; at = css.indexOf(opener, at + 1)) {
      let depth = 1
      let end = at + opener.length

      while (depth > 0 && end < css.length) {
        depth += css[end] === '{' ? 1 : css[end] === '}' ? -1 : 0
        end += 1
      }

      blocks.push(css.slice(at + opener.length, end - 1))
    }

    return blocks
  }

  it('shows the collapsed-header and row action groups without hover', () => {
    const touch = mediaBlocks('(hover: none), (pointer: coarse)').join('\n')
    const rule = /([^{}]+)\{([^{}]*)\}/g
    const visible = [...touch.matchAll(rule)].filter(([, , body]) => /opacity:\s*1\s*;/.test(body)).map(([, selector]) => selector)
    const selectors = visible.join(',')

    expect(selectors).toContain('.status-section-collapsed-actions')
    expect(selectors).toContain(".queue-row-actions")
    // Same specificity as the resting `opacity: 0` rule it overrides, and declared after it.
    expect(selectors).toContain("[data-slot='composer-status-stack'] .queue-row-actions")
    expect(css.indexOf('@media (hover: none), (pointer: coarse)')).toBeGreaterThan(
      css.indexOf("[data-slot='composer-status-stack'] .queue-row-actions {")
    )
  })
})
