import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import * as Gateway from '@/store/gateway'
import { _resetInboxForTests, type InboxItem, refreshInbox } from '@/store/inbox'
import { providePortalPresentation } from '@/store/shell-presentation'
import { $shellChoice } from '@/store/shell-variant'

import { $inboxUnreadOnly } from './use-inbox-filter'

import { InboxView } from './index'

vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent: vi.fn()
}))

afterEach(() => {
  cleanup()
  providePortalPresentation(atom(false))
  $shellChoice.set(null)
  $inboxUnreadOnly.set(false)
  _resetInboxForTests()
})

const result = (job: string, at: number, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: at,
  job_id: job,
  job_name: job,
  preview: `${job} at ${at}`,
  running: false,
  session_id: `${job}-${at}`,
  unread: false,
  ...over
})

const hourly = (job: string, count: number) => Array.from({ length: count }, (_, i) => result(job, 1000 - i))

const serve = (items: InboxItem[]) =>
  vi
    .mocked(Gateway.requestGatewayForAgent)
    .mockResolvedValue({ items, unread_count: items.filter(item => item.unread).length })

async function renderInbox(redesign = true) {
  providePortalPresentation(atom(redesign))
  $shellChoice.set(redesign)

  const view = render(
    <MemoryRouter initialEntries={['/inbox']}>
      <I18nProvider configClient={null} initialLocale="en">
        <InboxView />
      </I18nProvider>
    </MemoryRouter>
  )

  await act(async () => {})

  return view
}

const rows = () => screen.getAllByRole('button').filter(el => el.getAttribute('data-slot') === 'row-button').length
const fold = (job: string) => screen.getByRole('button', { name: new RegExp(`^${job}:`) })

it('shows a routine once, says what is folded, and opens it in place', async () => {
  serve([
    result('digest', 9),
    result('brief', 8),
    result('digest', 7, { unread: true }),
    result('digest', 6, { failed: true }),
    result('digest', 5, { running: true })
  ])
  await renderInbox()

  expect(rows()).toBe(2)
  expect(screen.getAllByRole('button', { expanded: false, name: /earlier/ })).toHaveLength(1)
  expect(fold('digest').textContent).toBe('digest: 3 earlier results · 1 unread · 1 failed · 1 running')

  fireEvent.click(fold('digest'))
  expect(fold('digest').getAttribute('aria-expanded')).toBe('true')
  expect(rows()).toBe(5)

  fireEvent.click(fold('digest'))
  expect(rows()).toBe(2)
})

it('keeps an open fold, its shown rows and the focus through a new result and a return to the page', async () => {
  const items = hourly('keep', 25)
  serve(items)
  const view = await renderInbox()
  fireEvent.click(fold('keep'))
  expect(rows()).toBe(21)

  const last = screen.getByRole('button', { name: /keep at 980/ })
  last.focus()
  serve([result('keep', 1001), ...items])
  await act(() => refreshInbox())
  expect(last.matches(':focus')).toBe(true)
  expect(rows()).toBe(22)

  view.unmount()
  await renderInbox()
  expect(rows()).toBe(22)
})

it('reveals a long fold in steps and hands the focus on when the last step removes the button', async () => {
  serve(hourly('long', 42))
  await renderInbox()
  fireEvent.click(fold('long'))

  const more = screen.getByRole('button', { name: 'Show more' })
  more.focus()
  fireEvent.click(more)
  expect(rows()).toBe(41)
  expect(more.matches(':focus')).toBe(true)

  fireEvent.click(more)
  expect(rows()).toBe(42)
  expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  expect(screen.getByRole('button', { name: /long at 959/ }).matches(':focus')).toBe(true)
})

it('shows only what differs in a folded row, and still names its routine and age', async () => {
  const hourAgo = Date.now() / 1000 - 3600
  serve([result('lean', hourAgo + 60), result('lean', hourAgo, { failed: true, preview: 'Two checks broke.' })])
  await renderInbox()
  fireEvent.click(fold('lean'))

  const row = screen.getByRole('button', { name: /^lean, ?Two checks broke\. ?Failed ?1 hr\. ago$/ })
  expect(within(row).getByText('lean,').className).toBe('sr-only')
  // No agent: it stands on the card above.
  expect(row.textContent).toBe('lean, Two checks broke.Failed1 hr. ago')
})

it('never dates a result in the future while the page clock lags', async () => {
  serve([result('fresh', Date.now() / 1000 + 13)])
  await renderInbox()

  expect(screen.queryByText(/^in \d/)).toBeNull()
})

it('keeps the flat list in classic', async () => {
  serve(hourly('flat', 3))
  await renderInbox(false)

  expect(rows()).toBe(3)
  expect(screen.queryByRole('button', { name: /earlier/ })).toBeNull()
})

/** jsdom has no layout: every card is 100px tall and so is a folded row, unless told otherwise, in a 300px box
 *  that starts at y=0. */
function layOutRows(foldedHeight = 100) {
  let top = 0
  const height = (holder: Element) => (holder.tagName === 'LI' ? foldedHeight : 100)
  const fakes: PropertyDescriptorMap = {
    clientHeight: { get: () => 300 },
    getBoundingClientRect: {
      value(this: Element) {
        const holder = this.closest('[data-inbox-key]')

        if (!holder) {
          return new DOMRect(0, 0, 0, 300)
        }

        const all = [...holder.ownerDocument.querySelectorAll('[data-inbox-key]')]
        const above = all.slice(0, all.indexOf(holder)).reduce((sum, row) => sum + height(row), 0)

        return new DOMRect(0, above - top, 0, height(holder))
      }
    },
    scrollHeight: { get: () => 10_000 },
    scrollTop: { get: () => top, set: value => void (top = value) }
  }

  // Not spies: two on one accessor are not fully undone, and later test files share this environment.
  const real = Object.fromEntries(
    Object.keys(fakes).map(key => [key, Object.getOwnPropertyDescriptor(Element.prototype, key)!])
  )

  for (const key of Object.keys(fakes)) {
    Object.defineProperty(Element.prototype, key, { ...fakes[key], configurable: true })
  }

  return {
    restore: () => void Object.defineProperties(Element.prototype, real),
    scrollTo: (value: number) => (top = value)
  }
}

it.each([
  ['the first visible row', false],
  ['the focused row', true]
])('keeps %s in place when another open routine moves above it, and the top at the top', async (_, keyboard) => {
  const page = layOutRows()

  try {
    const job = keyboard ? 'kept-focus' : 'kept-mouse'
    const items = [...hourly(job, 10), result(`${job}-other`, 500), result(`${job}-other`, 499)]
    serve(items)
    await renderInbox()
    fireEvent.click(fold(job))
    fireEvent.click(fold(`${job}-other`))

    // First visible: 995. Focused, further down: 993.
    page.scrollTo(530)
    const reading = () => screen.getByRole('button', { name: new RegExp(`${job} at ${keyboard ? 993 : 995}`) })

    if (keyboard) {
      reading().focus()
    }

    const before = reading().getBoundingClientRect().top
    serve([result(`${job}-other`, 2000), ...items])
    await act(() => refreshInbox())
    expect(reading().getBoundingClientRect().top).toBe(before)
    expect(reading().matches(':focus')).toBe(keyboard)

    page.scrollTo(0)
    serve([result(job, 3000), result(`${job}-other`, 2000), ...items])
    await act(() => refreshInbox())
    expect(screen.getByRole('button', { name: new RegExp(`${job} at 3000`) }).getBoundingClientRect().top).toBe(0)
  } finally {
    page.restore()
  }
})

it('keeps the visible results in place when the routine whose fold line was clicked delivers', async () => {
  const page = layOutRows()

  try {
    const items = [
      ...Array.from({ length: 6 }, (_, i) => result(`near-${i}`, 900 - i)),
      ...hourly('clicked', 2).map(item => ({ ...item, delivered_at: item.delivered_at - 500 }))
    ]
    serve(items)
    await renderInbox()
    fold('clicked').focus()
    page.scrollTo(430)

    const near = () => screen.getByRole('button', { name: /^near-5/ }).getBoundingClientRect().top
    const before = near()
    serve([result('clicked', 2000), ...items])
    await act(() => refreshInbox())
    expect(near()).toBe(before)
    expect(fold('clicked').matches(':focus')).toBe(true)
  } finally {
    page.restore()
  }
})

it("keeps a menu on the result it was opened for when a newer one takes the routine's card", async () => {
  const old = result('menu', 5, { unread: true })
  serve([old])
  await renderInbox()
  fireEvent.contextMenu(screen.getByRole('button', { name: /menu at 5/ }))
  serve([result('menu', 6, { unread: true }), old])
  await act(() => refreshInbox())

  fireEvent.click(screen.getByRole('menuitem', { name: 'Mark as read' }))
  const reads = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.read')
  expect(reads.map(call => call[3])).toEqual([{ read: true, session_id: 'menu-5' }])
})

it('keeps the rows on screen in place when their own card gets a newer result and shrinks into the fold', async () => {
  const page = layOutRows(40)

  try {
    const items = hourly('shrinks', 10)
    serve(items)
    await renderInbox()
    fireEvent.click(fold('shrinks'))
    // The card at 1000 is still partly on screen, above its older results.
    page.scrollTo(30)
    const row = () => screen.getByRole('button', { name: /shrinks at 998/ }).getBoundingClientRect().top
    const before = row()
    serve([result('shrinks', 2000), ...items])
    await act(() => refreshInbox())
    expect(row()).toBe(before)
  } finally {
    page.restore()
  }
})

it('comes back to the same place after the routines on screen delivered', async () => {
  const page = layOutRows()

  try {
    const items = [
      ...Array.from({ length: 6 }, (_, i) => result(`back-${i}`, 900 - i)),
      ...hourly('back-open', 6).map(item => ({ ...item, delivered_at: item.delivered_at - 500 }))
    ]
    serve(items)
    const view = await renderInbox()
    fireEvent.click(fold('back-open'))
    page.scrollTo(330)
    const row = () => screen.getByRole('button', { name: /^back-5/ })
    const before = row().getBoundingClientRect().top
    view.unmount()

    // The card at the top edge went to the top of the list with a newer result, and so did the open routine below.
    serve([result('back-open', 2000), result('back-3', 1999), ...items])
    await act(() => refreshInbox())
    await renderInbox()
    expect(row().getBoundingClientRect().top).toBe(before)
  } finally {
    page.restore()
  }
})

it('folds only what Unread keeps, says so once, and never opens empty', async () => {
  // Under All the fold is open down to the 20th older result; the unread ones are older than that.
  const items = hourly('mixed', 40).map((item, i) => ({ ...item, unread: i === 0 || i > 35 }))
  serve(items)
  await renderInbox()
  fireEvent.click(fold('mixed'))
  expect(rows()).toBe(21)

  await act(async () => $inboxUnreadOnly.set(true))
  expect(fold('mixed').textContent).toBe('mixed: 4 earlier results')
  expect(rows()).toBe(5)
  expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()

  // One is read while listed: now the two numbers differ.
  serve(items.map((item, i) => ({ ...item, unread: item.unread && i !== 36 })))
  await act(() => refreshInbox())
  expect(fold('mixed').textContent).toBe('mixed: 4 earlier results · 3 unread')
})

it("keeps the keyboard in the list when the opened card gives way to its routine's next unread result", async () => {
  // jsdom has no layout, so it has no scrollIntoView either.
  Element.prototype.scrollIntoView ??= () => {}
  const page = layOutRows()

  try {
    const items = [result('next', 9, { unread: true }), result('next', 8, { unread: true })]
    serve(items)
    $inboxUnreadOnly.set(true)
    const view = await renderInbox()
    const card = screen.getByRole('button', { name: /next at 9/ })
    card.focus()
    fireEvent.keyDown(card, { key: 'Enter' })
    view.unmount()
    serve([{ ...items[0], unread: false }, items[1]])
    await act(() => refreshInbox())
    await renderInbox()

    expect(screen.getByRole('button', { name: /next at 8/ }).matches(':focus')).toBe(true)
  } finally {
    page.restore()
  }
})
