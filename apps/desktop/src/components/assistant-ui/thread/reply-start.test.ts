// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it } from 'vitest'

import { setKeepReplyStart } from '@/store/reply-start'

import { ReplyStart } from './reply-start'

// A chat view over one turn. Only the geometry the rule reads is faked: where each element sits in the
// transcript, and how far the view has scrolled.
function chat(rows: readonly { slot: string; top: number; text?: string }[]) {
  const view = document.createElement('div')
  const group = document.createElement('div')
  const place = (el: HTMLElement, top: number) => {
    el.getBoundingClientRect = () => new DOMRect(0, top - view.scrollTop, 800, 20)
  }

  group.dataset.slot = 'aui_message-group'
  document.body.replaceChildren(view)
  view.append(document.createElement('div'))
  view.firstElementChild!.append(group)
  view.getBoundingClientRect = () => new DOMRect(0, 0, 800, 600)

  const add = (row: (typeof rows)[number]) => {
    const el = document.createElement('div')

    el.setAttribute(row.slot, '')
    el.textContent = row.text ?? ''
    place(el, row.top)
    group.append(el)

    return el
  }

  rows.forEach(add)

  return { add, view }
}

const REPLY = 'data-reply-content'
const TOOL = 'data-tool-row'

beforeEach(() => setKeepReplyStart(true))
afterEach(() => setKeepReplyStart(false))

it('offers the start of a new reply one stop, and none past a note with work under it', () => {
  const { add, view } = chat([])
  const start = new ReplyStart(view)

  start.stopAt(false)
  add({ slot: REPLY, text: 'Checking the build.', top: 900 })
  const work = add({ slot: TOOL, top: 940 })
  expect(start.stopAt(true)).toBeUndefined()

  // A question card is work too.
  work.removeAttribute(TOOL)
  work.dataset.slot = 'clarify-inline'
  expect(start.stopAt(true)).toBeUndefined()

  add({ slot: REPLY, text: 'The build is ready.', top: 1000 })
  view.scrollTop = 1500
  const stop = start.stopAt(true)!
  expect(stop).toBeGreaterThan(900)
  expect(stop).toBeLessThan(1000)

  // The reader went on to the latest text: the same reply never pulls them back, not even redrawn.
  start.stopped()
  view.querySelector(`[${REPLY}]:last-child`)!.remove()
  add({ slot: REPLY, text: 'The build is ready. Every check passed.', top: 1000 })
  expect(start.stopAt(true)).toBeUndefined()

  setKeepReplyStart(false)
  add({ slot: REPLY, text: 'Another.', top: 1400 })
  expect(start.stopAt(true)).toBeUndefined()
})

it('never pulls a reader back to a start that was written while they were not following', () => {
  const { add, view } = chat([{ slot: REPLY, text: 'Half written', top: 100 }])

  view.scrollTop = 2000
  // Opened mid-reply, at its end.
  const start = new ReplyStart(view)
  expect(start.stopAt(true)).toBeUndefined()

  // Reading elsewhere while the next text started, then back at the end.
  start.pause()
  add({ slot: REPLY, text: 'Second part', top: 1200 })
  expect(start.stopAt(true)).toBeUndefined()

  // Following a reply that still fits, away to reread, and back at the end once it has outgrown the view.
  add({ slot: REPLY, text: 'Third part', top: 2300 })
  expect(start.stopAt(true)).toBeDefined()
  start.pause()
  view.scrollTop = 3000
  expect(start.stopAt(true)).toBeUndefined()
  expect(start.stopAt(true)).toBeUndefined()
})

it('leaves the answer already there alone when a turn goes on without a new prompt', () => {
  const { add, view } = chat([{ slot: REPLY, text: 'The build is ready.', top: 100 }])
  const start = new ReplyStart(view)

  view.scrollTop = 1500
  start.stopAt(false)
  expect(start.stopAt(true)).toBeUndefined()

  // The next answer opens with the same words and still gets its own stop.
  add({ slot: REPLY, text: 'The build is ready.', top: 2100 })
  expect(start.stopAt(true)).toBeGreaterThan(1900)
})

it('gives no stop to a passed reply after the chat, the bubble or the setting changed', () => {
  const { add, view } = chat([{ slot: REPLY, text: 'Another chat', top: 100 }])
  const start = new ReplyStart(view)

  start.stopAt(false)
  view.querySelector(`[${REPLY}]`)!.remove()
  add({ slot: REPLY, text: 'Long under way', top: 200 })
  view.scrollTop = 2000
  expect(start.stopAt(true)).toBeUndefined()

  setKeepReplyStart(false)
  add({ slot: REPLY, text: 'Written while off', top: 900 })
  start.stopAt(true)
  setKeepReplyStart(true)
  expect(start.stopAt(true)).toBeUndefined()
})
