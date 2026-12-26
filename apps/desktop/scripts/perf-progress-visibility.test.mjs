// first-progress: the final answer counts only once the user can see it. answerInView (the answer's own line boxes in
// the transcript viewport, unclipped, on top), attributeFinal/visibilityGap over recorded visibility, and the recorder
// page code sampling a scroll that moves the answer into view without a DOM mutation. Split from perf-progress.test.mjs.
import { runInNewContext } from 'node:vm'

import { describe, expect, it } from 'vitest'

import { progressTimeline } from './perf/lib/progress.mjs'
import { answerInView, attributeFinal, recorder, turnSegments, visibilityGap } from './perf/scenarios/first-progress.mjs'

describe('first-progress final answer: credited when it is in the transcript viewport, not when it is mounted (Astra R6 #1)', () => {
  const VIEWPORT = '[data-slot="aui_thread-viewport"]'
  const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
  // A minimal laid-out DOM for answerInView: `box` is an element's client rect, text nodes carry `data`, the range
  // over the answer returns `lines` (its line boxes), and the hit test returns `top(x, y)`.
  const rect = (top, bottom, left = 0, right = 900) => ({ top, bottom, left, right, width: right - left, height: bottom - top })
  // `stack`: elements a hit test meets above the answer (elementsFromPoint order) inside the `covered` band
  function world({ lines, viewport = rect(0, 800), clipAncestor = null, covered = null, stack = null, texts = ['Done: ', ANSWER], hidden = false, detached = false, invisible = false }) {
    const make = (box, parent, extra = {}) => ({ parentElement: parent, getBoundingClientRect: () => box, ...extra })
    const vp = make(viewport, null)
    const wrap = make(clipAncestor ?? rect(-1e6, 1e6), vp, { overflow: clipAncestor ? 'hidden' : 'visible' })
    const part = make(rect(0, 0), wrap, {
      closest: sel => (sel === VIEWPORT && !detached ? vp : null),
      contains: el => el === part || el === inner,
      ...(invisible ? { checkVisibility: () => false } : {})
    })
    const inner = { parentElement: part }
    const nodes = texts.map(data => ({ data }))
    const doc = {
      visibilityState: hidden ? 'hidden' : 'visible',
      defaultView: { innerWidth: 1400, innerHeight: 1000, getComputedStyle: el => ({ overflowX: 'visible', overflowY: el.overflow ?? 'visible', ...el.style }) },
      createTreeWalker: () => { let i = -1; return { nextNode: () => nodes[++i] ?? null } },
      createRange: () => ({ setStart() {}, setEnd() {}, getClientRects: () => lines }),
      elementFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? { parentElement: null } : inner),
      ...(stack ? { elementsFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? [...stack, inner] : [inner]) } : {})
    }
    return { part, doc }
  }
  const inView = opts => { const { part, doc } = world(opts); return answerInView(part, ANSWER, VIEWPORT, doc) }

  it('is true only when a line box of the answer itself is inside the viewport, unclipped and on top', () => {
    expect(inView({ lines: [rect(300, 320)] })).toBe(true)
    // scrolled away: kept mounted below (or above) the viewport the reader is looking at
    expect(inView({ lines: [rect(1500, 1520)] })).toBe(false)
    expect(inView({ lines: [rect(-400, -380)] })).toBe(false)
    // a long answer partly in view: its first line is
    expect(inView({ lines: [rect(790, 810), rect(810, 830)] })).toBe(true)
    // clipped by an ancestor that scrolls or hides its overflow (a collapsed block), though inside the viewport
    expect(inView({ lines: [rect(300, 320)], clipAncestor: rect(0, 200) })).toBe(false)
    // covered: the composer, a sticky bubble or another layer is on top of it
    expect(inView({ lines: [rect(700, 720)], covered: rect(650, 800) })).toBe(false)
    // a layer whose own box paints nothing (the wheel-scroll shield, the composer dock's transparent padding around
    // its children) hides nothing; one that paints over the line does
    const paints = { backgroundColor: 'rgba(0, 0, 0, 0)', backgroundImage: 'none', boxShadow: 'none', backdropFilter: 'none',
      borderTopWidth: '0px', borderRightWidth: '0px', borderBottomWidth: '0px', borderLeftWidth: '0px' }
    const shield = { tagName: 'DIV', childNodes: [], style: paints }
    const dock = { tagName: 'DIV', childNodes: [{ nodeType: 1 }, { nodeType: 3, data: '\n ' }], style: { ...paints, boxShadow: 'rgba(0, 0, 0, 0.2) 0px 4px 12px 0px' } }
    const over = stack => inView({ lines: [rect(700, 720)], covered: rect(0, 800), stack })
    expect(over([shield])).toBe(true)
    expect(over([dock, shield])).toBe(true)
    expect(over([{ ...shield, style: { ...paints, backgroundColor: 'rgb(255, 255, 255)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, backgroundColor: 'oklab(0.2 0 0 / 0)' } }])).toBe(true)
    expect(over([{ ...shield, style: { ...paints, backgroundImage: 'linear-gradient(transparent, black)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, backdropFilter: 'blur(8px)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, boxShadow: 'rgb(0, 0, 0) 0px 0px 0px 40px inset' } }])).toBe(false)
    expect(over([{ ...shield, childNodes: [{ nodeType: 3, data: 'Jump to latest' }] }])).toBe(false)
    expect(over([{ ...shield, tagName: 'BUTTON' }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, borderTopWidth: '1px', borderTopColor: 'rgb(0, 0, 0)' } }])).toBe(false)
    // hidden by visibility / opacity
    expect(inView({ lines: [rect(300, 320)], invisible: true })).toBe(false)
    // collapsed: no line box at all
    expect(inView({ lines: [] })).toBe(false)
  })

  it('a container that intersects the viewport does not make its answer seen: only the answer\'s own range counts', () => {
    // the reply part spans the viewport (a long reply), but the answer sentence sits far below it
    expect(inView({ lines: [rect(2400, 2420)], texts: ['A long reply. '.repeat(200), ANSWER] })).toBe(false)
  })

  it('is null, never a guess, when its viewport, its text or the document cannot be read', () => {
    expect(inView({ lines: [rect(300, 320)], detached: true })).toBeNull()
    expect(inView({ lines: [rect(300, 320)], hidden: true })).toBeNull()
    // the answer split by markup the text nodes do not reproduce: its range cannot be found
    expect(inView({ lines: [rect(300, 320)], texts: ['REPLAY-ANSWER the tool-first', ' replay  finished'] })).toBeNull()
  })

  const segments = turnSegments([{ id: 'm1', parts: [{ kind: 'tool', empty: true }, { kind: 'text', empty: false }] }])
  const f = (at, visible, working = true) => ({ at, working, replies: [{ message: 'm1', answers: [true], visible: [visible] }] })

  it('credits the first frame with the final segment in view: true first paint, or the return of a reader who scrolled away', () => {
    // in view when painted: final at the paint (true first paint preserved)
    const first = progressTimeline(attributeFinal([f(300, true), f(400, true, false)], '1.0', segments.byMessage), { submitAt: 0, generationDoneAt: 280 })
    expect([first.final_ms, first.settled_ms, first.paint_lag_raw_ms]).toEqual([300, 400, 20])
    // painted while the reader looked at an earlier exchange, settled there, then scrolled back: final at the return
    const away = attributeFinal([f(300, false), f(400, false, false), f(5200, true, false)], '1.0', segments.byMessage)
    expect(away.map(x => [x.painted, x.final])).toEqual([[true, false], [true, false], [true, true]])
    const t = progressTimeline(away, { submitAt: 0, generationDoneAt: 280 })
    expect([t.final_ms, t.settled_ms, t.paint_lag_raw_ms]).toEqual([5200, 5200, 4920])
    expect(visibilityGap(away)).toBeNull()
    // seen, then the reader scrolled away again: still credited at the first sight; settled reads the painted answer
    const seenThenAway = progressTimeline(attributeFinal([f(300, true), f(400, false, false)], '1.0', segments.byMessage), { submitAt: 0 })
    expect([seenThenAway.final_ms, seenThenAway.settled_ms]).toEqual([300, 400])
    // never in view: nothing is final
    expect(attributeFinal([f(300, false), f(400, false, false)], '1.0', segments.byMessage).some(x => x.final)).toBe(false)
  })

  it('an unverifiable paint before the first seen one makes the turn unmeasurable; after it, it changes nothing', () => {
    expect(visibilityGap(attributeFinal([f(300, null), f(500, true, false)], '1.0', segments.byMessage))).toMatch(/could not be established/)
    expect(visibilityGap(attributeFinal([f(300, null, false)], '1.0', segments.byMessage))).toMatch(/could not be established/)
    expect(visibilityGap(attributeFinal([f(300, true), f(500, null, false)], '1.0', segments.byMessage))).toBeNull()
    // a frame recorded without any visibility (an older recorder) is unverifiable, never assumed seen
    const bare = [{ at: 300, working: false, replies: [{ message: 'm1', answers: [true] }] }]
    expect(attributeFinal(bare, '1.0', segments.byMessage)[0]).toMatchObject({ painted: true, final: false, unverified: true })
    // an earlier note in view holding the same text is not the final segment
    const note = turnSegments([{ id: 'm1', parts: [{ kind: 'text', empty: false }, { kind: 'tool', empty: true }, { kind: 'text', empty: false }] }])
    const noteSeen = [{ at: 300, working: false, replies: [{ message: 'm1', answers: [true, true], visible: [true, false] }] }]
    expect(attributeFinal(noteSeen, note.last, note.byMessage)[0]).toMatchObject({ painted: true, final: false })
  })

  // The recorder page code itself, in a scripted page: a scroll moves the answer into view WITHOUT any DOM mutation
  // and must still produce a sample; a callback queued before stop() never samples after it; stop() unsubscribes.
  it('samples a scroll that brings the answer into view without a DOM mutation, and nothing after stop', () => {
    const TAG = '[turn:fpvis-1]'
    let now = 10_000
    let scroll = 0
    let working = true
    const raf = []
    const listeners = { doc: new Map(), win: new Map() }
    const removed = []
    const el = (sel, text = '', children = [], extra = {}) => {
      const node = { sel, text, children, parentElement: null, attrs: {}, ...extra }
      children.forEach(c => { c.parentElement = node })
      node.matches = s => s === sel
      node.querySelectorAll = s => node.children.flatMap(c => [...(c.matches(s) ? [c] : []), ...c.querySelectorAll(s)])
      node.querySelector = s => node.querySelectorAll(s)[0] ?? null
      node.closest = s => { for (let e = node; e; e = e.parentElement) if (e.matches(s)) return e; return null }
      node.contains = o => { for (let e = o; e; e = e.parentElement) if (e === node) return true; return false }
      node.getAttribute = a => node.attrs[a] ?? null
      Object.defineProperty(node, 'innerText', { get: () => (node.children.length ? node.children.map(c => c.innerText).join('\n') : node.text) })
      Object.defineProperty(node, 'textContent', { get: () => node.innerText })
      Object.defineProperty(node, 'firstElementChild', { get: () => node.children[0] ?? null })
      node.getBoundingClientRect = extra.box ?? (() => rect(0, 0))
      return node
    }
    const user = el('[data-slot="aui_user-message-root"]', `${TAG} time a tool-first turn`)
    const toolRow = el('tool', 'terminal  sleep 2')
    const assistant = el('[data-slot="aui_assistant-message-root"]', '', [toolRow])
    assistant.attrs['data-message-id'] = 'm1'
    const pair = el('[data-slot="aui_turn-pair"]', '', [user, assistant])
    const content = el('[data-slot="aui_thread-content"]', '', [pair])
    const viewport = el(VIEWPORT, '', [content], { box: () => rect(0, 800) })
    const body = el('body', '', [viewport])
    const answerBox = () => rect(1500 - scroll, 1520 - scroll)
    const reply = el('[data-reply-content]', ANSWER, [], { box: answerBox })
    reply.textNode = { data: ANSWER }
    let mutate = null
    class MO { constructor(cb) { this.cb = cb; mutate = () => cb([]) } observe() {} disconnect() { mutate = () => {} } }
    class RO { observe() {} disconnect() {} }
    const doc = {
      body, visibilityState: 'visible',
      querySelectorAll: s => body.querySelectorAll(s),
      addEventListener: (type, fn) => listeners.doc.set(type, fn),
      removeEventListener: (type, fn) => { removed.push(['doc', type, fn === listeners.doc.get(type)]); listeners.doc.delete(type) },
      createTreeWalker: root => { const texts = root.textNode ? [root.textNode] : []; let i = -1; return { nextNode: () => texts[++i] ?? null } },
      createRange: () => ({ setStart() {}, setEnd() {}, getClientRects: () => [answerBox()] }),
      elementFromPoint: (x, y) => { const b = answerBox(); return y >= b.top && y <= b.bottom ? reply : viewport }
    }
    const win = {
      innerWidth: 1400, innerHeight: 1000,
      getComputedStyle: () => ({ overflowX: 'visible', overflowY: 'visible' }),
      addEventListener: (type, fn) => listeners.win.set(type, fn),
      removeEventListener: (type, fn) => { removed.push(['win', type, fn === listeners.win.get(type)]); listeners.win.delete(type) },
      __PERF_OWNERS__: { tags: { [TAG]: { submits: 1, sessions: ['s1'], submissions: ['sub1'] } } },
      __PERF_DRIVE__: {
        activeSession: () => 's1', sessionBusy: () => working, onSessionChange: () => () => {},
        turnParts: () => [{ id: 'm1', parts: [{ kind: 'tool', empty: true }, { kind: 'text', empty: false }] }]
      }
    }
    doc.defaultView = win
    const ctx = { window: win, document: doc, MutationObserver: MO, ResizeObserver: RO, requestAnimationFrame: cb => raf.push(cb),
      Date: { now: () => (now += 100) }, JSON, Object, Math, String, Array, Boolean }
    runInNewContext(recorder(TAG, { evidence: ['sleep 2'], answer: ANSWER }), ctx)
    const state = win.__FIRST_PROGRESS__
    const flush = () => raf.splice(0).forEach(cb => cb())
    state.armed = true
    // the answer paints, off screen below the reader (a DOM mutation), and the turn settles there
    assistant.children.push(reply); reply.parentElement = assistant
    mutate(); flush()
    working = false
    mutate(); flush()
    expect(state.attributed().some(x => x.final)).toBe(false)
    expect(state.attributed().at(-1)).toMatchObject({ painted: true, final: false, working: false })
    // the reader scrolls it into view: no DOM mutation at all, only the scroll event
    scroll = 1000
    listeners.doc.get('scroll')(); flush()
    const frames = state.attributed()
    expect(frames.at(-1)).toMatchObject({ painted: true, final: true })
    expect(frames.filter(x => x.final)).toHaveLength(1)
    // a callback queued just before stop() never adds a sample, and stop() unsubscribes every source it added
    scroll = 0
    listeners.doc.get('scroll')()
    const n = state.frames.length
    state.stop(); flush()
    expect(state.frames).toHaveLength(n)
    expect(removed).toEqual([['doc', 'scroll', true], ['win', 'resize', true]])
    expect(listeners.doc.size + listeners.win.size).toBe(0)
  })
})
