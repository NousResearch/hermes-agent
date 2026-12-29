// first-progress: useful progress counts only once the user can see it. textInView (the text's own line boxes in the
// transcript viewport, unclipped, on top) is the one visibility decision for the final answer AND the evidence;
// attributeFinal/visibilityGap over recorded visibility, classifyPair's evidence, and the recorder page code sampling a
// scroll that moves the work into view without a DOM mutation. Split from perf-progress.test.mjs.
import { runInNewContext } from 'node:vm'

import { describe, expect, it } from 'vitest'

import { progressTimeline } from './perf/lib/progress.mjs'
import { attributeFinal, classifyPair, qualifyingMarkers, recorder, textInView, turnSegments, visibilityGap } from './perf/scenarios/first-progress.mjs'

describe('first-progress final answer: credited when it is in the transcript viewport, not when it is mounted (Astra R6 #1)', () => {
  const VIEWPORT = '[data-slot="aui_thread-viewport"]'
  const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
  // A minimal laid-out DOM for textInView: `box` is an element's client rect, text nodes carry `data`, the range
  // over the answer returns `lines` (its line boxes), and the hit test returns `top(x, y)`.
  const rect = (top, bottom, left = 0, right = 900) => ({ top, bottom, left, right, width: right - left, height: bottom - top })
  // `stack`: elements a hit test meets above the answer (elementsFromPoint order) inside the `covered` band
  // `lines` is the line boxes of every range, or a function of the range's start offset (one text, several occurrences)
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
      createRange: () => { let from = 0; return { setStart(node, offset) { from = nodes.indexOf(node) * 1e6 + offset }, setEnd() {}, getClientRects: () => (typeof lines === 'function' ? lines(from) : lines) } },
      elementFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? { parentElement: null } : inner),
      ...(stack ? { elementsFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? [...stack, inner] : [inner]) } : {})
    }
    return { part, doc }
  }
  const inView = (opts, text = ANSWER) => { const { part, doc } = world(opts); return textInView(part, text, VIEWPORT, doc) }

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

  it('the evidence goes through the same decision: a tool row is seen only when its own text is in view (Astra R7 #1)', () => {
    const row = { texts: ['terminal  ', 'sleep 2'] }
    expect(inView({ ...row, lines: [rect(300, 320)] }, 'sleep 2')).toBe(true)
    // mounted while the reader is scrolled away, clipped by a folded block, covered, hidden: not seen
    expect(inView({ ...row, lines: [rect(1500, 1520)] }, 'sleep 2')).toBe(false)
    expect(inView({ ...row, lines: [rect(300, 320)], clipAncestor: rect(0, 200) }, 'sleep 2')).toBe(false)
    expect(inView({ ...row, lines: [rect(700, 720)], covered: rect(650, 800) }, 'sleep 2')).toBe(false)
    expect(inView({ ...row, lines: [rect(300, 320)], invisible: true }, 'sleep 2')).toBe(false)
    expect(inView({ ...row, lines: [rect(300, 320)], detached: true }, 'sleep 2')).toBeNull()
    // the same text twice in one element: any occurrence in view is seen, wherever the first one is
    const twice = { texts: ['sleep 2 then sleep 2'], lines: from => (from === 0 ? [rect(-400, -380)] : [rect(300, 320)]) }
    expect(inView(twice, 'sleep 2')).toBe(true)
    expect(inView({ ...twice, lines: () => [rect(-400, -380)] }, 'sleep 2')).toBe(false)
  })

  describe('classifyPair evidence with a visibility decision', () => {
    const USER = '[data-slot="aui_user-message-root"]'
    const ASSISTANT = '[data-slot="aui_assistant-message-root"]'
    const REPLY = '[data-reply-content]'
    const SLOT = { user: USER, assistant: ASSISTANT, reply: REPLY }
    const el = (slot, innerText, children = []) => {
      const node = {
        slot, children,
        get innerText() { return children.length ? children.map(c => c.innerText).join('\n') : innerText },
        matches: sel => SLOT[slot] === sel,
        getAttribute: a => (a === 'data-message-id' ? 'm1' : null),
        querySelector: sel => node.querySelectorAll(sel)[0] ?? null,
        querySelectorAll: sel => children.flatMap(c => [...(c.matches(sel) ? [c] : []), ...c.querySelectorAll(sel)])
      }
      return node
    }
    const echo = el('user', '[turn:fp-1] time a tool-first turn')
    const opts = { evidence: ['sleep 2', 'REPLAY-ANSWER'], answer: ANSWER, userSelector: USER, assistantSelector: ASSISTANT, replySelector: REPLY }
    const build = () => {
      const cmd = el('cmd', 'sleep 2')
      const row = el('row', '', [el('label', 'terminal'), cmd])
      const reply = el('reply', ANSWER)
      const block = el('block', '', [row])
      return { cmd, row, reply, pair: el('pair', '', [echo, el('assistant', '', [block, reply])]) }
    }

    it('asks only about the deepest element holding a marker, never a container that merely intersects', () => {
      const { cmd, reply, pair } = build()
      const asked = []
      const c = classifyPair(pair, { ...opts, inView: (e, text) => { asked.push([e, text]); return false } })
      expect(asked.map(([e, t]) => [e === cmd || e === reply, t])).toEqual([[true, ANSWER], [true, 'sleep 2'], [true, 'REPLAY-ANSWER']])
      // mounted, nothing in view: structural evidence, not seen
      expect([c.evidence, c.evidenceSeen]).toEqual([true, false])
    })

    it('is seen when any marker is in view, unknown when one cannot be established and none is seen', () => {
      const { cmd, reply, pair } = build()
      expect(classifyPair(pair, { ...opts, inView: e => e === cmd }).evidenceSeen).toBe(true)
      expect(classifyPair(pair, { ...opts, inView: e => (e === cmd ? null : false) }).evidenceSeen).toBeNull()
      expect(classifyPair(pair, { ...opts, inView: e => (e === cmd ? null : e === reply) }).evidenceSeen).toBe(true)
      // nothing of the work mounted yet: not seen, never unknown
      expect(classifyPair(el('pair', '', [echo]), { ...opts, inView: () => null })).toMatchObject({ evidence: false, evidenceSeen: false })
    })

    it('the answer-only marker: evidence and final are the same text, seen by the same decision', () => {
      const { reply, pair } = build()
      const only = { ...opts, evidence: ['REPLAY-ANSWER'] }
      const away = classifyPair(pair, { ...only, inView: () => false })
      expect([away.evidenceSeen, away.replies[0].visible]).toEqual([false, [false]])
      const back = classifyPair(pair, { ...only, inView: e => e === reply })
      expect([back.evidenceSeen, back.replies[0].visible]).toEqual([true, [true]])
    })

    it('the answer always qualifies: a folded tool row never seen leaves the evidence at the first sight of the answer', () => {
      expect(qualifyingMarkers(['sleep 2'], ANSWER)).toEqual(['sleep 2', ANSWER])
      expect(qualifyingMarkers(['sleep 2', ANSWER], ANSWER)).toEqual(['sleep 2', ANSWER])
      // settled and folded: the tool row is gone from the work, only the reply holds a marker
      const reply = el('reply', ANSWER)
      const folded = el('pair', '', [echo, el('assistant', '', [el('worked', 'Worked for 3s'), reply])])
      const markers = qualifyingMarkers(['sleep 2'], ANSWER)
      expect(classifyPair(folded, { ...opts, evidence: markers, inView: e => e === reply }).evidenceSeen).toBe(true)
      expect(classifyPair(folded, { ...opts, evidence: markers, inView: () => false })).toMatchObject({ evidence: true, evidenceSeen: false })
    })

    it('an unverifiable evidence paint before the first seen one rejects the turn; after it, nothing changes', () => {
      const fr = (at, o) => ({ at, working: true, replies: [], evidence: false, evidenceUnverified: false, ...o })
      expect(visibilityGap([fr(300, { evidenceUnverified: true }), fr(500, { evidence: true })])).toMatch(/evidence .*could not be established/)
      expect(visibilityGap([fr(300, { evidenceUnverified: true })])).toMatch(/evidence/)
      expect(visibilityGap([fr(300, { evidence: true }), fr(500, { evidenceUnverified: true })])).toBeNull()
      // credited at the return of a reader who was away when the tool row painted, first sight kept after that
      const t = progressTimeline([fr(200, { shown: true }), fr(900, { shown: true }), fr(5200, { shown: true, evidence: true }), fr(5300, { shown: true })], { submitAt: 0 })
      expect(t.evidence_ms).toBe(5200)
    })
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
    const rowBox = () => rect(1400 - scroll, 1420 - scroll)
    const toolRow = el('tool', 'terminal  sleep 2', [], { box: rowBox })
    toolRow.textNode = { data: 'terminal  sleep 2', box: rowBox }
    const assistant = el('[data-slot="aui_assistant-message-root"]', '', [toolRow])
    assistant.attrs['data-message-id'] = 'm1'
    const pair = el('[data-slot="aui_turn-pair"]', '', [user, assistant])
    const content = el('[data-slot="aui_thread-content"]', '', [pair])
    const viewport = el(VIEWPORT, '', [content], { box: () => rect(0, 800) })
    const body = el('body', '', [viewport])
    const answerBox = () => rect(1500 - scroll, 1520 - scroll)
    const reply = el('[data-reply-content]', ANSWER, [], { box: answerBox })
    reply.textNode = { data: ANSWER, box: answerBox }
    let mutate = null
    class MO { constructor(cb) { this.cb = cb; mutate = () => cb([]) } observe() {} disconnect() { mutate = () => {} } }
    class RO { observe() {} disconnect() {} }
    const doc = {
      body, visibilityState: 'visible',
      querySelectorAll: s => body.querySelectorAll(s),
      addEventListener: (type, fn) => listeners.doc.set(type, fn),
      removeEventListener: (type, fn) => { removed.push(['doc', type, fn === listeners.doc.get(type)]); listeners.doc.delete(type) },
      createTreeWalker: root => { const texts = root.textNode ? [root.textNode] : []; let i = -1; return { nextNode: () => texts[++i] ?? null } },
      createRange: () => { let n = null; return { setStart(node) { n = node }, setEnd() {}, getClientRects: () => [n.box()] } },
      elementFromPoint: (x, y) => [reply, toolRow].find(e => { const b = e.getBoundingClientRect(); return y >= b.top && y <= b.bottom }) ?? viewport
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
    // the tool row is mounted off screen below the reader (scrolled away before it painted): mounted, not seen
    mutate(); flush()
    expect(state.frames.at(-1)).toMatchObject({ evidenceMounted: true, evidence: false, evidenceUnverified: false })
    // the answer paints, off screen below the reader (a DOM mutation), and the turn settles there
    assistant.children.push(reply); reply.parentElement = assistant
    mutate(); flush()
    working = false
    mutate(); flush()
    expect(state.attributed().some(x => x.final || x.evidence)).toBe(false)
    expect(state.attributed().at(-1)).toMatchObject({ painted: true, final: false, working: false })
    // the reader scrolls it into view: no DOM mutation at all, only the scroll event
    scroll = 1000
    listeners.doc.get('scroll')(); flush()
    const frames = state.attributed()
    expect(frames.at(-1)).toMatchObject({ painted: true, final: true, evidence: true })
    expect(frames.filter(x => x.final)).toHaveLength(1)
    // evidence and final are both first credited at the return, and nothing was ever unverifiable
    expect(frames.findIndex(x => x.evidence)).toBe(frames.length - 1)
    expect(visibilityGap(frames)).toBeNull()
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
