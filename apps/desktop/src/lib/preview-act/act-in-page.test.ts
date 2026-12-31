// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { actEngineSource, actInPage, type PreviewActHolder } from './act-in-page'
import { readPageText } from './page-text'

/** jsdom lays nothing out, so every rect is 0×0 and the engine's visibility
 *  check would reject the whole page. Give elements a plausible box, honouring
 *  an explicit width/height so a test can lay out a 1px one, and let
 *  `display: none` (which jsdom DOES compute) carry the hiding. */
function layOutTheDocument() {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const style = getComputedStyle(this)
    const width = style.display === 'none' ? 0 : parseFloat(style.width) || 40
    const height = style.display === 'none' ? 0 : parseFloat(style.height) || 40
    const left = parseFloat(style.left) || 0

    return { bottom: height, height, left, right: left + width, top: 0, width, x: left, y: 0 } as DOMRect
  })
}

function page(html: string): PreviewActHolder {
  document.body.innerHTML = html

  return {}
}

/** Take the inventory the agent would take before acting. */
function inventory(holder: PreviewActHolder) {
  return actInPage(document, holder, { kind: 'elements' })
}

/** Take the inventory and hand back the handle for the first thing on the page.
 *  Tests address elements the way the agent does — by asking what they are
 *  called — rather than predicting what the engine will name them. */
function firstRef(holder: PreviewActHolder) {
  return inventory(holder).elements![0].ref
}

beforeEach(() => {
  vi.restoreAllMocks()
  layOutTheDocument()
  Element.prototype.scrollIntoView = vi.fn()
  // jsdom has no hit-testing at all, so the engine skips the occlusion check
  // here by default. Tests that stand one in must not leak it into the next.
  delete (document as unknown as { elementFromPoint?: unknown }).elementFromPoint
})

describe('self-containment', () => {
  // The pane injects `actEngineSource()` into the guest page, where module
  // scope does not exist. A single free identifier — a module-level constant,
  // an imported helper, or a kit factory the assembler forgot to ship — is a
  // ReferenceError on every call, and Electron reports it only as "Script
  // failed to execute". Evaluating the bundle the way the guest does is the
  // only way to catch that here: a plain import of these functions resolves
  // the very names the guest would be missing.
  //
  // It is also the guard on the build. The renderer minifies, so an imported
  // binding named inside the stringified core would be renamed to something
  // the bundle never declares — green in dev and in this suite if the source
  // were assembled any other way, broken only once packaged.
  it('runs after being stringified and eval’d with no module scope', () => {
    const page = document.createElement('div')
    page.innerHTML = '<button id="save">Save</button>'
    document.body.replaceChildren(page)

    const injected = new Function('return ' + actEngineSource())() as typeof actInPage
    const holder: PreviewActHolder = {}

    const [save] = injected(document, holder, { kind: 'elements' }).elements!

    expect(save.label).toBe('Save')

    const clicked = vi.fn()
    document.getElementById('save')!.addEventListener('click', clicked)

    expect(injected(document, holder, { kind: 'click', ref: save.ref }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()
  })
})

describe('secret-shaped fields', () => {
  // An unlabelled control is named after its value and its ref is slugged from
  // that name. Nothing the agent receives may carry what such a field holds,
  // in any spelling — the slug is a lowercased, re-punctuated copy.
  const leaks = (result: unknown) => /made-?up-?secret/i.test(JSON.stringify(result))

  const fill = () => {
    page(`
      <input id="pw" type="password" />
      <input name="api_token" />
      <button>Sign in</button>
    `)
    const pw = document.getElementById('pw') as HTMLInputElement
    pw.value = 'Made-Up-Secret-123'
    pw.setAttribute('value', 'Made-Up-Secret-123')
    ;(document.querySelector('[name="api_token"]') as HTMLInputElement).value = 'Made-Up-Secret-456'
  }

  it('lists a filled password box and a secret-named field without their contents', () => {
    fill()
    const holder: PreviewActHolder = {}
    const result = inventory(holder)

    expect(leaks(result)).toBe(false)
    expect(result.elements?.map(e => [e.ref, e.value])).toEqual([
      ['inp-filled', 'filled'],
      ['inp-api-token', 'filled'],
      ['btn-sign-in', undefined]
    ])
    expect(leaks(actInPage(document, holder, { kind: 'click', ref: 'inp-filled' }))).toBe(false)
  })

  it('applies the same rule in the injected engine', () => {
    fill()
    const injected = new Function('return ' + actEngineSource())() as typeof actInPage

    expect(leaks(injected(document, {}, { kind: 'elements' }))).toBe(false)
  })

  it('takes the guest preload at its word that a plain text field was a password box', () => {
    page('<label for="p" id="echo">Made-Up-Secret-9</label><input id="p" /><input id="q" aria-label="Help on password" />')
    const [box, search] = ['p', 'q'].map(id => document.getElementById(id) as HTMLInputElement)
    box.value = 'Made-Up-Secret-9'
    search.value = 'reset it'
    const answer = (event: Event) => event.target === box && event.preventDefault()
    window.addEventListener('hermes-was-password', answer, true)

    try {
      for (const look of [actInPage, new Function('return ' + actEngineSource())() as typeof actInPage]) {
        const result = look(document, {}, { kind: 'elements' })

        expect(leaks(result)).toBe(false)
        expect(result.elements!.slice(-2).map(e => e.value)).toEqual(['filled', 'reset it'])
      }

      expect(leaks(readPageText(document))).toBe(false)
    } finally {
      window.removeEventListener('hermes-was-password', answer, true)
    }
  })

  it('lists data-secret native controls without their contents', () => {
    page(`
      <input data-secret value="Made-Up-Secret-1" />
      <textarea data-secret>Made-Up-Secret-2</textarea>
      <select data-secret><option value="Made-Up-Secret-3">Made-Up-Secret-3</option></select>
    `)

    expect(leaks(inventory({}))).toBe(false)
    expect(leaks(actInPage(document, {}, { kind: 'type', selector: 'select', text: 'x' }))).toBe(false)
  })

  it('chooses in a data-secret dropdown without saying which option it was', () => {
    page('<select data-secret><option value="0">None</option><option value="1">Made-Up-Secret-3</option></select>')
    const select = document.querySelector('select')!
    // What the page does about the choice must not lift the rule for this reply.
    select.addEventListener('change', () => select.removeAttribute('data-secret'))

    const injected = new Function('return ' + actEngineSource())() as typeof actInPage
    const listed = injected(document, {}, { kind: 'elements' })
    const result = injected(document, {}, { kind: 'type', selector: 'select', text: '1' })

    expect(listed.elements?.[0]).not.toHaveProperty('options')
    expect(result.success).toBe(true)
    expect(select.value).toBe('1')
    expect(leaks([listed, result])).toBe(false)
  })

  it.each([
    ['inside a secret element', '<div data-secret><select>OPTIONS</select></div>'],
    [
      'tied to a filled password field',
      '<input type="password" aria-describedby="hint" /><select id="hint">OPTIONS</select>'
    ],
    ['with an option tied to one', '<input type="password" aria-describedby="hint" /><select>OPTIONS</select>']
  ])('keeps the options of a dropdown %s on the page', (_where, html) => {
    const id = html.includes('id="hint"') ? '' : ' id="hint"'
    page(html.replace('OPTIONS', `<option value="0">None</option><option value="1"${id}>Made-Up-Secret-4</option>`))
    document.querySelectorAll('input').forEach(field => (field.value = 'Made-Up-Secret-4'))

    const injected = new Function('return ' + actEngineSource())() as typeof actInPage
    const listed = injected(document, {}, { kind: 'elements' })
    const refused = injected(document, {}, { kind: 'type', selector: 'select', text: 'x' })
    const chosen = injected(document, {}, { kind: 'type', selector: 'select', text: '1' })

    expect(listed.elements?.some(entry => entry.role === 'select')).toBe(true)
    expect([refused.success, chosen.success]).toEqual([false, true])
    expect(document.querySelector('select')!.value).toBe('1')
    expect([listed, refused, chosen].map(leaks)).toEqual([false, false, false])
  })

  it('keeps a secret field out of the names of the elements around it', () => {
    page(`
      <div role="button">Row <textarea name="api_token">Made-Up-Secret-1</textarea></div>
      <input id="pw" type="password" aria-labelledby="copy" />
      <textarea id="copy" name="api_token">Made-Up-Secret-1</textarea>
    `)

    expect(leaks(inventory({}))).toBe(false)
    expect(leaks(actInPage(document, {}, { kind: 'locate', selector: '#pw' }))).toBe(false)
  })

  it('never names a password box after metadata that repeats its contents', () => {
    page('<input id="pw" type="password" /><button>Go</button>')
    const pw = document.getElementById('pw') as HTMLInputElement
    pw.value = 'Made-Up-Secret-123'
    const holder: PreviewActHolder = {}
    inventory(holder)

    for (const attr of ['aria-label', 'placeholder', 'title']) {
      pw.setAttribute(attr, pw.value)

      expect(leaks(inventory({}))).toBe(false)
      expect(leaks(inventory(holder))).toBe(false)
      expect(leaks(actInPage(document, {}, { kind: 'locate', selector: '#pw' }))).toBe(false)
      pw.removeAttribute(attr)
    }
  })

  // Every trip into the page evaluates the engine afresh, so the memory of
  // which boxes were passwords has to outlive one evaluation.
  it('keeps a password box secret after a show-password toggle', () => {
    page('<input id="pw" type="password" /><button>Show</button>')
    const pw = document.getElementById('pw') as HTMLInputElement
    pw.value = 'Made-Up-Secret-123'
    const trip = () =>
      (new Function('return ' + actEngineSource())() as typeof actInPage)(document, {}, { kind: 'elements' })

    trip()
    pw.type = 'text'

    expect(leaks(trip())).toBe(false)
    expect(leaks(inventory({}))).toBe(false)
  })

  it('lends no name from a labelling element inside a secret control', () => {
    page(`
      <button aria-labelledby="part">Go</button>
      <div data-secret role="textbox"><span id="part">Made-Up-Secret-1</span></div>
    `)

    expect(leaks(inventory({}))).toBe(false)
  })

  it('still takes an inventory after the page overwrote the remembered password boxes', () => {
    page('<input id="pw" type="password" /><button>Go</button>')
    ;(document.getElementById('pw') as HTMLInputElement).value = 'Made-Up-Secret-123'
    const store = window as unknown as Record<symbol, unknown>
    const key = Symbol.for('hermes.preview.password-boxes')

    try {
      store[key] = {}
      const result = inventory({})

      expect(result.success).toBe(true)
      expect(leaks(result)).toBe(false)
    } finally {
      delete store[key]
    }
  })
})

describe('elements tied to a password field by markup', () => {
  // A page can copy what a password field holds into the field's label, hint,
  // output or legend. Those are listed as entries of their own, so the copy
  // must not become their name, value, ref or locate description.
  const held = 'Made-Up-Secret-123'
  const leaks = (result: unknown) => /made-?up-?secret/i.test(JSON.stringify(result))
  const injected = () => new Function('return ' + actEngineSource())() as typeof actInPage

  const ties: [string, string][] = [
    ['label[for]', '<label id="target" for="pw">@</label><input id="pw" type="password" />'],
    ['a wrapping label', '<label id="target" tabindex="0">@ <input /><input id="pw" type="password" /></label>'],
    [
      'an aria-labelledby source',
      '<button id="target">@</button><input id="pw" type="password" aria-labelledby="no target" />'
    ],
    [
      'an aria-describedby hint',
      '<p id="target" tabindex="0">@</p><input id="pw" type="password" aria-describedby="no target" />'
    ],
    [
      'a focusable child of a hint',
      '<p id="hint">Strength <a id="target" href="#x">@</a></p><input id="pw" type="password" aria-describedby="hint" />'
    ],
    [
      'a focusable wrapper around a hint',
      '<div id="target" tabindex="0"><span id="hint">@</span></div><input id="pw" type="password" aria-describedby="hint" />'
    ],
    ['output[for]', '<input id="pw" type="password" /><output id="target" for="no pw" tabindex="0">@</output>'],
    [
      'an output wrapping a hint',
      '<output id="target" tabindex="0"><span id="hint">@</span></output><input id="pw" type="password" aria-describedby="hint" />'
    ],
    [
      'a legend',
      '<fieldset><legend><button id="target" type="button">@</button></legend><fieldset><input id="pw" type="password" /></fieldset></fieldset>'
    ]
  ]

  const show = (html: string, copy: string, value = held) => {
    page(html.replace('@', copy))
    ;(document.getElementById('pw') as HTMLInputElement).value = value
  }

  it.each(ties)('keeps the contents out of the entry for %s', (_kind, html) => {
    show(html, held)

    for (const engine of [actInPage, injected()]) {
      const listed = engine(document, {}, { kind: 'elements', full: true })

      expect(listed.success).toBe(true)
      expect(leaks(listed)).toBe(false)
      expect(listed.elements?.map(e => e.value)).toContain('filled')
    }
  })

  it.each(ties)('keeps the contents out of the description when locating %s', (_kind, html) => {
    show(html, held)

    for (const engine of [actInPage, injected()]) {
      const located = engine(document, {}, { kind: 'locate', selector: '#target' })

      expect(located.acted).toMatch(/^looking at \w+/)
      expect(leaks(located)).toBe(false)
    }
  })

  // An id list is split on ASCII whitespace only, as the browser does, so a
  // no-break space is part of an id.
  it('follows an id that contains a no-break space as one id', () => {
    const odd = 'target\u00a0hint'
    show(
      `<button title="Check">${held}</button><output tabindex="0">${held}</output><input id="pw" type="password" />`,
      held
    )
    document.querySelector('button')!.id = odd
    document.getElementById('pw')!.id = odd + '\u00a0pw'
    document.querySelector('input')!.setAttribute('aria-describedby', `gone\t${odd}\n`)
    document.querySelector('output')!.setAttribute('for', `gone\f${odd}\u00a0pw\r`)

    for (const engine of [actInPage, injected()]) {
      const listed = engine(document, {}, { kind: 'elements', full: true })

      // The output has nothing left to be listed under.
      expect(listed.elements?.map(e => [e.role, e.label, e.value])).toEqual([
        ['button', 'Check', undefined],
        ['input:password', '', 'filled']
      ])
    }
  })

  it.each(ties)('names %s as before when it does not repeat the contents', (_kind, html) => {
    show(html, 'Password')

    expect(inventory({}).elements?.map(e => e.label)).toContain('Password')
    expect(actInPage(document, {}, { kind: 'locate', selector: '#target' }).acted).toMatch(
      /^looking at \w+ "Password"$/
    )
  })

  it('falls back to the next name the element offers', () => {
    show('<label id="target" for="pw" title="Password">@</label><input id="pw" type="password" />', held)

    expect(inventory({}).elements?.map(e => [e.ref, e.label])).toEqual([
      ['el-password', 'Password'],
      ['inp-filled', '']
    ])

    show('<label id="target" for="pw" aria-label="@">Password</label><input id="pw" type="password" />', held)

    expect(inventory({}).elements?.map(e => e.ref)).toEqual(['el-password', 'inp-password'])
  })

  // The other fields followed: a credential autocomplete, `data-secret`, and a
  // password box that a show-password toggle turned into plain text.
  it.each([
    ['a credential autocomplete', '<input id="pw" autocomplete="current-password" />', false],
    ['data-secret', '<input id="pw" data-secret />', false],
    ['data-secret on an output', '<output id="pw" data-secret tabindex="0"></output>', false],
    ['a password box shown as plain text', '<input id="pw" type="password" />', true]
  ])('keeps the contents out of the label of a field with %s', (_kind, field, toggle) => {
    show(`<label id="target" for="pw">@</label>${field}`, held)

    if (toggle) {
      inventory({})
      document.getElementById('pw')!.setAttribute('type', 'text')
    }

    for (const engine of [actInPage, injected()]) {
      expect(leaks(engine(document, {}, { kind: 'elements', full: true }))).toBe(false)
    }
  })

  it('leaves an element with no tie to the field alone, whatever the field holds', () => {
    show(
      '<label for="pw">Password</label><input id="pw" type="password" /><button id="target">Step 1 of 2</button>',
      'x',
      '1'
    )

    expect(inventory({}).elements?.map(e => e.ref)).toEqual(['el-password', 'inp-password', 'btn-step-1-of-2'])
  })

  // A hidden input, or a field that only has a secret-sounding name, often
  // holds a short ordinary value. Its own contents stay unreported, but text
  // near it that happens to repeat them is still a name.
  it('still names a form and a label after text that a hidden or secret-named field happens to repeat', () => {
    page(`
      <form id="target" onclick="void 0" aria-describedby="target">
        <input type="hidden" name="step" value="1" data-secret aria-describedby="target" />
        <label for="key">Key 1</label><input id="key" name="api_key" value="1" />
        <button>Step 1: Continue</button>
      </form>
    `)

    expect(inventory({}).elements?.map(e => [e.ref, e.value])).toEqual([
      ['el-key-1-step-1-continue', undefined],
      ['el-key-1', undefined],
      ['inp-api-key', 'filled'],
      ['btn-step-1-continue', undefined]
    ])
    expect(actInPage(document, {}, { kind: 'locate', selector: '#target' }).acted).toBe(
      'looking at form "Key 1 Step 1: Continue"'
    )
  })

  it('takes the inventory of a page whose ids are not valid selectors', () => {
    const odd = 'target\nnext "x"] [y'
    show('<button>Save changes</button><button>Close</button><input id="pw" type="password" />', held)
    document.querySelectorAll('button').forEach(button => (button.id = odd))
    document.getElementById('pw')!.setAttribute('aria-describedby', 'gone ' + (odd + ' ').repeat(300))

    for (const engine of [actInPage, injected()]) {
      expect(engine(document, {}, { kind: 'elements' }).elements?.map(e => e.label)).toEqual([
        'Save changes',
        'Close',
        ''
      ])
      expect(engine(document, {}, { kind: 'locate', selector: 'button' }).acted).toBe(
        'looking at button "Save changes"'
      )
    }
  })

  // Recorded from the engine before this rule existed: a page with no password
  // field, and an ordinary filled login form, read exactly as they did.
  it('reads ordinary pages exactly as before', () => {
    page(`
      <nav aria-label="Main"><a href="/a" id="home">Home</a><a href="/b">Docs</a></nav>
      <form aria-label="Search"><label for="q">Query</label><input id="q" value="cats" /><output for="q">cats</output>
        <fieldset><legend>Scope</legend><input type="radio" name="s" checked /><select><option>All</option></select></fieldset>
        <button aria-describedby="tip">Go</button><p id="tip" tabindex="0">Searches everything</p></form>
    `)

    expect(injected()(document, {}, { kind: 'elements' }).elements).toEqual([
      { label: 'Home', ref: 'lnk-home', role: 'a', selector: '#home' },
      { label: 'Docs', ref: 'lnk-docs', role: 'a' },
      { label: 'Query', ref: 'el-query', role: 'label' },
      { label: 'Query', ref: 'inp-query', role: 'input:text', selector: '#q', value: 'cats' },
      { label: 's', ref: 'rdo-s', role: 'input:radio', value: 'checked' },
      { label: 'All', options: ['All'], ref: 'sel-all', role: 'select', value: 'All' },
      { label: 'Go', ref: 'btn-go', role: 'button' },
      { label: 'Searches everything', ref: 'el-searches-everything', role: 'p', selector: '#tip' }
    ])

    page(`
      <form aria-label="Sign in"><label for="user">Email</label><input id="user" type="email" value="a@example.test" />
        <label for="pw">Password</label><input id="pw" type="password" aria-describedby="rule" />
        <p id="rule" tabindex="0">At least 8 characters</p>
        <label><input type="checkbox" checked /> Remember me</label><button>Sign in</button></form>
    `)
    ;(document.getElementById('pw') as HTMLInputElement).value = held

    expect(injected()(document, {}, { kind: 'elements' }).elements).toEqual([
      { label: 'Email', ref: 'el-email', role: 'label' },
      { label: 'Email', ref: 'inp-email', role: 'input:email', selector: '#user', value: 'a@example.test' },
      { label: 'Password', ref: 'el-password', role: 'label' },
      { label: 'Password', ref: 'inp-password', role: 'input:password', selector: '#pw', value: 'filled' },
      { label: 'At least 8 characters', ref: 'el-at-least-8-characters', role: 'p', selector: '#rule' },
      { label: 'Remember me', ref: 'chk-remember-me', role: 'input:checkbox', value: 'checked' },
      { label: 'Sign in', ref: 'btn-sign-in', role: 'button' }
    ])
  })
})

describe('elements', () => {
  // The handle says what the thing is and which one it is, so a delta line the
  // agent reads ten turns later needs no lookup to make sense of.
  it('names the interactive nodes after their role and label', () => {
    const holder = page(`
      <button id="save">Save</button>
      <a href="/help">Help</a>
      <input id="who" placeholder="Your name" />
      <p>Not interactive</p>
    `)

    const result = inventory(holder)

    expect(result.success).toBe(true)
    expect(result.elements?.map(e => [e.ref, e.label])).toEqual([
      ['btn-save', 'Save'],
      ['lnk-help', 'Help'],
      ['inp-your-name', 'Your name']
    ])
  })

  it('tells two elements with the same name apart', () => {
    const holder = page(`
      <button>Edit</button>
      <button>Edit</button>
      <button>Edit</button>
    `)

    expect(inventory(holder).elements?.map(e => e.ref)).toEqual(['btn-edit', 'btn-edit-1', 'btn-edit-2'])
  })

  // Handing a retired name to a different element would silently redirect a
  // handle the agent is still holding. The two ids here also disagree, which is
  // the page saying outright that these are different buttons — so this must
  // not re-bind despite the identical label.
  it('never reissues the name of an element that went away', () => {
    const holder = page(`
      <div id="host"><button id="a">Edit</button></div>
      <a href="/help">Help</a>
      <a href="/terms">Terms</a>
    `)

    expect(firstRef(holder)).toBe('btn-edit')

    document.getElementById('host')!.innerHTML = '<button id="b">Edit</button>'

    const again = inventory(holder)

    expect(again.delta?.removed).toEqual(['btn-edit'])
    expect(again.delta?.added?.map(e => e.ref)).toEqual(['btn-edit-1'])
  })

  it('reports role, current value, and disabled state', () => {
    const holder = page(`
      <input id="email" aria-label="Email" type="email" value="a@b.co" />
      <button id="go" disabled>Go</button>
    `)

    const [email, go] = inventory(holder).elements!

    expect(email).toMatchObject({ label: 'Email', role: 'input:email', value: 'a@b.co' })
    expect(go).toMatchObject({ disabled: true, label: 'Go' })
    expect(email.disabled).toBeUndefined()
  })

  it('skips hidden controls and unlabelled ones', () => {
    const holder = page(`
      <button id="real">Real</button>
      <button id="gone" style="display: none">Gone</button>
      <button id="mystery"></button>
    `)

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Real'])
  })

  // The screen-reader-only recipe is a 1px box parked at the document origin,
  // and it passed a `width >= 1` check. Skip links and CSS-only menu toggles are
  // built this way and come FIRST in the document, so they landed on @e1 — the
  // agent would aim at one and the pointer would fly to the top-left corner and
  // click nothing.
  it('skips the visually-hidden controls that sit at the document origin', () => {
    const holder = page(`
      <a href="#content" style="width: 1px; height: 1px; clip: rect(0, 0, 0, 0)">Jump to content</a>
      <input aria-label="Toggle sidebar" style="width: 1px; height: 1px" type="checkbox" />
      <a href="#main" style="clip-path: inset(50%)">Skip navigation</a>
      <button id="real">Search</button>
    `)

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Search'])
  })

  it('skips a control parked off the left edge, which no scroll brings back', () => {
    const holder = page(`
      <button style="position: absolute; left: -9999px">Hidden</button>
      <button id="real">Search</button>
    `)

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Search'])
  })

  // Wikipedia and friends are full of these: decorative chrome and collapsed
  // menus that are perfectly solid boxes as far as layout is concerned, but
  // that the page has already declared are not for anyone to interact with.
  it('skips controls the page marked aria-hidden or inert', () => {
    const holder = page(`
      <div aria-hidden="true"><button>Decoration</button></div>
      <div inert><button>Collapsed menu</button></div>
      <button id="real">Search</button>
    `)

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Search'])
  })

  it('skips a control buried under another layer, which would take the click instead', () => {
    const holder = page(`
      <button style="left: 100px">Accept cookies</button>
      <button id="real" style="left: 300px">Search</button>
    `)

    const wall = document.createElement('div')
    document.body.append(wall)

    // Stand in for the hit-testing jsdom does not do: every element reports
    // itself except the buried one, which reports the sheet lying over it.
    document.elementFromPoint = (x: number) => (x === 120 ? wall : document.getElementById('real'))

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Search'])
  })

  it('keeps a control whose own child is what the hit test lands on', () => {
    const holder = page('<a href="/home" id="real"><svg id="icon"></svg> Home</a>')

    document.elementFromPoint = () => document.getElementById('icon')

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Home'])
  })

  // The overlay draws far more than the agent is told about, so the two lists
  // are collected separately: the field is every visible control, the inventory
  // is the describable subset that refs point into.
  it('parks the whole interactive field for the overlay, not just the inventory', () => {
    const holder = page(`
      <button id="named">Search</button>
      <button id="mystery"></button>
      <button id="gone" style="display: none">Gone</button>
    `)

    expect(inventory(holder).elements?.map(e => e.label)).toEqual(['Search'])
    expect(holder.nodes).toEqual([document.getElementById('named')])
    expect(holder.field).toEqual([document.getElementById('named'), document.getElementById('mystery')])
  })

  // The positional `:nth-child` chain this used to fall back to was 74% of a
  // real page's inventory and nothing read it. An identity selector is short
  // and stable, so it stays; everything else addresses by ref.
  it('carries an identity selector only, and omits it when there is none', () => {
    const holder = page(`
      <div><button data-testid="submit">Send</button></div>
      <div><button id="cancel">Cancel</button></div>
      <div><button>Plain</button></div>
    `)

    const [byTestId, byId, plain] = inventory(holder).elements!

    expect(byTestId.selector).toBe('[data-testid="submit"]')
    expect(byId.selector).toBe('#cancel')
    expect(plain.selector).toBeUndefined()
    expect(plain.ref).toBe('btn-plain')
  })

  it('honours the cap', () => {
    const holder = page(Array.from({ length: 10 }, (_, i) => `<button>B${i}</button>`).join(''))

    expect(inventory(holder).elements).toHaveLength(10)
    expect(actInPage(document, holder, { full: true, kind: 'elements', max: 3 }).elements).toHaveLength(3)
  })
})

// Re-sending the whole inventory after every click is what made a ten-step
// session cost several times what it needed to: the page barely moves between
// steps and the agent was charged for a fresh copy of it each time.
describe('delta', () => {
  it('gives the full inventory the first time it looks at a page', () => {
    const holder = page('<button>Save</button>')
    const first = inventory(holder)

    expect(first.elements).toHaveLength(1)
    expect(first.delta).toBeUndefined()
  })

  it('reports only what moved on every look after that', () => {
    const holder = page(`
      <div id="host">
        <button id="save">Save</button>
        <button id="undo">Undo</button>
        <button id="redo">Redo</button>
      </div>
    `)

    inventory(holder)

    document.getElementById('host')!.insertAdjacentHTML('beforeend', '<button id="quit">Quit</button>')

    const next = inventory(holder)

    expect(next.elements).toBeUndefined()
    expect(next.delta?.added?.map(e => e.ref)).toEqual(['btn-quit'])
    expect(next.delta?.same).toBe(3)
  })

  it('says nothing about a page that did not move', () => {
    const holder = page('<button id="save">Save</button>')
    inventory(holder)

    const still = inventory(holder)

    expect(still.delta).toEqual({ same: 1 })
  })

  it('reports a relabelled control as changed, keeping its handle', () => {
    const holder = page(`
      <button id="cart">Add to cart</button>
      <a href="/help">Help</a>
      <a href="/terms">Terms</a>
    `)

    const ref = firstRef(holder)

    document.getElementById('cart')!.textContent = 'Added'

    const next = inventory(holder)

    expect(next.delta?.changed?.map(e => [e.ref, e.label])).toEqual([[ref, 'Added']])
    expect(actInPage(document, holder, { kind: 'click', ref }).success).toBe(true)
  })

  // `changed` fires on nearly every step of a long task, so it is the one part
  // of the payload whose cost compounds. It carries the moved field and the
  // handle, and nothing the agent already knows.
  it('reports only the field that moved, not the whole element', () => {
    const holder = page(`
      <input id="q" aria-label="Search" />
      <a href="/help">Help</a>
      <a href="/terms">Terms</a>
    `)

    inventory(holder)
    ;(document.getElementById('q') as HTMLInputElement).value = 'shoes'

    const [moved] = inventory(holder).delta!.changed!

    expect(moved).toEqual({ ref: 'inp-search', value: 'shoes' })
  })

  it('reports a control becoming available on its own', () => {
    const holder = page(`
      <button id="go" disabled>Continue</button>
      <a href="/help">Help</a>
      <a href="/terms">Terms</a>
    `)

    inventory(holder)
    ;(document.getElementById('go') as HTMLButtonElement).disabled = false

    expect(inventory(holder).delta?.changed).toEqual([{ disabled: false, ref: 'btn-continue' }])
  })

  it('falls back to the whole inventory when most of the page is new', () => {
    const holder = page('<div id="host"><button id="save">Save</button></div>')
    inventory(holder)

    document.getElementById('host')!.innerHTML = '<a href="/a">A</a><a href="/b">B</a><a href="/c">C</a>'

    const next = inventory(holder)

    expect(next.delta).toBeUndefined()
    expect(next.elements?.map(e => e.ref)).toEqual(['lnk-a', 'lnk-b', 'lnk-c'])
  })

  // An element that slid past the cap is still clickable, so calling it removed
  // would be a lie the agent acts on.
  it('does not report an element as removed just because it fell past the cap', () => {
    const holder = page(Array.from({ length: 4 }, (_, i) => `<button>B${i}</button>`).join(''))
    inventory(holder)

    const capped = actInPage(document, holder, { kind: 'elements', max: 2 })

    expect(capped.delta?.removed).toBeUndefined()
    expect(actInPage(document, holder, { kind: 'click', ref: 'btn-b3' }).success).toBe(true)
  })

  // The contract the whole delta exists for. Not a fixed byte count — that
  // would break on any wording change — but the relationship between the two
  // payloads, which is what has to hold.
  it('costs a fraction of the inventory on a page that mostly held still', () => {
    const holder = page(`
      <nav>${Array.from({ length: 8 }, (_, i) => `<a href="/n${i}">Section ${i}</a>`).join('')}</nav>
      <main>
        ${Array.from({ length: 24 }, (_, i) => `<button id="row-${i}">Row action ${i}</button>`).join('')}
        <input id="q" placeholder="Search everything" />
        <div id="host"></div>
      </main>
    `)

    const baseline = JSON.stringify(inventory(holder).elements)

    document.getElementById('host')!.innerHTML = '<button id="toast">Dismiss</button>'
    document.getElementById('row-3')!.textContent = 'Row action 3 (done)'

    const next = inventory(holder)

    expect(next.delta?.same).toBe(32)
    // Measured at roughly 15x on this fixture; the bar is set well below that
    // so a wording change does not fail the build, but a regression to
    // re-sending the page would.
    expect(JSON.stringify(next.delta).length * 5).toBeLessThan(baseline.length)
  })

  it('retires every handle when the page navigates', () => {
    const holder = page('<button id="save">Save</button>')
    inventory(holder)
    holder.url = 'https://elsewhere.example/other'

    const landed = inventory(holder)

    expect(landed.delta).toBeUndefined()
    expect(landed.elements?.map(e => e.ref)).toEqual(['btn-save'])
  })
})

// The headline case. A framework re-render destroys the node and builds a new
// one; the agent's handle has to survive that, and it has to hear about it in
// one word rather than as a removal it must react to plus an addition it must
// re-read.
describe('rebind', () => {
  /** A page with a stable nav around the part that re-renders, so the re-bind
   *  has to pick its candidate rather than being handed the only one going. */
  function app(inner: string) {
    return page(`
      <nav><a href="/">Home</a><a href="/docs">Docs</a><a href="/pricing">Pricing</a></nav>
      <main id="host">${inner}</main>
    `)
  }

  function rerender(inner: string) {
    document.getElementById('host')!.innerHTML = inner
  }

  it('keeps the handle when a re-render replaces the node', () => {
    const holder = app('<button>Sign in</button>')
    const ref = inventory(holder).elements!.find(e => e.label === 'Sign in')!.ref
    const before = document.querySelector('button')

    rerender('<span><button>Sign in</button></span>')

    const next = inventory(holder)

    expect(document.querySelector('button')).not.toBe(before)
    expect(next.delta?.rebound).toEqual([ref])
    expect(next.delta?.added).toBeUndefined()
    expect(next.delta?.removed).toBeUndefined()
    expect(actInPage(document, holder, { kind: 'click', ref }).success).toBe(true)
  })

  it('follows a label through a count badge appearing on it', () => {
    const holder = app('<a href="/in">Inbox</a>')
    const ref = inventory(holder).elements!.find(e => e.label === 'Inbox')!.ref

    rerender('<div><a href="/in">Inbox (3)</a></div>')

    expect(inventory(holder).delta?.rebound).toEqual([ref])
  })

  it('will not move a handle across roles', () => {
    const holder = app('<button>Continue</button>')
    inventory(holder)

    rerender('<a href="/next">Continue</a>')

    const next = inventory(holder)

    expect(next.delta?.rebound).toBeUndefined()
    expect(next.delta?.removed).toEqual(['btn-continue'])
    expect(next.delta?.added?.map(e => e.ref)).toEqual(['lnk-continue'])
  })

  // Two unrelated buttons trading places must not trade handles with them.
  it('mints a new handle rather than guess between unrelated candidates', () => {
    const holder = app('<button>Delete account</button>')
    inventory(holder)

    rerender('<button>Upload photo</button>')

    const next = inventory(holder)

    expect(next.delta?.rebound).toBeUndefined()
    expect(next.delta?.removed).toEqual(['btn-delete-account'])
    expect(next.delta?.added?.map(e => e.ref)).toEqual(['btn-upload-photo'])
  })

  // Both carry an id and the ids disagree, which is the page saying outright
  // that these are two different controls however alike they read.
  it('will not move a handle between elements the page marks as distinct', () => {
    const holder = app('<button id="save-draft">Save</button>')
    inventory(holder)

    rerender('<button id="save-final">Save</button>')

    const next = inventory(holder)

    expect(next.delta?.rebound).toBeUndefined()
    expect(next.delta?.removed).toEqual(['btn-save'])
  })
})

describe('click', () => {
  it('activates the element a ref points at', () => {
    const holder = page('<button id="save">Save</button>')
    const ref = firstRef(holder)

    const clicked = vi.fn()
    document.getElementById('save')!.addEventListener('click', clicked)

    const result = actInPage(document, holder, { kind: 'click', ref })

    expect(result.success).toBe(true)
    expect(result.acted).toContain('Save')
    expect(clicked).toHaveBeenCalledOnce()
  })

  it('replays the pointer/mouse sequence frameworks bind to', () => {
    const holder = page('<button id="save">Save</button>')
    const ref = firstRef(holder)

    const seen: string[] = []

    for (const type of ['pointerdown', 'mousedown', 'mouseup', 'pointerup', 'click']) {
      document.getElementById('save')!.addEventListener(type, () => seen.push(type))
    }

    actInPage(document, holder, { kind: 'click', ref })

    expect(seen).toContain('mousedown')
    expect(seen).toContain('mouseup')
    expect(seen.at(-1)).toBe('click')
  })

  it('takes a raw CSS selector when no ref fits', () => {
    const holder = page('<button id="save">Save</button>')
    const clicked = vi.fn()
    document.getElementById('save')!.addEventListener('click', clicked)

    expect(actInPage(document, holder, { kind: 'click', selector: '#save' }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()
  })

  it('takes the first VISIBLE match of a raw selector, not the first DOM match', () => {
    // jsdom lays nothing out and only reads an element's OWN display, so the
    // hiding sits on the button itself rather than on a wrapper.
    const holder = page(
      '<button class="pick" id="hidden" style="display: none">Hidden</button>' +
        '<button class="pick" id="shown">Shown</button>'
    )
    const hidden = vi.fn()
    const shown = vi.fn()

    document.getElementById('hidden')!.addEventListener('click', hidden)
    document.getElementById('shown')!.addEventListener('click', shown)

    expect(actInPage(document, holder, { kind: 'click', selector: '.pick' }).success).toBe(true)
    expect(shown).toHaveBeenCalledOnce()
    expect(hidden).not.toHaveBeenCalled()
  })

  it('names a selector whose every match is hidden instead of acting on one', () => {
    const holder = page('<button class="pick" id="hidden" style="display: none">Hidden</button>')
    const hidden = vi.fn()

    document.getElementById('hidden')!.addEventListener('click', hidden)

    const result = actInPage(document, holder, { kind: 'click', selector: '.pick' })

    expect(result.success).toBe(false)
    expect(result.error).toContain('Only hidden elements match .pick')
    expect(hidden).not.toHaveBeenCalled()
  })

  it('refuses a disabled control instead of silently doing nothing', () => {
    const holder = page('<button id="save" disabled>Save</button>')
    const result = actInPage(document, holder, { kind: 'click', ref: firstRef(holder) })

    expect(result.success).toBe(false)
    expect(result.error).toContain('disabled')
  })

  it('reports the live url so a navigation is visible to the agent', () => {
    const holder = page('<button id="save">Save</button>')

    expect(actInPage(document, holder, { kind: 'click', ref: firstRef(holder) }).url).toBe(document.location.href)
  })
})

describe('locate aims at the part of the target that is on screen', () => {
  // A full-width field on a page laid out wider than the pane: scrollIntoView
  // brings its leading edge in, and its box centre sits past the right edge.
  it('aims a field wider than the viewport inside the viewport', () => {
    const holder = page('<label for="name">App name</label><input id="name" style="width: 3000px">')
    inventory(holder)

    const found = actInPage(document, holder, { kind: 'locate', selector: '#name' })

    expect(found.success).toBe(true)
    expect(found.point!.x).toBeGreaterThanOrEqual(0)
    expect(found.point!.x).toBeLessThan(window.innerWidth)
  })

  it('aims inside the clipping container rather than at the hidden half', () => {
    const holder = page(
      '<div style="overflow: hidden; width: 300px"><input id="name" style="left: 200px; width: 400px"></div>'
    )
    const field = document.getElementById('name')!
    // jsdom cannot hit-test; stand in a page where only the visible slice of
    // the field (x 200-300) is the field, and the rest belongs to the page.
    ;(document as unknown as { elementFromPoint: (x: number) => Element }).elementFromPoint = (x: number) =>
      x >= 200 && x < 300 ? field : document.body

    const found = actInPage(document, holder, { kind: 'locate', selector: '#name' })

    expect(found.point!.x).toBeGreaterThanOrEqual(200)
    expect(found.point!.x).toBeLessThan(300)
  })

  it('still reports a target with nothing on screen as off-screen', () => {
    const holder = page('<input id="name" style="left: 5000px; width: 200px">')

    const found = actInPage(document, holder, { kind: 'locate', selector: '#name' })

    expect(found.point!.x).toBeGreaterThan(window.innerWidth)
  })

  it('steps around a badge, and names what covers the whole target', () => {
    const holder = page(
      '<div id="stack"><button id="pay" style="width: 300px">Pay</button>' +
        '<div id="notice"><b id="word">Cookie</b> notice</div></div>'
    )

    const [pay, word] = ['pay', 'word'].map(id => document.getElementById(id)!)
    const locate = () => actInPage(document, holder, { kind: 'locate', selector: '#pay' })
    document.elementFromPoint = (x: number) => (x > 100 && x < 200 ? word : pay)

    expect(locate().blocked).toBeUndefined()
    expect(locate().point!.x).toBeLessThanOrEqual(100)

    document.elementFromPoint = () => word

    expect(locate().blocked).toBe('is covered by div "Cookie notice" (selector to click it: #word)')
  })

  it('lists and keeps a control with something over its middle, and clicks it by its ref', () => {
    const holder = page(
      '<div><button id="pay" style="width: 300px">Pay</button><span id="chip">New</span></div><button>Other</button>'
    )

    const [pay, chip] = ['pay', 'chip'].map(id => document.getElementById(id)!)
    const other = document.querySelectorAll('button')[1]
    const clicked = vi.fn()
    pay.addEventListener('click', clicked)
    other.style.left = '400px'
    document.elementFromPoint = x => (x >= 400 ? other : pay)
    const { ref } = inventory(holder).elements![0]

    document.elementFromPoint = x => (x >= 400 ? other : x > 100 && x < 200 ? chip : pay)

    expect(inventory(holder).delta).toEqual({ same: 2 })
    expect(inventory({}).elements!.map(e => e.label)).toEqual(['Pay', 'Other'])
    expect(actInPage(document, holder, { kind: 'locate', ref }).point!.x).toBeLessThanOrEqual(100)
    expect(actInPage(document, holder, { kind: 'click', ref }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()

    document.elementFromPoint = x => (x >= 400 ? other : chip)

    expect(inventory(holder).delta).toEqual({ removed: [ref], same: 1 })
  })

  it.each([
    ['a sibling with no id', '<p><input id="t"><span class="c">Message</span></p><p><span>Other</span></p>'],
    [
      'a span with an id in a plain wrapper',
      '<div><input id="t"><div><span class="c" id="go">Message</span></div></div>'
    ],
    ['one of many with a shared test id', '<a data-testid="x">1</a><b id="t">T</b><a data-testid="x" class="c">2</a>']
  ])('gives a selector for the very element on top: %s', (_, html) => {
    const holder = page(html)
    const top = document.querySelector('.c')!
    document.elementFromPoint = () => top

    const { blocked } = actInPage(document, holder, { kind: 'locate', selector: '#t' })
    const selector = /selector to click it: (.+)\)$/.exec(blocked ?? '')?.[1]

    expect(Array.from(document.querySelectorAll(selector!))).toEqual([top])
    expect(actInPage(document, holder, { kind: 'locate', selector }).blocked).toBeUndefined()
  })

  it.each([
    [
      'the text of a card under its stretched link',
      '<div><h3 id="t">Title</h3><a href="/x" class="c">Read</a></div>',
      false
    ],
    ['a button under a stretched link', '<div><button id="t">Save</button><a href="/x" class="c">Read</a></div>', true],
    ['a checkbox under its drawn box', '<div><input type="checkbox" id="t"><i class="c"></i></div>', false],
    ['one of two checkboxes in a box', '<div><input type="checkbox" id="t"><input><i class="c"></i></div>', true],
    ['a control in its own wrapper', '<div class="c"><button id="t">Save</button></div>', false],
    ['a control under the veil of a form', '<div class="c"><button id="t">Save</button><button>No</button></div>', true]
  ])('knows a cover that belongs to its target: %s', (_, html, refused) => {
    const holder = page(html)
    const top = document.querySelector('.c')!
    const link = top.closest('a')
    document.elementFromPoint = () => top

    // The link's own box is only its words; its ::after covers the card.
    if (link) {
      link.getBoundingClientRect = () => new DOMRect(0, 500, 10, 10)
    }

    expect(!!actInPage(document, holder, { kind: 'locate', selector: '#t' }).blocked).toBe(refused)
  })

  it('takes the drawn box of a checkbox as the checkbox', () => {
    const holder = page('<label id="agree"><input type="checkbox" id="real"><i id="drawn"></i>Agree</label>')
    document.elementFromPoint = () => document.getElementById('drawn')

    expect(actInPage(document, holder, { kind: 'locate', selector: '#real' }).blocked).toBeUndefined()
  })

  it('leaves an ordinary on-screen target aimed at its centre', () => {
    const holder = page('<button id="save" style="left: 100px; width: 80px">Save</button>')

    const found = actInPage(document, holder, { kind: 'locate', selector: '#save' })

    expect(found.point).toEqual({ x: 140, y: 20 })
  })
})

describe('stale refs', () => {
  it('names an unknown ref rather than acting on whatever is nearby', () => {
    const holder = page('<button>Only</button>')
    inventory(holder)

    const result = actInPage(document, holder, { kind: 'click', ref: 'btn-imaginary' })

    expect(result.success).toBe(false)
    expect(result.error).toContain('elements')
  })

  it('catches a node that was removed after the snapshot', () => {
    const holder = page('<button id="save">Save</button>')
    const ref = firstRef(holder)
    document.getElementById('save')!.remove()

    expect(actInPage(document, holder, { kind: 'click', ref }).error).toContain('removed')
  })

  it('invalidates every ref when the page navigated under them', () => {
    const holder = page('<button>Save</button>')
    const ref = firstRef(holder)
    holder.url = 'https://elsewhere.example/other'

    expect(actInPage(document, holder, { kind: 'click', ref }).error).toContain('navigated')
  })

  it('asks for a target when given neither', () => {
    expect(actInPage(document, page('<button>Save</button>'), { kind: 'click' }).error).toContain('selector')
  })

  it('reports a selector that matches nothing', () => {
    expect(actInPage(document, page(''), { kind: 'click', selector: '#nope' }).error).toContain('No element')
  })
})

describe('type', () => {
  it('enters text and fires the events a controlled input listens for', () => {
    const holder = page('<input id="who" placeholder="Your name" />')
    const ref = firstRef(holder)

    const input = document.getElementById('who') as HTMLInputElement
    const events: string[] = []
    input.addEventListener('input', () => events.push('input'))
    input.addEventListener('change', () => events.push('change'))

    const result = actInPage(document, holder, { kind: 'type', ref, text: 'Brooklyn' })

    expect(result.success).toBe(true)
    expect(input.value).toBe('Brooklyn')
    expect(events).toEqual(['input', 'change'])
  })

  it('bypasses the own-property shadow React installs on tracked inputs', () => {
    const holder = page('<input id="who" placeholder="Your name" />')
    const ref = firstRef(holder)

    // React defines its own `value` accessor on the node to track what it last
    // wrote, and ignores an input event that agrees with it. Writing through
    // that shadow is exactly how typed text snaps back on the next render.
    const input = document.getElementById('who') as HTMLInputElement
    const nativeValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!
    const shadowWrites: string[] = []

    Object.defineProperty(input, 'value', {
      configurable: true,
      get: () => nativeValue.get!.call(input),
      set: (next: string) => {
        shadowWrites.push(next)
      }
    })

    actInPage(document, holder, { kind: 'type', ref, text: 'Brooklyn' })

    expect(shadowWrites).toEqual([])
    expect(nativeValue.get!.call(input)).toBe('Brooklyn')
  })

  it('submits the owning form when asked', () => {
    const holder = page('<form id="f"><input id="q" placeholder="Search" /></form>')
    const ref = firstRef(holder)

    const form = document.getElementById('f') as HTMLFormElement
    form.requestSubmit = vi.fn()

    const result = actInPage(document, holder, { kind: 'type', ref, submit: true, text: 'cats' })

    expect(form.requestSubmit).toHaveBeenCalledOnce()
    expect(result.acted).toContain('submitted')
  })

  it('refuses a target that has no text to type into', () => {
    const holder = page('<button id="b">Press</button>')

    expect(actInPage(document, holder, { kind: 'type', ref: firstRef(holder), text: 'x' }).error).toContain(
      'not a text field'
    )
  })
})

describe('dropdown', () => {
  const form = () =>
    page(`
      <select id="country" aria-label="Country">
        <option value="us">United States</option><option value="gb">United Kingdom</option>
        <option value="ca">Canada</option><option value="fr" disabled>France</option>
      </select>
      <select id="region" aria-label="Region"><option>Texas</option></select>
      <button>One</button><button>Two</button><button>Three</button>
    `)

  // Through the injected source, which is what the guest page runs.
  const act = new Function('return ' + actEngineSource())() as typeof actInPage

  it('lists the choices, picks one by its text and tells the page', () => {
    const holder = form()
    const country = document.getElementById('country') as HTMLSelectElement
    const region = document.getElementById('region') as HTMLSelectElement
    const heard: string[] = []
    country.addEventListener('input', () => heard.push('input'))
    country.addEventListener('change', () => {
      heard.push('change ' + country.value)
      region.innerHTML = '<option>Ontario</option><option>Quebec</option>'
    })

    const listed = act(document, holder, { kind: 'elements' }).elements!
    expect(listed[0].options).toEqual(['United States', 'United Kingdom', 'Canada'])
    expect(listed[2].options).toBeUndefined()

    const result = act(document, holder, { kind: 'type', ref: listed[0].ref, text: 'canada' })
    expect(result).toMatchObject({ acted: 'chose "Canada" in select "Country"', success: true })
    expect(heard).toEqual(['input', 'change ca'])

    expect(act(document, holder, { kind: 'elements' }).delta?.changed).toEqual([
      { ref: listed[0].ref, value: 'ca' },
      { options: ['Ontario', 'Quebec'], ref: listed[1].ref, value: 'Ontario' }
    ])
  })

  it('reports the new choices when the page rebuilds the dependent dropdowns, except protected ones', () => {
    const holder = form()
    const country = document.getElementById('country') as HTMLSelectElement
    const account = '<select id="account" aria-label="Account" data-secret><option>Made-Up-Secret-1</option></select>'
    country.insertAdjacentHTML('afterend', account)
    country.addEventListener('change', () => {
      document.getElementById('region')!.outerHTML =
        '<select id="region" aria-label="Region"><option>Ontario</option><option>Quebec</option></select>'
      document.getElementById('account')!.outerHTML = account.replace(
        '</select>',
        '<option>Made-Up-Secret-2</option></select>'
      )
    })

    const listed = act(document, holder, { kind: 'elements' }).elements!
    const refOf = (label: string) => listed.find(entry => entry.label === label)!.ref
    act(document, holder, { kind: 'type', ref: refOf('Country'), text: 'Canada' })
    const next = act(document, holder, { kind: 'elements' })

    expect(next.delta?.changed).toEqual([
      { ref: refOf('Country'), value: 'ca' },
      { options: ['Ontario', 'Quebec'], ref: refOf('Region'), value: 'Ontario' }
    ])
    expect(next.delta?.rebound).toEqual([refOf('Account'), refOf('Region')])
    expect(JSON.stringify([listed, next])).not.toMatch(/made-up-secret/i)
  })

  it('chooses nothing when the text fits no option or several, and says which exist', () => {
    const holder = form()
    const country = document.getElementById('country') as HTMLSelectElement

    for (const text of ['France', 'Narnia', 'United']) {
      const result = act(document, holder, { kind: 'type', selector: '#country', text })

      expect(result.success).toBe(false)
      expect(result.error).toContain('United Kingdom')
      expect(country.value).toBe('us')
    }
  })
})

describe('press', () => {
  it('sends the key to the target', () => {
    const holder = page('<input id="q" placeholder="Search" />')
    const ref = firstRef(holder)

    const keys: string[] = []
    document.getElementById('q')!.addEventListener('keydown', e => keys.push((e as KeyboardEvent).key))

    expect(actInPage(document, holder, { key: 'Enter', kind: 'press', ref }).success).toBe(true)
    expect(keys).toEqual(['Enter'])
  })

  it('needs a key', () => {
    const holder = page('<input id="q" placeholder="Search" />')

    expect(actInPage(document, holder, { kind: 'press', ref: firstRef(holder) }).error).toContain('key')
  })
})

describe('scroll', () => {
  it('scrolls the page by about a screen when given no distance', () => {
    const holder = page('<p>long page</p>')
    const scrollBy = vi.spyOn(window, 'scrollBy').mockImplementation(() => {})

    const result = actInPage(document, holder, { kind: 'scroll' })

    expect(result.success).toBe(true)
    expect(scrollBy).toHaveBeenCalledWith({ behavior: 'smooth', top: Math.round(window.innerHeight * 0.9) })
  })

  it('drops the animation for a reader who asked for reduced motion', () => {
    const holder = page('<p>long page</p>')
    const scrollBy = vi.spyOn(window, 'scrollBy').mockImplementation(() => {})

    // Passing 'smooth' explicitly overrides the OS preference, so the engine has
    // to opt back out itself rather than leaving it to the browser.
    vi.stubGlobal('matchMedia', () => ({ matches: true }))

    actInPage(document, holder, { kind: 'scroll' })
    vi.unstubAllGlobals()

    const [options] = scrollBy.mock.calls[0] as unknown as [ScrollToOptions]

    expect(options.behavior).toBe('auto')
  })

  it('jumps to the bottom', () => {
    const holder = page('<p>long page</p>')
    const scrollBy = vi.spyOn(window, 'scrollBy').mockImplementation(() => {})

    actInPage(document, holder, { kind: 'scroll', to: 'bottom' })

    const [options] = scrollBy.mock.calls[0] as unknown as [ScrollToOptions]

    expect(options.top).toBeGreaterThan(window.innerHeight)
  })

  it('scrolls a ref’d container instead of the page', () => {
    const holder = page('<div id="list" aria-label="Results" tabindex="0" style="overflow: auto"></div>')
    const ref = firstRef(holder)

    const list = document.getElementById('list') as HTMLElement
    list.scrollBy = vi.fn()
    const pageScroll = vi.spyOn(window, 'scrollBy').mockImplementation(() => {})

    const result = actInPage(document, holder, { amount: 200, kind: 'scroll', ref })

    expect(list.scrollBy).toHaveBeenCalledWith({ behavior: 'smooth', top: 200 })
    expect(pageScroll).not.toHaveBeenCalled()
    expect(result.acted).toContain('Results')
  })

  // Regression: drive_preview type must work on React controlled inputs,
  // contenteditable rich-text editors, and submit-with-Enter forms (#98048).
  describe('type (regression #98048)', () => {
    it('contenteditable uses execCommand insertText so rich editors see the insertion', () => {
      const execSpy = vi.fn(() => true)
      document.execCommand = execSpy as unknown as typeof document.execCommand

      try {
        const holder = page('<div id="ced" contenteditable="true" aria-label="Body"></div>')
        const result = actInPage(document, holder, { kind: 'type', ref: firstRef(holder), text: 'hello' })

        expect(execSpy).toHaveBeenCalledWith('insertText', false, 'hello')
        expect(result.success).toBe(true)
      } finally {
        delete (document as { execCommand?: unknown }).execCommand
      }
    })

    it('falls back to a textContent write when execCommand is unavailable', () => {
      const holder = page('<div id="ced" contenteditable="true" aria-label="Body"></div>')

      const result = actInPage(document, holder, { kind: 'type', ref: firstRef(holder), text: 'hello' })

      expect(document.getElementById('ced')!.textContent).toBe('hello')
      expect(result.success).toBe(true)
    })

    it('input elements dispatch InputEvent with data property', () => {
      const holder = page('<input id="name" placeholder="Name" />')
      const ref = firstRef(holder)
      const input = document.getElementById('name') as HTMLInputElement
      const dispatched: Event[] = []
      input.dispatchEvent = vi.fn((ev: Event) => {
        dispatched.push(ev)

        return true
      })

      const result = actInPage(document, holder, { kind: 'type', ref, text: 'test' })
      const inputEv = dispatched.find(e => e.type === 'input') as InputEvent | undefined

      expect(inputEv).toBeDefined()
      expect(inputEv?.data).toBe('test')
      expect(inputEv?.inputType).toBe('insertText')
      expect(result.success).toBe(true)
    })

    it('submit KeyboardEvent includes keyCode 13', () => {
      const holder = page('<input id="name" placeholder="Name" />')
      const ref = firstRef(holder)
      const input = document.getElementById('name') as HTMLInputElement
      const dispatched: KeyboardEvent[] = []
      input.dispatchEvent = vi.fn((ev: Event) => {
        if (ev instanceof KeyboardEvent) {
          dispatched.push(ev)
        }

        return true
      })

      actInPage(document, holder, { kind: 'type', ref, submit: true, text: 'test' })

      expect(dispatched.length).toBeGreaterThanOrEqual(2)
      expect(dispatched[0].keyCode).toBe(13)
      expect(dispatched[0].which).toBe(13)
    })
  })
})

describe('open shadow roots', () => {
  const embed = (inner: string) => {
    const holder = page('<shop-form></shop-form>')
    const root = document.querySelector('shop-form')!.attachShadow({ mode: 'open' })
    root.innerHTML = inner

    return { holder, root }
  }

  it('lists controls inside an open shadow root and acts on them by ref and selector', () => {
    const { holder, root } = embed('<input id="mail" type="email" aria-label="Email" />')
    const [entry] = inventory(holder).elements!
    const heard = vi.fn()
    document.querySelector('shop-form')!.addEventListener('input', heard)

    expect(entry.label).toBe('Email')
    expect(actInPage(document, holder, { kind: 'type', ref: entry.ref, text: 'a@b.test' }).success).toBe(true)
    expect(root.querySelector('input')!.value).toBe('a@b.test')
    expect(heard).toHaveBeenCalled()
    expect(actInPage(document, holder, { kind: 'click', selector: '#mail' }).success).toBe(true)
  })

  it('does not name a shadow element after what a password field beside it holds', () => {
    const { holder } = embed(
      '<input id="pw" type="password" aria-label="Password" aria-describedby="hint" />' +
        '<button id="hint">Sample-Value-42</button>'
    )

    document.querySelector('shop-form')!.shadowRoot!.querySelector('input')!.value = 'Sample-Value-42'

    const seen = inventory(holder)

    expect(seen.elements!.map(entry => entry.label)).toContain('Password')
    expect(JSON.stringify(seen)).not.toContain('Sample-Value-42')
  })

  it.for(['data-secret', 'type="password"', 'autocomplete="current-password"'])(
    'reports a control under a host marked %s as filled, never as its contents',
    mark => {
      const holder = page(`<shop-field ${mark}></shop-field>`)
      const root = document.querySelector('shop-field')!.attachShadow({ mode: 'open' })
      root.innerHTML = '<input aria-label="Code" />'
      root.querySelector('input')!.value = 'Sample-Value-42'
      const seen = inventory(holder)

      expect(seen.elements!.map(entry => entry.value)).toEqual(['filled'])
      expect(JSON.stringify(seen)).not.toContain('Sample-Value-42')
    }
  )

  it('keeps a shadow control that the hit test answers with its host or slotted content', () => {
    const { root } = embed('<button id="send" aria-label="Send"><slot></slot></button>')
    const host = document.querySelector('shop-form')!
    host.innerHTML = '<span>Go</span>'
    const scope = root as unknown as { elementFromPoint: () => Element | null }

    for (const hit of [host, host.firstElementChild]) {
      scope.elementFromPoint = () => hit

      expect(inventory({}).elements!.map(entry => entry.label)).toContain('Send')
    }
  })

  it('does not move a handle to another field that repeats its shadow id', () => {
    const { holder, root } = embed('<input id="input" placeholder="Email" />')
    const [email] = inventory(holder).elements!

    root.innerHTML = '<input id="input" placeholder="Phone" />'
    inventory(holder)

    expect(actInPage(document, holder, { kind: 'type', ref: email.ref, text: 'a@b.test' }).success).toBe(false)
    expect(root.querySelector('input')!.value).toBe('')
  })

  it('still answers a click that removed a control named by aria-labelledby', () => {
    const holder = page('<span id="t">Dismiss</span><button id="x" aria-labelledby="t"></button>')
    const button = document.getElementById('x')!
    button.addEventListener('click', () => button.remove())

    expect(actInPage(document, holder, { kind: 'click', selector: '#x' }).success).toBe(true)
  })
})

/** Put a same-origin frame in `parent`, its document laid out at `at`. */
function frameIn(parent: Element, html: string, at: { left?: number; top?: number } = {}) {
  const frame = parent.appendChild(parent.ownerDocument.createElement('iframe'))
  const inner = frame.contentDocument!
  const realm = frame.contentWindow as unknown as { Element: typeof Element }

  const box = { height: 40, left: at.left || 0, top: at.top || 0, width: 40 }

  realm.Element.prototype.getBoundingClientRect = () =>
    ({ ...box, bottom: box.top + 40, right: box.left + 40, x: box.left, y: box.top }) as DOMRect
  realm.Element.prototype.scrollIntoView = vi.fn()
  inner.body.innerHTML = html

  return { frame, inner }
}

describe('same-origin frames', () => {
  it('never reports what a protected field inside a frame holds', () => {
    const holder = page('<div data-secret id="guarded"></div><div id="open"></div>')

    frameIn(
      document.getElementById('open')!,
      '<label for="pw">hunter2</label><input id="pw" type="password" aria-label="hunter2" value="hunter2">' +
        '<input name="api_key" placeholder="Key" value="sk-1">'
    )
    frameIn(document.getElementById('guarded')!, '<input placeholder="Plain" value="inherited">')

    const out = JSON.stringify(inventory(holder))

    expect(out).toContain('"value":"filled"')
    expect(out).toContain('Plain')
    expect(out).not.toMatch(/hunter2|sk-1|inherited/)
  })

  it('lists and acts on controls in nested frames, by ref and by selector', () => {
    const holder = page('<button>Outside</button><div id="slot"></div>')
    const outer = frameIn(document.getElementById('slot')!, '<label for="n">Full name</label><input id="n"><div></div>')
    const { inner } = frameIn(outer.inner.querySelector('div')!, '<button id="go">Send it</button>')
    const clicked = vi.fn()

    inner.getElementById('go')!.addEventListener('click', clicked)

    const seen = inventory(holder).elements!

    expect(seen.map(entry => entry.label)).toEqual(['Outside', 'Full name', 'Full name', 'Send it'])
    expect(actInPage(document, holder, { kind: 'click', ref: seen[3].ref }).success).toBe(true)
    expect(actInPage(document, holder, { kind: 'type', selector: '#n', text: 'Ada' }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()
    expect((outer.inner.getElementById('n') as HTMLInputElement).value).toBe('Ada')
  })

  it('aims at the top page, adding every frame around the target', () => {
    const holder = page('<div id="slot" ></div>')
    const outer = frameIn(document.getElementById('slot')!, '<div></div>', { left: 100, top: 200 })
    const { frame } = frameIn(outer.inner.querySelector('div')!, '<button id="go">Go</button>', { left: 10, top: 20 })

    Object.defineProperty(outer.frame, 'clientLeft', { value: 5 })
    frame.style.paddingTop = '7px'

    // Button 10,20 in the inner frame, that frame 100,200 (+7 padding) in the
    // outer one, which sits at 0,0 (+5 border); plus half of its 40px box.
    expect(actInPage(document, holder, { kind: 'locate', selector: '#go' }).point).toEqual({ x: 135, y: 247 })
  })

  it('says what covers a frame in the page around it, and aims past it where it can', () => {
    const holder = page('<div id="slot"></div><div id="notice">Cookie notice</div>')
    const { frame, inner } = frameIn(document.getElementById('slot')!, '<button id="go">Go</button>')
    const [go, notice] = [inner.getElementById('go')!, document.getElementById('notice')!]
    const locate = () => actInPage(document, holder, { kind: 'locate', selector: '#go' })
    inner.elementFromPoint = () => go
    document.elementFromPoint = () => notice

    expect(locate().blocked).toBe('is covered by div "Cookie notice" (selector to click it: #notice)')

    document.elementFromPoint = (x: number) => (x < 15 ? frame : notice)
    expect(locate().blocked).toBeUndefined()
    expect(locate().point!.x).toBeLessThan(15)
  })

  it('tells the selector of a cover inside a frame only when it leads to that cover', () => {
    const holder = page('<div id="slot"></div>')

    const { frame, inner } = frameIn(
      document.getElementById('slot')!,
      '<button id="go">Go</button><div id="veil">Notice</div>'
    )

    const told = () => {
      const { blocked } = actInPage(document, holder, { kind: 'locate', selector: '#go' })

      expect(blocked).toContain('is covered by div "Notice"')

      return /selector to click it: (.+)\)$/.exec(blocked!)?.[1]
    }

    inner.elementFromPoint = () => inner.getElementById('veil')
    document.elementFromPoint = () => frame
    expect(told()).toBe('#veil')

    // The same id in the page around it: `#veil` could mean that one.
    document.body.insertAdjacentHTML('afterbegin', '<div id="veil">Menu</div>')
    const selector = told()

    expect(selector).not.toBe('#veil')
    expect(!selector || actInPage(document, holder, { kind: 'locate', selector }).acted?.includes('Notice')).toBe(true)
  })

  it('retires a ref once its frame shows another document', () => {
    const holder = page('<div id="slot"></div>')
    const { frame } = frameIn(document.getElementById('slot')!, '<button>Pay</button>')
    const { ref } = inventory(holder).elements![0]

    frame.remove()

    expect(actInPage(document, holder, { kind: 'click', ref }).error).toContain('has been removed')
  })

  it('names the site of a frame it cannot enter, without its path', () => {
    const holder = page('<iframe src="https://pay.example/form?token=abc"></iframe>')

    Object.defineProperty(document.querySelector('iframe')!, 'contentDocument', { value: null })

    const { note } = inventory(holder)

    expect(note).toContain('embedded from https://pay.example.')
    expect(note).not.toContain('token')
  })
})

describe('click-only controls', () => {
  const hand = 'style="cursor: pointer"'

  it('lists the outermost hand-cursor element once, and nothing that only wraps a listed control', () => {
    const holder = page(
      `<div ${hand}><span ${hand}>Yes</span></div><label class="active" ${hand}>No</label><div ${hand}></div>` +
        `<div ${hand}><button>Save</button></div><label ${hand}><input type="checkbox"> Remember</label>` +
        `<button><span ${hand}>Inner</span></button><div ${hand} hidden>Gone</div>`
    )

    const seen = inventory(holder).elements!

    expect(seen.map(entry => [entry.role, entry.label, entry.value])).toEqual([
      ['button', 'Save', undefined],
      ['input:checkbox', 'Remember', 'unchecked'],
      ['button', 'Inner', undefined],
      ['div', 'Yes', undefined],
      ['label', 'No', 'selected']
    ])
  })

  it('says nothing about a page that puts the hand on everything', () => {
    const holder = page('<p>One</p><p>Two</p>')

    document.body.style.cursor = 'pointer'

    try {
      expect(inventory(holder).elements).toEqual([])
    } finally {
      document.body.style.cursor = ''
    }
  })
})

it('reports toggle state and aria-disabled', () => {
  const holder = page(
    '<button aria-pressed="true">Bold</button><button aria-pressed="false">Italic</button>' +
      '<div role="tab" aria-selected="true">One</div><div role="menuitemcheckbox" tabindex="0" aria-checked="true">Wrap</div>' +
      '<button aria-disabled="true">Send</button>'
  )

  const seen = inventory(holder).elements!

  expect(seen.map(entry => entry.value)).toEqual(['pressed', 'not pressed', 'selected', 'checked', undefined])
  expect(seen[4].disabled).toBe(true)
})

describe('a field and its own label', () => {
  it('names empty, wrapped and tickable fields by what their label says', () => {
    const holder = page(
      '<label for="a">Full name</label><input id="a"><label>Country <select><option>Peru</option><option>Chile</option></select></label>' +
        '<label>About you <textarea>typed before</textarea></label><label><input type="checkbox"> Send me news</label>' +
        '<label for="b"></label><input id="b" placeholder="City"><label for="c">No</label><input id="c" aria-label="Yes">'
    )

    const fields = inventory(holder).elements!.filter(entry => entry.role !== 'label')

    expect(fields.map(entry => [entry.ref, entry.label])).toEqual([
      ['inp-full-name', 'Full name'],
      ['sel-country', 'Country'],
      ['txt-about-you', 'About you'],
      ['chk-send-me-news', 'Send me news'],
      ['inp-city', 'City'],
      ['inp-yes', 'Yes']
    ])
  })

  const typed = 'tr0ub4dor&3'

  it.each([
    ['for=', `<label for="pw">Password ${typed}</label><input id="pw" type="password">`],
    ['wrapped', `<label>Password ${typed}<input id="pw" type="password"></label>`],
    ['split over elements', '<label>Password <b>tr0u</b><i>b4dor&amp;3</i><input id="pw" type="password"></label>'],
    ['in other case and spacing', `<label for="pw">Password\n ${typed.toUpperCase()} </label><input id="pw" type="password">`],
    ['a second label', `<label for="pw">Password</label><label for="pw">${typed}</label><input id="pw" type="password">`],
    ['cut short', `<label for="pw">${'<i></i>'.repeat(1990)}${typed.slice(0, 6)}<b>${typed.slice(6)}</b></label><input id="pw" type="password">`],
    ['a neighbour in the same label', `<label>${typed}<input id="next"><input id="pw" type="password"></label>`]
  ])('never takes a typed password copied into the label: %s', (_kind, html) => {
    for (const engine of [actInPage, new Function('return ' + actEngineSource())() as typeof actInPage]) {
      const holder = page(html)
      const field = document.getElementById('pw') as HTMLInputElement

      field.value = typed

      const told = [engine(document, holder, { kind: 'elements' }), engine(document, holder, { kind: 'locate', selector: '#pw' })]

      // Shown as plain text by the page's own toggle, it is still a password.
      field.type = 'text'
      told.push(engine(document, holder, { full: true, kind: 'elements' }))

      expect(JSON.stringify(told)).toContain('filled')
      expect(JSON.stringify(told).toLowerCase()).not.toMatch(/tr0u|b4dor/)
    }
  })
})

describe('scrolled controls', () => {
  /** Lay elements out by `data-top` on the page, scrolled down by `by`. */
  function scrolledTo(by: number) {
    vi.stubGlobal('scrollY', by)
    vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
      const box = this.closest('[data-box]')
      const own = Number(this.getAttribute('data-top') || 0)
      const top = own + (box && box !== this ? 100 - box.scrollTop : 0) - by
      const height = this === box ? 100 : 40

      return { bottom: top + height, height, left: 0, right: 40, top, width: 40 } as DOMRect
    })
  }

  it('keeps what was scrolled past, and still leaves out what is parked off the page', () => {
    const holder = page('<a href="#m" data-top="-9999">Skip</a><button data-top="10">First</button><button data-top="3000">Last</button>')

    scrolledTo(0)
    const { ref } = inventory(holder).elements![0]

    scrolledTo(2900)
    const after = inventory(holder)

    expect(after.delta).toEqual({ same: 2 })
    expect(actInPage(document, holder, { kind: 'locate', ref }).success).toBe(true)
    expect(inventory({}).elements!.map(entry => entry.label)).toEqual(['First', 'Last'])
    vi.unstubAllGlobals()
  })

  it('keeps what a scrolling box has moved out of its own view, either way', () => {
    const holder = page(
      '<div data-box data-top="100" style="overflow-x: auto; overflow-y: auto"><button data-top="0">Top row</button><button data-top="50">Middle</button>' +
        '<button data-top="400">End row</button><button data-top="-9999">Parked</button></div><p id="rest"></p>'
    )
    const box = document.querySelector('[data-box]')!

    scrolledTo(0)
    ;(document as unknown as { elementFromPoint: unknown }).elementFromPoint = (_x: number, y: number) =>
      (y >= 100 && y < 200 && Array.from(box.children).find(el => Math.abs(el.getBoundingClientRect().top + 20 - y) < 20)) ||
      (y >= 100 && y < 200 ? box : document.getElementById('rest'))

    expect(inventory(holder).elements!.map(entry => entry.label)).toEqual(['Top row', 'Middle', 'End row'])
    box.scrollTop = 390
    expect(inventory(holder).delta).toEqual({ same: 3 })
    // Kept, but nothing is drawn where the box has clipped it away.
    expect(holder.field!.map(el => el.textContent)).toEqual(['End row'])
  })

  it('gives the room to what is in view when more was scrolled past than fits', () => {
    page(Array.from({ length: 200 }, (_, n) => `<button data-top="${n * 50}">Row ${n}</button>`).join(''))
    scrolledTo(9000)

    const labels = inventory({}).elements!.map(entry => entry.label)

    expect(labels).toHaveLength(120)
    expect(labels.slice(-20)).toEqual(Array.from({ length: 20 }, (_, n) => `Row ${180 + n}`))
    vi.unstubAllGlobals()
  })
})

/** Two components of one kind, each with the same field inside, told apart by its label. */
function twins(field: (name: string) => string) {
  const holder = page('<shop-card></shop-card><shop-card></shop-card>')

  document.querySelectorAll('shop-card').forEach((host, n) => {
    host.attachShadow({ mode: 'open' }).innerHTML = field(['Billing', 'Shipping'][n])
  })

  return holder
}

describe('one control per handle, across components and frames', () => {
  it.each(['id', 'name', 'data-testid', 'aria-label'])('never leads to the twin that repeats the %s', attr => {
    const holder = twins(name => `<label for="email">${name}</label><input ${attr}="email" id="email">`)
    const [billing, shipping] = inventory(holder).elements!.filter(entry => entry.role === 'input:text')
    const fields = () =>
      Array.from(document.querySelectorAll('shop-card'), host => host.shadowRoot!.querySelector('input')!)

    // Both answer to `#email`, so neither is told it.
    expect([billing.selector, shipping.selector]).toEqual([undefined, undefined])
    expect(actInPage(document, holder, { kind: 'type', ref: shipping.ref, text: 'Ada' }).success).toBe(true)
    expect(fields().map(field => field.value)).toEqual(['', 'Ada'])

    // Billing goes and Shipping is built again: neither old ref may land there.
    const cards = document.querySelectorAll('shop-card')
    const again = document.createElement('shop-card')

    again.attachShadow({ mode: 'open' }).innerHTML = `<label for="email">Shipping</label><input ${attr}="email" id="email">`
    cards[0].remove()
    cards[1].replaceWith(again)
    inventory(holder)

    expect(actInPage(document, holder, { kind: 'type', ref: billing.ref, text: 'Oops' }).success).toBe(false)
    expect(fields().map(field => field.value)).toEqual([''])
  })

  it('tells a selector only when it leads to that very control', () => {
    const holder = page('<button id="go" style="display: none">Old</button><button id="go">New</button><button id="one">One</button><div id="slot"></div>')

    frameIn(document.getElementById('slot')!, '<button id="one">Framed</button><button data-testid="only">Only</button>')

    expect(inventory(holder).elements!.map(entry => [entry.label, entry.selector])).toEqual([
      ['New', '#go'],
      ['One', undefined],
      ['Framed', undefined],
      ['Only', '[data-testid="only"]']
    ])
  })

  it.each([false, true])('does not follow a told selector into another component (listed again: %s)', again => {
    const holder = page('<shop-card></shop-card>')
    const build = (host: Element, label: string) =>
      (host.attachShadow({ mode: 'open' }).innerHTML = `<input id="email" aria-label="${label}">`)

    build(document.querySelector('shop-card')!, 'Billing')
    expect(inventory(holder).elements![0].selector).toBe('#email')

    const other = document.createElement('shop-card')

    build(other, 'Shipping')
    document.querySelector('shop-card')!.before(other)

    // Both answer to it now, so this list names it for neither.
    if (again) {
      inventory(holder)
    }

    expect(actInPage(document, holder, { kind: 'type', selector: '#email', text: 'Ada' }).acted).toContain('Billing')

    document.querySelectorAll('shop-card')[1].remove()
    expect(actInPage(document, holder, { kind: 'type', selector: '#email', text: 'Oops' }).error).toContain('another part')
    expect(other.shadowRoot!.querySelector('input')!.value).toBe('')
  })

  it.each([['Item', 'Item', 'Item 1'], ['Item 1', 'Item', 'Item']])('gives %s, %s and %s a ref each', (...labels) => {
    const refs = inventory(page(labels.map(label => `<button>${label}</button>`).join(''))).elements!.map(entry => entry.ref)

    expect(new Set(refs).size).toBe(3)
  })
})

it.each(['tabindex="0"', 'onclick="1"'])('lists the options in a box with %s one by one', attr => {
  const hand = 'style="cursor: pointer"'
  const holder = page(`<div ${attr}><span ${hand}>Yes</span><span ${hand}>No</span></div><button><i ${hand}>Save</i></button>`)

  expect(inventory(holder).elements!.map(entry => entry.label)).toEqual(['YesNo', 'Save', 'Yes', 'No'])
})

it.each([
  ['opacity: 0', '', false],
  ['', 'inert', false],
  ['', 'aria-hidden="true"', false],
  ['opacity: 0', 'type="file"', true]
])('a selector with only a %s %s match: acted on is %s', (style, attr, ok) => {
  const holder = page(`<input id="x" aria-label="X" style="${style}" ${attr}>`)

  expect(actInPage(document, holder, { kind: 'locate', selector: '#x' }).success).toBe(ok)
})

it('keeps a control on screen in the list when a component further down fills it', () => {
  const holder = page('<shop-list></shop-list><button data-on>Save</button>')

  document.querySelector('shop-list')!.attachShadow({ mode: 'open' }).innerHTML = Array.from(
    { length: 150 },
    (_, n) => `<button>Row ${n}</button>`
  ).join('')
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const top = this.hasAttribute('data-on') ? 10 : 5000

    return { bottom: top + 40, height: 40, left: 0, right: 40, top, width: 40 } as DOMRect
  })

  const labels = inventory(holder).elements!.map(entry => entry.label)

  expect(labels).toHaveLength(120)
  expect(labels).toContain('Save')
})

it('gives the value and the state of a toggle that has both', () => {
  const holder = page(
    '<button value="b" aria-pressed="true">Bold</button><button value="i" aria-pressed="false">Italic</button>' +
      '<button value="plain">Plain</button><input type="checkbox" aria-checked="true" checked aria-label="Wrap">'
  )

  expect(inventory(holder).elements!.map(entry => entry.value)).toEqual(['b, pressed', 'i, not pressed', 'plain', 'checked'])
})

describe('a selector whose control has left the page', () => {
  const part = (id: string, name: string) => {
    const host = document.getElementById(id)!
    const root = host.shadowRoot ?? host.attachShadow({ mode: 'open' })
    root.innerHTML = `<button id="save">${name}</button>`

    return { button: root.querySelector('button')!, host }
  }

  /** `#save` is told for one part, a twin comes up in another, the first goes; listed after each step. */
  const orphan = (holder: PreviewActHolder) => {
    const first = part('a', 'Save order')
    expect(inventory(holder).elements![0].selector).toBe('#save')
    const twin = part('b', 'Delete account')
    const clicked = vi.fn()
    twin.button.addEventListener('click', clicked)
    inventory(holder)
    first.host.remove()
    expect(inventory(holder).delta?.removed).toEqual(['btn-save-order'])

    return clicked
  }

  const shell = '<div id="a"></div><div id="b"></div>' + '<button>Other</button>'.repeat(8)

  it('is refused for its twin elsewhere until the agent is told it for that one', () => {
    const holder = page(shell)
    const clicked = orphan(holder)
    const refused = actInPage(document, holder, { kind: 'click', selector: '#save' })

    expect(refused.error).toContain('was listed for a control that has left the page')
    expect(refused.error).toContain('elements list')
    expect(clicked).not.toHaveBeenCalled()

    const listed = actInPage(document, holder, { full: true, kind: 'elements' }).elements!
    expect(listed.find(entry => entry.label === 'Delete account')?.selector).toBe('#save')
    expect(actInPage(document, holder, { kind: 'click', selector: '#save' }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()
  })

  it('is not remembered without limit', () => {
    const holder = page('<main></main>' + '<button>Other</button>'.repeat(300))

    for (let n = 0; n < 230; n++) {
      document.querySelector('main')!.innerHTML = `<button id="n${n}">Row ${n}</button>`
      inventory(holder)
    }

    expect(holder.gone!.length).toBe(200)
  })
})

it('scrolls sideways to a control without a box of its own', () => {
  const holder = page('<div id="strip" style="overflow-x: auto"><span role="button" tabindex="0" style="display: contents">Far</span></div>')
  const strip = document.getElementById('strip')!
  Object.defineProperties(strip, { clientHeight: { value: 40 }, clientWidth: { value: 300 } })
  strip.getBoundingClientRect = () => new DOMRect(0, 0, 300, 40)
  strip.scrollBy = vi.fn()
  vi.spyOn(window, 'scrollBy').mockImplementation(() => {})
  Range.prototype.getBoundingClientRect = () => new DOMRect(900, 0, 40, 40)

  actInPage(document, holder, { kind: 'locate', selector: '[role=button]' })

  expect(strip.scrollBy).toHaveBeenCalledWith({ behavior: 'instant', left: 770, top: 0 })
})
