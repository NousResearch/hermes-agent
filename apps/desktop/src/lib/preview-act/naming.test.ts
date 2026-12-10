// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { secretKit } from '../preview-secret'

import { identityKit } from './identity'
import { namingKit } from './naming'
import type { PreviewActBinding } from './types'

const naming = () => namingKit(document, secretKit())

function el(html: string): Element {
  document.body.innerHTML = html

  return document.body.firstElementChild!
}

/** A remembered element, with only the fields a given test cares about set. */
function bound(over: Partial<PreviewActBinding>): PreviewActBinding {
  return {
    el: document.body,
    label: '',
    name: '',
    off: false,
    path: 'root',
    ref: 'btn-x',
    role: 'button',
    stable: '',
    value: '',
    ...over
  }
}

beforeEach(() => {
  document.body.innerHTML = ''
})

describe('slug', () => {
  it('reads as words a person would recognise', () => {
    expect(naming().slug('Sign In')).toBe('sign-in')
    expect(naming().slug('  Add to cart!  ')).toBe('add-to-cart')
  })

  it('collapses runs of punctuation rather than stacking hyphens', () => {
    expect(naming().slug('Save — and / continue')).toBe('save-and-continue')
  })

  it('stays short enough to read at a glance, and never ends on a hyphen', () => {
    const long = naming().slug('Subscribe to our weekly newsletter for updates')

    expect(long.length).toBeLessThanOrEqual(24)
    expect(long.endsWith('-')).toBe(false)
  })

  it('has nothing to say about an unlabelled element', () => {
    expect(naming().slug('!!!')).toBe('')
  })
})

describe('stemOf', () => {
  // The stem is the part of a handle that survives translation: whatever the
  // button says, `btn-` tells the agent it is a button.
  it('gives each interactive role its own prefix', () => {
    const { stemOf } = naming()

    expect(stemOf('button')).toBe('btn')
    expect(stemOf('a')).toBe('lnk')
    expect(stemOf('input:search')).toBe('srch')
    expect(stemOf('input:checkbox')).toBe('chk')
    expect(stemOf('select')).toBe('sel')
  })

  it('treats every other kind of text field as one thing', () => {
    const { stemOf } = naming()

    expect(stemOf('input:email')).toBe('inp')
    expect(stemOf('input:date')).toBe('inp')
    expect(stemOf('textbox')).toBe('inp')
  })

  it('falls back rather than inventing a prefix for something unknown', () => {
    expect(naming().stemOf('marquee')).toBe('el')
  })
})

describe('labelOf', () => {
  it('prefers what the page tells assistive clients', () => {
    expect(naming().labelOf(el('<button aria-label="Close dialog">×</button>'))).toBe('Close dialog')
  })

  it('follows aria-labelledby to the element that names it', () => {
    document.body.innerHTML = '<h2 id="t">Billing</h2><button aria-labelledby="t">→</button>'

    expect(naming().labelOf(document.querySelector('button')!)).toBe('Billing')
  })

  it('falls back through placeholder and title before giving up', () => {
    expect(naming().labelOf(el('<input placeholder="Your email" />'))).toBe('Your email')
    expect(naming().labelOf(el('<a href="/x" title="Help"></a>'))).toBe('Help')
    expect(naming().labelOf(el('<button></button>'))).toBe('')
  })

  it('flattens the whitespace a formatted template leaves behind', () => {
    expect(naming().labelOf(el('<button>\n  Save\n  changes\n</button>'))).toBe('Save changes')
  })

  // Some frameworks mirror what was typed into the `value` attribute, and the
  // label is what an unlabelled element is named and handled after.
  it('never names a password box after a value attribute that mirrors what was typed', () => {
    const box = el('<input type="password" />') as HTMLInputElement

    box.value = 'Made-Up-Secret-123'
    box.setAttribute('value', 'Made-Up-Secret-123')

    expect(naming().labelOf(box)).toBe('')
  })

  it('names a secret-named field by its name, never by its contents', () => {
    expect(naming().labelOf(el('<input name="api_token" value="Made-Up-Secret-123" />'))).toBe('api_token')
    expect(naming().labelOf(el('<textarea name="secret">Made-Up-Secret-123</textarea>'))).toBe('secret')
  })

  it('leaves a secret field out of the text it would lend another element', () => {
    const row = el('<div role="button">Row <textarea name="api_token">Made-Up-Secret-123</textarea></div>')

    expect(naming().labelOf(row)).toBe('Row')

    document.body.innerHTML =
      '<input id="pw" type="password" aria-labelledby="body" /><textarea id="body" data-secret>Made-Up-Secret-123</textarea>'

    expect(naming().labelOf(document.getElementById('pw')!)).toBe('')
  })

  // A page can copy what was typed into the box's own metadata.
  it('skips any label source of a secret field that repeats what it holds', () => {
    for (const attr of ['aria-label', 'placeholder', 'title']) {
      const box = el('<input type="password" name="pw" />') as HTMLInputElement

      box.value = 'Made-Up-Secret-123'
      box.setAttribute(attr, 'made-up-secret-123')

      expect(naming().labelOf(box)).toBe('pw')
    }

    const box = el('<input type="password" aria-label="Password" />') as HTMLInputElement

    box.value = 'Made-Up-Secret-123'

    expect(naming().labelOf(box)).toBe('Password')
  })

  it('still names an ordinary control after its value attribute', () => {
    expect(naming().labelOf(el('<input type="submit" value="Send" />'))).toBe('Send')
  })

  // The labelling element can sit inside the secret control rather than
  // contain it: an option of a secret select, a span in a marked widget.
  it('takes no name from text that sits inside a secret control', () => {
    document.body.innerHTML = `
      <button id="a" aria-labelledby="opt">Go</button>
      <select data-secret><option id="opt">Made-Up-Secret-1</option></select>
      <button id="b" aria-labelledby="part">Go</button>
      <div data-secret role="textbox"><span id="part">Made-Up-Secret-2</span></div>
      <div data-secret><span id="c" role="button">Made-Up-Secret-3</span></div>
    `

    for (const id of ['a', 'b', 'c']) {
      expect(naming().labelOf(document.getElementById(id)!)).not.toMatch(/made-up-secret/i)
    }
  })

  it('names an element whose subtree is very large', () => {
    const wide = el('<button>Save changes</button>')

    for (let i = 0; i < 5000; i++) {
      wide.appendChild(document.createElement('span')).textContent = ' more'
    }

    const wideName = naming().labelOf(wide)

    expect(wideName.startsWith('Save changes more more')).toBe(true)
    expect(wideName.length).toBe(80)
  })

  it('reads a name split by whitespace-only nodes the same as one written out', () => {
    const gap = '<span> \n </span>'.repeat(400)

    expect(naming().labelOf(el(`<button title="Fallback">${gap}Save changes</button>`))).toBe('Save changes')
    expect(naming().labelOf(el(`<button title="Fallback">Save${gap}changes</button>`))).toBe('Save changes')
  })

  it('takes no part of a copy that a very large tied element was cut short in', () => {
    document.body.innerHTML =
      '<div id="wrap"><span id="hint">Made-Up-' +
      '<i></i>'.repeat(2500) +
      'Secret-123</span></div>' +
      '<input id="pw" type="password" aria-describedby="hint" /><div id="plain">Made-Up-' +
      '<i></i>'.repeat(2500) +
      '</div>'
    ;(document.getElementById('pw') as HTMLInputElement).value = 'Made-Up-Secret-123'

    expect(naming().labelOf(document.getElementById('wrap')!)).toBe('')
    expect(naming().labelOf(document.getElementById('hint')!)).toBe('')
    expect(naming().labelOf(document.getElementById('plain')!)).toBe('Made-Up-')
  })

  it('lends another element no name from a hint that repeats its password field', () => {
    document.body.innerHTML =
      '<button aria-labelledby="hint" title="Check">Go</button><p id="hint">Made-Up-Secret-123</p>' +
      '<input id="pw" type="password" aria-describedby="hint" />'
    ;(document.getElementById('pw') as HTMLInputElement).value = 'Made-Up-Secret-123'

    expect(naming().labelOf(document.querySelector('button')!)).toBe('Check')
  })

  it('takes no part of a copy for a tied element from a very large source it is labelled by', () => {
    document.body.innerHTML =
      '<p id="hint"><button aria-labelledby="src" title="Check">Go</button></p>' +
      '<div id="src">Made-Up-' +
      '<i></i>'.repeat(2500) +
      'Secret-123</div>' +
      '<input id="pw" type="password" aria-describedby="hint" />'
    ;(document.getElementById('pw') as HTMLInputElement).value = 'Made-Up-Secret-123'

    expect(naming().labelOf(document.querySelector('button')!)).toBe('Check')
  })

  // A mirror of what the box holds, spread over many nodes, must not lend the
  // box a name made of the part read before the walk stopped.
  it('takes no part of a long mirrored label as a password box name', () => {
    for (const filler of ['<span> \n </span>'.repeat(395), '']) {
      const tail = filler ? '' : '<span></span>'.repeat(2000)

      document.body.innerHTML =
        '<input id="pw" type="password" name="pw" aria-labelledby="mirror" />' +
        `<div id="mirror">${filler}<span>Made-Up-</span>${tail}<span>Secret-123</span></div>`

      const box = document.getElementById('pw') as HTMLInputElement

      box.value = 'Made-Up-Secret-123'

      expect(naming().labelOf(box)).toBe('pw')
    }
  })
})

describe('selectorFor', () => {
  // Identity only. A positional chain was 74% of the inventory and wrong the
  // moment a sibling appeared.
  it('names the element only when the page gave it a durable name', () => {
    const { selectorFor } = naming()

    expect(selectorFor(el('<button id="save">S</button>'))).toBe('#save')
    expect(selectorFor(el('<button data-testid="save">S</button>'))).toBe('[data-testid="save"]')
    expect(selectorFor(el('<button class="btn primary">S</button>'))).toBe('')
  })
})

describe('valueOf', () => {
  it('remembers an empty password box first seen during label lookup', () => {
    document.body.innerHTML = '<button>Continue</button><input type="password" />'
    const input = document.querySelector('input')!

    expect(naming().labelOf(document.querySelector('button')!)).toBe('Continue')
    input.type = 'text'
    expect(secretKit().isSecretControl(input)).toBe(true)
  })

  // Browsers answer a form's property with its control of that name; jsdom
  // does not, so each row says it with defineProperty.
  it.for(['labels', 'getAttribute', 'hasAttribute', 'tagName', 'textContent', 'closest'])(
    'names elements on a page whose marked form has a control called %s',
    prop => {
      document.body.innerHTML = `<button>Continue</button><form data-secret>text<input name="${prop}" /></form>`
      Object.defineProperty(document.querySelector('form')!, prop, { value: document.querySelector('input') })

      expect(naming().labelOf(document.querySelector('button')!)).toBe('Continue')
    }
  )

  it('names elements when a form around a password fieldset has a control called closest', () => {
    document.body.innerHTML =
      '<button>Continue</button><form><fieldset><input type="password" value="Sample-Value-42" /></fieldset><input name="closest" /></form>'
    Object.defineProperty(document.querySelector('form')!, 'closest', {
      value: document.querySelector('[name=closest]')
    })

    expect(naming().labelOf(document.querySelector('button')!)).toBe('Continue')
  })

  it('reports what a control currently holds', () => {
    const input = el('<input value="shoes" />')

    expect(naming().valueOf(input)).toBe('shoes')
  })

  it('reports no value that repeats the password field an output is for', () => {
    document.body.innerHTML =
      '<input id="pw" type="password" /><output for="pw">Made-Up-Secret-123</output><output>ok</output>'
    ;(document.getElementById('pw') as HTMLInputElement).value = 'Made-Up-Secret-123'
    const [tied, free] = Array.from(document.querySelectorAll('output'))

    expect(naming().valueOf(tied)).toBe('')
    expect(naming().valueOf(free)).toBe('ok')
  })

  // An unlabelled element is named after its value and its ref is coined from
  // that name, so a password box must never answer with what it holds.
  it('reports a password box as filled, never as its contents', () => {
    const box = el('<input type="password" />') as HTMLInputElement

    expect(naming().valueOf(box)).toBe('')

    box.value = 'Made-Up-Secret-123'

    expect(naming().valueOf(box)).toBe('filled')
  })

  it('reports hidden and secret-named fields as filled, never as their contents', () => {
    const { valueOf } = naming()

    expect(valueOf(el('<input type="hidden" value="Made-Up-Secret-123" />'))).toBe('filled')
    expect(valueOf(el('<input name="session_key" value="Made-Up-Secret-123" />'))).toBe('filled')
    expect(valueOf(el('<input autocomplete="current-password" value="Made-Up-Secret-123" />'))).toBe('filled')
    expect(valueOf(el('<textarea id="client-secret">Made-Up-Secret-123</textarea>'))).toBe('filled')
    expect(valueOf(el('<input name="api_token" />'))).toBe('')
  })

  it('honours an explicit data-secret marker on native controls', () => {
    const { valueOf } = naming()

    expect(valueOf(el('<input data-secret value="Made-Up-Secret-123" />'))).toBe('filled')
    expect(valueOf(el('<textarea data-secret>Made-Up-Secret-123</textarea>'))).toBe('filled')
    expect(valueOf(el('<select data-secret><option>Made-Up-Secret-123</option></select>'))).toBe('filled')
    expect(valueOf(el('<input autocomplete="one-time-code" value="123456" />'))).toBe('filled')
  })

  // The memory of password boxes lives on the page's window, where page
  // script can put anything under its key.
  it('still reports a password box as filled when the page overwrote the remembered boxes', () => {
    const key = Symbol.for('hermes.preview.password-boxes')
    const store = window as unknown as Record<symbol, unknown>
    const box = el('<input type="password" />') as HTMLInputElement

    box.value = 'Made-Up-Secret-123'

    try {
      for (const junk of [{}, 'x', 1, new Set()]) {
        store[key] = junk

        expect(naming().valueOf(box)).toBe('filled')
        expect(naming().labelOf(box)).toBe('')
      }

      Object.defineProperty(window, key, {
        configurable: true,
        get() {
          throw new Error('no')
        }
      })

      expect(naming().valueOf(box)).toBe('filled')
    } finally {
      delete store[key]
    }
  })

  // A show-password toggle turns the same box, holding the same contents,
  // into `type=text`; each trip into the page builds a fresh kit.
  it('keeps a password box secret after it is switched to plain text', () => {
    const box = el('<input type="password" />') as HTMLInputElement

    box.value = 'Made-Up-Secret-123'

    expect(naming().valueOf(box)).toBe('filled')

    box.type = 'text'

    expect(naming().valueOf(box)).toBe('filled')
    expect(naming().labelOf(box)).toBe('')
  })

  it('still reports the state of a tickable control whose name reads like a secret', () => {
    const box = el('<input type="checkbox" name="remember_session" />') as HTMLInputElement

    box.checked = true

    expect(naming().valueOf(box)).toBe('checked')
  })

  // The DOM hands back "on" for an unset checkbox value, so reading the value
  // first made both states identical to the agent.
  it('reports a checkbox as its state rather than the value the DOM invents', () => {
    const box = el('<input type="checkbox" />') as HTMLInputElement

    expect(naming().valueOf(box)).toBe('unchecked')

    box.checked = true

    expect(naming().valueOf(box)).toBe('checked')
  })

  it('still reports a checkbox state when the page did set a value', () => {
    const box = el('<input type="checkbox" value="weekly" />') as HTMLInputElement
    box.checked = true

    expect(naming().valueOf(box)).toBe('checked')
  })

  it('leaves a radio group readable the same way', () => {
    const radio = el('<input type="radio" name="plan" value="pro" />') as HTMLInputElement

    expect(naming().valueOf(radio)).toBe('unchecked')
  })
})

describe('anchorOf', () => {
  // Coarse on purpose: a wrapper div appearing in the chain must not change
  // this string, because that churn is exactly what a re-bind sees through.
  it('places an element by the landmark it sits in', () => {
    document.body.innerHTML = '<nav><div><div><button>Home</button></div></div></nav>'

    expect(naming().anchorOf(document.querySelector('button')!)).toBe('nav')
  })

  it('tells two same-tag landmarks apart by their label', () => {
    document.body.innerHTML = '<nav aria-label="Primary nav"><button>Home</button></nav>'

    expect(naming().anchorOf(document.querySelector('button')!)).toBe('nav#primary-nav')
  })

  it('says so when there is no landmark to place it in', () => {
    expect(naming().anchorOf(el('<button>Home</button>'))).toBe('root')
  })
})

describe('alike', () => {
  const { alike } = identityKit(naming())

  it('sees through a count badge and a copy edit', () => {
    expect(alike('Inbox', 'Inbox (3)')).toBe(true)
    expect(alike('Save changes', 'Save your changes')).toBe(true)
  })

  it('does not call two unrelated labels the same thing', () => {
    expect(alike('Sign in', 'Delete account')).toBe(false)
    expect(alike('Save', '')).toBe(false)
  })
})

describe('affinity', () => {
  const { affinity } = identityKit(naming())

  it('is certain when both sides carry the same stable attribute', () => {
    expect(affinity(bound({ stable: 'save' }), bound({ stable: 'save' }))).toBe(1)
  })

  // The page is telling us outright that these are different things.
  it('refuses outright when two stable attributes disagree', () => {
    expect(affinity(bound({ stable: 'save' }), bound({ stable: 'cancel' }))).toBe(0)
  })

  it('refuses to move a handle across roles, however alike the rest reads', () => {
    const was = bound({ name: 'Save', role: 'button' })
    const now = bound({ name: 'Save', role: 'a' })

    expect(affinity(was, now)).toBe(0)
  })

  it('clears the bar on name and place together, and not on place alone', () => {
    const named = affinity(bound({ name: 'Save', path: 'main' }), bound({ name: 'Save', path: 'main' }))
    const placed = affinity(bound({ name: 'Save', path: 'main' }), bound({ name: 'Publish', path: 'main' }))

    expect(named).toBeGreaterThanOrEqual(0.6)
    expect(placed).toBeLessThan(0.6)
  })
})

describe('coin', () => {
  const mint = () => {
    const { coin } = identityKit(naming())
    const coined: Record<string, number> = {}

    return (role: string, name: string) => coin(coined, role, name)
  }

  it('names a handle after what the thing is and what it says', () => {
    const coin = mint()

    expect(coin('button', 'Sign in')).toBe('btn-sign-in')
    expect(coin('input:email', 'Email')).toBe('inp-email')
  })

  it('tells repeats apart without renaming the first one', () => {
    const coin = mint()

    expect(coin('button', 'Edit')).toBe('btn-edit')
    expect(coin('button', 'Edit')).toBe('btn-edit-1')
    expect(coin('button', 'Edit')).toBe('btn-edit-2')
  })

  // Never rewound, so a retired handle's name is not later handed to a
  // different element on the same page.
  it('does not reissue a name after the element holding it goes away', () => {
    const coin = mint()

    coin('button', 'Edit')
    coin('button', 'Edit')

    expect(coin('button', 'Edit')).toBe('btn-edit-2')
  })

  it('still mints something for a role it has no name for', () => {
    expect(mint()('button', '')).toBe('btn')
  })
})
