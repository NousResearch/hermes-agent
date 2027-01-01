/** What the in-app Browser tells the agent about ordinary page shapes, judged by a real browser: jsdom has
 *  no layout, no `innerText` and no `checkVisibility`, which is all this is about. */
import { type Browser, expect, type Page, test } from '@playwright/test'

import { actEngineSource } from '../../src/lib/preview-act/act-in-page'
import { type PageTextPart, pageTextSource } from '../../src/lib/preview-act/page-text'

import { launchCoreChromium } from './harness'

const SECRET = 'tr0ub4dor3'

const LOGIN =
  '<form><label>Email <input name="email" type="email"></label><label for="pw">Password</label>' +
  `<input id="pw" name="password" type="password" value="${SECRET}"><input type="hidden" name="csrf" value="abc123">` +
  '<select name="lang"><option>English</option><option>Dutch</option></select><button>Sign in</button></form>'

/** Protected words in the middle of a sentence, and a label that repeats what its password field holds. */
const GUARDED =
  `<p>Your code: <b data-secret>${SECRET}</b> expires soon.</p>` +
  `<label for="pw2">${SECRET}</label><input id="pw2" type="password" value="${SECRET}">`

const GONE =
  '<p style="display:none">GONE one</p><p hidden>GONE two</p><p style="visibility:hidden">GONE three</p>' +
  '<div style="content-visibility:hidden">GONE four<p>GONE five</p></div>' +
  '<div style="display:none"><div style="display:contents">GONE six<p>GONE seven</p></div></div>' +
  '<div style="content-visibility:hidden"><div style="display:contents">GONE eight</div></div>' +
  '<div style="visibility:hidden"><div style="display:contents">GONE nine</div></div>' +
  '<details>GONE ten<summary>More help</summary><div style="display:contents">GONE eleven<p>GONE twelve</p></div></details>'

/** Every shape is given the form and must keep showing everything around it. */
const SHAPES: [string, (form: string) => string][] = [
  ['plain', form => `<h1>Garden shop</h1><p>Spring  sale:\n 20 <i>percent</i> off.</p>${form}<footer>Open daily<br>9 to 5</footer>`],
  [
    'SvelteKit',
    form => `<div style="display: contents"><header><h1>Garden shop</h1></header><main><p>Spring sale</p>${form}</main></div>`
  ],
  ['React root', form => `<div id="root"><div class="App"><h1>Garden shop</h1><span>One</span> <span>Two</span>${form}</div></div>`],
  [
    'Next.js',
    form =>
      `<div id="__next"><div style="display:contents"><nav><a href="/">Home</a><a href="/b">Blog</a></nav></div><main>${form}</main></div>` +
      '<script id="__NEXT_DATA__" type="application/json">{"a":1}</script><next-route-announcer></next-route-announcer>'
  ],
  [
    'table',
    form =>
      '<table><thead><tr><th>Order</th><th>Ships</th></tr></thead><tbody><tr><td>1182</td><td>Monday</td></tr>' +
      `<tr><td>1183</td><td>${form}</td></tr></tbody></table>`
  ],
  ['list', form => `<ul><li>Pots</li><li>Seeds <ul><li>Basil</li></ul></li><li>${form}</li></ul><ol><li>First</li></ol>`],
  ['details', form => `<details open><summary>Account</summary>Words of its own ${form}</details><details><summary>Closed</summary>Later</details>`],
  ['dialog', form => `<p>Behind</p><dialog open><h2>Welcome back</h2>${form}</dialog><dialog>Not open</dialog>`],
  [
    'slots',
    form =>
      `<shop-card><h2 slot="title">Card title</h2>${form}</shop-card><script>document.querySelector('shop-card')` +
      ".attachShadow({mode:'open'}).innerHTML='<slot name=title></slot><div><slot></slot></div>'</script>"
  ],
  [
    'sticky header',
    form =>
      '<header style="position:sticky;top:0;text-transform:uppercase">Garden shop <a href="/">Home</a></header>' +
      `<main style="display:flex"><aside>Offers</aside><section>${form}<pre>a\n  b</pre></section></main>`
  ]
]

let browser: Browser
let page: Page

test.beforeAll(async () => {
  browser = await launchCoreChromium()
  page = await browser.newPage()
})

test.afterAll(() => browser?.close())

async function read(html: string) {
  await page.setContent(`<!doctype html><title>Shape</title><body>${html}</body>`)

  // What a page read answered before frames and components were part of it.
  const plain = await page.evaluate(() => document.body.innerText)
  const parts = (await page.evaluate(pageTextSource())) as PageTextPart[]

  return { parts, plain, text: String(parts[0] ?? '') }
}

/** Blank lines and spaces next to taken-out words may close up; words, their order and their lines may not change. */
const lines = (text: string) =>
  text
    .split(SECRET)
    .join('')
    .split('\n')
    .map(line => line.replace(/ +/g, ' ').trim())
    .filter(Boolean)

for (const [name, shape] of SHAPES) {
  test(`${name}: a page with a login form reads word for word as the browser shows it`, async () => {
    for (const html of [shape(LOGIN), shape(LOGIN + GONE), `<div style="display:contents">${shape(LOGIN)}</div>`]) {
      const { parts, plain, text } = await read(html)

      expect(text).toBe(plain)
      expect(text).toContain('Sign in')
      expect(parts).toHaveLength(1)
    }
  })

  test(`${name}: only the protected words are missing when the page shows some`, async () => {
    for (const html of [shape(LOGIN + GUARDED), shape(GUARDED + GONE + LOGIN), `<div style="display:contents">${shape(LOGIN + GUARDED)}</div>`]) {
      const { parts, plain, text } = await read(html)

      expect(plain).toContain(SECRET)
      expect(JSON.stringify(parts)).not.toContain(SECRET)
      expect(text).not.toContain('GONE')
      expect(lines(text)).toEqual(lines(plain))
    }
  })
}

test('components and frames read the same inside something without a box', async () => {
  const inner = `<div style="display:contents">Loose words <p>In a wrapper</p>${GUARDED}</div>${GONE}`
  const parts = (
    await read(
      '<div style="display:contents"><shop-form style="display:contents"></shop-form><iframe></iframe></div><script>' +
        `const html = ${JSON.stringify(inner)};document.querySelector('shop-form').attachShadow({mode:'open'}).innerHTML = html;` +
        "document.querySelector('iframe').contentDocument.body.innerHTML = html</script>"
    )
  ).parts

  expect(parts).toHaveLength(2)

  for (const part of parts) {
    expect(part).toMatch(/Loose words\s+In a wrapper\s+Your code: +expires soon\./)
    expect(part).not.toMatch(new RegExp(`GONE|${SECRET}`))
  }
})

test('controls without a box are judged, aimed at and picked by what is in them', async () => {
  const bare = 'style="display:contents"'

  await page.setContent(
    `<body style="margin:0"><button class="pick" ${bare}><i style="display:none">Off</i></button>` +
      `<div ${bare}><button class="pick">Boxed</button></div><a href="#a" ${bare}><div style="height:40px">Card link</div></a>` +
      `<button id="bare" ${bare}>Just words</button><div ${bare}><div style="cursor:pointer;width:90px">Click-only</div></div>` +
      `<div style="cursor:pointer;display:contents"><div style="width:90px">Bare click-only</div></div>` +
      `<div style="display:none"><a href="#b" ${bare}><b>GONE</b></a></div><div style="opacity:0"><a href="#c" ${bare}>GONE</a></div>` +
      `<div style="height:3000px"></div><a href="#d" id="low" ${bare}><b>Low link</b></a><div ${bare}><div style="height:900px"></div></div></body>`
  )

  const told = await page.evaluate(source => {
    const act = (0, eval)(source)
    const holder = {}
    const seen = act(document, holder, { kind: 'elements' })
    const hits = ['.pick', '#bare', '#low'].map(selector => {
      const { point } = act(document, holder, { kind: 'locate', selector })

      return document.elementFromPoint(point.x, point.y)?.textContent
    })

    return { hits, labels: seen.elements.map((entry: { label: string }) => entry.label) }
  }, actEngineSource())

  expect(told.labels).toEqual(['Boxed', 'Card link', 'Just words', 'Low link', 'Click-only', 'Bare click-only'])
  expect(told.hits).toEqual(['Boxed', 'Just words', 'Low link'])
})

/** Put `shadow` into every `<x-box>` and let the engine and the reader answer. */
async function told(light: string, shadow: string) {
  await page.setContent(`<!doctype html><title>Slots</title><body><p>Around</p>${light}</body>`)

  return page.evaluate(
    ([html, engine, reader]) => {
      document.querySelectorAll('x-box').forEach(host => (host.attachShadow({ mode: 'open' }).innerHTML = html))

      for (const frame of document.querySelectorAll('iframe')) {
        frame.contentDocument!.body.innerHTML = frame.dataset.words || ''
      }

      const seen = (0, eval)(engine)(document, {}, { kind: 'elements' })

      return {
        labels: seen.elements.map((entry: { label: string }) => entry.label) as string[],
        // `chosen` is what picking an unknown option answers, which quotes the options there are.
        said: JSON.stringify([
          seen,
          (0, eval)(reader),
          ...Array.from(document.querySelectorAll('x-box > select'), () =>
            (0, eval)(engine)(document, {}, { kind: 'type', selector: 'select', text: 'nope' })
          )
        ])
      }
    },
    [shadow, actEngineSource(), pageTextSource()]
  )
}

const PUT_IN: [string, string][] = [
  ['bare text', SECRET],
  ['span', `<span>${SECRET}</span>`],
  ['button', `<button>${SECRET}</button>`],
  ['button value', `<button value="${SECRET}">Go</button>`],
  ['input', `<input value="${SECRET}">`],
  ['textarea', `<textarea>${SECRET}</textarea>`],
  ['select', `<select><option>${SECRET}</option><option>${SECRET}2</option></select>`],
  ['hand cursor', `<div style="cursor:pointer">${SECRET}</div>`],
  ['frame', `<iframe data-words="<p>${SECRET}</p><button>${SECRET}</button>"></iframe>`],
  ['two halves', `<b>${SECRET.slice(0, 5)}</b><i>${SECRET.slice(5)}</i>`]
]

for (const [name, light] of PUT_IN) {
  test(`${name} put into a component's protected slot stays out of everything the agent gets`, async () => {
    for (const slot of ['<div data-secret><slot></slot></div>', '<slot data-secret></slot>', '<div autocomplete="one-time-code"><p><slot></slot></p></div>']) {
      const { said } = await told(`<x-box>${light}</x-box>`, slot)

      expect(said).toContain('Around')
      expect(said).not.toContain(SECRET.slice(0, 5))
      expect(said).not.toContain(SECRET.slice(5))
    }

    // The same words in an ordinary slot are there to be read.
    if (!light.includes('value=')) {
      expect((await told(`<x-box>${light}</x-box>`, '<div><slot></slot></div>')).said).toContain(SECRET.slice(0, 5))
    }
  })
}

test('a component inside a protected slot is not entered', async () => {
  const { said } = await told(`<x-box><x-box></x-box></x-box>`, `<div data-secret><slot></slot><p>${SECRET}</p></div>`)

  expect(said).not.toContain(SECRET)
})

for (const [name, light, shadow] of [
  ['a hint component', '<input type="password" aria-describedby="h" value="PW"><x-box id="h"></x-box>', '<p>You typed PW</p>'],
  ['a hint around a component', '<input type="password" aria-describedby="h" value="PW"><div id="h"><x-box></x-box></div>', '<b>PW1</b><i>PW2</i>'],
  ['a label put into a slot', '<x-box>PW</x-box>', '<label for="pw"><slot></slot></label><input id="pw" type="password" value="PW">'],
  ['a label around the slot of its field', '<x-box><input type="password" value="PW"></x-box>', '<label>Now PW <slot></slot></label>'],
  ['a frame in the label', '<label for="p">Secret <iframe data-words="<p>PW</p>"></iframe></label><input id="p" type="password" value="PW">', '']
] as const) {
  test(`${name} that repeats a typed password is not read out`, async () => {
    const fill = (html: string) =>
      html.replaceAll('PW1', SECRET.slice(0, 5)).replaceAll('PW2', SECRET.slice(5)).replaceAll('PW', SECRET)
    const { said } = await told(fill(light), fill(shadow))

    expect(said).toContain('Around')
    expect(said).not.toContain(SECRET)
    expect(said).not.toContain(SECRET.slice(5))
  })
}

test('controls that get their words through a slot are listed once, by those words', async () => {
  const button = '<style>button{color:red}</style><button><slot>Fallback</slot></button>'

  expect((await told('<x-box>Save</x-box><x-box></x-box>', button)).labels).toEqual(['Save', 'Fallback'])
  expect((await told('<x-box style="cursor:pointer"><b style="cursor:pointer">Save</b></x-box>', button)).labels).toEqual(['Save'])
  expect((await told('<x-box><input></x-box>', '<label>Full name <slot></slot></label>')).labels).toEqual(['Full name'])
})

test('a control put into an inert or aria-hidden wrapper is not offered', async () => {
  for (const attr of ['inert', 'aria-hidden="true"']) {
    expect((await told('<x-box><button>Off</button></x-box>', `<div ${attr}><slot></slot></div>`)).labels).toEqual([])
  }
})
