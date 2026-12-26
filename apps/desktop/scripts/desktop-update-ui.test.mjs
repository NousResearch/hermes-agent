import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
import { JSDOM } from 'jsdom'
import { afterEach, test, vi } from 'vitest'

// Execute the shipped page, including its inline script, rather than matching
// source strings or testing a second implementation of the progress client.
const html = fs.readFileSync(new URL('../../../scripts/desktop-update/ui.html', import.meta.url), 'utf8')
const windows = []

test.each([false, true])('panel resolves its page with explicit path: %s', explicit => {
  const script = fs.readFileSync(new URL('../../../scripts/desktop-update/update-panel.js', import.meta.url), 'utf8')
  const args = ['/tmp/status']
  if (explicit) args.push('/other/ui.html')
  const reachedPage = new Error('stop before window creation')
  let page
  const context = {
    ObjC: { import() {}, deepUnwrap: value => value },
    $: {
      NSApplication: { sharedApplication: { setActivationPolicy() {} } },
      NSProcessInfo: { processInfo: { arguments: ['/usr/bin/osascript', '-l', 'JavaScript', '/app dir/update-panel.js', ...args] } },
      NSURL: { fileURLWithPath(path) { page = path; throw reachedPage } }
    }
  }
  vm.runInNewContext(script, context)
  assert.throws(() => context.run(args), error => error === reachedPage)
  assert.equal(page, explicit ? '/other/ui.html' : '/app dir/ui.html')
})

function openPage(fetch, copy) {
  vi.useFakeTimers()
  const page = copy ? html.replace('<!-- windows-update-ui-copy -->', JSON.stringify(copy)) : html
  const dom = new JSDOM(page, {
    url: 'http://127.0.0.1:12345/',
    runScripts: 'dangerously',
    beforeParse(window) {
      window.fetch = fetch
      window.AbortController = AbortController
      window.setTimeout = setTimeout
      window.clearTimeout = clearTimeout
      window.requestAnimationFrame = () => 1
      window.cancelAnimationFrame = () => {}
    }
  })
  windows.push(dom.window)
  return dom.window.document
}

afterEach(() => {
  windows.splice(0).forEach(window => window.close())
  vi.useRealTimers()
})

test.each(['done', 'manual', 'error'])('renders %s before acknowledging terminal delivery', async status => {
  let document
  const requests = []
  const receipt = '550e8400-e29b-41d4-a716-446655440000'
  const fetch = vi.fn(async (url, options) => {
    requests.push(url)
    if (url.startsWith('/ack/')) {
      assert.equal(options.method, 'POST')
      assert.equal(document.body.className, status === 'error' ? 'error' : 'done')
      assert.notEqual(document.getElementById('title').textContent, 'Updating Hermes')
      return { ok: true }
    }
    return { ok: true, json: async () => ({ status, receipt, message: 'The updater result' }) }
  })
  document = openPage(fetch)
  await vi.advanceTimersByTimeAsync(1000)
  assert.equal(document.body.className, status === 'error' ? 'error' : 'done')
  assert.notEqual(document.getElementById('title').textContent, 'Updating Hermes')
  assert.equal(document.getElementById('loader').getAttribute('aria-hidden'), 'true')
  if (status === 'error') assert.equal(document.defaultView.getComputedStyle(document.querySelector('canvas')).display, 'none')
  assert.deepEqual(requests, ['/progress', `/ack/${receipt}`])
  if (status === 'done') {
    await vi.advanceTimersByTimeAsync(2000)
    assert.equal(document.body.hasAttribute('data-relaunch'), false)
    assert.match(document.getElementById('line').textContent, /You can close this window/)
  }
})

test.each(['disconnect', 'hung', 'hung-body', 'http', 'invalid'])('bounds %s progress failures without inventing an update outcome', async failure => {
  let attempts = 0
  const fetch = vi.fn((_url, options) => {
    attempts++
    if (attempts === 1) {
      return Promise.resolve({ ok: true, json: async () => ({ status: 'running', message: 'Installing dependencies' }) })
    }
    if (failure === 'hung' || failure === 'hung-body') {
      const pending = () => new Promise((_resolve, reject) => {
        options.signal?.addEventListener('abort', () => reject(new Error('timeout')), { once: true })
      })
      return failure === 'hung' ? pending() : Promise.resolve({ ok: true, json: pending })
    }
    if (failure === 'http') return Promise.resolve({ ok: false })
    if (failure === 'invalid') return Promise.resolve({ ok: true, json: async () => ({}) })
    return Promise.reject(new Error('connection refused'))
  })
  const document = openPage(fetch)
  await vi.advanceTimersByTimeAsync(20_000)
  assert.equal(document.body.className, 'disconnected')
  assert.ok(attempts <= 4, `unbounded retry loop: ${attempts}`)
})

test.each(['legacy', 'transient', 'ack-failure'])('preserves terminal truth with %s servers', async mode => {
  let attempts = 0
  const fetch = vi.fn(async url => {
    if (url.startsWith('/ack/')) throw new Error('server already stopped')
    if (++attempts === 1 && mode === 'transient') throw new Error('temporary disconnect')
    return { ok: true, json: async () => ({ status: 'done', ...(mode === 'ack-failure' ? { receipt: 'test-receipt' } : {}) }) }
  })
  const document = openPage(fetch)
  await vi.advanceTimersByTimeAsync(20_000)
  assert.equal(document.body.className, 'done')
})

test('continues displaying a healthy long update while progress remains reachable', async () => {
  const fetch = vi.fn(async () => ({ ok: true, json: async () => ({ status: 'running', message: 'Building Desktop' }) }))
  const document = openPage(fetch)
  await vi.advanceTimersByTimeAsync(60_000)
  assert.equal(document.body.className, '')
  assert.equal(document.getElementById('line').textContent, 'Building Desktop')
})

test('keeps the Windows hand-off copy through the running and relaunch states', async () => {
  const translations = JSON.parse(
    fs.readFileSync(new URL('../../../scripts/desktop-update/windows-ui.json', import.meta.url), 'utf8')
  ).ru
  const message = translations.stages['Building the desktop app']
  const fetch = vi.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ status: 'running', message, elapsed_seconds: 659 }) })
    .mockResolvedValueOnce({ ok: true, json: async () => ({ status: 'done' }) })
  const document = openPage(fetch, { locale: 'ru', labels: translations.labels })
  const title = document.getElementById('title')
  const line = document.getElementById('line')
  await vi.advanceTimersByTimeAsync(0)
  assert.equal(document.documentElement.lang, 'ru')
  assert.equal(title.textContent, 'Обновление Hermes')
  assert.equal(line.textContent, `${message}\nПрошло 10 мин 59 с`)

  await vi.advanceTimersByTimeAsync(400)
  assert.equal(document.body.hasAttribute('data-relaunch'), true)
  assert.equal(title.textContent, 'Обновление завершено')
  assert.equal(line.textContent, 'Запускаем Hermes…')

  await vi.advanceTimersByTimeAsync(2000)
  assert.equal(document.body.hasAttribute('data-relaunch'), false)
  assert.equal(line.textContent, 'Запускаем Hermes…\nЭто окно можно закрыть.')
})
