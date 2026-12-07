import assert from 'node:assert/strict'
import fs from 'node:fs'
import { JSDOM } from 'jsdom'
import { afterEach, test, vi } from 'vitest'

// Execute the shipped page, including its inline script, rather than matching
// source strings or testing a second implementation of the progress client.
const html = fs.readFileSync(new URL('../../../scripts/desktop-update/ui.html', import.meta.url), 'utf8')
const windows = []

function openPage(fetch, { reducedMotion = false } = {}) {
  vi.useFakeTimers()
  const dom = new JSDOM(html, {
    url: 'http://127.0.0.1:12345/',
    runScripts: 'dangerously',
    beforeParse(window) {
      window.fetch = fetch
      window.AbortController = AbortController
      window.setTimeout = setTimeout
      window.clearTimeout = clearTimeout
      window.requestAnimationFrame = () => 1
      window.cancelAnimationFrame = () => {}
      window.matchMedia = query => ({ matches: reducedMotion && query.includes('prefers-reduced-motion'), media: query })
      // jsdom has no media pipeline: record what the page asks of the element.
      window.HTMLMediaElement.prototype.play = vi.fn(() => Promise.resolve())
      window.HTMLMediaElement.prototype.pause = vi.fn()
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
  assert.deepEqual(requests, ['/progress', `/ack/${receipt}`])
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

const running = () => vi.fn(async () => ({ ok: true, json: async () => ({ status: 'running', message: 'Building Desktop' }) }))

test('plays a supplied clip silently on a loop, and only shows it once it has data', () => {
  const document = openPage(running())
  const clip = document.getElementById('clip')
  const video = clip.querySelector('video')

  assert.equal(video.getAttribute('src'), '/updating.webm')
  assert.ok(video.autoplay && video.loop && video.muted && video.playsInline)
  assert.equal(video.hasAttribute('controls'), false)
  assert.equal(clip.hidden, true)

  video.dispatchEvent(new document.defaultView.Event('loadeddata'))
  assert.equal(clip.hidden, false)
})

test('tries the MP4 when the WebM will not play, then keeps the plain card', async () => {
  const document = openPage(running())
  const video = document.querySelector('#clip video')
  video.dispatchEvent(new document.defaultView.Event('error'))
  assert.equal(video.getAttribute('src'), '/updating.mp4')
  video.dispatchEvent(new document.defaultView.Event('error'))
  await vi.advanceTimersByTimeAsync(1000)

  assert.equal(document.getElementById('clip'), null)
  assert.equal(document.getElementById('title').textContent, 'Updating Hermes')
  assert.equal(document.getElementById('line').textContent, 'Building Desktop')
})

test('under reduced motion shows a poster and plays only when clicked', () => {
  const document = openPage(running(), { reducedMotion: true })
  const clip = document.getElementById('clip')
  const video = clip.querySelector('video')
  const play = document.defaultView.HTMLMediaElement.prototype.play

  assert.equal(video.autoplay, false)
  assert.equal(video.getAttribute('poster'), '/updating-poster.jpg')
  assert.equal(video.getAttribute('preload'), 'none')
  assert.equal(play.mock.calls.length, 0)

  clip.click()
  assert.equal(play.mock.calls.length, 1)
})

test.each(['done', 'error'])('stops and hides the clip once the update is %s', async status => {
  const fetch = vi.fn(async () => ({ ok: true, json: async () => ({ status }) }))
  const document = openPage(fetch)
  await vi.advanceTimersByTimeAsync(1000)

  assert.equal(document.defaultView.getComputedStyle(document.getElementById('clip')).display, 'none')
  assert.ok(document.defaultView.HTMLMediaElement.prototype.pause.mock.calls.length > 0)
})
