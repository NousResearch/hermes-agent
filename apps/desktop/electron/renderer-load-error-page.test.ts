import assert from 'node:assert/strict'

import { test } from 'vitest'

import { buildRendererLoadErrorPage, loadRendererLoadErrorPage } from './renderer-load-error-page'

test('error page names the failure and carries a Reload button', () => {
  const html = buildRendererLoadErrorPage({
    errorCode: -6,
    errorDescription: 'The desktop renderer bundle is incomplete after the last update (2 missing file(s)).',
    missingAssets: ['assets/app-C0ffee.js', 'assets/shiki-block-DeadBeef.js'],
    repairHint: 'hermes desktop --force-build'
  })

  assert.match(html, /incomplete after the last update \(2 missing file\(s\)\)/)
  assert.match(html, /-6/)
  assert.match(html, /assets\/app-C0ffee\.js/)
  assert.match(html, /assets\/shiki-block-DeadBeef\.js/)
  assert.match(html, /hermes desktop --force-build/)
  assert.match(html, /location\.reload\(\)/)
})

test('error page reload button targets the real renderer URL when provided', () => {
  const html = buildRendererLoadErrorPage({
    errorDescription: 'load failed',
    reloadUrl: 'file:///C:/Hermes%20Agent/dist/index.html'
  })

  // A data: page cannot recover with location.reload() (it would re-render
  // the error page) — the button must navigate back to the app URL.
  assert.match(html, /location\.replace\("file:\/\/\/C:\/Hermes%20Agent\/dist\/index\.html"\)/)
  assert.doesNotMatch(html, /location\.reload\(\)/)
})

test('error page says where the replaced version is, and how to get past its newer-version notice', () => {
  const html = buildRendererLoadErrorPage({ previousAppImage: '/home/u/Apps/Hermes <b>-previous.AppImage' })

  assert.match(html, /The version you had is still at <code>\/home\/u\/Apps\/Hermes &lt;b&gt;-previous\.AppImage<\/code>/)
  assert.match(html, /quit Hermes and open that file\. To quit, choose <b>Quit Hermes<\/b> in its tray menu, or press Alt\+F4 if it has no tray icon/)
  assert.match(html, /Continue without changing links/)
  assert.doesNotMatch(buildRendererLoadErrorPage(), /The version you had/)
})

test('error page escapes HTML in failure details', () => {
  const html = buildRendererLoadErrorPage({
    errorDescription: '<script>alert("pwned")</script>',
    url: 'file:///C:/x/index.html?<b>',
    missingAssets: ['assets/<img src=x onerror=alert(1)>.js']
  })

  assert.doesNotMatch(html, /<script>alert\("pwned"\)<\/script>/)
  assert.match(html, /&lt;script&gt;alert/)
})

test('reloadUrl cannot break out of the inline script block', () => {
  // JSON.stringify alone does not escape '<' — a reloadUrl containing a
  // script-tag sequence would otherwise terminate the inline <script>
  // element and inject markup/script into the error page.
  const html = buildRendererLoadErrorPage({
    errorDescription: 'load failed',
    reloadUrl: 'file:///C:/x/index.html</script><script>alert("pwned")</script>'
  })

  assert.doesNotMatch(html, /<\/script><script>/)
  assert.doesNotMatch(html, /alert\("pwned"\)/)
  // The payload is preserved as inert \u003c escapes inside the JS string.
  assert.match(html, /\\u003c\/script/)
  assert.match(html, /\\u003cscript\\u003ealert/)
})

test('loadRendererLoadErrorPage loads a data: URL and swallows loadURL rejections', async () => {
  const loads: string[] = []

  const win = {
    loadURL: async (url: string) => {
      loads.push(url)
    }
  }

  await loadRendererLoadErrorPage(win, { errorCode: -6, errorDescription: 'torn bundle' })

  assert.equal(loads.length, 1)
  assert.ok(loads[0].startsWith('data:text/html;charset=utf-8,'))
  assert.ok(decodeURIComponent(loads[0]).includes('torn bundle'))

  // A rejected loadURL must not become an unhandled rejection — the white
  // screen is strictly better than a crashed recovery path.
  const rejectingWin = {
    loadURL: async () => {
      throw new Error('boom')
    }
  }

  await assert.doesNotReject(() => loadRendererLoadErrorPage(rejectingWin))
})

test('the Reload button reloads the renderer through the main process, again after a failed reload', async () => {
  // Chromium blocks a data: page's navigation to file: ("Not allowed to load local resource"), so the
  // page's own location.replace never leaves it on a packaged install. Run the page's real click
  // handler against a document whose navigation is refused and feed its title changes to the window.
  const reloadUrl = 'file:///C:/Hermes%20Agent/dist/index.html'
  const loads: string[] = []
  const titleListeners: ((event: { preventDefault: () => void }, title: string) => void)[] = []

  const win = {
    loadURL: async (url: string) => {
      loads.push(url)
    },
    webContents: {
      on: (_event: 'page-title-updated', listener: (typeof titleListeners)[number]) => titleListeners.push(listener)
    }
  }

  await loadRendererLoadErrorPage(win, { title: 'Hermes desktop UI was terminated', reloadUrl })
  await loadRendererLoadErrorPage(win, { title: 'Hermes desktop UI was terminated', reloadUrl })
  const html = decodeURIComponent(loads[0].slice('data:text/html;charset=utf-8,'.length))
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)![1]
  let click = () => {}
  const document = {
    title: '',
    getElementById: () => ({ addEventListener: (_type: string, fn: () => void) => (click = fn) })
  }
  new Function('document', 'location', script)(document, { replace: () => undefined, reload: () => undefined })

  for (let attempt = 1; attempt <= 2; attempt += 1) {
    let prevented = false
    click()
    titleListeners.forEach(listener => listener({ preventDefault: () => (prevented = true) }, document.title))
    assert.equal(prevented, true)
    assert.deepEqual(loads.slice(2), Array(attempt).fill(reloadUrl))
  }
})

test('a terminated-UI page never recommends a rebuild; a broken-install page names its repair', () => {
  const terminated = buildRendererLoadErrorPage({
    title: 'Hermes desktop UI was terminated',
    errorDescription: 'The desktop UI process was terminated unexpectedly (reason: oom).'
  })

  assert.doesNotMatch(terminated, /--force-build/)
  assert.match(terminated, /restart the app/)
  assert.match(
    buildRendererLoadErrorPage({ repairHint: 'hermes desktop --force-build' }),
    /hermes desktop --force-build/
  )
})

test('the crash page offers only the restarts it was given, and only the page itself can trigger them', async () => {
  const fired: string[] = []
  let url = ''
  let onTitle = (_event: { preventDefault: () => void }, _title: string) => {}

  const win = {
    loadURL: async (next: string) => void (url = next),
    webContents: { getURL: () => url, on: (_event: 'page-title-updated', listener: typeof onTitle) => (onTitle = listener) }
  }

  const ask = (title: string) => onTitle({ preventDefault: () => undefined }, title)
  const recovery = { restart: () => void fired.push('restart') }

  await loadRendererLoadErrorPage(win, { recovery })

  const html = decodeURIComponent(url)
  const titles = [...html.matchAll(/document\.title='([^']+)'\+Date\.now\(\)">([^<]+)</g)]
  assert.deepEqual(titles.map(match => match[2]), ['Restart Hermes'])

  // A button that was not offered does nothing; the offered one runs once.
  ask('hermes-recovery:software-rendering1')
  assert.deepEqual(fired, [])
  await loadRendererLoadErrorPage(win, { recovery })
  ask(`${titles[0][1]}1`)
  ask(`${titles[0][1]}2`)
  assert.deepEqual(fired, ['restart'])

  // Back in the real UI, a chat whose name becomes the window title cannot restart the app.
  await loadRendererLoadErrorPage(win, { recovery })
  url = 'file:///dist/index.html'
  ask(`${titles[0][1]}3`)
  assert.deepEqual(fired, ['restart'])
})
