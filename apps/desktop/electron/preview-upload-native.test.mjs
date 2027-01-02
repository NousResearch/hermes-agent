import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { registerHooks } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { app, BrowserWindow, session } from 'electron'

// See preview-activity-native.test.mjs: the modules under test import extensionless siblings.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (/^\.\.?\//.test(specifier) && !/\.[cm]?[jt]s$/.test(specifier)) {
      try {
        return nextResolve(`${specifier}.ts`, context)
      } catch {
        // Not a sibling .ts module: resolve the specifier as written.
      }
    }

    return nextResolve(specifier, context)
  }
})

// Real Electron, and a window that is never shown: an upload may need neither focus nor the screen.
const dir = mkdtempSync(join(tmpdir(), 'hermes-preview-upload-'))
app.setPath('userData', dir)
app.setPath('sessionData', dir)
app.dock?.hide()

const watchdog = setTimeout(() => {
  console.error('Native preview upload fixture exceeded 60 seconds')
  app.exit(1)
}, 60_000)

const PAGE = `<!doctype html><title>Upload</title>
<input id="one" type="file">
<input id="many" type="file" multiple>
<input id="behind" type="file" multiple hidden>
<button id="button" onclick="document.getElementById('behind').click()">Upload</button>
<label id="label" for="one">Choose</label>
<button id="picker" onclick="showOpenFilePicker().catch(() => {})">Open</button>
<button id="nothing">Nothing</button>
<iframe id="same" srcdoc="<input id='framed' type='file'>"></iframe>
<script>
  window.got = []
  const note = event => window.got.push({
    id: event.target.id, files: [...event.target.files].map(file => file.name), trusted: event.isTrusted
  })
  document.addEventListener('change', note)
  document.getElementById('same').addEventListener('load', event =>
    event.target.contentDocument.addEventListener('change', note))
</script>`

const given = (name, content) => {
  const path = join(dir, name)
  writeFileSync(path, content)

  return { path, sha256: createHash('sha256').update(content).digest('hex') }
}

async function run() {
  const { applyPreviewGuestAttachPrefs } = await import('./preview-guest-throttle.ts')
  const { uploadIntoPreviewGuest } = await import('./preview-guest-upload.ts')
  const { actEngineSource } = await import('../src/lib/preview-act/act-in-page.ts')

  const server = createServer((_request, reply) => {
    reply.writeHead(200, { 'content-type': 'text/html' })
    reply.end(PAGE)
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const origin = `http://127.0.0.1:${server.address().port}`
  const window = new BrowserWindow({ show: false, webPreferences: { webviewTag: true } })

  try {
    window.webContents.on('will-attach-webview', (_e, webPreferences, params) => {
      applyPreviewGuestAttachPrefs(webPreferences, params.partition, '/preload.js', p => session.fromPartition(p))
    })
    const attached = once(window.webContents, 'did-attach-webview')
    await window.loadURL(
      'data:text/html,' + encodeURIComponent(`<webview partition="persist:hermes-preview" src="${origin}/"></webview>`)
    )
    const [, guest] = await attached

    if (!guest.getURL() || guest.isLoadingMainFrame()) {
      await once(guest, 'did-stop-loading')
    }

    const a = given('a.png', 'first')
    const b = given('b.png', 'second')

    const upload = async (selector, files, site = origin) => {
      const action = JSON.stringify({ kind: 'locate', selector })
      const located = await guest.executeJavaScript(
        `window.got = []; window.__hermesActHolder = {}; (${actEngineSource()})(document, __hermesActHolder, ${action})`
      )
      assert.equal(located.error, undefined)
      await guest.executeJavaScript('window.beforeUpload?.(); 0')
      const answer = await uploadIntoPreviewGuest(window.webContents, guest, { files, origin: site })
      const got = await guest.executeJavaScript('window.got')
      assert.equal(guest.debugger.isAttached(), false)
      assert.equal(BrowserWindow.getFocusedWindow(), null)
      assert.equal(window.isVisible(), false)

      return { ...answer, got }
    }

    const took = (id, ...files) => ({ got: [{ files, id, trusted: true }] })

    assert.deepEqual(await upload('#one', [a]), took('one', 'a.png'))
    assert.equal(await guest.executeJavaScript("document.getElementById('one').files[0].text()"), 'first')
    assert.deepEqual(await upload('#many', [b, a]), took('many', 'b.png', 'a.png'))
    assert.deepEqual(await upload('#button', [a, b]), took('behind', 'a.png', 'b.png'))
    assert.deepEqual(await upload('#label', [b]), took('one', 'b.png'))
    assert.deepEqual(await upload('#framed', [a]), took('framed', 'a.png'))

    const refused = async (pattern, ...args) => {
      const { error, got } = await upload(...args)
      assert.match(error, pattern)
      assert.deepEqual(got, [])
    }

    await refused(/one file at a time/, '#one', [a, b])
    await refused(/one file at a time/, '#label', [a, b])
    await refused(/no longer on/, '#one', [a], 'https://example.com')
    await refused(/changed after it was approved/, '#one', [{ ...a, sha256: b.sha256 }])
    await refused(/is not a file on the computer/, '#one', [{ ...a, path: join(dir, 'gone.png') }])
    await refused(/does not take files through a file field/, '#picker', [a])
    await refused(/did not ask for a file/, '#nothing', [a])
    await guest.executeJavaScript('window.beforeUpload = () => { window.__hermesActHolder = undefined }; 0')
    await refused(/no longer on the page/, '#one', [a])
    console.log('Native preview upload contracts passed')
  } finally {
    window.destroy()
    server.closeAllConnections()
    server.close()
  }
}

app
  .whenReady()
  .then(run)
  .then(() => {
    clearTimeout(watchdog)
    app.exit(0)
  })
  .catch(error => {
    console.error(error)
    app.exit(1)
  })
