// Offline renderer fixture for unread-bench.mjs. Deliberately no gateway, native services,
// user secrets or protocol registration. Load the actual production renderer and preload.
const { app, BrowserWindow, ipcMain, session } = require('electron')
const { writeFileSync } = require('node:fs')
const { join } = require('node:path')

const { UNREAD_DIST: dist, UNREAD_FIXTURE: home } = process.env
if (!dist || !home || home !== process.env.HOME) throw new Error('Use unread-bench.mjs')

app.setPath('userData', home)
app.commandLine.appendSwitch('disable-renderer-backgrounding')
app.commandLine.appendSwitch('disable-backgrounding-occluded-windows')
for (const topic of [
  'translucency:support',
  'hud:windowing',
  'feature-flags',
  'skin:local',
  'ui-preferences:snapshot'
]) {
  ipcMain.on('hermes:' + topic, event => {
    event.returnValue = null
  })
}

async function exercise() {
  const tiles = window.__HERMES_SESSION_TILES__
  if (!tiles?.seedSessions) throw new Error('Rebuild with VITE_PERF_PROBE=1')
  const samples = []
  const frames = () =>
    new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(performance.now()))))
  const button = () => document.querySelector('button[aria-label="Mark all as read"]')

  async function run(label, action, rows, unread = false) {
    await frames()
    const start = performance.now()
    action()
    const sync = performance.now() - start
    const elapsed = (await frames()) - start
    if (Boolean(button()) !== unread || !document.body.innerText.includes(rows[0].title)) {
      throw new Error(label + ' did not render the expected sidebar state')
    }
    const counts = JSON.parse(localStorage.getItem('hermes.desktop.sessionSeenCounts'))
    if (tiles.sessions().length !== rows.length || !rows.every(row => counts.default[row.id] === row.message_count)) {
      throw new Error(label + ' failed session or persisted read count checks')
    }
    const bytes = new TextEncoder().encode(JSON.stringify([tiles.sessions(), counts]))
    const hash = await crypto.subtle.digest('SHA-256', bytes)
    const digest = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('')
    samples.push({ label, sync, frames: elapsed, digest })
  }

  for (const n of [50, 300, 2000, 5000]) {
    const rows = Array.from({ length: n }, (_, i) => ({
      id: `sample-${n}-${i}`,
      title: `Example ${n} row ${i}`,
      source: 'gui',
      profile: 'default',
      model: 'hermes-4',
      message_count: 12,
      last_active: 1797346220 - i * 60,
      started_at: 1797346190 - i * 60,
      input_tokens: 1200,
      output_tokens: 800,
      is_active: false,
      ended_at: null,
      preview: 'Seeded row',
      cwd: '/example/project-' + (i % 7)
    }))
    await run('load-' + n, () => tiles.seedSessions(rows), rows)
    await run('repeat-' + n, () => tiles.seedSessions(rows.map(row => ({ ...row }))), rows)
    const some = rows.map((row, i) => ({ ...row, message_count: row.message_count + (i % 10 === 0 ? 1 : 0) }))
    tiles.seedSessions(some)
    await run('mark-tenth-' + n, () => button().click(), some)

    const updated = some.map(row => ({ ...row, message_count: row.message_count + 1 }))
    tiles.seedSessions(updated)
    await run('refresh-unread-' + n, () => tiles.seedSessions(updated.slice()), some, true)
    await run('mark-all-' + n, () => button().click(), updated)

    if (n === 2000) {
      const older = rows.slice(-50).map(row => ({ ...row, id: 'older-' + row.id, last_active: row.last_active - 3000 }))
      const page = updated.concat(older)
      await run('append-50-to-2000', () => tiles.seedSessions(page), page)
    }
  }
  return samples
}

async function main() {
  await app.whenReady()
  app.dock?.hide()
  session.defaultSession.webRequest.onBeforeRequest(
    { urls: ['http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*'] },
    (_request, done) => done({ cancel: true })
  )
  const win = new BrowserWindow({
    width: 1220,
    height: 800,
    show: false,
    webPreferences: {
      preload: join(dist, 'electron-preload.js'),
      backgroundThrottling: false,
      contextIsolation: true,
      sandbox: true
    }
  })
  await win.loadFile(join(dist, 'index.html'))
  const samples = await win.webContents.executeJavaScript(`(async () => {
    for (let i = 0; i < 100 && !window.__PERF_DRIVE__; i++) await new Promise(r => setTimeout(r, 30))
    await new Promise(r => setTimeout(r, 700))
    return (${exercise.toString()})()
  })()`)
  writeFileSync(join(home, 'results.json'), JSON.stringify({ electron: process.versions.electron, samples }))
}

main().then(
  () => app.exit(),
  error => {
    console.error(error)
    app.exit(1)
  }
)
