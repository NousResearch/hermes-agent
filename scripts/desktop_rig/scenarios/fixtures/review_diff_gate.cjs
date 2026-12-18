// Rig-only Electron main-process fixture (loaded with NODE_OPTIONS=--require by the rig when
// DESKTOP_RIG_ELECTRON_REQUIRE names this file). It wraps the real `hermes:git:review:diff`
// IPC handler so a scenario can make one file's review read fail or wait, from outside the
// app: the renderer, its stores and its bridge stay exactly as shipped.
//
// Control: <DESKTOP_RIG_FIXTURE_DIR>/ctl.json = {"reject": [path...], "hold": [path...]}, read
// on every call. A rejected read throws (the IPC promise rejects in the renderer); a held read
// waits until its path leaves "hold", then runs the real handler (a real `git diff`). Every
// call is appended to calls.jsonl so the scenario can prove the read was in flight.
'use strict'

const CHANNEL = 'hermes:git:review:diff'

// `electron` is not resolvable while --require preloads run and the app's main bundle is ESM,
// so wait for the app to register its handler, then swap in a wrapper around that same handler.
if (process.env.DESKTOP_RIG_FIXTURE_DIR) {
  const timer = setInterval(() => {
    let ipcMain

    try {
      ipcMain = require('electron').ipcMain
    } catch {
      return
    }

    const real = ipcMain && ipcMain._invokeHandlers && ipcMain._invokeHandlers.get(CHANNEL)

    if (!real) {
      return
    }

    clearInterval(timer)
    ipcMain.removeHandler(CHANNEL)
    ipcMain.handle(CHANNEL, gated(real))
    log(null, 'installed')
  }, 25)

  timer.unref()
}

function control() {
  const fs = require('node:fs')
  const path = require('node:path')

  try {
    return JSON.parse(fs.readFileSync(path.join(process.env.DESKTOP_RIG_FIXTURE_DIR, 'ctl.json'), 'utf8'))
  } catch {
    return {}
  }
}

function log(file, action) {
  const fs = require('node:fs')
  const path = require('node:path')
  const dir = process.env.DESKTOP_RIG_FIXTURE_DIR

  fs.mkdirSync(dir, { recursive: true })
  fs.appendFileSync(path.join(dir, 'calls.jsonl'), JSON.stringify({ t: Date.now(), file, action }) + '\n')
}

function gated(handler) {
  return async (event, ...args) => {
    const file = args[1]

    if ((control().reject || []).includes(file)) {
      log(file, 'reject')
      throw new Error('rig fixture: review diff read rejected')
    }

    if ((control().hold || []).includes(file)) {
      log(file, 'held')

      while ((control().hold || []).includes(file)) {
        await new Promise(resolve => setTimeout(resolve, 100))
      }

      log(file, 'released')
    } else {
      log(file, 'pass')
    }

    return handler(event, ...args)
  }
}
