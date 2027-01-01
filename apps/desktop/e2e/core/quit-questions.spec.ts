/**
 * Core: quitting or closing asks only about what would be lost, in Hermes's own dialog.
 *
 * A chat goes on running on its gateway after the app is gone, so it is no reason to ask. An unsaved file edit is.
 * The native box is left for a window that cannot show the question.
 */

import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import path from 'node:path'

import { type ElectronApplication, expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  sandboxProcesses,
  send,
  stopSandboxGateway,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { gate, type ScriptedProvider, startScriptedProvider } from './provider'

const SAVED = 'saved text\n'

interface Journey {
  /** What the native box was asked. It answers yes. */
  nativeQuestions: () => string[]
  open: () => Promise<{ app: ElectronApplication; hasExited: () => Promise<void>; page: Page }>
  provider: ScriptedProvider
  sandbox: CoreSandbox
}

async function journey(label: string, body: (journey: Journey) => Promise<void>) {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox(label)
  const asked = path.join(sandbox.root, 'native-questions')
  const launched: { closed: Promise<unknown>; electron: ReturnType<ElectronApplication['process']> }[] = []
  writeProviderHome(sandbox.hermesHome, provider.url)

  const open: Journey['open'] = async () => {
    const { app, page } = await launchCoreApp(coreAppEnv(sandbox, { HERMES_DESKTOP_SKIP_QUIT_CONFIRM: '0' }))
    const electron = app.process()
    launched.push({ closed: app.waitForEvent('close', { timeout: 0 }), electron })
    await app.evaluate(({ dialog }, file) => {
      const record = (args: unknown[]) => {
        const { message } = args.at(-1) as { message: string }
        process.getBuiltinModule('node:fs').appendFileSync(file, `${message}\n`)
      }

      dialog.showMessageBox = (async (...args: unknown[]) => {
        record(args)

        return { checkboxChecked: false, response: 1 }
      }) as typeof dialog.showMessageBox
      dialog.showMessageBoxSync = ((...args: unknown[]) => {
        record(args)

        return 1
      }) as typeof dialog.showMessageBoxSync
    }, asked)
    await waitForInteractive(app, page)

    return {
      app,
      hasExited: () =>
        expect
          .poll(() => electron.exitCode ?? electron.signalCode, { timeout: 30_000, message: 'Hermes has quit' })
          .toBe(0),
      page
    }
  }

  try {
    await body({
      nativeQuestions: () =>
        fs.existsSync(asked) ? fs.readFileSync(asked, 'utf8').trim().split('\n').filter(Boolean) : [],
      open,
      provider,
      sandbox
    })
  } finally {
    for (const { closed, electron } of launched) {
      electron.kill('SIGKILL')
      // Playwright's next test trips over a context that is still closing.
      await closed
    }

    stopSandboxGateway(sandbox, { interrupt: true })

    for (const proc of sandboxProcesses(sandbox)) {
      try {
        process.kill(proc.pid, 'SIGKILL')
      } catch {
        /* already gone */
      }
    }

    await provider.close()
    sandbox.cleanup()
  }
}

const quit = (app: ElectronApplication) => app.evaluate(({ app: hermes }) => void setImmediate(() => hermes.quit()))

const closeWindow = (app: ElectronApplication, page: Page) =>
  app
    .browserWindow(page)
    .then(window => window.evaluate((one: { close: () => void }) => void setImmediate(() => one.close())))

/** Ctrl or Cmd with `keyCode`, as the keyboard sends it: Playwright's own keys do not pass through main. */
const pressInMain = async (app: ElectronApplication, page: Page, keyCode: string) =>
  (await app.browserWindow(page)).evaluate(
    (window, { code, modifier }) =>
      window.webContents.sendInputEvent({ keyCode: code, modifiers: [modifier], type: 'keyDown' }),
    { code: keyCode, modifier: process.platform === 'darwin' ? ('meta' as const) : ('control' as const) }
  )

/** Has the agent link a file, opens it from the chat and types in it without saving. */
async function editFile({ provider, sandbox }: Journey, page: Page): Promise<string> {
  const file = path.join(sandbox.home, 'notes.md')
  const marker = `U1-${Math.random().toString(36).slice(2, 8).padEnd(6, 'q')}`
  fs.writeFileSync(file, SAVED)
  provider.script(marker, [{ text: [`Here it is:\n\n- [notes.md](${file})`] }])
  await send(page, `${marker} where are my notes?`, 'Enter', recordWebSockets(page))
  const edit = page.getByRole('button', { exact: true, name: 'Edit' })
  // The row is replaced when the reply settles, and a click just before that opens nothing. On a slow machine
  // a click that timed out can still have opened the file, and the button then says Hide.
  await expect(async () => {
    if (!(await edit.isVisible())) {
      await page.getByRole('button', { name: 'Open preview' }).first().click({ timeout: 2_000 })
    }

    await expect(edit).toBeVisible({ timeout: 5_000 })
  }).toPass()
  await edit.click()
  const editor = page.locator('.cm-content').first()
  await editor.click()
  await editor.pressSequentially('unsaved words ')

  return file
}

test('quitting mid-reply asks nothing, and the reply is there on the next launch', async () => {
  await journey('quit-mid-reply', async one => {
    const marker = `U1-${Math.random().toString(36).slice(2, 8).padEnd(6, 'q')}`
    const hold = gate()
    one.provider.script(marker, [{ holdAfterFirstChunk: hold, text: ['The first half', ' and the second half.'] }])

    const first = await one.open()
    await send(first.page, `${marker} take your time`, 'Enter', recordWebSockets(first.page))
    await one.provider.streamStarted(marker)
    await expect(first.page.getByText('The first half').filter({ visible: true }).first()).toBeVisible()
    await quit(first.app)
    await first.hasExited()
    expect(one.nativeQuestions()).toEqual([])

    hold.open()
    const second = await one.open()
    await second.page.getByText(marker).filter({ visible: true }).first().click()
    await expect(
      second.page.getByText('The first half and the second half.').filter({ visible: true }).first()
    ).toBeVisible()
  })
})

test('an unsaved edit holds up a quit and a close in the app itself, until the user lets it go', async () => {
  await journey('quit-unsaved', async one => {
    const { app, hasExited, page } = await one.open()
    const file = await editFile(one, page)
    const question = page.getByRole('dialog').filter({ hasText: 'You have unsaved changes in 1 file.' })

    for (const leave of [quit, closeWindow]) {
      await leave(app, page)
      await expect(question).toContainText('notes.md')
      // Nothing opens behind the question, where it would take Enter, or comes up after it.
      await page.keyboard.press('ControlOrMeta+k')
      const isQuit = leave === quit || process.platform !== 'darwin'
      await expect(question.getByRole('button', { name: isQuit ? 'Cancel' : 'Keep Editing' })).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(question).toHaveCount(0)
      await expect(page.locator('.cm-content').first()).toContainText('unsaved words')
      await expect(page.getByPlaceholder('Search chats, views, and actions')).toHaveCount(0)
    }

    // Search, and something in full screen such as a chat's video, may be up: the question is still in reach.
    await page.keyboard.press('ControlOrMeta+k')
    await expect(page.getByPlaceholder('Search chats, views, and actions')).toBeVisible()
    await page.evaluate(async () => {
      const cover = document.createElement('div')
      cover.style.cssText = 'position: fixed; inset: 0; z-index: var(--z-crash)'
      document.body.append(cover)
      await cover.requestFullscreen()
    })
    await quit(app)
    await question.getByRole('heading').click({ trial: true })
    await question.getByRole('button', { name: 'Quit Without Saving' }).click()
    await hasExited()
    expect(one.nativeQuestions()).toEqual([])
    expect(fs.readFileSync(file, 'utf8')).toBe(SAVED)
  })
})

test('closing one of two windows asks about its own edit and leaves the other open', async () => {
  await journey('close-unsaved', async one => {
    const { app, page } = await one.open()
    await editFile(one, page)
    const opened = app.waitForEvent('window')
    await page.evaluate(
      () => void (window as unknown as { hermesDesktop: { openWindow: () => void } }).hermesDesktop.openWindow()
    )
    const other = await opened
    await other.waitForLoadState('domcontentloaded')

    const question = page.getByRole('dialog').filter({ hasText: 'You have unsaved changes in 1 file.' })
    await closeWindow(app, page)
    await expect(question).toBeVisible()
    // Electron calls a window that has not closed after 5 s unresponsive, also when it waits for an answer.
    await page.waitForTimeout(8_000)
    await question.getByRole('button', { name: 'Keep Editing' }).click()
    await expect(question).toHaveCount(0)
    expect(page.isClosed()).toBe(false)

    await closeWindow(app, page)
    const closed = page.waitForEvent('close')
    await question.getByRole('button', { name: 'Discard Changes' }).click()
    await closed
    expect(other.isClosed()).toBe(false)
    expect(one.nativeQuestions()).toEqual([])
  })
})

test('Discard holds for that one close, not for a later one', async () => {
  test.skip(process.platform === 'darwin', 'on macOS the app outlives its windows')
  await journey('discard-once', async one => {
    const { app, page } = await one.open()
    await editFile(one, page)
    const openPeer = async () => {
      const opened = app.waitForEvent('window')
      await page.evaluate(
        () => void (window as unknown as { hermesDesktop: { openWindow: () => void } }).hermesDesktop.openWindow()
      )
      const peer = await opened
      await peer.waitForLoadState('domcontentloaded')

      return peer
    }

    // The other window goes while this one asks, so the close that follows Discard would end the app.
    const peer = await openPeer()
    const question = page.getByRole('dialog').filter({ hasText: 'You have unsaved changes in 1 file.' })
    await closeWindow(app, page)
    await expect(question.getByRole('button', { name: 'Discard Changes' })).toBeVisible()
    const peerClosed = peer.waitForEvent('close')
    await closeWindow(app, peer)
    await peerClosed
    await question.getByRole('button', { name: 'Discard Changes' }).click()
    await expect(question.getByRole('button', { name: 'Quit Without Saving' })).toBeVisible()
    await question.getByRole('button', { name: 'Cancel' }).click()
    await expect(question).toHaveCount(0)

    await openPeer()
    await closeWindow(app, page)
    await expect(question.getByRole('button', { name: 'Discard Changes' })).toBeVisible()
    await question.getByRole('button', { name: 'Keep Editing' }).click()
    await expect(page.locator('.cm-content').first()).toContainText('unsaved words')
  })
})

test('discarding an edit in the last chat window leaves a popped-out Browser open', async () => {
  test.skip(process.platform === 'darwin', 'on macOS the app outlives its windows')
  await journey('discard-popout', async one => {
    const { app, page } = await one.open()
    await editFile(one, page)
    await page.evaluate(
      () =>
        void (
          window as unknown as { hermesDesktop: { openBrowserWindow: (tab: string) => void } }
        ).hermesDesktop.openBrowserWindow('popped-out')
    )
    const popout = await findWindow(app, 'win=browser')
    await popout.waitForLoadState('domcontentloaded')

    const question = page.getByRole('dialog').filter({ hasText: 'You have unsaved changes in 1 file.' })
    await closeWindow(app, page)
    const closed = page.waitForEvent('close')
    await question.getByRole('button', { name: 'Discard Changes' }).click()
    await closed
    // Long enough for a quit to follow the window.
    await popout.waitForTimeout(3_000)
    expect(popout.isClosed()).toBe(false)
  })
})

const PAGE = `<title>Timetable</title><input id="from"><script>
  addEventListener('beforeunload', event => { if (document.querySelector('#from').value) event.preventDefault() })
</script>`

/** A chat that is still answering, with a page it opened in the in-app Browser beside it. */
async function withPage(
  label: string,
  body: (ctx: {
    app: ElectronApplication
    finishReply: () => void
    one: Journey
    page: Page
    site: Page
  }) => Promise<void>
) {
  const server = http.createServer((_request, response) => response.end(PAGE))
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`
  const hold = gate()

  try {
    await journey(label, async one => {
      const marker = `U1-${Math.random().toString(36).slice(2, 8).padEnd(6, 'q')}`
      // The scripted model calls the preview tool directly instead of searching for it first.
      fs.appendFileSync(path.join(one.sandbox.hermesHome, 'config.yaml'), '\ntools:\n  tool_search:\n    defer: []\n')
      one.provider.script(marker, [
        { toolCalls: [{ args: { action: 'open', url }, name: 'desktop_preview' }] },
        { holdAfterFirstChunk: hold, text: ['The first half', ' and the second half.'] }
      ])
      const { app, page } = await one.open()
      await send(page, `${marker} show me the trains`, 'Enter', recordWebSockets(page))
      await one.provider.streamStarted(marker, 1)
      // A page in the Browser is a window to Playwright too.
      const site = await findWindow(app, url)
      await body({ app, finishReply: () => hold.open(), one, page, site })
      hold.open()
    })
  } finally {
    server.close()
  }
}

async function findWindow(app: ElectronApplication, address: string): Promise<Page> {
  const find = () => app.windows().find(window => window.url().includes(address))
  await expect.poll(() => Boolean(find()), { message: `a window at ${address}` }).toBe(true)

  return find()!
}

const openPages = (app: ElectronApplication) =>
  app.evaluate(
    ({ webContents }) =>
      webContents.getAllWebContents().filter(one => one.getType() === 'webview' && one.getTitle() === 'Timetable')
        .length
  )

test('closing the last chat window mid-reply leaves a popped-out Browser page open', async () => {
  test.skip(process.platform === 'darwin', 'on macOS the app outlives its windows')
  await withPage('close-popout', async ({ app, one, page }) => {
    const tab = page.locator('[data-tree-tab]').filter({ hasText: 'Timetable' }).filter({ visible: true })
    await tab.click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Pop out' }).click()
    const popout = await findWindow(app, 'win=browser')
    await expect(popout.locator('webview')).toHaveCount(1)
    await expect.poll(() => openPages(app)).toBe(1)

    const closed = page.waitForEvent('close')
    await closeWindow(app, page)
    await closed
    // Long enough for a quit to follow the window.
    await popout.waitForTimeout(3_000)
    expect(popout.isClosed()).toBe(false)
    expect(await openPages(app)).toBe(1)
    expect(one.nativeQuestions()).toEqual([])
  })
})

test('closing one of two windows asks about text in the page docked in it', async () => {
  await withPage('close-docked', async ({ app, one, page, site }) => {
    await site.locator('#from').click()
    await site.keyboard.type('Utrecht')
    await page.evaluate(
      () => void (window as unknown as { hermesDesktop: { openWindow: () => void } }).hermesDesktop.openWindow()
    )
    await expect
      .poll(() => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().filter(w => w.isVisible()).length))
      .toBe(2)

    const question = page.getByRole('dialog').filter({ hasText: 'Leave this page?' })
    const tab = (name: string) => page.locator('[data-tree-tab]').filter({ hasText: name }).filter({ visible: true })

    // Main takes these keys itself. A reload goes to the page in front, or to the window when the page is in
    // the background; either would lose the text that is being asked about.
    for (const front of ['Timetable', 'Overview']) {
      await tab(front).click()
      await closeWindow(app, page)
      await expect(question).toContainText('Timetable')
      // Right after a window got the focus they are ignored, and a reload takes a moment.
      await page.waitForTimeout(1_000)
      await pressInMain(app, page, 'R')
      await pressInMain(app, page, 'W')
      await page.waitForTimeout(1_000)
      await expect(page.getByText('Reloading can lose')).toHaveCount(0)
      await question.getByRole('button', { name: 'Stay' }).click()
      await expect(question).toHaveCount(0)
      await expect(tab(front)).toHaveCount(1)
      expect(await site.locator('#from').inputValue()).toBe('Utrecht')
    }

    await closeWindow(app, page)
    const closed = page.waitForEvent('close')
    await question.getByRole('button', { name: 'Leave' }).click()
    await closed
    expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().some(w => w.isVisible()))).toBe(true)
    expect(one.nativeQuestions()).toEqual([])
  })
})

test('keeping the window after a second close takes that quit back, so a later one asks', async () => {
  test.skip(process.platform === 'darwin', 'on macOS the app outlives its windows')
  await withPage('close-twice', async ({ app, finishReply, one, page, site }) => {
    await site.locator('#from').click()
    await site.keyboard.type('Utrecht')
    finishReply()
    await editFile(one, page)
    const question = page.getByRole('dialog').filter({ hasText: 'You have unsaved changes in 1 file.' })
    const leave = question.getByRole('button', { name: 'Quit Without Saving' })

    await closeWindow(app, page)
    await expect(leave).toBeVisible()
    // Asked for again after a moment, the quit goes ahead, but the window still asks about its own file.
    await page.waitForTimeout(1_000)
    await closeWindow(app, page)
    await question.getByRole('button', { name: 'Keep Editing' }).click()
    await expect(question).toHaveCount(0)

    await quit(app)
    await expect(leave).toBeVisible()
    await question.getByRole('button', { name: 'Cancel' }).click()
    await expect(page.locator('.cm-content').first()).toContainText('unsaved words')
  })
})

test('a window too busy to show the question leaves it to the native box', async () => {
  await journey('quit-busy', async one => {
    const { app, hasExited, page } = await one.open()
    await editFile(one, page)
    // Quitting a moment too soon would still find a window that can ask by itself.
    const hangs = page.waitForEvent('console', message => message.text() === 'hanging')
    void page
      .evaluate(() => {
        console.log('hanging')
        const until = performance.now() + 8_000

        while (performance.now() < until) {
          /* hang */
        }
      })
      .catch(() => undefined)
    await hangs
    await quit(app)
    await hasExited()
    expect(one.nativeQuestions()).toEqual(['You have unsaved changes in 1 file.'])
  })
})
