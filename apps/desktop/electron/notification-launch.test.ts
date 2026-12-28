import { spawnSync } from 'node:child_process'
import { EventEmitter } from 'node:events'

import type { BrowserWindow, IpcMainInvokeEvent } from 'electron'
import { beforeEach, expect, it, vi } from 'vitest'

import type { HermesNotification } from './notification-types'

const host = vi.hoisted(() => ({
  handle: vi.fn(),
  fromWebContents: vi.fn(),
  toastXml: [] as (string | undefined)[]
}))

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents: host.fromWebContents },
  ipcMain: { handle: host.handle },
  Notification: class extends EventEmitter {
    constructor(options: { toastXml?: string }) {
      super()
      host.toastXml.push(options.toastXml)
    }

    static isSupported() {
      return true
    }

    show() {}
  }
}))

import { registerNativeNotifications } from './notification-ipc'

const EXEC_PATH =
  'C:\\Program Files\\WindowsApps\\NousResearch.HermesBundled_2026.8397.2045.0_x64__e60prshbsznhj\\app\\Hermes.exe'

const approval: HermesNotification = {
  kind: 'approval',
  sessionId: 'runtime-1',
  focusSessionId: 'stored 1',
  title: 'A & B',
  // A whole emoji followed by half of one, as a length-capped body can end.
  body: '<rm> "x" \u{1F389}\uD83C',
  icon: 'C:\\Hermes art\\icon.png',
  actions: [
    { id: 'approve', text: 'Approve' },
    { id: 'reject', text: 'Reject' }
  ]
}

function packagedApp() {
  const window = Object.assign(new EventEmitter(), {
    flashFrame: vi.fn(),
    isDestroyed: vi.fn(() => false),
    isFocused: () => true,
    webContents: { send: vi.fn() }
  })

  host.fromWebContents.mockReturnValue(window)
  const focusWindow = vi.fn()

  const notifications = registerNativeNotifications({
    getMainWindow: () => window as unknown as BrowserWindow,
    focusWindow,
    platform: 'win32',
    windowsStore: true,
    execPath: EXEC_PATH
  })

  const notify = host.handle.mock.calls[0][1] as (event: IpcMainInvokeEvent, payload: HermesNotification) => unknown

  return {
    focusWindow,
    // Late-bound so a build without launch links fails on the behaviour, not on setup.
    follow: (url: string) => notifications.followLaunchLink(url),
    send: window.webContents.send,
    window,
    show: async (payload: HermesNotification) => {
      await notify({ sender: {} } as unknown as IpcMainInvokeEvent, payload)
      const xml = host.toastXml.at(-1) ?? ''

      return {
        body: /<toast launch="([^"]+)"/.exec(xml)?.[1] ?? '',
        buttons: [...xml.matchAll(/ arguments="([^"]+)"/g)].map(match => match[1]),
        xml
      }
    }
  }
}

beforeEach(() => {
  host.handle.mockReset()
  host.toastXml.length = 0
})

it('answers a packaged Windows toast click the way an in-app notification click is answered', async () => {
  const app = packagedApp()
  const toast = await app.show(approval)

  expect(toast.buttons).toHaveLength(2)
  expect(app.follow(toast.buttons[1])).toBeNull()
  expect(app.send.mock.calls).toEqual([['hermes:notification-action', { sessionId: 'runtime-1', actionId: 'reject' }]])
  expect(app.focusWindow).not.toHaveBeenCalled()

  const next = await app.show({ ...approval, sessionId: 'runtime-2', focusSessionId: 'stored-2' })

  expect(app.follow(next.body)).toBeNull()
  expect(app.focusWindow).toHaveBeenCalledWith(app.window)
  expect(app.send).toHaveBeenLastCalledWith('hermes:focus-session', 'stored-2')
})

it('only opens the chat when the link is stale, reused or made up, and never answers its approval', async () => {
  const app = packagedApp()
  const { body, buttons } = await app.show(approval)

  expect(app.follow('hermes://open/stored%201?hermes-toast=guess.0')).toBe('hermes://open/stored%201')
  app.window.isDestroyed.mockReturnValue(true)
  expect(app.follow(buttons[0])).toBe('hermes://open/stored%201')
  app.window.isDestroyed.mockReturnValue(false)
  expect(app.follow(buttons[0])).toBe('hermes://open/stored%201')
  expect(app.follow(body)).toBe('hermes://open/stored%201')
  expect(app.send).not.toHaveBeenCalled()

  // Links that are not ours pass through untouched, and a chat-less toast falls back to the app.
  expect(app.follow('hermes://index-network/intent/1?tab=a&x=1')).toBe('hermes://index-network/intent/1?tab=a&x=1')
  const test = await app.show({ kind: 'test', title: 'Test' })
  expect(app.follow(test.body)).toBeNull()
  expect(app.follow(test.body)).toBe('hermes://launch')
})

// Windows' own toast parser is the judge of the XML: needs a Windows host.
it.runIf(process.platform === 'win32')(
  'Windows accepts the toast and reads back its text and links',
  async () => {
    const { body, buttons, xml } = await packagedApp().show(approval)

    const script = `
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$null = [Windows.UI.Notifications.ToastNotification, Windows.UI.Notifications, ContentType = WindowsRuntime]
$null = [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime]
$doc = [Windows.Data.Xml.Dom.XmlDocument]::new()
$doc.LoadXml([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${Buffer.from(xml).toString('base64')}')))
$null = [Windows.UI.Notifications.ToastNotification]::new($doc)
$root = $doc.DocumentElement
@{ launch = $root.GetAttribute('launch'); type = $root.GetAttribute('activationType')
   app = $root.GetAttribute('protocolActivationTargetApplicationPfn')
   text = @($doc.GetElementsByTagName('text') | ForEach-Object { $_.InnerText })
   icon = @($doc.GetElementsByTagName('image') | ForEach-Object { $_.GetAttribute('src') })
   buttons = @($doc.GetElementsByTagName('action') | ForEach-Object { $_.GetAttribute('arguments') }) } | ConvertTo-Json -Compress`

    const run = spawnSync(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')],
      { encoding: 'utf8', timeout: 60_000, windowsHide: true }
    )

    expect(run.status, run.stderr).toBe(0)
    expect(JSON.parse(run.stdout)).toEqual({
      app: 'NousResearch.HermesBundled_e60prshbsznhj',
      buttons,
      icon: ['file:///C:/Hermes%20art/icon.png'],
      launch: body,
      text: ['A & B', '<rm> "x" \u{1F389}'],
      type: 'protocol'
    })
  },
  90_000
)
