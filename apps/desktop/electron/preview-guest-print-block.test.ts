import { EventEmitter } from 'node:events'
import { createContext, runInContext } from 'node:vm'

import { expect, it, vi } from 'vitest'

import { afterPrintBlock, blockNativePrint } from './preview-guest-print-block'

function openPage() {
  const sendCommand = vi.fn(async (_method: string, _params: object, _session?: string) => ({}))
  let attached = false

  const tools = Object.assign(new EventEmitter(), {
    attach: vi.fn(() => (attached = true)),
    isAttached: () => attached,
    sendCommand
  })

  const contents = Object.assign(new EventEmitter(), { debugger: tools, isDestroyed: () => false })
  blockNativePrint(contents as never)
  const sent = (session?: string) => sendCommand.mock.calls.filter(call => call[2] === session).map(([method]) => method)

  return { contents, sendCommand, sent, tools }
}

/** The script every new document runs first. */
const script = () =>
  (openPage().sendCommand.mock.calls.find(([method]) => method === 'Page.addScriptToEvaluateOnNewDocument')![1] as { source: string })
    .source

/** A window as a page has it, with a print and an open that read as native code. */
function windowIn(around: object, source?: string) {
  const world = createContext({}) as Record<string, unknown>
  const native = vi.fn()
  world.window = world
  world.print = Object.assign(native, {}).bind(null)
  world.open = (() => world.next).bind(null)
  world.parent = world
  const document = { defaultView: world }
  world.document = document
  world.Document = { prototype: { execCommand: (() => native()).bind(null) } }
  Object.assign(world, around)

  if (source) {
    runInContext(source, world)
  }

  return { native, world }
}

it('gives every document the block, another site\u2019s frame too, and holds none up: the PDF viewer would never load', () => {
  const { contents, sendCommand, sent, tools } = openPage()

  expect(sent()).toContain('Page.addScriptToEvaluateOnNewDocument')
  tools.emit('message', {}, 'Target.attachedToTarget', { sessionId: 'frame' })
  expect(sent('frame')).toContain('Page.addScriptToEvaluateOnNewDocument')

  const attached = sendCommand.mock.calls.filter(([method]) => method === 'Target.setAutoAttach')
  expect(attached.map(([, params]) => (params as { waitForDebuggerOnStart: boolean }).waitForDebuggerOnStart)).toEqual([false, false])

  const before = sent().length
  contents.emit('did-start-navigation')
  expect(sent().length).toBeGreaterThan(before)
})

it('holds back the first page of a tab until the block is there, and nothing after it', () => {
  vi.useFakeTimers()
  const { contents } = openPage()
  const go = vi.fn()

  afterPrintBlock(contents as never, 'image', go)
  expect(go).toHaveBeenCalledTimes(1)
  afterPrintBlock(contents as never, 'mainFrame', go)
  expect(go).toHaveBeenCalledTimes(1)
  vi.runAllTimers()
  expect(go).toHaveBeenCalledTimes(2)
  afterPrintBlock(contents as never, 'mainFrame', go)
  expect(go).toHaveBeenCalledTimes(3)
  vi.useRealTimers()
})

it('hands the print of a blank frame, a frame in it and a window the page opens up to the page', () => {
  const source = script()
  const print = vi.fn()
  const page = { print }
  const outer = windowIn({ parent: page }, source)
  const nested = windowIn({ parent: outer.world }, source)
  const popup = windowIn({})
  // Here the preload was first.
  const opener = windowIn({ next: popup.world, print }, source)

  runInContext('print()', outer.world)
  runInContext('print()', nested.world)
  runInContext('open().print()', opener.world)
  runInContext("Document.prototype.execCommand.call(document, 'Print')", outer.world)

  expect(print.mock.calls).toEqual([[true], [true], [true], [true]])
  expect([outer, nested, popup, opener].flatMap(({ native }) => native.mock.calls)).toEqual([])
})
