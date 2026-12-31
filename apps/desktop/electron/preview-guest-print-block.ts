/**
 * No page of the in-app Browser reaches the system's print panel, which crashes the whole app on
 * macOS (#101880) and hangs the page elsewhere.
 *
 * Electron 44 has no switch or event for a page's `print()`, `disableDialogs` leaves it alone, and a
 * preload does not run in a blank frame, which a page can fill and print. The DevTools protocol runs a
 * script in every new document, blank frames included, before the page can touch its window. A frame
 * with a preload replaces `print` once more (preview-guest-keys.ts); any other hands the call up to
 * the frame or page that made it.
 */

import type { WebContents } from 'electron'

/** Runs in the page's own world. A Proxy still reads as native code there. */
const BLOCK_PRINT = `(() => {
  const isNative = run => /\\[native code\\]/.test(Function.prototype.toString.call(run))
  const native = window.print
  // The preload may have been first.
  if (isNative(native)) {
    window.print = new Proxy(native, {
      apply() {
        try { (parent === window ? opener : parent).print(true) } catch {}
      }
    })
  }
  // The other way to print from a script does not go through window.print.
  Document.prototype.execCommand = new Proxy(Document.prototype.execCommand, {
    apply(run, self, args) {
      if (String(args[0]).toLowerCase() !== 'print') return Reflect.apply(run, self, args)
      ;(self.defaultView ?? window).print()
      return true
    }
  })
  // A window the page opens can be printed in the same step, before this script gets there.
  window.open = new Proxy(window.open, {
    apply(open, self, args) {
      const opened = Reflect.apply(open, self, args)
      try {
        if (opened !== window && isNative(opened.print)) {
          opened.print = new Proxy(opened.print, { apply() { window.print(true) } })
        }
      } catch {}
      return opened
    }
  })
})()`

/** Chromium drops a command that a page's first load overtakes: 6 of 150 pages without this, none with it. */
const FIRST_LOAD_HOLD_MS = 30

const firstLoads = new WeakSet<WebContents>()

export function blockNativePrint(contents: WebContents): void {
  const { debugger: tools } = contents

  const block = (sessionId?: string) => {
    const send = (method: string, params = {}) => void tools.sendCommand(method, params, sessionId).catch(() => {})

    send('Page.enable')
    send('Page.addScriptToEvaluateOnNewDocument', { runImmediately: true, source: BLOCK_PRINT })
    // Another site's frame is a target of its own. Not held until the script is in: Chromium's PDF viewer
    // never loads then.
    send('Target.setAutoAttach', { autoAttach: true, filter: [{ type: 'iframe' }], flatten: true, waitForDebuggerOnStart: false })
  }

  const attach = () => {
    if (!contents.isDestroyed()) {
      if (!tools.isAttached()) {
        tools.attach('1.3')
      }

      block()
    }
  }

  tools.on('message', (_event, method, { sessionId }) => {
    if (method === 'Target.attachedToTarget') {
      block(sessionId)
    }
  })
  tools.on('detach', () => setImmediate(attach))

  // Sent again around the first load, for a command that got lost on the way.
  firstLoads.add(contents)
  attach()
  contents.once('did-start-navigation', attach)
  contents.once('did-navigate', attach)
}

/** Calls `go` for a request of `contents`; the first page of a tab waits until the block is there. */
export function afterPrintBlock(contents: undefined | WebContents, resourceType: string, go: () => void): void {
  if (resourceType === 'mainFrame' && contents && firstLoads.delete(contents)) {
    setTimeout(go, FIRST_LOAD_HOLD_MS)
  } else {
    go()
  }
}
