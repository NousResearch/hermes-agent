/*
 * Host the shared updater page in a macOS accessory window.
 *
 *   /usr/bin/osascript -l JavaScript update-panel.js <status-file> <ui.html>
 *
 * Must remain here, next to posix.sh.
 * The desktop spawns this directory as-is (see resolvePosixScriptHandoff) and the script references it via
 * its own path.
 */
ObjC.import('AppKit')
ObjC.import('QuartzCore') // CACurrentMediaTime
ObjC.import('WebKit')

function readStatus (path) {
  // write_status emits a flat, one-line JSON pair we control, so a missing
  // or malformed file simply yields undefined (no update this tick). The
  // writer's atomic mv guarantees we never observe a partial file.
  try {
    const data = $.NSString.stringWithContentsOfFileEncodingError(path, $.NSUTF8StringEncoding, null)
    if (data.js === '') return undefined
    const state = JSON.parse(ObjC.unwrap(data))
    if (!state || typeof state.status !== 'string') return undefined
    return state
  } catch (_) {
    return undefined
  }
}

function run (argv) {
  if (!argv.length) throw new Error('usage: osascript -l JavaScript update-panel.js <status-file> [ui.html]')
  const statusPath = argv[0]

  const app = $.NSApplication.sharedApplication
  // Accessory: no Dock icon — this is a status panel, not an app.
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory)

  // Older shims pass only the status file. osascript places the script path
  // immediately before it, so the page is its sibling.
  let pagePath = argv[1]
  if (!pagePath) {
    const args = ObjC.deepUnwrap($.NSProcessInfo.processInfo.arguments)
    const script = args[args.length - 2]
    pagePath = script.slice(0, script.lastIndexOf('/') + 1) + 'ui.html'
  }
  const page = $.NSURL.fileURLWithPath(pagePath)

  // 280x320 like the Chrome --window-size the shim uses.
  const styleMask =
    $.NSWindowStyleMaskTitled |
    $.NSWindowStyleMaskClosable

  const win = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer(
    $.NSMakeRect(0, 0, 280, 320),
    styleMask,
    $.NSBackingStoreBuffered,
    false
  )

  // Don't allow closing while Hermes is updating.
  const closeButton = win.standardWindowButton($.NSWindowCloseButton)
  closeButton.enabled = false

  win.title = 'Hermes'
  win.center
  win.releasedWhenClosed = false
  const config = $.WKWebViewConfiguration.alloc.init
  config.websiteDataStore = $.WKWebsiteDataStore.nonPersistentDataStore
  const view = $.WKWebView.alloc.initWithFrameConfiguration(win.contentView.bounds, config)
  win.contentView = view
  view.loadFileURLAllowingReadAccessToURL(page, page)
  win.makeKeyAndOrderFront(null)
  app.activateIgnoringOtherApps(true)

  const start = $.CACurrentMediaTime()
  let published = false
  let previous = ''
  while (true) {
    linger(0.1)
    if (view.loading) continue
    const state = readStatus(statusPath)
    if (!state && published) return // Orchestrator removed its status file.
    if (state) published = true
    const progress = state || { status: 'running' }
    progress.elapsed_seconds = Math.floor($.CACurrentMediaTime() - start)
    const payload = JSON.stringify(progress)
    if (payload === previous) continue
    previous = payload
    view.evaluateJavaScriptCompletionHandler(`apply(${payload})`, () => {})
    if (['done', 'manual', 'error'].includes(progress.status)) {
      closeButton.enabled = true
      linger(progress.status === 'done' ? 1.5 : 15)
      return
    }
  }
}

function linger (seconds) {
  // Dispatch AppKit visibility events too: a run-loop-only pump leaves WebKit
  // hidden, suspending requestAnimationFrame even when the window is onscreen.
  const app = $.NSApplication.sharedApplication
  const end = $.NSDate.dateWithTimeIntervalSinceNow(seconds)
  while (end.timeIntervalSinceNow > 0) {
    const event = app.nextEventMatchingMaskUntilDateInModeDequeue(
      $.NSEventMaskAny, end, $.NSDefaultRunLoopMode, true
    )
    if (!event.isNil()) app.sendEvent(event)
  }
}
