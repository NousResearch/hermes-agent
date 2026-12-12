if (typeof ObjC !== 'undefined' && typeof ObjC.import === 'function') {
  ObjC.import('AppKit')
}

// JXA bridges ObjC nil to a truthy wrapper whose isNil() returns true, so `!value` misses it.
function isObjCNil(value) {
  return value == null || (typeof value.isNil === 'function' && Boolean(value.isNil()))
}

function unwrapUrlPath(url, objc) {
  if (isObjCNil(url)) return null
  const rawPath = url.path
  if (isObjCNil(rawPath)) return null
  const unwrapped = objc.unwrap(rawPath)
  return typeof unwrapped === 'string' && unwrapped.length > 0 ? unwrapped : null
}

function resolveUrlPath(url, objc) {
  if (isObjCNil(url)) return null
  return unwrapUrlPath(url.URLByResolvingSymlinksInPath, objc)
}

function readAppExecutablePaths(app, objc) {
  try {
    if (isObjCNil(app)) return null
    const execUrl = app.executableURL
    if (isObjCNil(execUrl)) return null
    const appPath = unwrapUrlPath(execUrl, objc)
    let resolvedPath = null
    try {
      resolvedPath = resolveUrlPath(execUrl, objc)
    } catch {
      resolvedPath = null
    }
    if (appPath === null && resolvedPath === null) return null
    return { appPath, resolvedPath }
  } catch {
    return null
  }
}

function quitInstalledApp(installedBin, bridge, options) {
  if (typeof installedBin !== 'string' || installedBin.length === 0) {
    throw new Error('installed binary path is required')
  }
  const $bridge = bridge.$
  const objc = bridge.ObjC
  const timeoutMs = options && typeof options.timeoutMs === 'number' ? options.timeoutMs : 120000
  const pollSeconds = options && typeof options.pollSeconds === 'number' ? options.pollSeconds : 0.2
  const now = options && typeof options.now === 'function' ? options.now : Date.now

  let targetPath = installedBin
  try {
    const targetUrl = $bridge.NSURL.fileURLWithPath(installedBin)
    targetPath = resolveUrlPath(targetUrl, objc) || unwrapUrlPath(targetUrl, objc) || installedBin
  } catch {
    targetPath = installedBin
  }

  const apps = $bridge.NSWorkspace.sharedWorkspace.runningApplications
  if (isObjCNil(apps)) return 0

  const count = Number(apps.count) || 0
  let terminatedCount = 0
  for (let i = 0; i < count; i++) {
    let app
    try {
      app = apps.objectAtIndex(i)
    } catch {
      continue
    }
    const paths = readAppExecutablePaths(app, objc)
    if (!paths) continue
    const matched = paths.appPath === installedBin || paths.resolvedPath === targetPath
    if (!matched) continue

    if (app.terminated) continue
    if (!app.terminate) {
      $bridge.NSRunLoop.currentRunLoop.runUntilDate(
        $bridge.NSDate.dateWithTimeIntervalSinceNow(pollSeconds)
      )
      if (app.terminated) continue
      throw new Error('normal Quit refused')
    }
    // AppKit updates `terminated` only from the run loop, and delay()
    // does not run it, so poll by spinning the run loop instead.
    const deadline = now() + timeoutMs
    while (!app.terminated && now() < deadline) {
      $bridge.NSRunLoop.currentRunLoop.runUntilDate(
        $bridge.NSDate.dateWithTimeIntervalSinceNow(pollSeconds)
      )
    }
    if (!app.terminated) throw new Error('installed app did not quit normally')
    terminatedCount++
  }
  return terminatedCount
}

function run(args) {
  if (!args || args.length < 1) {
    throw new Error('usage: osascript -l JavaScript mac-quit-installed-app.js <installed-bin>')
  }
  quitInstalledApp(String(args[0]), { $, ObjC })
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    isObjCNil,
    unwrapUrlPath,
    resolveUrlPath,
    readAppExecutablePaths,
    quitInstalledApp,
    run,
  }
}
