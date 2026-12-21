import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import vm from 'node:vm'

import { expect, test } from 'vitest'

const helperPath = path.resolve(
  import.meta.dirname,
  '../tests/install/e2e-assets/mac-quit-installed-app.js'
)
const { isObjCNil, quitInstalledApp, readAppExecutablePaths, resolveUrlPath } = createRequire(
  import.meta.url
)(helperPath)

const INSTALLED_BIN = '/var/folders/e2e/home/.hermes/hermes-agent/apps/desktop/release/mac-arm64/Hermes.app/Contents/MacOS/Hermes'
const RESOLVED_BIN = `/private${INSTALLED_BIN}`

function makeObjCNil() {
  return {
    isNil() {
      return true
    },
  }
}

function makeNSString(value) {
  return {
    __nsString: value,
    isNil() {
      return false
    },
  }
}

function makeNSURL(rawPath, resolvedPath) {
  const effectiveResolved = arguments.length < 2 ? rawPath : resolvedPath
  const url = {
    isNil() {
      return false
    },
    path: rawPath === null ? makeObjCNil() : rawPath === undefined ? undefined : makeNSString(rawPath),
  }
  Object.defineProperty(url, 'URLByResolvingSymlinksInPath', {
    get() {
      if (effectiveResolved instanceof Error) throw effectiveResolved
      if (effectiveResolved === null) return makeObjCNil()
      if (effectiveResolved === undefined) return undefined
      return {
        isNil() {
          return false
        },
        path: makeNSString(effectiveResolved),
      }
    },
  })
  return url
}

function makeFakeApp({ executableURL, terminateResult = true, terminateTicks = 1, alreadyTerminated = false } = {}) {
  let terminated = alreadyTerminated
  let terminateCalls = 0
  let ticksRemaining = terminateTicks
  const app = {
    isNil() {
      return false
    },
    get executableURL() {
      if (executableURL instanceof Error) throw executableURL
      return executableURL
    },
    get terminated() {
      return terminated
    },
    get terminate() {
      terminateCalls += 1
      if (terminateResult && ticksRemaining === 0) terminated = true
      return terminateResult
    },
    onRunLoopTick() {
      if (terminateCalls > 0 && ticksRemaining > 0) {
        ticksRemaining -= 1
        if (ticksRemaining === 0 && terminateResult) terminated = true
      }
    },
    get terminateCalls() {
      return terminateCalls
    },
  }
  return app
}

function makeJxaBridge({ apps = [], targetUrlFactory } = {}) {
  const imported = []
  let nowMs = 1_000
  const runLoopPolls = []
  const ObjC = {
    import(framework) {
      imported.push(framework)
    },
    unwrap(value) {
      if (value == null) return undefined
      if (typeof value.isNil === 'function' && value.isNil()) return undefined
      if (typeof value.__nsString === 'string') return value.__nsString
      return value
    },
  }
  const $ = {
    NSURL: {
      fileURLWithPath(filePath) {
        if (targetUrlFactory) return targetUrlFactory(filePath)
        const resolved = filePath.startsWith('/var/') ? `/private${filePath}` : filePath
        return makeNSURL(filePath, resolved)
      },
    },
    NSWorkspace: {
      sharedWorkspace: {
        runningApplications: {
          count: apps.length,
          objectAtIndex(i) {
            const entry = apps[i]
            if (entry instanceof Error) throw entry
            return entry
          },
        },
      },
    },
    NSDate: {
      dateWithTimeIntervalSinceNow(seconds) {
        return { seconds }
      },
    },
    NSRunLoop: {
      currentRunLoop: {
        runUntilDate(date) {
          runLoopPolls.push(date.seconds)
          nowMs += Math.round(date.seconds * 1000)
          for (const entry of apps) {
            if (entry && typeof entry.onRunLoopTick === 'function') entry.onRunLoopTick()
          }
        },
      },
    },
  }
  return {
    $,
    ObjC,
    imported,
    runLoopPolls,
    now: () => nowMs,
  }
}

test('skips processes with ObjC nil, undefined, unresolvable, or throwing executableURL and terminates matching symlinked app', () => {
  const nilExecProxy = makeFakeApp({ executableURL: makeObjCNil() })
  const missingExec = makeFakeApp({ executableURL: undefined })
  const nilResolvedProxy = makeFakeApp({
    executableURL: makeNSURL('/System/Library/CoreServices/Finder.app/Contents/MacOS/Finder', null),
  })
  const undefinedResolved = makeFakeApp({
    executableURL: makeNSURL('/usr/libexec/xpcproxy', undefined),
  })
  const throwingExec = makeFakeApp({
    executableURL: new Error('process exited mid-inspection'),
  })
  const throwingResolved = makeFakeApp({
    executableURL: makeNSURL('/usr/libexec/transient', new Error('ENOENT')),
  })
  const unrelatedHermes = makeFakeApp({
    executableURL: makeNSURL('/Applications/Hermes.app/Contents/MacOS/Hermes'),
  })
  const matchingSymlinked = makeFakeApp({
    executableURL: makeNSURL(RESOLVED_BIN, RESOLVED_BIN),
    terminateTicks: 2,
  })

  const bridge = makeJxaBridge({
    apps: [
      nilExecProxy,
      missingExec,
      nilResolvedProxy,
      undefinedResolved,
      throwingExec,
      throwingResolved,
      unrelatedHermes,
      matchingSymlinked,
    ],
  })

  const terminated = quitInstalledApp(INSTALLED_BIN, bridge, { now: bridge.now })
  expect(terminated).toBe(1)
  expect(matchingSymlinked.terminateCalls).toBe(1)
  expect(matchingSymlinked.terminated).toBe(true)
  expect(bridge.runLoopPolls).toEqual([0.2, 0.2])
  for (const skipped of [
    nilExecProxy,
    missingExec,
    nilResolvedProxy,
    undefinedResolved,
    throwingExec,
    throwingResolved,
    unrelatedHermes,
  ]) {
    expect(skipped.terminateCalls).toBe(0)
  }
})

test('still matches exact executable path when URLByResolvingSymlinksInPath returns undefined or throws', () => {
  const undefinedResolvedTarget = makeFakeApp({
    executableURL: makeNSURL(INSTALLED_BIN, undefined),
    terminateTicks: 1,
  })
  const throwingResolvedTarget = makeFakeApp({
    executableURL: makeNSURL(INSTALLED_BIN, new Error('symlink resolve failed')),
    terminateTicks: 1,
  })
  const bridge = makeJxaBridge({
    apps: [undefinedResolvedTarget, throwingResolvedTarget],
    targetUrlFactory: () => makeNSURL(INSTALLED_BIN, null),
  })

  expect(quitInstalledApp(INSTALLED_BIN, bridge, { now: bridge.now })).toBe(2)
  expect(undefinedResolvedTarget.terminateCalls).toBe(1)
  expect(throwingResolvedTarget.terminateCalls).toBe(1)
})

test('never matches an unrelated app when target URL resolution yields nil and app resolved path is null', () => {
  const noPathApp = makeFakeApp({ executableURL: makeNSURL(null, null) })
  const bridge = makeJxaBridge({
    apps: [noPathApp],
    targetUrlFactory: () => makeObjCNil(),
  })

  expect(quitInstalledApp(INSTALLED_BIN, bridge, { now: bridge.now })).toBe(0)
  expect(noPathApp.terminateCalls).toBe(0)
})

test('skips an already-terminated matching app and tolerates one that exits right before terminate', () => {
  const alreadyGone = makeFakeApp({
    executableURL: makeNSURL(INSTALLED_BIN, RESOLVED_BIN),
    alreadyTerminated: true,
    terminateResult: false,
  })
  let exitedAfterTick = false
  let racingTerminateCalls = 0
  const racingExit = {
    isNil: () => false,
    executableURL: makeNSURL(INSTALLED_BIN, RESOLVED_BIN),
    get terminated() {
      return exitedAfterTick
    },
    get terminate() {
      racingTerminateCalls += 1
      return false
    },
    onRunLoopTick() {
      exitedAfterTick = true
    },
  }
  const bridge = makeJxaBridge({ apps: [alreadyGone, racingExit] })

  expect(quitInstalledApp(INSTALLED_BIN, bridge, { now: bridge.now })).toBe(0)
  expect(alreadyGone.terminateCalls).toBe(0)
  expect(racingTerminateCalls).toBe(1)
  expect(bridge.runLoopPolls).toEqual([0.2])
})

test('propagates quit refusal and quit timeout instead of swallowing them in per-app inspection guards', () => {
  const refusing = makeFakeApp({
    executableURL: makeNSURL(INSTALLED_BIN, RESOLVED_BIN),
    terminateResult: false,
  })
  const refusingBridge = makeJxaBridge({ apps: [refusing] })
  expect(() => quitInstalledApp(INSTALLED_BIN, refusingBridge, { now: refusingBridge.now })).toThrow(
    'normal Quit refused'
  )

  const hung = makeFakeApp({
    executableURL: makeNSURL(INSTALLED_BIN, RESOLVED_BIN),
    terminateResult: true,
    terminateTicks: 100,
  })
  const hungBridge = makeJxaBridge({ apps: [hung] })
  expect(() =>
    quitInstalledApp(INSTALLED_BIN, hungBridge, { now: hungBridge.now, timeoutMs: 600, pollSeconds: 0.2 })
  ).toThrow('installed app did not quit normally')
  expect(hungBridge.runLoopPolls).toEqual([0.2, 0.2, 0.2])
})

test('JXA top-level entrypoint imports AppKit, handles nil executableURL proxies, and returns undefined', () => {
  const nilProxyApp = makeFakeApp({ executableURL: makeObjCNil() })
  const matchingApp = makeFakeApp({
    executableURL: makeNSURL(RESOLVED_BIN, RESOLVED_BIN),
    terminateTicks: 1,
  })
  const bridge = makeJxaBridge({ apps: [nilProxyApp, matchingApp] })
  const context = vm.createContext({
    $: bridge.$,
    ObjC: bridge.ObjC,
    Date: { now: bridge.now },
  })
  const script = fs.readFileSync(helperPath, 'utf8')
  vm.runInContext(script, context, { filename: helperPath })

  expect(bridge.imported).toEqual(['AppKit'])
  const returnValue = vm.runInContext(`run(${JSON.stringify([INSTALLED_BIN])})`, context)
  expect(returnValue).toBeUndefined()
  expect(matchingApp.terminateCalls).toBe(1)
  expect(matchingApp.terminated).toBe(true)
  expect(nilProxyApp.terminateCalls).toBe(0)
})

test('helper predicates distinguish ObjC nil proxies from valid URL objects', () => {
  expect(isObjCNil(null)).toBe(true)
  expect(isObjCNil(undefined)).toBe(true)
  expect(isObjCNil(makeObjCNil())).toBe(true)
  expect(isObjCNil(makeNSURL('/Applications/Hermes.app/Contents/MacOS/Hermes'))).toBe(false)

  const bridge = makeJxaBridge()
  expect(resolveUrlPath(makeObjCNil(), bridge.ObjC)).toBeNull()
  expect(resolveUrlPath(makeNSURL('/usr/libexec/xpcproxy', undefined), bridge.ObjC)).toBeNull()
  expect(resolveUrlPath(makeNSURL('/usr/libexec/xpcproxy', null), bridge.ObjC)).toBeNull()
  expect(resolveUrlPath(makeNSURL(INSTALLED_BIN, RESOLVED_BIN), bridge.ObjC)).toBe(RESOLVED_BIN)

  expect(readAppExecutablePaths(makeObjCNil(), bridge.ObjC)).toBeNull()
  expect(readAppExecutablePaths(makeFakeApp({ executableURL: makeObjCNil() }), bridge.ObjC)).toBeNull()
  expect(
    readAppExecutablePaths(makeFakeApp({ executableURL: makeNSURL('/usr/libexec/xpcproxy', null) }), bridge.ObjC)
  ).toEqual({ appPath: '/usr/libexec/xpcproxy', resolvedPath: null })
  expect(
    readAppExecutablePaths(makeFakeApp({ executableURL: makeNSURL(null, RESOLVED_BIN) }), bridge.ObjC)
  ).toEqual({ appPath: null, resolvedPath: RESOLVED_BIN })
})
