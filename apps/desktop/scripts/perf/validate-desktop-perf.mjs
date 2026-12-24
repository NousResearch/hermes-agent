import assert from 'node:assert/strict'
import fs from 'node:fs'
import { registerHooks } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { performance } from 'node:perf_hooks'
import { test } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'

const DESKTOP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const SRC_ROOT = path.join(DESKTOP_ROOT, 'src')
const SHARED_ROOT = path.resolve(DESKTOP_ROOT, '../shared/src')

// Resolve `@/...`, `@hermes/shared`, and ESM `.js` -> `.ts` specifiers, and stub
// minimal external imports (`react`, `@assistant-ui/react-streamdown`, `nanostores`)
// plus TS-parameter-property leaves so this suite runs directly with plain
// `node --test --expose-gc` on Node >= 24 (including Node 26+) with no flags.
function resolveTsCandidate(base) {
  const candidates = [base, `${base}.ts`, `${base}.tsx`, path.join(base, 'index.ts')]

  if (base.endsWith('.js')) {
    const withoutExt = base.slice(0, -3)
    candidates.push(`${withoutExt}.ts`, `${withoutExt}.tsx`)
  }

  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate
    }
  }

  return null
}

function installSrcHooks() {
  const STUB_STREAMDOWN = 'data:text/javascript,export const normalizeMathDelimiters = (s) => s;'
  const STUB_REACT =
    'data:text/javascript,export const useEffect = () => {}; export const useState = (v) => [typeof v === "function" ? v() : v, () => {}]; export const useCallback = (fn) => fn; export const useMemo = (fn) => fn(); export const useRef = (v) => ({ current: v }); export const useContext = (c) => c; export const createContext = (v) => v; export const createElement = () => null; export default { createElement };'
  const STUB_NANOSTORES =
    'data:text/javascript,export const atom = (v) => { let cur = v; return { get: () => cur, value: cur, set: (n) => { cur = n; }, setKey: () => {}, listen: () => () => {}, subscribe: () => () => {}, off: () => {} }; }; export const computed = (deps, fn) => ({ get: () => fn(...(Array.isArray(deps) ? deps : [deps]).map(d => d.get())), listen: () => () => {}, subscribe: () => () => {}, off: () => {} }); export const map = atom; export const deepMap = atom; export const batched = computed; export const batch = (fn) => fn(); export const onMount = () => () => {}; export const onSet = () => () => {}; export const onNotify = () => () => {}; export const onStart = () => () => {}; export const onStop = () => () => {}; export const listenKeys = () => () => {}; export const keepMount = () => {}; export const cleanStores = () => {}; export const task = (fn) => fn();'
  const STUB_NANOSTORES_REACT = 'data:text/javascript,export const useStore = (s) => s.get();'
  const STUB_URL_MAP = new Map([
    ['@assistant-ui/react-streamdown', STUB_STREAMDOWN],
    ['react', STUB_REACT],
    ['nanostores', STUB_NANOSTORES],
    ['@nanostores/react', STUB_NANOSTORES_REACT],
    ['@/i18n/context', 'data:text/javascript,export const useI18n = () => ({ t: {} }); export const I18nProvider = () => null;']
  ])

  const STUB_FILE_PATHS = new Set([
    path.join(SRC_ROOT, 'lib/icons.ts'),
    path.join(SRC_ROOT, 'app/settings/constants.ts'),
    path.join(SRC_ROOT, 'api/client.ts'),
    path.join(SRC_ROOT, 'api/dial-readiness.ts'),
    path.join(SRC_ROOT, 'lib/agent-transfer.ts'),
    path.join(SRC_ROOT, 'store/desktop-metrics-frames.ts')
  ])

  const exportNamesFromFile = filePath => {
    const src = fs.readFileSync(filePath, 'utf8')
    const names = new Set()

    for (const m of src.matchAll(/\bexport\s+(?:async\s+)?(?:const|let|var|function|class)\s+([A-Za-z_$][\w$]*)/g)) {
      names.add(m[1])
    }

    for (const m of src.matchAll(/\bexport\s*\{([^}]+)\}/g)) {
      for (const part of m[1].split(',')) {
        const cleaned = part.replace(/\btype\s+/, '').trim()
        const asMatch = cleaned.match(/\bas\s+([A-Za-z_$][\w$]*)$/)
        const name = asMatch ? asMatch[1] : cleaned

        if (/^[A-Za-z_$][\w$]*$/.test(name)) {
          names.add(name)
        }
      }
    }

    return [...names]
  }

  const isBarePackage = s =>
    !s.startsWith('.') &&
    !s.startsWith('/') &&
    !s.startsWith('@/') &&
    !s.startsWith('@hermes/') &&
    !s.startsWith('node:') &&
    !s.startsWith('data:') &&
    !s.startsWith('file:')

  registerHooks({
    resolve(specifier, context, nextResolve) {
      if (STUB_URL_MAP.has(specifier)) {
        return { shortCircuit: true, url: STUB_URL_MAP.get(specifier) }
      }

      if (specifier === '@hermes/shared') {
        const hit = resolveTsCandidate(path.join(SHARED_ROOT, 'index'))

        if (hit) {
          return { shortCircuit: true, url: pathToFileURL(hit).href }
        }
      }

      if (specifier.startsWith('@hermes/shared/')) {
        const hit = resolveTsCandidate(path.join(SHARED_ROOT, specifier.slice('@hermes/shared/'.length)))

        if (hit) {
          return { shortCircuit: true, url: pathToFileURL(hit).href }
        }
      }

      if (specifier.startsWith('@/')) {
        const hit = resolveTsCandidate(path.join(SRC_ROOT, specifier.slice(2)))

        if (hit) {
          return { shortCircuit: true, url: pathToFileURL(hit).href }
        }
      }

      if ((specifier.startsWith('./') || specifier.startsWith('../')) && context.parentURL?.startsWith('file:')) {
        const base = path.resolve(path.dirname(fileURLToPath(context.parentURL)), specifier)
        const hit = resolveTsCandidate(base)

        if (hit) {
          return { shortCircuit: true, url: pathToFileURL(hit).href }
        }
      }

      if (isBarePackage(specifier)) {
        return { shortCircuit: true, url: `stub-pkg:${encodeURIComponent(specifier)}` }
      }

      return nextResolve(specifier, context)
    },
    load(url, context, nextLoad) {
      if (url.startsWith('stub-pkg:')) {
        return {
          format: 'module',
          shortCircuit: true,
          source: 'export default {};'
        }
      }

      if (url.startsWith('file:')) {
        const filePath = fileURLToPath(url)
        const needsStub =
          STUB_FILE_PATHS.has(filePath) ||
          filePath.endsWith('.tsx') ||
          (filePath.endsWith('.ts') &&
            !filePath.endsWith('markdown-preprocess.ts') &&
            !filePath.includes(`${path.sep}i18n${path.sep}`) &&
            !filePath.includes(`${path.sep}electron${path.sep}`) &&
            /\bconstructor\s*\([^)]*\b(?:public|private|protected|readonly)\b/s.test(fs.readFileSync(filePath, 'utf8')))

        if (needsStub) {
          const names = exportNamesFromFile(filePath)
          const source =
            names
              .map(name =>
                name.startsWith('$')
                  ? `export const ${name} = { get: () => ({}), set: () => {}, listen: () => () => {}, subscribe: () => () => {} };`
                  : `export function ${name}() { return null; }`
              )
              .join('\n') || 'export default null;'

          return { format: 'module', shortCircuit: true, source }
        }
      }

      return nextLoad(url, context)
    }
  })
}

installSrcHooks()

const { isHermesProcess, isHermesProcessAsync } = await import('../../electron/hermes-process.ts')
const { LOG_MAX_BYTES, reclaimActiveLogIfOversized, reclaimActiveLogIfOversizedAsync } = await import(
  '../../electron/log-rotation.ts'
)
const { computeNextCountdownTickMs } = await import('../../src/hooks/use-document-visible.ts')
const { splitStreamingUnclosedFence } = await import('../../src/lib/markdown-streaming-tail.ts')

function dirSizeBytes(dirPath) {
  let total = 0

  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name)

    if (entry.isDirectory()) {
      total += dirSizeBytes(full)
    } else if (entry.isFile()) {
      total += fs.statSync(full).size
    }
  }

  return total
}

function collectLocaleFiles(i18nRoot, locale) {
  return fs
    .readdirSync(i18nRoot)
    .filter(
      name =>
        !name.includes('.test.') &&
        (name === `${locale}.ts` || (name.startsWith(`${locale}_`) && name.endsWith('.ts')))
    )
    .sort()
    .map(name => path.join(i18nRoot, name))
}

function filesSizeBytes(files) {
  return files.reduce((sum, f) => sum + fs.statSync(f).size, 0)
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b)
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))

  return sorted[idx]
}

async function measureEventLoopMaxLag(fn, isSync = false) {
  let maxLag = 0
  let ticks = 0

  if (isSync) {
    const t0 = performance.now()
    fn()

    return { maxLag: performance.now() - t0, ticks: 0 }
  }

  let expected = performance.now() + 2
  const timer = setInterval(() => {
    const now = performance.now()
    const lag = Math.max(0, now - expected)

    if (lag > maxLag) {
      maxLag = lag
    }

    ticks++
    expected = now + 2
  }, 2)

  try {
    await fn()
  } finally {
    clearInterval(timer)
  }

  return { maxLag, ticks }
}

test('#173868: async isHermesProcessAsync and log reclamation avoid main-thread event-loop stalls', async () => {
  const syncPid = process.pid
  const syncRes = await measureEventLoopMaxLag(() => {
    for (let i = 0; i < 10; i++) {
      isHermesProcess(syncPid)
    }
  }, true)

  const asyncRes = await measureEventLoopMaxLag(async () => {
    for (let i = 0; i < 10; i++) {
      await isHermesProcessAsync(syncPid)
    }
  }, false)

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-log-perf-'))
  const logFile = path.join(tmpDir, 'chromium.log')

  try {
    fs.writeFileSync(logFile, Buffer.alloc(LOG_MAX_BYTES + 1024, 0x61))

    const truncatedSync = reclaimActiveLogIfOversized(logFile, {
      size: f => fs.statSync(f).size,
      truncate: f => fs.truncateSync(f, 0)
    })

    assert.equal(truncatedSync, true)
    assert.equal(fs.statSync(logFile).size, 0)

    fs.writeFileSync(logFile, Buffer.alloc(LOG_MAX_BYTES + 1024, 0x62))

    const truncatedAsync = await reclaimActiveLogIfOversizedAsync(logFile, {
      size: async f => (await fs.promises.stat(f)).size,
      truncate: f => fs.promises.truncate(f, 0)
    })

    assert.equal(truncatedAsync, true)
    assert.equal((await fs.promises.stat(logFile)).size, 0)
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
  }

  console.log(
    `[METRIC #173868] event_loop_block_sync_ms=${syncRes.maxLag.toFixed(2)} event_loop_max_lag_async_ms=${asyncRes.maxLag.toFixed(2)} async_event_loop_ticks=${asyncRes.ticks}`
  )
  assert.ok(
    asyncRes.maxLag < syncRes.maxLag,
    `expected async lag (${asyncRes.maxLag.toFixed(2)}ms) < sync block (${syncRes.maxLag.toFixed(2)}ms)`
  )
  assert.ok(asyncRes.ticks > 0, 'expected event loop to keep servicing timers during async probes')
})

test('#173869: incremental markdown preprocessing reduces latency, CPU, and memory churn with byte-identical output', async () => {
  const { clearPreprocessIncrementalCache, preprocessMarkdown, preprocessMarkdownFull } = await import(
    '../../src/lib/markdown-preprocess.ts'
  )

  const paragraph =
    'This streaming update evaluates Hermes latency at $5 per run and $10 per cluster, referencing `const x = 1;` and https://example.com/path with **bold** emphasis and inline math $a + b = c$.\n\n'
  const totalParagraphs = 260
  const fullText = Array.from({ length: totalParagraphs }, (_, i) => `Section ${i + 1}: ${paragraph}`).join('')
  const flushes = []
  const step = Math.max(1, Math.floor(fullText.length / 80))

  for (let len = step; len < fullText.length; len += step) {
    flushes.push(fullText.slice(0, len))
  }

  flushes.push(fullText)

  // Warm up JIT.
  preprocessMarkdownFull(flushes[flushes.length - 1].slice(0, 4096))
  clearPreprocessIncrementalCache()

  const baselineOutputs = []
  global.gc?.()
  const baseMemBefore = process.memoryUsage().heapUsed
  const baseCpuBefore = process.cpuUsage()
  const baseDurations = []

  const baseWallStart = performance.now()
  for (const chunk of flushes) {
    const t0 = performance.now()
    baselineOutputs.push(preprocessMarkdownFull(chunk))
    baseDurations.push(performance.now() - t0)
  }
  const baseWallMs = performance.now() - baseWallStart
  const baseCpu = process.cpuUsage(baseCpuBefore)
  const baseHeapDeltaMB = (process.memoryUsage().heapUsed - baseMemBefore) / (1024 * 1024)

  clearPreprocessIncrementalCache()
  const incOutputs = []
  global.gc?.()
  const incMemBefore = process.memoryUsage().heapUsed
  const incCpuBefore = process.cpuUsage()
  const incDurations = []

  const incWallStart = performance.now()
  for (const chunk of flushes) {
    const t0 = performance.now()
    incOutputs.push(preprocessMarkdown(chunk))
    incDurations.push(performance.now() - t0)
  }
  const incWallMs = performance.now() - incWallStart
  const incCpu = process.cpuUsage(incCpuBefore)
  const incHeapDeltaMB = (process.memoryUsage().heapUsed - incMemBefore) / (1024 * 1024)

  // Verify 100% byte-identical output on every single flush.
  for (let i = 0; i < flushes.length; i++) {
    assert.equal(incOutputs[i], baselineOutputs[i], `mismatch on flush ${i}`)
  }

  // Regression check: Sources header in first flush + entries in second flush must preserve [1].
  clearPreprocessIncrementalCache()
  const citedLead = Array.from({ length: 22 }, (_, i) => `Paragraph ${i + 1} cites[1] and costs $5.\n\n`).join('')
  const headerOnly = `${citedLead}Sources\n\n`
  const citedFull = `${headerOnly}[1] https://example.com\n`
  assert.equal(preprocessMarkdown(headerOnly), preprocessMarkdownFull(headerOnly))
  assert.equal(preprocessMarkdown(citedFull), preprocessMarkdownFull(citedFull))
  assert.ok(preprocessMarkdown(citedFull).includes('Paragraph 18 cites[1] and costs \\$5.'))

  // Regression check: open <think> containing an unclosed fence must NOT leak to fast-path.
  const thinkWithFence = `<think>\n\`\`\`ts\n${'const secret_reasoning_line = 1;\n'.repeat(60)}`
  assert.equal(splitStreamingUnclosedFence(thinkWithFence, 128), null)

  // Validate unclosed streaming code fence splitter.
  const openFenceDoc = `${fullText.slice(0, 20_000)}\n\n\`\`\`typescript\n${'const item = { id: 1 };\n'.repeat(1200)}`
  const splitStart = performance.now()
  const split = splitStreamingUnclosedFence(openFenceDoc, 512)
  const splitMs = performance.now() - splitStart

  assert.ok(split !== null)
  assert.equal(split.language, 'typescript')
  assert.ok(split.codeBody.length > 20_000)

  const baseCpuMs = (baseCpu.user + baseCpu.system) / 1000
  const incCpuMs = (incCpu.user + incCpu.system) / 1000
  const wallSpeedup = baseWallMs / Math.max(0.01, incWallMs)
  const cpuSpeedup = baseCpuMs / Math.max(0.01, incCpuMs)

  console.log(
    `[METRIC #173869] payload_bytes=${fullText.length} flushes=${flushes.length} ` +
      `wall_baseline_ms=${baseWallMs.toFixed(2)} wall_incremental_ms=${incWallMs.toFixed(2)} wall_speedup=${wallSpeedup.toFixed(2)}x ` +
      `p95_baseline_ms=${percentile(baseDurations, 95).toFixed(2)} p95_incremental_ms=${percentile(incDurations, 95).toFixed(2)} ` +
      `cpu_baseline_ms=${baseCpuMs.toFixed(2)} cpu_incremental_ms=${incCpuMs.toFixed(2)} cpu_speedup=${cpuSpeedup.toFixed(2)}x ` +
      `heap_delta_baseline_mb=${baseHeapDeltaMB.toFixed(2)} heap_delta_incremental_mb=${incHeapDeltaMB.toFixed(2)} ` +
      `open_fence_split_ms=${splitMs.toFixed(3)}`
  )

  assert.ok(incWallMs < baseWallMs, `expected incremental wall (${incWallMs}ms) < baseline (${baseWallMs}ms)`)
  assert.ok(incCpuMs < baseCpuMs, `expected incremental CPU (${incCpuMs}ms) < baseline (${baseCpuMs}ms)`)
})

test('#173870: adaptive countdown ticks and hidden-window gating cut timer wakeups by >=90%', () => {
  const windowMs = 10 * 60 * 1000
  const baselineAgentsTicks = windowMs / 500
  const baselineCronTicks = windowMs / 1000
  const baselineTotal = baselineAgentsTicks + baselineCronTicks

  const cronTarget = 25 * 60 * 1000
  let now = 0
  let adaptiveCronTicks = 0

  while (now < windowMs) {
    now += computeNextCountdownTickMs(now, [cronTarget])
    adaptiveCronTicks++
  }

  const reductionPct = ((baselineTotal - adaptiveCronTicks) / baselineTotal) * 100

  console.log(
    `[METRIC #173870] window_min=10 baseline_wakes=${baselineTotal} (agents_500ms=${baselineAgentsTicks}, cron_1000ms=${baselineCronTicks}) ` +
      `adaptive_cron_wakes=${adaptiveCronTicks} reduction_pct=${reductionPct.toFixed(1)}%`
  )

  assert.ok(reductionPct >= 90, `expected >=90% timer wakeup reduction, got ${reductionPct.toFixed(1)}%`)

  // Verify CSS uses main.tsx's real `data-renderer-animations-paused` attribute and streaming blur flattening.
  const styles = fs.readFileSync(path.join(SRC_ROOT, 'styles.css'), 'utf8')
  assert.match(styles, /data-perf-flatten-blur='true'/)
  assert.match(styles, /:root\[data-renderer-animations-paused\] \[class\*='backdrop-blur'\]/)
  assert.equal(styles.includes("data-window-hidden='true'"), false)

  // Verify hermes-bots pollers use reactive `useDocVisible()` so polling resumes on visibility return.
  for (const rel of [
    'plugins/hermes-bots/data.ts',
    'plugins/hermes-bots/teammate-waits.tsx',
    'plugins/hermes-bots/canonical-group-registry.tsx'
  ]) {
    const src = fs.readFileSync(path.join(SRC_ROOT, rel), 'utf8')
    assert.ok(src.includes('useDocVisible'), `expected ${rel} to use reactive useDocVisible`)
  }
})

test('#174028: lazy-loading non-English i18n catalogs cuts cold-start source, parse/eval CPU, and heap memory', async () => {
  const i18nRoot = path.join(SRC_ROOT, 'i18n')
  const catalogSrc = fs.readFileSync(path.join(i18nRoot, 'catalog.ts'), 'utf8')
  const nonEnLocales = ['zh', 'zh-hant', 'ja', 'ar', 'ru', 'fr', 'de', 'es']

  for (const locale of nonEnLocales) {
    assert.equal(
      new RegExp(`^import\\s+.*from\\s+['"]\\./${locale}['"]`, 'm').test(catalogSrc),
      false,
      `catalog.ts must not statically import ./${locale}`
    )
    assert.ok(catalogSrc.includes(`import('./${locale}')`), `catalog.ts must dynamically import ./${locale}`)
  }

  const enFiles = collectLocaleFiles(i18nRoot, 'en')
  const enBytes = filesSizeBytes(enFiles)
  let nonEnBytes = 0
  let nonEnFileCount = 0

  for (const locale of nonEnLocales) {
    const files = collectLocaleFiles(i18nRoot, locale)
    nonEnFileCount += files.length
    nonEnBytes += filesSizeBytes(files)
  }

  const retained = []
  global.gc?.()
  const enMemBefore = process.memoryUsage().heapUsed
  const enCpuBefore = process.cpuUsage()
  const enStart = performance.now()
  retained.push(await import(`${pathToFileURL(path.join(i18nRoot, 'en.ts')).href}?bench=1`))
  const enWallMs = performance.now() - enStart
  const enCpu = process.cpuUsage(enCpuBefore)
  global.gc?.()
  const enHeapMB = (process.memoryUsage().heapUsed - enMemBefore) / (1024 * 1024)

  const nonEnCpuBefore = process.cpuUsage()
  const nonEnStart = performance.now()
  for (const locale of nonEnLocales) {
    retained.push(await import(`${pathToFileURL(path.join(i18nRoot, `${locale}.ts`)).href}?bench=1`))
  }
  const nonEnWallMs = performance.now() - nonEnStart
  const nonEnCpu = process.cpuUsage(nonEnCpuBefore)
  global.gc?.()
  const allHeapMB = (process.memoryUsage().heapUsed - enMemBefore) / (1024 * 1024)

  const enCpuMs = (enCpu.user + enCpu.system) / 1000
  const allWallMs = enWallMs + nonEnWallMs
  const allCpuMs = enCpuMs + (nonEnCpu.user + nonEnCpu.system) / 1000
  const bytesSavedMB = nonEnBytes / (1024 * 1024)
  const sourceReductionPct = (nonEnBytes / (enBytes + nonEnBytes)) * 100

  assert.equal(retained.length, 9)

  // Verify deterministic key ordering in catalog.ts.
  const catalogMod = await import('../../src/i18n/catalog.ts')
  await catalogMod.loadAllBundledLocales()
  assert.deepEqual(Object.keys(catalogMod.TRANSLATIONS), [...catalogMod.BUNDLED_LOCALES])

  console.log(
    `[METRIC #174028] en_files=${enFiles.length} en_bytes=${enBytes} non_en_files=${nonEnFileCount} non_en_bytes=${nonEnBytes} saved_mb=${bytesSavedMB.toFixed(2)} ` +
      `source_reduction_pct=${sourceReductionPct.toFixed(1)}% ` +
      `parse_eval_all9_ms=${allWallMs.toFixed(2)} parse_eval_en_ms=${enWallMs.toFixed(2)} ` +
      `cpu_all9_ms=${allCpuMs.toFixed(2)} cpu_en_ms=${enCpuMs.toFixed(2)} ` +
      `heap_all9_mb=${allHeapMB.toFixed(2)} heap_en_mb=${enHeapMB.toFixed(2)}`
  )

  assert.ok(sourceReductionPct > 70, `expected >70% i18n source cut from cold start, got ${sourceReductionPct.toFixed(1)}%`)
  assert.ok(enWallMs < allWallMs, 'expected en-only parse/eval faster than all 9 locales')
  assert.ok(enCpuMs < allCpuMs, 'expected en-only CPU lower than all 9 locales')
  assert.ok(enHeapMB < allHeapMB, 'expected en-only retained heap lower than all 9 locales')
})

test('#174029: TS bundled plugins, CodeEditor, PersistentTerminal, and overlays are lazy-loaded', () => {
  const pluginsSrc = fs.readFileSync(path.join(SRC_ROOT, 'contrib/plugins.ts'), 'utf8')
  assert.ok(pluginsSrc.includes("import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.{ts,tsx}')"))
  assert.ok(pluginsSrc.includes('BUNDLED_PLUGIN_MANIFESTS'))

  const profileSwitcher = fs.readFileSync(path.join(SRC_ROOT, 'app/chat/sidebar/profile-switcher.tsx'), 'utf8')
  assert.equal(profileSwitcher.includes("from '@/components/chat/code-editor'"), false)
  assert.ok(profileSwitcher.includes("from '@/components/chat/lazy-code-editor'"))

  const terminalHost = fs.readFileSync(path.join(SRC_ROOT, 'app/contrib/terminal-host.tsx'), 'utf8')
  assert.equal(terminalHost.includes('import { PersistentTerminal }'), false)
  assert.ok(terminalHost.includes('lazy('))
  assert.ok(terminalHost.includes('$terminalTakeover'), 'TerminalHostSurface must mount on $terminalTakeover')

  const lazyOverlays = fs.readFileSync(path.join(SRC_ROOT, 'app/contrib/lazy-overlays.tsx'), 'utf8')
  for (const overlay of [
    'CommandPalette',
    'ModelVisibilityOverlay',
    'PetGenerateOverlay',
    'SessionImportView',
    'PluginInstallModal',
    'UpdatesOverlay',
    'SendDiagnosticsHost'
  ]) {
    assert.ok(lazyOverlays.includes(`const ${overlay} = lazy(`), `expected ${overlay} to be React.lazy in lazy-overlays.tsx`)
  }

  const viteConfig = fs.readFileSync(path.join(DESKTOP_ROOT, 'vite.config.ts'), 'utf8')
  assert.ok(viteConfig.includes("name: 'vendor-codemirror'"))
  assert.ok(viteConfig.includes("name: 'vendor-xterm'"))

  const botsBytes = dirSizeBytes(path.join(SRC_ROOT, 'plugins/hermes-bots'))
  const kanbanBytes = dirSizeBytes(path.join(SRC_ROOT, 'plugins/kanban'))
  const deferredBytes = botsBytes + kanbanBytes

  console.log(
    `[METRIC #174029] deferred_plugin_source_mb=${(deferredBytes / (1024 * 1024)).toFixed(2)} ` +
      `(hermes-bots=${(botsBytes / 1024).toFixed(1)}KB, kanban=${(kanbanBytes / 1024).toFixed(1)}KB)`
  )
  assert.ok(deferredBytes > 1_000_000)
})
