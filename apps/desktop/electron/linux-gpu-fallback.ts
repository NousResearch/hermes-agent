/**
 * Linux GPU-child software fallback for #124843.
 *
 * On Mesa/Wayland (Intel iGPU, no NVIDIA driver) the Chromium GPU child can
 * fail initialization (`GPU process launch failed: error_code=1002`) and —
 * instead of crashing — retry inside a sub-zygote forever: ~20 spinning
 * threads, repeated `/dev/dri/renderD128` opens, no `--type=gpu-process`,
 * ~350% CPU from launch with no recovery. Chromium never surfaces a fatal,
 * so the app must bound the retry itself: one relaunch into software
 * rendering, then a sticky per-version marker so the next boot goes straight
 * to software. An app update re-probes the GPU once instead of degrading
 * forever.
 *
 * Deliberately reactive, not proactive: a healthy Mesa/Wayland stack (Brave
 * renders the same node at ~1% CPU) keeps full acceleration. The fallback
 * engages only on a witnessed GPU launch failure/crash, two consecutive
 * mid-boot aborts, or a sticky marker from a prior recovery.
 *
 * Skipped when software rendering is already on (remote-display path,
 * NVIDIA SwiftShader path, `HERMES_DESKTOP_DISABLE_GPU=1`, `--disable-gpu`),
 * and never when `HERMES_DESKTOP_DISABLE_GPU=0` keeps the GPU on.
 *
 * Pure + dependency-free so it can be unit-tested and called before app ready.
 * `--disable-gpu` argv helpers are reused from windows-stack-cookie-fallback
 * (one spelling per concept) — they are platform-agnostic despite the name.
 */

import fs from 'node:fs'
import path from 'node:path'

import { INSTALL_STAMP, type InstallStamp } from './install-stamp'
import { launchBuildIdentity, launchMarkerNeedsReprobe } from './launch-build-identity'
import { alreadyHasDisableGpu, isHermesDesktopGpuOverrideOff } from './windows-stack-cookie-fallback'

export const LINUX_GPU_FALLBACK_MARKER_FILENAME = 'linux-gpu-fallback.json'

/** Consecutive mid-boot aborts required before falling back to software. */
export const BOOT_ABORTS_BEFORE_LINUX_GPU_FALLBACK = 2

/**
 * How long after the first window reveals a GPU-child death still counts as
 * this launch failing to bring the GPU up. Later deaths (session logout or OOM
 * killing the GPU child, a driver reset after suspend) are runtime events that
 * Chromium recovers from itself; pinning every future launch to software
 * rendering for them turned healthy hosts into 4-9 core CPU burns (#131321, #141753).
 */
export const LINUX_GPU_DEATH_WITNESS_GRACE_MS = 60_000

export interface LinuxGpuBootWindow {
  /** The first window is on screen. Only the first call counts. */
  revealed: () => void
  /** A GPU death now is a runtime event: no recovery ladder may relaunch or write a fallback for it. */
  afterBootWindow: () => boolean
}

/**
 * One boot clock per Linux launch, whatever the GPU vendor: the `--disable-gpu`
 * ladder (Mesa, AMD, Intel, NVIDIA) and the NVIDIA ANGLE ladder both read it,
 * so a late crash pins neither.
 */
export function createLinuxGpuBootWindow(
  options: { platform?: NodeJS.Platform | string; now?: () => number } = {}
): LinuxGpuBootWindow {
  const linux = (options.platform ?? process.platform) === 'linux'
  const now = options.now ?? Date.now
  let revealedAt: number | null = null

  return {
    revealed: () => {
      if (linux) {
        revealedAt ??= now()
      }
    },
    afterBootWindow: () => revealedAt !== null && now() - revealedAt > LINUX_GPU_DEATH_WITNESS_GRACE_MS
  }
}

/**
 * Seconds after the main window reveals before the #124843 silent-retry check
 * looks for a GPU child: long enough that a healthy host's GPU child exists,
 * short enough that a sub-zygote spinning at ~350% CPU gets bounded fast.
 */
export const LINUX_GPU_SILENT_RETRY_GRACE_S = 30

/** `child-process-gone` reasons that witness a broken GPU child. */
// `launch-failed` is the reason Electron actually emits (`Details['reason']`);
// `launch-failure` never arrives but stays so a legacy spelling still matches.
const GPU_FAILURE_REASONS = new Set(['crashed', 'launch-failed', 'launch-failure'])

/** Marker reason for a GPU-child death, keyed on Electron's real reason spelling. */
export function linuxGpuFallbackReasonForDeath(reason: unknown): LinuxGpuFallbackReason {
  const normalized = String(reason || '').toLowerCase()

  return normalized === 'launch-failed' || normalized === 'launch-failure' ? 'gpu-launch-failure' : 'gpu-crash'
}

export type LinuxGpuMarkerState = 'booting' | 'fallback' | 'ok'

export type LinuxGpuFallbackReason = 'gpu-launch-failure' | 'gpu-crash' | 'boot-loop'

export interface LinuxGpuMarker {
  state: LinuxGpuMarkerState
  /** Why the fallback engaged (state === 'fallback'). */
  reason?: LinuxGpuFallbackReason
  /** App version that entered fallback — a version change triggers a re-probe. */
  version?: string
  /** Artifact identity beyond the version label (source builds all read 0.0.0):
   *  a rebuild that changes it triggers the same one-shot GPU re-probe. */
  build?: string
  /** Consecutive aborted boots observed so far (state === 'booting'). */
  bootAborts?: number
  /** This boot is a GPU re-probe after an app update; an abort returns
   *  straight to fallback instead of restarting the two-strike count. */
  reprobe?: boolean
}

export function linuxGpuMarkerPath(userDataDir: string): string {
  return path.join(String(userDataDir || ''), LINUX_GPU_FALLBACK_MARKER_FILENAME)
}

const FALLBACK_REASONS: readonly string[] = ['gpu-launch-failure', 'gpu-crash', 'boot-loop']

export function parseLinuxGpuMarker(raw: unknown): LinuxGpuMarker | null {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const record = raw as Record<string, unknown>
  const state = record.state

  if (state !== 'booting' && state !== 'fallback' && state !== 'ok') {
    return null
  }

  const marker: LinuxGpuMarker = { state }

  if (typeof record.reason === 'string' && FALLBACK_REASONS.includes(record.reason)) {
    marker.reason = record.reason as LinuxGpuFallbackReason
  }

  if (typeof record.version === 'string' && record.version) {
    marker.version = record.version
  }

  if (typeof record.build === 'string' && record.build) {
    marker.build = record.build
  }

  const aborts = Number(record.bootAborts)

  if (Number.isInteger(aborts) && aborts > 0) {
    marker.bootAborts = aborts
  }

  if (record.reprobe === true) {
    marker.reprobe = true
  }

  return marker
}

export function readLinuxGpuMarker(
  userDataDir: string,
  { readFileSync = fs.readFileSync } = {}
): LinuxGpuMarker | null {
  try {
    const raw = JSON.parse(readFileSync(linuxGpuMarkerPath(userDataDir), 'utf8'))

    return parseLinuxGpuMarker(raw)
  } catch {
    return null
  }
}

export function writeLinuxGpuMarker(
  userDataDir: string,
  marker: LinuxGpuMarker,
  {
    mkdirSync = fs.mkdirSync,
    writeFileSync = fs.writeFileSync
  }: {
    mkdirSync?: typeof fs.mkdirSync
    writeFileSync?: typeof fs.writeFileSync
  } = {}
): void {
  const dir = String(userDataDir || '')

  if (!dir) {
    return
  }

  mkdirSync(dir, { recursive: true })
  writeFileSync(linuxGpuMarkerPath(dir), `${JSON.stringify(marker)}\n`, 'utf8')
}

/**
 * Build identity recorded on this launch's marker: the baked install stamp when
 * the bundle carries one (source installs all report version 0.0.0, so the
 * stamp is what moves on a rebuild), the version label alone otherwise.
 */
export function linuxGpuBuildIdentity(
  appVersion?: string,
  installStamp: Readonly<Pick<InstallStamp, 'commit' | 'builtAt' | 'dirty'>> | null = INSTALL_STAMP
): string {
  const version = String(appVersion ?? '')

  return version ? launchBuildIdentity({ appVersion: version, installStamp }) : ''
}

export function linuxGpuFallbackMarker(
  reason: LinuxGpuFallbackReason,
  appVersion?: string,
  buildIdentity: string = linuxGpuBuildIdentity(appVersion)
): LinuxGpuMarker {
  const marker: LinuxGpuMarker = { state: 'fallback', reason }

  if (appVersion) {
    marker.version = appVersion
  }

  if (buildIdentity && buildIdentity !== appVersion) {
    marker.build = buildIdentity
  }

  return marker
}

/**
 * After the main window is revealed: keep the sticky fallback when we
 * launched with software rendering, otherwise mark a clean boot so future
 * launches trust the GPU again.
 */
export function linuxGpuMarkerAfterSuccessfulBoot(options: {
  fallbackActive: boolean
  appVersion?: string
  buildIdentity?: string
}): LinuxGpuMarker {
  if (!options.fallbackActive) {
    return { state: 'ok' }
  }

  return linuxGpuFallbackMarker(
    'gpu-launch-failure',
    options.appVersion,
    options.buildIdentity ?? linuxGpuBuildIdentity(options.appVersion)
  )
}

/**
 * A deliberate exit before the first window (a clean quit mid-boot, the runtime --no-sandbox
 * restart) settles this launch's `booting` witness as `ok`. Left behind, the next launch reads
 * it as a boot abort or a failed re-probe and engages software rendering. A sticky fallback
 * keeps its marker.
 */
export function clearLinuxGpuBootMarker(
  userDataDir: string,
  fallbackSticky: boolean,
  platform: NodeJS.Platform = process.platform
): void {
  if (fallbackSticky || platform !== 'linux') {
    return
  }

  try {
    writeLinuxGpuMarker(userDataDir, linuxGpuMarkerAfterSuccessfulBoot({ fallbackActive: false }))
  } catch {
    void 0
  }
}

export interface LinuxGpuLaunchDecision {
  enable: boolean
  reason: string | null
  /** Marker to persist immediately, before GPU children start. */
  nextMarker: LinuxGpuMarker
}

/**
 * Single launch-time transition: decide whether this Linux launch disables
 * GPU hardware acceleration AND what the marker becomes for crash-detection
 * on the next launch. Same lifecycle as the Windows sandbox fallback:
 * sticky per app version, two-strike boot-loop detection, one post-update
 * re-probe.
 */
export function decideLinuxGpuLaunch(
  options: {
    platform?: NodeJS.Platform | string
    argv?: readonly string[]
    env?: NodeJS.ProcessEnv
    marker?: LinuxGpuMarker | null
    appVersion?: string
    buildIdentity?: string
    remoteDisplayReason?: string | null
    nvidiaFallbackActive?: boolean
  } = {}
): LinuxGpuLaunchDecision {
  const appVersion = String(options.appVersion || '')
  const buildIdentity = options.buildIdentity ?? linuxGpuBuildIdentity(appVersion)

  if ((options.platform ?? process.platform) !== 'linux') {
    return { enable: false, reason: null, nextMarker: { state: 'booting' } }
  }

  const argv = options.argv ?? process.argv
  const env = options.env ?? process.env
  const marker = options.marker ?? null

  // A user who forced GPU back on owns that call — even over a sticky marker. That boot is
  // the recovery path this file documents, so it must not leave the stale fallback marker
  // behind: keeping it makes `main.ts` sticky again, the next override-free launch re-engages
  // software rendering (`sticky-fallback`) and only an app-version change would clear it.
  if (isHermesDesktopGpuOverrideOff(env)) {
    return { enable: false, reason: null, nextMarker: { state: 'booting' } }
  }

  if (alreadyHasDisableGpu(argv, env)) {
    // Honor the explicit flag; keep the marker lifecycle unchanged. When the
    // relaunch path set the flag, the fallback marker it wrote is preserved.
    const nextMarker: LinuxGpuMarker = marker?.state === 'fallback' ? marker : { state: 'booting' }

    return { enable: true, reason: 'already-enabled', nextMarker }
  }

  // The remote-display and NVIDIA paths already force software rendering;
  // don't pile a second fallback on top of theirs.
  if (options.remoteDisplayReason || options.nvidiaFallbackActive) {
    return { enable: false, reason: null, nextMarker: { state: 'booting' } }
  }

  if (marker?.state === 'fallback') {
    if (launchMarkerNeedsReprobe(marker, { appVersion, buildIdentity })) {
      // App updated (or source checkout rebuilt — every source build reads
      // 0.0.0, so the install stamp is the identity that moves) since the
      // fallback engaged: re-probe the GPU once instead of degrading forever.
      return {
        enable: false,
        reason: null,
        nextMarker: { state: 'booting', reprobe: true, bootAborts: 0 }
      }
    }

    return {
      enable: true,
      reason: `sticky-fallback (${marker.reason ?? 'gpu-launch-failure'})`,
      nextMarker: { ...marker, version: marker.version || appVersion || undefined }
    }
  }

  if (marker?.state === 'booting') {
    const abortsObserved = (marker.bootAborts ?? 0) + 1

    if (marker.reprobe) {
      // The one post-update GPU re-probe aborted → back to fallback.
      return {
        enable: true,
        reason: 'reprobe-failed (boot-loop)',
        nextMarker: linuxGpuFallbackMarker('boot-loop', appVersion, buildIdentity)
      }
    }

    if (abortsObserved >= BOOT_ABORTS_BEFORE_LINUX_GPU_FALLBACK) {
      return {
        enable: true,
        reason: 'boot-loop',
        nextMarker: linuxGpuFallbackMarker('boot-loop', appVersion, buildIdentity)
      }
    }

    return {
      enable: false,
      reason: null,
      nextMarker: { state: 'booting', bootAborts: abortsObserved }
    }
  }

  // No marker, or a clean `ok` from the previous run.
  return { enable: false, reason: null, nextMarker: { state: 'booting' } }
}

/**
 * True when a Linux GPU child died with launch-failure/crash evidence and we
 * should one-shot relaunch with `--disable-gpu` before Chromium's retry loop
 * burns the machine (#124843). Bounded: once per process (caller tracks
 * `relaunchAttempted`), sticky across boots via the marker the caller writes.
 */
export function shouldRelaunchForLinuxGpuCrash(options: {
  platform?: NodeJS.Platform | string
  details?: { type?: string; reason?: string } | null
  alreadySoftware?: boolean
  relaunchAttempted?: boolean
}): boolean {
  if ((options.platform ?? process.platform) !== 'linux') {
    return false
  }

  if (options.alreadySoftware || options.relaunchAttempted) {
    return false
  }

  const type = String(options.details?.type || '').toLowerCase()

  if (type !== 'gpu') {
    return false
  }

  return GPU_FAILURE_REASONS.has(String(options.details?.reason || '').toLowerCase())
}

/**
 * Exit status Chromium uses to SIGTERM its GPU process when it never became
 * usable (#121954): the sandbox-blocked GPU child dies pre-main on an
 * FD-ownership violation and the browser prints "GPU process isn't usable.
 * Goodbye." before SIGTERMing it. Node reports signal deaths as `null`
 * exitCode + `signalName: 'SIGTERM'`; Electron serializes that as 143.
 */
export const GPU_CHILD_SANDBOX_SIGTERM_EXIT = 143

export type LinuxGpuDeathPath = 'no-sandbox' | 'disable-gpu' | null

/**
 * Coalesced recovery decision for one Linux GPU-child death (#86073, #124843,
 * #121954). One death produces exactly one bounded relaunch:
 *
 * - The sandbox signature (SIGTERM/143, #121954) is tried FIRST: that host
 *   matrix shows `--disable-gpu` still crashes, so software fallback would
 *   waste the one shot. `alreadyNoSandbox` covers a sticky/relaunched
 *   `--no-sandbox` boot, `sandboxRelaunchAttempted` the one-shot guard.
 * - Any other GPU failure reason (crashed / launch-failure, #124843) falls to
 *   the software ladder — including the RELAPSE after a `--no-sandbox`
 *   relaunch died again: that second death proves the sandbox was not the
 *   (only) problem, so the next bounded step is `--disable-gpu`.
 * - null when the death matches neither ladder or both are spent/already on.
 *
 * Pure so tests never boot Electron; the caller owns the relaunch flags.
 */
export function linuxGpuChildDeathPath(options: {
  platform?: NodeJS.Platform | string
  details?: { type?: string; reason?: string; exitCode?: number | null; signalName?: string | null } | null
  alreadyNoSandbox?: boolean
  alreadySoftware?: boolean
  sandboxRelaunchAttempted?: boolean
  softwareRelaunchAttempted?: boolean
  /** The GPU survived this boot's witness window; Chromium recovers a later death itself. */
  runtimeDeath?: boolean
}): LinuxGpuDeathPath {
  if ((options.platform ?? process.platform) !== 'linux' || options.runtimeDeath) {
    return null
  }

  const type = String(options.details?.type || '').toLowerCase()

  if (type !== 'gpu') {
    return null
  }

  const reason = String(options.details?.reason || '').toLowerCase()

  const sandboxSignature =
    options.details?.exitCode === GPU_CHILD_SANDBOX_SIGTERM_EXIT &&
    String(options.details?.signalName || '').toUpperCase() === 'SIGTERM'

  if (sandboxSignature && !options.alreadyNoSandbox && !options.sandboxRelaunchAttempted) {
    return 'no-sandbox'
  }

  if (GPU_FAILURE_REASONS.has(reason) && !options.alreadySoftware && !options.softwareRelaunchAttempted) {
    return 'disable-gpu'
  }

  return null
}

/**
 * #97616: `HERMES_DESKTOP_DISABLE_GPU=1` must fully prevent the GPU process,
 * not just compositing. `disableHardwareAcceleration()` alone provably still
 * spawns a GPU child (which then fails error_code=1002 on AMD/Mesa). The
 * remote-display detection reasons keep their long-standing compositing-only
 * behavior; only the explicit env override gains the spawn-blocking switch.
 */
export function disableGpuSwitchNeededForReason(remoteDisplayReason: string | null): boolean {
  return typeof remoteDisplayReason === 'string' && remoteDisplayReason.startsWith('override')
}

/**
 * #124843 silent-retry manifestation: the app boots "successfully" (window
 * reveals, marker flips to ok) while a sub-zygote retries GPU init forever —
 * no `child-process-gone` event ever fires. N seconds after the main window
 * reveals, the absence of a `--type=gpu-process` child on a boot that was
 * supposed to have one means the retry loop is running: engage the sticky
 * software fallback. A GPU child present, a non-Linux host, software already
 * on, or the check run before the grace window elapsed all decline.
 */
export function shouldEngageSilentGpuRetryFallback(options: {
  platform?: NodeJS.Platform | string
  gpuChildPresent?: boolean
  graceElapsed?: boolean
  alreadySoftware?: boolean
}): boolean {
  if ((options.platform ?? process.platform) !== 'linux') {
    return false
  }

  if (options.alreadySoftware || !options.graceElapsed || options.gpuChildPresent) {
    return false
  }

  return true
}
