import { type RefObject, useRef, useState } from 'react'

import type { DesktopConnectionConfigInput, DesktopConnectionProbeResult } from '@/global'
import { useI18n } from '@/i18n'
import type { NotificationInput } from '@/store/notifications'

import type { RemoteSetupHost } from './use-remote-setup'

// A main-process IPC that never settles leaves the Test button spinning forever — the
// "stuck on CONNECTING" report. Main bounds its own HTTP calls, so this is a backstop:
// the UI must always recover and be able to say why.
const TEST_IPC_DEADLINE_MS = 20_000

function withDeadline<T>(promise: Promise<T>, fallbackMessage: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(fallbackMessage)), TEST_IPC_DEADLINE_MS)
    promise.then(
      value => {
        clearTimeout(timer)
        resolve(value)
      },
      error => {
        clearTimeout(timer)
        reject(error)
      }
    )
  })
}

interface RemoteConnectionTestOptions {
  host: RemoteSetupHost
  url: string
  payload: DesktopConnectionConfigInput
  canTest: boolean
  authResolved: boolean
  targetSeq: RefObject<number>
  acceptProbe: (result: DesktopConnectionProbeResult) => void
  notify: (notice: NotificationInput) => void
}

export interface RemoteConnectionTest {
  testing: boolean
  error: string | null
  success: string | null
  // The last passing test covered exactly the payload on screen.
  passed: boolean
  invalidateTest: () => void
  clearTestOutcome: () => void
  reportError: (err: unknown, title?: string, kind?: 'error' | 'warning') => void
  test: () => Promise<void>
}

/** Test/feedback leg of the remote editor: one generation per test, fenced by target and payload. */
export function useRemoteConnectionTest(options: RemoteConnectionTestOptions): RemoteConnectionTest {
  const { t } = useI18n()
  const g = t.settings.gateway
  const { host, url, payload, canTest, authResolved, targetSeq, acceptProbe, notify } = options
  const [testing, setTesting] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)
  const [testedKey, setTestedKey] = useState<string | null>(null)
  const testSeq = useRef<number>(0)
  const payloadKey: string = JSON.stringify(payload)
  const currentKey = useRef<string>(payloadKey)
  currentKey.current = payloadKey

  const invalidateTest = (): void => {
    testSeq.current += 1
    setTesting(false)
    setTestedKey(null)
    setError(null)
    setSuccess(null)
  }

  // A retargeted probe drops the verdict but keeps the last error visible.
  const clearTestOutcome = (): void => {
    testSeq.current += 1
    setTesting(false)
    setTestedKey(null)
    setSuccess(null)
  }

  const reportError = (err: unknown, title: string = g.testFailed, kind: 'error' | 'warning' = 'error'): void => {
    const raw: string = err instanceof Error ? err.message : String(err || '')
    // An Error with an empty message (Windows can surface those, e.g. a wrapped
    // AggregateError) must still produce the generic failure copy, not a blank toast.
    const message: string = raw.trim() || title
    setError(message)
    notify({ kind, title, message })
  }

  const reportSuccess = (message: string): void => {
    setSuccess(message)
    notify({ kind: 'success', title: g.reachableTitle, message })
  }

  const test = async (): Promise<void> => {
    if (!canTest) {
      return
    }

    const target: number = targetSeq.current
    const seq: number = ++testSeq.current

    const current = (): boolean =>
      target === targetSeq.current && seq === testSeq.current && payloadKey === currentKey.current

    setTesting(true)
    setError(null)
    setSuccess(null)
    setTestedKey(null)

    try {
      if (!authResolved) {
        const result = await withDeadline(
          window.hermesDesktop.probeConnectionConfig(url),
          g.testFailed
        )

        if (current()) {
          acceptProbe(result)

          if (!result.reachable || result.authMode === 'unknown') {
            reportError(result.error || g.probeError)
          }
        }

        return
      }

      const result = await withDeadline(
        window.hermesDesktop.testConnectionConfig(payload),
        g.testFailed
      )

      if (!current()) {
        return
      }

      if (result.ok === false || result.reachable === false) {
        throw new Error(result.error || g.testFailed)
      }

      reportSuccess(
        (host === 'first-run' ? t.install.testSucceeded : g.connectedTo)(
          result.baseUrl || url,
          result.version ?? undefined
        )
      )
      setTestedKey(payloadKey)
    } catch (err) {
      if (current()) {
        reportError(err)
      }
    } finally {
      // The spinner belongs to the newest test, not to the payload it started with: an
      // edit mid-flight used to leave `testing` true forever (stuck "CONNECTING").
      if (seq === testSeq.current) {
        setTesting(false)
      }
    }
  }

  return {
    testing,
    error,
    success,
    passed: testedKey === payloadKey,
    invalidateTest,
    clearTestOutcome,
    reportError,
    test
  }
}
