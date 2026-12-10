/**
 * Print each failing test's errors the moment it fails.
 *
 * The `list` reporter prints error details only in its end-of-run summary. A lane whose
 * failures each burn a 30-60 s wait reaches its job timeout first, the job is cancelled, and
 * the log names the failed tests without a single error (the 12-02 and 12-03 canaries' core
 * E2E did exactly that). This reporter writes them as the run goes, beside `list`.
 */
import path from 'node:path'

import type { Reporter, TestCase, TestError, TestResult } from '@playwright/test/reporter'

const MAX_MESSAGE = 3000

interface FailureFacts {
  title: string
  file: string
  line: number
  status: TestResult['status']
  durationMs: number
  errors: Pick<TestError, 'message' | 'value' | 'location'>[]
  attempt?: number
  maxAttempts?: number
}

interface FlakyPassFacts {
  title: string
  file: string
  line: number
  durationMs: number
  attempt: number
  maxAttempts: number
}

/** The block one failed test prints: its title and location, then every error it raised. */
export function formatFailure({
  title,
  file,
  line,
  status,
  durationMs,
  errors,
  attempt,
  maxAttempts
}: FailureFacts): string {
  const attemptNote =
    attempt !== undefined && maxAttempts !== undefined && maxAttempts > 1
      ? ` [attempt ${attempt}/${maxAttempts}${attempt < maxAttempts ? ', retrying' : ''}]`
      : ''
  const lines = [
    `✘ failed now: ${title} (${file}:${line}) ${status} after ${(durationMs / 1000).toFixed(1)}s${attemptNote}`
  ]

  for (const error of errors) {
    const text = (error.message ?? error.value ?? 'an error with no message').trim()
    lines.push(...(text.length > MAX_MESSAGE ? `${text.slice(0, MAX_MESSAGE)}…` : text).split('\n').map(row => `    ${row}`))

    if (error.location) {
      lines.push(`    at ${error.location.file}:${error.location.line}:${error.location.column}`)
    }
  }

  return lines.join('\n')
}

/** The one-line notice printed immediately when a failed test passes on retry. */
export function formatFlakyPass({ title, file, line, durationMs, attempt, maxAttempts }: FlakyPassFacts): string {
  return `⚠ FLAKY: ${title} (${file}:${line}) passed on retry after ${(durationMs / 1000).toFixed(1)}s [attempt ${attempt}/${maxAttempts}]`
}

export default class FailNowReporter implements Reporter {
  onTestEnd(test: TestCase, result: TestResult): void {
    const title = test.titlePath().filter(Boolean).join(' › ')
    const file = path.relative(process.cwd(), test.location.file)
    const maxAttempts = test.retries + 1
    const attempt = result.retry + 1

    if (result.status === test.expectedStatus) {
      if (result.retry > 0 && test.outcome() === 'flaky') {
        process.stdout.write(
          `${formatFlakyPass({
            title,
            file,
            line: test.location.line,
            durationMs: result.duration,
            attempt,
            maxAttempts
          })}\n`
        )
      }

      return
    }

    // A skip is not a failure. An interrupted test with no error is one the run stopped before it
    // could fail; one with errors is the test a cancelled job was stuck in, the case this is for.
    if (result.status === 'skipped' || (result.status === 'interrupted' && result.errors.length === 0)) {
      return
    }

    const facts: FailureFacts = {
      title,
      file,
      line: test.location.line,
      status: result.status,
      durationMs: result.duration,
      errors: result.errors,
      ...(maxAttempts > 1 ? { attempt, maxAttempts } : {})
    }

    process.stdout.write(`${formatFailure(facts)}\n`)
  }
}
