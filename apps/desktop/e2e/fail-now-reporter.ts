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
}

/** The block one failed test prints: its title and location, then every error it raised. */
export function formatFailure({ title, file, line, status, durationMs, errors }: FailureFacts): string {
  const lines = [`✘ failed now: ${title} (${file}:${line}) ${status} after ${(durationMs / 1000).toFixed(1)}s`]

  for (const error of errors) {
    const text = (error.message ?? error.value ?? 'an error with no message').trim()
    lines.push(...(text.length > MAX_MESSAGE ? `${text.slice(0, MAX_MESSAGE)}…` : text).split('\n').map(row => `    ${row}`))

    if (error.location) {
      lines.push(`    at ${error.location.file}:${error.location.line}:${error.location.column}`)
    }
  }

  return lines.join('\n')
}

export default class FailNowReporter implements Reporter {
  onTestEnd(test: TestCase, result: TestResult): void {
    // A skip is not a failure. An interrupted test with no error is one the run stopped before it
    // could fail; one with errors is the test a cancelled job was stuck in, the case this is for.
    if (
      result.status === test.expectedStatus ||
      result.status === 'skipped' ||
      (result.status === 'interrupted' && result.errors.length === 0)
    ) {
      return
    }

    const facts: FailureFacts = {
      title: test.titlePath().filter(Boolean).join(' › '),
      file: path.relative(process.cwd(), test.location.file),
      line: test.location.line,
      status: result.status,
      durationMs: result.duration,
      errors: result.errors
    }

    process.stdout.write(`${formatFailure(facts)}\n`)
  }
}
