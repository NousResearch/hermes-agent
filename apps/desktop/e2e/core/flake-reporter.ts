/**
 * Core-only Playwright reporter for loud flake telemetry.
 *
 * Saves Playwright's canonical `FullConfig` and root `Suite` in `onBegin` and
 * reads `suite.allTests()` in `onEnd`, surfacing every test with
 * `test.outcome() === 'flaky'` through:
 *  - GitHub Actions `::warning::` annotations naming the exact file, line, test
 *    title, and attempt-1 error;
 *  - a `FLAKY` Markdown table appended to `$GITHUB_STEP_SUMMARY`;
 *  - `flaky_count` and `has_flaky` outputs written to `$GITHUB_OUTPUT` so
 *    `e2e-desktop-core.yml` uploads attempt-1 traces, screenshots, `results.json`,
 *    and the HTML report whenever a shard passes via retry.
 */
import * as fs from 'node:fs'
import * as path from 'node:path'

import type { FullConfig, FullResult, Reporter, Suite, TestCase, TestError, TestResult } from '@playwright/test/reporter'

const MAX_ERROR_LENGTH = 300
const DEFAULT_REPO_ROOT = path.resolve(import.meta.dirname, '..', '..', '..', '..')
// CSI and OSC ANSI escape sequences Playwright embeds in assertion diffs.
const ANSI_ESCAPE_RE = new RegExp(
  `${String.fromCharCode(0x1b)}(?:\\[[0-9;?]*[ -/]*[@-~]|\\][^${String.fromCharCode(0x07)}]*(?:${String.fromCharCode(0x07)}|${String.fromCharCode(0x1b)}\\\\))`,
  'g'
)

export interface FlakyTestRecord {
  repoFile: string
  specFile: string
  line: number
  title: string
  attempts: number
  initialStatus: TestResult['status']
  initialDurationMs: number
  retryDurationMs: number
  initialError: string
  retainedArtifacts: string[]
}

export interface FlakeFormatOptions {
  shard?: string
  artifactName?: string
}

export interface FlakeReporterOptions {
  artifactName?: string
  repoRoot?: string
  stepSummaryPath?: string
  githubOutputPath?: string
  stdout?: Pick<NodeJS.WriteStream, 'write'>
}

function toPosix(filePath: string): string {
  return filePath.replaceAll('\\', '/')
}

export function stripAnsi(text: string): string {
  return text.replace(ANSI_ESCAPE_RE, '')
}

function escapeWorkflowProperty(value: string): string {
  return value
    .replaceAll('%', '%25')
    .replaceAll('\r', '%0D')
    .replaceAll('\n', '%0A')
    .replaceAll(':', '%3A')
    .replaceAll(',', '%2C')
}

function escapeWorkflowData(value: string): string {
  return value.replaceAll('%', '%25').replaceAll('\r', '%0D').replaceAll('\n', '%0A')
}

function escapeMarkdownCell(value: string): string {
  return value.replaceAll('\r\n', ' ').replaceAll('\n', ' ').replaceAll('|', '\\|').trim()
}

function formatInlineCode(value: string): string {
  const safe = escapeMarkdownCell(value)
  const fence = safe.includes('`') ? '``' : '`'

  return `${fence}${safe.startsWith('`') || safe.endsWith('`') ? ` ${safe} ` : safe}${fence}`
}

function formatSeconds(durationMs: number): string {
  return `${(durationMs / 1000).toFixed(1)}s`
}

function resolveRepoFile(file: string, rootDir: string, repoRoot: string): string {
  const relativeToRepo = toPosix(path.relative(repoRoot, file))

  if (relativeToRepo && !relativeToRepo.startsWith('..') && !path.isAbsolute(relativeToRepo)) {
    return relativeToRepo
  }

  return toPosix(path.relative(rootDir, file)) || toPosix(file)
}

function formatTestTitle(test: TestCase): string {
  // Playwright's titlePath() is [root (''), projectName, fileSuite, ...describes, testTitle].
  const scoped = test.titlePath().slice(3).filter(Boolean)

  return scoped.length > 0 ? scoped.join(' › ') : test.title
}

/** Collapse error text to one capped line: ANSI stripped, lines trimmed, blank lines dropped. */
export function formatInitialError(text: string): string {
  const cleaned = stripAnsi(text)
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
    .join(' | ')

  return cleaned.length > MAX_ERROR_LENGTH ? `${cleaned.slice(0, MAX_ERROR_LENGTH)}…` : cleaned
}

/**
 * The text Playwright's JSON reporter records for an error (its `formatError`, without colours):
 * the message, its source snippet, the stack frames, then each `[cause]:` in turn.
 */
function errorText(error: TestError): string {
  const message = error.message || error.value || ''

  if (!error.stack && !error.location) {
    return message
  }

  const lines = error.stack ? error.stack.split('\n') : []
  const firstFrame = lines.findIndex(line => line.startsWith('    at '))
  const frames = firstFrame === -1 ? [] : lines.slice(firstFrame)
  const tokens = [lines.slice(0, firstFrame === -1 ? undefined : firstFrame).join('\n') || message]

  if (error.snippet) {
    tokens.push('', stripAnsi(error.snippet))
  }

  if (frames.length > 0) {
    tokens.push(frames.join('\n'))
  }

  if (error.cause) {
    tokens.push(`[cause]: ${errorText(error.cause)}`)
  }

  return tokens.join('\n')
}

function extractInitialError(result: TestResult | undefined): string {
  if (!result) {
    return 'no error recorded'
  }

  const candidates: TestError[] = [...(result.errors ?? []), ...(result.error ? [result.error] : [])]

  for (const candidate of candidates) {
    const cleaned = formatInitialError(errorText(candidate))

    if (cleaned) {
      return cleaned
    }
  }

  return `${result.status || 'failed'} with no error message`
}

function collectRetainedArtifacts(results: TestResult[], expectedStatus: TestCase['expectedStatus']): string[] {
  const names = new Set<string>()

  for (const result of results) {
    if (result.status === expectedStatus) {
      continue
    }

    for (const attachment of result.attachments ?? []) {
      if (attachment.name) {
        names.add(attachment.name)
      }
    }
  }

  return [...names]
}

/** Convert Playwright's flaky `TestCase` instances into normalized records. */
export function collectFlakyTests(
  tests: readonly TestCase[],
  rootDir: string,
  repoRoot: string = DEFAULT_REPO_ROOT
): FlakyTestRecord[] {
  const out: FlakyTestRecord[] = []

  for (const test of tests) {
    if (test.outcome() !== 'flaky') {
      continue
    }

    const results = test.results ?? []
    const firstFailure = results.find(r => r.status !== test.expectedStatus && r.status !== 'skipped') ?? results[0]
    const passingAttempt =
      [...results].reverse().find(r => r.status === test.expectedStatus) ?? results[results.length - 1]
    const specFile = toPosix(path.relative(rootDir, test.location.file))

    out.push({
      repoFile: resolveRepoFile(test.location.file, rootDir, repoRoot),
      specFile,
      line: test.location.line,
      title: formatTestTitle(test),
      attempts: results.length,
      initialStatus: firstFailure?.status ?? 'failed',
      initialDurationMs: firstFailure?.duration ?? 0,
      retryDurationMs: passingAttempt?.duration ?? 0,
      initialError: extractInitialError(firstFailure),
      retainedArtifacts: collectRetainedArtifacts(results, test.expectedStatus)
    })
  }

  return out
}

/** Format one GitHub Actions `::warning::` annotation line for a flaky test. */
export function formatFlakyAnnotation(record: FlakyTestRecord, options: FlakeFormatOptions = {}): string {
  const shardTag = options.shard ? ` (shard ${options.shard})` : ''
  const title = `FLAKY Desktop core E2E${shardTag}`
  const props = [`file=${escapeWorkflowProperty(record.repoFile)}`]

  if (record.line > 0) {
    props.push(`line=${record.line}`)
  }

  props.push(`title=${escapeWorkflowProperty(title)}`)

  const label = record.specFile ? `${record.specFile} › ${record.title}` : record.title
  const message =
    `${label} failed on attempt 1 ` +
    `(${record.initialStatus}, ${formatSeconds(record.initialDurationMs)}) and passed on retry ` +
    `(attempt ${record.attempts}/${record.attempts}). Initial error: ${record.initialError}`

  return `::warning ${props.join(',')}::${escapeWorkflowData(message)}`
}

/** Format a `$GITHUB_STEP_SUMMARY` Markdown FLAKY table, or `""` when there are no flakes. */
export function formatFlakyStepSummary(flakyTests: FlakyTestRecord[], options: FlakeFormatOptions = {}): string {
  if (flakyTests.length === 0) {
    return ''
  }

  const shardTag = options.shard ? ` (shard ${options.shard})` : ''
  const noun = flakyTests.length === 1 ? 'test' : 'tests'
  const artifactRef = options.artifactName ? `the \`${options.artifactName}\` artifact` : 'the shard artifact'

  const lines = [
    `### FLAKY: Desktop core E2E${shardTag} — ${flakyTests.length} ${noun} passed on retry`,
    '',
    `> These tests failed on attempt 1 and passed on an in-job retry. Attempt-1 failure traces, screenshots, \`results.json\`, and the HTML report are retained in ${artifactRef}.`,
    '',
    '| Spec | Test | Attempts | Attempt 1 | Initial error | Retained artifacts |',
    '|---|---|---|---|---|---|'
  ]

  for (const record of flakyTests) {
    const specLoc = record.line > 0 ? `${record.specFile}:${record.line}` : record.specFile
    const artifacts = record.retainedArtifacts.length > 0 ? record.retainedArtifacts.join(', ') : 'none'

    lines.push(
      `| ${formatInlineCode(specLoc)} ` +
        `| ${escapeMarkdownCell(record.title)} ` +
        `| ${record.attempts} ` +
        `| ${escapeMarkdownCell(record.initialStatus)} (${formatSeconds(record.initialDurationMs)}) ` +
        `| ${formatInlineCode(record.initialError)} ` +
        `| ${escapeMarkdownCell(artifacts)} |`
    )
  }

  return `${lines.join('\n')}\n`
}

/** Format `GITHUB_OUTPUT` lines so downstream steps know whether any test flaked. */
export function formatFlakyGithubOutputs(flakyTests: FlakyTestRecord[]): string {
  return `flaky_count=${flakyTests.length}\nhas_flaky=${flakyTests.length > 0 ? 'true' : 'false'}\n`
}

function appendIfSet(targetPath: string | undefined, content: string): void {
  if (!targetPath || !content) {
    return
  }

  fs.appendFileSync(targetPath, content, 'utf8')
}

export default class FlakeReporter implements Reporter {
  private readonly options: FlakeReporterOptions
  private config: FullConfig | undefined
  private suite: Suite | undefined

  constructor(options: FlakeReporterOptions = {}) {
    this.options = options
  }

  printsToStdio(): boolean {
    return false
  }

  onBegin(config: FullConfig, suite: Suite): void {
    this.config = config
    this.suite = suite
  }

  onEnd(_result: FullResult): void {
    const stdout = this.options.stdout ?? process.stdout
    const rootDir = this.config?.rootDir ?? process.cwd()
    const repoRoot = this.options.repoRoot ?? DEFAULT_REPO_ROOT
    const shard = this.config?.shard ? `${this.config.shard.current}/${this.config.shard.total}` : undefined
    const artifactName = this.options.artifactName ?? (process.env.HERMES_E2E_CORE_ARTIFACT || undefined)
    const stepSummaryPath = this.options.stepSummaryPath ?? process.env.GITHUB_STEP_SUMMARY
    const githubOutputPath = this.options.githubOutputPath ?? process.env.GITHUB_OUTPUT

    const flakyTests = this.suite ? collectFlakyTests(this.suite.allTests(), rootDir, repoRoot) : []

    for (const record of flakyTests) {
      stdout.write(`${formatFlakyAnnotation(record, { shard })}\n`)
    }

    const summary = formatFlakyStepSummary(flakyTests, { shard, artifactName })

    if (summary) {
      appendIfSet(stepSummaryPath, `\n${summary}`)
    }

    appendIfSet(githubOutputPath, formatFlakyGithubOutputs(flakyTests))
  }
}
