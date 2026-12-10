/**
 * Loud flake telemetry for the Desktop core E2E suite.
 *
 * Parses Playwright's structured JSON report (`test-results/core/results.json`),
 * finds every test that failed on an earlier attempt and passed on retry
 * (`status === 'flaky'`), and surfaces it through:
 *  - GitHub Actions `::warning::` annotations naming the exact file, line, test
 *    title, and initial error;
 *  - a `FLAKY` Markdown table appended to `$GITHUB_STEP_SUMMARY`;
 *  - `flaky_count` and `has_flaky` outputs written to `$GITHUB_OUTPUT` so the
 *    workflow retains/uploads attempt-1 traces, screenshots, and HTML reports
 *    whenever a shard passes via retry.
 */
import * as fs from 'node:fs'
import * as path from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

const DEFAULT_REPO_PREFIX = 'apps/desktop/e2e/core'
const MAX_ERROR_LENGTH = 300
// CSI and OSC ANSI escape sequences Playwright embeds in assertion diffs.
const ANSI_ESCAPE_RE = new RegExp(
  `${String.fromCharCode(0x1b)}(?:\\[[0-9;?]*[ -/]*[@-~]|\\][^${String.fromCharCode(0x07)}]*(?:${String.fromCharCode(0x07)}|${String.fromCharCode(0x1b)}\\\\))`,
  'g'
)

export interface PlaywrightJsonError {
  message?: string
  value?: string
  stack?: string
  location?: { file: string; line: number; column: number }
}

export interface PlaywrightJsonAttachment {
  name: string
  contentType: string
  path?: string
}

export interface PlaywrightJsonResult {
  retry: number
  status: string
  duration: number
  error?: PlaywrightJsonError
  errors?: PlaywrightJsonError[]
  attachments?: PlaywrightJsonAttachment[]
}

export interface PlaywrightJsonTest {
  status: string
  expectedStatus?: string
  projectName?: string
  results: PlaywrightJsonResult[]
}

export interface PlaywrightJsonSpec {
  title: string
  file: string
  line: number
  column?: number
  ok?: boolean
  tests: PlaywrightJsonTest[]
}

export interface PlaywrightJsonSuite {
  title: string
  file?: string
  line?: number
  column?: number
  specs?: PlaywrightJsonSpec[]
  suites?: PlaywrightJsonSuite[]
}

export interface PlaywrightJsonReport {
  config?: { rootDir?: string }
  suites?: PlaywrightJsonSuite[]
  stats?: {
    expected?: number
    skipped?: number
    unexpected?: number
    flaky?: number
    duration?: number
  }
}

export interface FlakyTestRecord {
  repoFile: string
  specFile: string
  line: number
  title: string
  attempts: number
  initialStatus: string
  initialDurationMs: number
  retryDurationMs: number
  initialError: string
  retainedArtifacts: string[]
}

export interface CollectFlakyOptions {
  repoPrefix?: string
  repoRoot?: string
}

export interface FlakeFormatOptions {
  shard?: string
  artifactName?: string
}

export interface RunFlakeReportOptions extends CollectFlakyOptions, FlakeFormatOptions {
  resultsPath: string
  stepSummaryPath?: string
  githubOutputPath?: string
  stdout?: Pick<NodeJS.WriteStream, 'write'>
}

export interface RunFlakeReportResult {
  flakyTests: FlakyTestRecord[]
  missingReport: boolean
  parseError?: string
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

function resolveRepoFile(
  specFile: string,
  rootDir: string | undefined,
  repoRoot: string | undefined,
  repoPrefix: string
): string {
  const normalizedSpec = toPosix(specFile)

  if (rootDir && repoRoot && normalizedSpec) {
    const absolute = path.resolve(rootDir, normalizedSpec)
    const relative = toPosix(path.relative(repoRoot, absolute))

    if (relative && !relative.startsWith('..') && !path.isAbsolute(relative)) {
      return relative
    }
  }

  if (!normalizedSpec) {
    return repoPrefix
  }

  const normalizedPrefix = toPosix(repoPrefix).replace(/\/+$/, '')

  if (normalizedSpec.startsWith(`${normalizedPrefix}/`) || normalizedSpec === normalizedPrefix) {
    return normalizedSpec
  }

  return normalizedPrefix ? `${normalizedPrefix}/${normalizedSpec}` : normalizedSpec
}

function extractInitialError(result: PlaywrightJsonResult | undefined): string {
  if (!result) {
    return 'no error recorded'
  }

  const candidates: PlaywrightJsonError[] = [...(result.errors ?? []), ...(result.error ? [result.error] : [])]

  for (const candidate of candidates) {
    const raw = candidate.message ?? candidate.value ?? candidate.stack

    if (!raw) {
      continue
    }

    const cleaned = stripAnsi(raw)
      .split(/\r?\n/)
      .map(line => line.trim())
      .filter(Boolean)
      .join(' | ')

    if (cleaned) {
      return cleaned.length > MAX_ERROR_LENGTH ? `${cleaned.slice(0, MAX_ERROR_LENGTH)}…` : cleaned
    }
  }

  return `${result.status || 'failed'} with no error message`
}

function collectRetainedArtifacts(results: PlaywrightJsonResult[], expectedStatus: string): string[] {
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

function toFlakyRecord(
  spec: PlaywrightJsonSpec,
  test: PlaywrightJsonTest,
  suiteTitles: string[],
  rootDir: string | undefined,
  repoRoot: string | undefined,
  repoPrefix: string
): FlakyTestRecord {
  const expectedStatus = test.expectedStatus ?? 'passed'
  const results = test.results ?? []
  const firstFailure = results.find(r => r.status !== expectedStatus && r.status !== 'skipped') ?? results[0]
  const passingAttempt = [...results].reverse().find(r => r.status === expectedStatus) ?? results[results.length - 1]
  const specFile = toPosix(spec.file)
  const titleParts = [...suiteTitles, spec.title].filter(Boolean)

  return {
    repoFile: resolveRepoFile(specFile, rootDir, repoRoot, repoPrefix),
    specFile,
    line: spec.line ?? 0,
    title: titleParts.join(' › '),
    attempts: results.length,
    initialStatus: firstFailure?.status ?? 'failed',
    initialDurationMs: firstFailure?.duration ?? 0,
    retryDurationMs: passingAttempt?.duration ?? 0,
    initialError: extractInitialError(firstFailure),
    retainedArtifacts: collectRetainedArtifacts(results, expectedStatus)
  }
}

function walkSuite(
  suite: PlaywrightJsonSuite,
  ancestors: string[],
  rootDir: string | undefined,
  repoRoot: string | undefined,
  repoPrefix: string,
  out: FlakyTestRecord[]
): void {
  const isFileSuite = Boolean(suite.file && suite.title === suite.file)
  const nextAncestors = !isFileSuite && suite.title ? [...ancestors, suite.title] : ancestors

  for (const spec of suite.specs ?? []) {
    for (const test of spec.tests ?? []) {
      if (test.status === 'flaky') {
        out.push(toFlakyRecord(spec, test, nextAncestors, rootDir, repoRoot, repoPrefix))
      }
    }
  }

  for (const child of suite.suites ?? []) {
    walkSuite(child, nextAncestors, rootDir, repoRoot, repoPrefix, out)
  }
}

/** Extract every flaky test (failed on an earlier attempt, passed on retry) from a Playwright JSON report. */
export function collectFlakyTests(
  report: PlaywrightJsonReport,
  options: CollectFlakyOptions = {}
): FlakyTestRecord[] {
  const repoPrefix = options.repoPrefix ?? DEFAULT_REPO_PREFIX
  const rootDir = report.config?.rootDir
  const out: FlakyTestRecord[] = []

  for (const suite of report.suites ?? []) {
    walkSuite(suite, [], rootDir, options.repoRoot, repoPrefix, out)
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
export function formatFlakyStepSummary(
  flakyTests: FlakyTestRecord[],
  options: FlakeFormatOptions = {}
): string {
  if (flakyTests.length === 0) {
    return ''
  }

  const shardTag = options.shard ? ` (shard ${options.shard})` : ''
  const noun = flakyTests.length === 1 ? 'test' : 'tests'
  const artifactRef = options.artifactName ? `the \`${options.artifactName}\` artifact` : 'the shard artifact'

  const lines = [
    `### FLAKY: Desktop core E2E${shardTag} — ${flakyTests.length} ${noun} passed on retry`,
    '',
    `> This shard passed only after in-job test-level retry. Attempt-1 failure traces, screenshots, \`results.json\`, and the HTML report are retained in ${artifactRef}.`,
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

/** Read a Playwright JSON report and emit warnings, step summary, and GitHub outputs. */
export function runFlakeReport(options: RunFlakeReportOptions): RunFlakeReportResult {
  const stdout = options.stdout ?? process.stdout

  if (!fs.existsSync(options.resultsPath)) {
    appendIfSet(options.githubOutputPath, formatFlakyGithubOutputs([]))

    return { flakyTests: [], missingReport: true }
  }

  let report: PlaywrightJsonReport

  try {
    report = JSON.parse(fs.readFileSync(options.resultsPath, 'utf8')) as PlaywrightJsonReport
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error)
    const shardTag = options.shard ? ` (shard ${options.shard})` : ''

    stdout.write(
      `::warning title=${escapeWorkflowProperty(`Desktop core E2E flake report${shardTag}`)}::` +
        `${escapeWorkflowData(`Could not parse ${options.resultsPath}: ${detail}`)}\n`
    )
    appendIfSet(options.githubOutputPath, formatFlakyGithubOutputs([]))

    return { flakyTests: [], missingReport: false, parseError: detail }
  }

  const flakyTests = collectFlakyTests(report, {
    repoPrefix: options.repoPrefix,
    repoRoot: options.repoRoot
  })

  for (const record of flakyTests) {
    stdout.write(`${formatFlakyAnnotation(record, { shard: options.shard })}\n`)
  }

  const summary = formatFlakyStepSummary(flakyTests, {
    shard: options.shard,
    artifactName: options.artifactName
  })

  if (summary) {
    appendIfSet(options.stepSummaryPath, `\n${summary}`)
  }

  appendIfSet(options.githubOutputPath, formatFlakyGithubOutputs(flakyTests))

  return { flakyTests, missingReport: false }
}

function main(argv: string[]): void {
  const { values } = parseArgs({
    args: argv,
    options: {
      results: { type: 'string', default: 'test-results/core/results.json' },
      shard: { type: 'string' },
      'artifact-name': { type: 'string' },
      'repo-prefix': { type: 'string', default: DEFAULT_REPO_PREFIX },
      'repo-root': { type: 'string' }
    }
  })

  const defaultRepoRoot = path.resolve(import.meta.dirname, '..', '..', '..', '..')

  runFlakeReport({
    resultsPath: path.resolve(values.results),
    shard: values.shard,
    artifactName: values['artifact-name'],
    repoPrefix: values['repo-prefix'],
    repoRoot: values['repo-root'] ? path.resolve(values['repo-root']) : defaultRepoRoot,
    stepSummaryPath: process.env.GITHUB_STEP_SUMMARY,
    githubOutputPath: process.env.GITHUB_OUTPUT
  })
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main(process.argv.slice(2))
}
