import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { load } from 'js-yaml'
import { expect, test } from 'vitest'
import { listJobs, planTracker } from '../tests/install/e2e-assets/red-tracker.mjs'

const TESTED = '0123456789abcdef0123456789abcdef01234567'
const MAIN_TIP = 'fedcba9876543210fedcba9876543210fedcba98'
const run = (conclusion) => ({ display_title: `Canary E2E on ${TESTED}`, conclusion, html_url: 'https://example.test/runs/1', head_sha: MAIN_TIP, created_at: '2026-09-26T19:24:13Z' })
const leg = (name, conclusion, step) => ({ name, conclusion, html_url: `https://example.test/job/${name.length}`, steps: step ? [{ name: 'checkout', conclusion: 'success' }, { name: step, conclusion }] : [] })

test('one tracker: a red run opens it, the next red run rewrites it, a green run closes it', () => {
  const jobs = [
    leg('windows: installer-script -> hermes-update (v2026.9.24 -> HEAD) / e2e', 'cancelled', 'Install v2026.9.24 (installer-script)'),
    leg('windows: installer-script+desktop -> hermes-update (HEAD -> NEXT) / e2e', 'cancelled', 'Install HEAD (installer-script+desktop)'),
    leg('linux: installer-script -> hermes-update (HEAD -> NEXT) / install & update', 'success'),
    leg('linux: installer-script -> installer-script (HEAD -> NEXT) / install & update', 'skipped'),
  ]

  const opened = planTracker(run('cancelled'), jobs, null)
  expect(opened.action).toBe('open')
  expect(opened.title).toBe(`Canary E2E on ${TESTED} is red (2 jobs)`)
  // Both Windows legs hung in the same driver step: one class, not two.
  expect(opened.body).toContain('**2 × cancelled in step `Install <ref>`**')
  expect(opened.body).not.toContain('linux:')

  expect(planTracker(run('failure'), jobs, { number: 7 }).action).toBe('update')
  expect(planTracker(run('success'), [jobs[2]], { number: 7 }).action).toBe('close')
  expect(planTracker(run('success'), [jobs[2]], null).action).toBe('none')
})

test('a run replaced while pending (cancelled, no jobs) leaves the tracker alone', () => {
  expect(planTracker(run('cancelled'), [], null).action).toBe('none')
  expect(planTracker(run('cancelled'), [], { number: 7 }).action).toBe('none')
  // A run cancelled after its jobs started still reports them.
  expect(planTracker(run('cancelled'), [leg('Full CI pipeline / e2e', 'cancelled', 'Run e2e tests')], null).action).toBe('open')
})

test('the tracker names the commit under test, never the workflow_run head', () => {
  const failed = [leg('Full CI pipeline / Python tests / e2e', 'failure', 'Run e2e tests')]
  for (const plan of [planTracker(run('failure'), failed, null), planTracker(run('success'), [], { number: 7 })]) {
    expect(plan.body).toContain(TESTED)
    expect(plan.body).not.toContain(MAIN_TIP.slice(0, 10))
  }
})

test('non-gating diagnostic Linux failures never block closing or pollute the red list', () => {
  const diag = leg('Build diagnostic Linux bundle (linux-x64) / bundled linux-x64 (linux-x64)', 'failure', 'Audit bundle architecture')
  const diagSmoke = leg('Build diagnostic Linux bundle (linux-arm64) / Smoke Linux arm64 AppImage / Linux install and chat', 'failure', 'Install and chat on Linux')
  const passed = leg('Full CI pipeline / Python tests / unit', 'success')
  expect(planTracker(run('success'), [passed, diag, diagSmoke], { number: 7 }).action).toBe('close')
  expect(planTracker(run('success'), [passed, diag, diagSmoke], null).action).toBe('none')

  const realFail = leg('Build signed release candidates (win32-bundle) / Assemble and stage', 'failure', 'Assemble')
  const opened = planTracker(run('failure'), [diag, diagSmoke, realFail], null)
  expect(opened.action).toBe('open')
  expect(opened.title).toContain('(1 job)')
  expect(opened.body).toContain('win32-bundle')
  expect(opened.body).not.toContain('Build diagnostic Linux bundle')
})

test('manual replay of a failed run with only diagnostic Linux failures closes the tracker', () => {
  const diag = leg('Build diagnostic Linux bundle (linux-x64) / bundled linux-x64 (linux-x64)', 'failure', 'Audit bundle architecture')
  const passed = leg('Stable release is green', 'success')
  expect(planTracker(run('failure'), [passed, diag], { number: 7 }).action).toBe('close')
  expect(planTracker(run('failure'), [passed, diag], null).action).toBe('none')
  // A failure with no red jobs at all (no diagnostic explanation) still opens/updates fail-closed.
  expect(planTracker(run('failure'), [passed], null).action).toBe('open')
  // A cancelled run is never reclassified as green.
  const diagCancelled = leg('Build diagnostic Linux bundle (linux-x64) / bundled linux-x64 (linux-x64)', 'cancelled', 'Audit')
  expect(planTracker(run('cancelled'), [passed, diagCancelled], { number: 7 }).action).toBe('update')
})

test('a replay never counts the run\'s own tracker job as a release failure', () => {
  // continue-on-error keeps the release going, but the jobs API still reports the failed tracker job.
  const tracker = leg('Update the install-e2e-red tracker', 'failure', 'Open, update or close the tracker')
  const passed = leg('Stable release is green', 'success')
  expect(planTracker(run('success'), [passed, tracker], { number: 7 }).action).toBe('close')
  expect(planTracker(run('failure'), [passed, tracker], { number: 7 }).action).toBe('close')
  const realFail = leg('Build signed release candidates (win32-bundle) / Assemble and stage', 'failure', 'Assemble')
  const opened = planTracker(run('failure'), [tracker, realFail], null)
  expect(opened.title).toContain('(1 job)')
  expect(opened.body).not.toContain('Update the install-e2e-red tracker')
})

const LOCAL = './.github/workflows/'
const workflow = (file) => load(readFileSync(new URL(`../.github/workflows/${file}`, import.meta.url), 'utf8')).jobs

/** Every job a workflow runs, named as GitHub lists it, and whether its failure fails the caller. */
function* jobsOf(file, gating, prefix = '') {
  for (const [id, job] of Object.entries(workflow(file))) {
    const name = prefix + String(job.name ?? id).replace(/\$\{\{.*?\}\}/g, 'x')
    const gates = gating(id) && job['continue-on-error'] !== true
    if (job.uses?.startsWith(LOCAL)) yield* jobsOf(job.uses.slice(LOCAL.length), () => gates, `${name} / `)
    else yield { id, name, gates }
  }
}

test('the tracker counts exactly the jobs that can fail a canary', () => {
  const release = workflow('stable-release.yml')
  const gating = new Set(['complete'])
  for (const id of gating) {
    // No canary runs these two (lanes.POLICY_JOBS), so what only they require, Hermes Light, gates no canary.
    if (!['publishable', 'publish-commit'].includes(id)) for (const need of [release[id].needs ?? []].flat()) gating.add(need)
  }
  // The first two run only on stable releases. A failed purge already leaves purge-cdn green, so its red is a setup failure.
  const exempt = new Set(['canary-catch-up', 'stable-store', 'purge-cdn'])
  const jobs = [...jobsOf('stable-release.yml', (id) => gating.has(id))].filter((job) => !exempt.has(job.id))
  expect(new Set(jobs.map((job) => job.gates))).toEqual(new Set([true, false]))

  const counted = (name) => planTracker(run('success'), [leg(name, 'failure')], null).action === 'open'
  expect(jobs.filter((job) => !job.gates && counted(job.name)).map((job) => job.name)).toEqual([])
  expect(jobs.filter((job) => job.gates && !counted(job.name)).map((job) => job.name)).toEqual([])
})

// A real execFileSync failure, as gh's own would read: stderr carried in the message.
const ghFails = (stderr) => () => execFileSync(process.execPath, ['-e', `process.stderr.write(${JSON.stringify(stderr)}); process.exit(1)`], { encoding: 'utf8', stdio: 'pipe' })

test('the job listing reads 50 per page and retries only a transient gh failure', async () => {
  const job = { name: 'linux / e2e', conclusion: 'failure', html_url: 'https://example.test/job/1', steps: [] }
  for (const [stderr, retried] of [['gh: Server Error (HTTP 502)\n', true], ['gh: Not Found (HTTP 404)\n', false]]) {
    const calls = []
    const waits = []
    const run = (args) => {
      calls.push(args)
      if (calls.length === 1) ghFails(stderr)()
      return `${JSON.stringify(job)}\n`
    }
    const listing = listJobs('o/r', '502', { run, wait: async (ms) => { waits.push(ms) } })
    if (retried) {
      expect(await listing).toEqual([job])
    } else {
      await expect(listing).rejects.toThrow('HTTP 404')
    }
    expect(calls.length).toBe(retried ? 2 : 1)
    expect(waits.length).toBe(retried ? 1 : 0)
    expect(calls[0]).toContain('repos/o/r/actions/runs/502/jobs?per_page=50')
  }
})
