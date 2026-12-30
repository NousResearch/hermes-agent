#!/usr/bin/env node
/**
 * Keep ONE tracking issue in step with the latest automatic Canary release run.
 *
 * Run by .github/workflows/stable-release.yml (`track-canary-red`) after every
 * Canary release run (and manually via .github/workflows/install-e2e-red.yml
 * for dry-run preview/replay). A red run (any gating job failed, was cancelled,
 * or timed out) opens the issue labelled `install-e2e-red`, or rewrites the
 * body of the one already open, so the issue always names the CURRENT red jobs
 * and the run that produced them. A green run closes it with a pointer to that
 * run. Never a second issue and never a comment per red run: subscribers hear
 * about the open and the close, and the body is the live state in between.
 *
 *   node tests/install/e2e-assets/red-tracker.mjs --run-id <id> [--conclusion <result>] [--dry-run]
 *
 * Needs GH_TOKEN (issues: write, actions: read) and GITHUB_REPOSITORY.
 */
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { retryTransient } from '../../../scripts/build/transient-failures.mjs';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

export const LABEL = 'install-e2e-red';
const RED = new Set(['failure', 'cancelled', 'timed_out', 'startup_failure']);
// The jobs API reports a continue-on-error job as `failure`, though it fails nothing.
const NON_GATING = [
  /^\w+ diagnostic /,
  /^Full CI pipeline \/ Desktop perf \(advisory\) \//,
  /^Install and update E2E \/ Prepare [^/]+ leg inputs$/,
  /^Update the install-e2e-red tracker$/,
  /^Post the canary status to Discord$/,
];
const MAX_ROWS = 60;

/** A job whose failure does not make the release red. @param {{name?: string}} job */
const nonGating = (job) => NON_GATING.some((pattern) => pattern.test(String(job.name || '')));

/**
 * Decide what the tracker does for one completed run. Pure, so the policy is
 * testable without GitHub.
 *
 * The run is named by its display title, which carries the commit under test
 * (canary-e2e.yml's run-name). Its head_sha is main's tip when the
 * workflow_run event fired, not that commit.
 *
 * @param {{display_title: string, conclusion: string | null, html_url: string, created_at: string}} run
 * @param {{name: string, conclusion: string | null, html_url: string, steps?: {name: string, conclusion: string | null}[]}[]} jobs
 * @param {{number: number} | null} openIssue
 * @returns {{action: 'open' | 'update' | 'close' | 'none', title?: string, body?: string}}
 */
export function planTracker(run, jobs, openIssue) {
  // A run a newer one replaced while it was still pending ends cancelled with
  // no jobs: nothing ran, so it says nothing about the commit.
  if (run.conclusion === 'cancelled' && jobs.length === 0) return { action: 'none' };
  const nonGatingRed = jobs.filter((j) => RED.has(String(j.conclusion)) && nonGating(j));
  const red = jobs.filter((j) => RED.has(String(j.conclusion)) && !nonGating(j));
  const nonGatingOnlyFailure = run.conclusion === 'failure' && red.length === 0 && nonGatingRed.length > 0;
  const effectiveConclusion = nonGatingOnlyFailure ? 'success' : run.conclusion;
  const runRed = RED.has(String(effectiveConclusion)) || red.length > 0;
  if (!runRed) {
    if (effectiveConclusion === 'success' && openIssue) {
      return { action: 'close', body: `**${run.display_title}** is green: ${run.html_url}. Closing; the next red run opens a fresh tracker.` };
    }
    return { action: 'none' };
  }
  // Group by (conclusion, step) so 34 legs cancelled in the same step read as
  // one failure class, not 34 unrelated reds.
  /** @type {Map<string, typeof red>} */
  const classes = new Map();
  for (const job of red) {
    const step = (job.steps || []).find((s) => RED.has(String(s.conclusion)))?.name || '(no step reported)';
    // "Install v2026.9.24 (installer-script)" and "Install HEAD (installer-script+desktop)"
    // are the same step of the driver; the leg name already carries ref and method.
    const phase = step.replace(/\bv\d{4}\.\d+\.\d+(?:\.\d+)?\b|\bHEAD\b|\bNEXT\b/g, '<ref>').replace(/\s*\([^)]*\)\s*$/, '');
    const key = `${job.conclusion} in step \`${phase}\``;
    if (!classes.has(key)) classes.set(key, []);
    classes.get(key)?.push(job);
  }
  const lines = [
    `**${run.display_title}** (${run.html_url}, started ${run.created_at}) finished **${run.conclusion}** with ${red.length} red job(s).`,
    '',
    'This issue is rewritten in place by `.github/workflows/stable-release.yml` (`track-canary-red`) after every Canary release run, and closed by the first green one. Root-cause each class below; a historical-release limitation that cannot be fixed goes into `tests/install/e2e-assets/known-failures.json`.',
    '',
    '### Red jobs by failure class',
  ];
  let rows = 0;
  for (const [key, members] of [...classes].sort((a, b) => b[1].length - a[1].length)) {
    lines.push('', `**${members.length} × ${key}**`, '');
    for (const job of members) {
      if (rows >= MAX_ROWS) break;
      lines.push(`- [${job.name}](${job.html_url})`);
      rows += 1;
    }
  }
  if (red.length > rows) lines.push('', `…and ${red.length - rows} more; see the run's jobs list.`);
  const title = `${run.display_title} is red (${red.length} job${red.length === 1 ? '' : 's'})`;
  return { action: openIssue ? 'update' : 'open', title, body: lines.join('\n') };
}

/** @param {string[]} args @returns {string} */
function gh(args) {
  return execFileSync('gh', args, { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
}

/**
 * The run's jobs. Large release runs can consistently 502 at 100 jobs/page (see
 * waiver.JOBS_PAGE_SIZE), so read 50. Only this read is retried: replaying a later issue
 * creation could create two trackers.
 * @param {string} repo
 * @param {string} runId
 * @param {{ run?: (args: string[]) => string, wait?: (ms: number) => Promise<void> }} [io]
 * @returns {Promise<{name: string, conclusion: string | null, html_url: string, steps: {name: string, conclusion: string | null}[]}[]>}
 */
export async function listJobs(repo, runId, { run = gh, wait } = {}) {
  const listing = await retryTransient(async () => run(['api', '--paginate', `repos/${repo}/actions/runs/${runId}/jobs?per_page=50`,
    '--jq', '.jobs[] | {name, conclusion, html_url, steps: [.steps[]? | {name, conclusion}]}']), { label: 'List release jobs', wait });
  return listing.split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
}

async function main() {
  const { values } = parseArgs({
    options: {
      'run-id': { type: 'string' },
      conclusion: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
    },
  });
  const repo = process.env.GITHUB_REPOSITORY;
  const runId = values['run-id'];
  if (!repo || !runId || !/^\d+$/.test(runId)) throw new Error('need GITHUB_REPOSITORY and a numeric --run-id');
  const run = JSON.parse(gh(['api', `repos/${repo}/actions/runs/${runId}`]));
  // When invoked from inside the same workflow run (track-canary-red), the run's API
  // conclusion is still null until the job exits; accept the verdict from needs.complete.result.
  if (values.conclusion) run.conclusion = values.conclusion;
  const jobs = await listJobs(repo, runId);
  const open = JSON.parse(gh(['api', `repos/${repo}/issues?labels=${LABEL}&state=open&per_page=5`]))
    .filter((/** @type {any} */ i) => !i.pull_request);
  const openIssue = open.length ? { number: open[0].number } : null;
  const plan = planTracker(run, jobs, openIssue);
  const redCount = jobs.filter((j) => RED.has(String(j.conclusion)) && !nonGating(j)).length;
  console.log(`run ${runId}: conclusion=${run.conclusion} red-jobs=${redCount} open-tracker=${openIssue ? `#${openIssue.number}` : 'none'} -> ${plan.action}`);
  if (values['dry-run'] || plan.action === 'none') {
    if (plan.body) console.log(`\n--- ${plan.title || 'comment'} ---\n${plan.body}`);
    return;
  }
  if (plan.action === 'open') {
    gh(['label', 'create', LABEL, '--repo', repo, '--force', '--color', 'B60205',
      '--description', 'The latest automatic Canary E2E run is red (managed by install-e2e-red.yml)']);
    const url = gh(['issue', 'create', '--repo', repo, '--label', LABEL, '--title', String(plan.title), '--body', String(plan.body)]);
    console.log(`opened ${url.trim()}`);
  } else if (plan.action === 'update' && openIssue) {
    gh(['api', '-X', 'PATCH', `repos/${repo}/issues/${openIssue.number}`, '-f', `title=${plan.title}`, '-f', `body=${plan.body}`]);
    console.log(`updated #${openIssue.number} in place`);
  } else if (plan.action === 'close' && openIssue) {
    gh(['issue', 'comment', String(openIssue.number), '--repo', repo, '--body', String(plan.body)]);
    gh(['issue', 'close', String(openIssue.number), '--repo', repo]);
    console.log(`closed #${openIssue.number}`);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  await main();
}
