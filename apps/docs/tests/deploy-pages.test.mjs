import assert from 'node:assert/strict';
import test from 'node:test';
import deploy from '../scripts/deploy-pages.cjs';

const create = 'POST /repos/{owner}/{repo}/pages/deployments';
const cancelRoute = 'POST /repos/{owner}/{repo}/pages/deployments/{deployment_id}/cancel';

// Each status is what one GET answers; an Error entry is thrown by that GET instead.
function fixture(statuses) {
  const calls = [];
  const core = {getIDToken: async () => 'oidc', info() {}, warning() {}, setOutput: (...v) => calls.push(v)};
  const github = {request: async (route, payload) => {
    calls.push([route, payload]);
    if (route.startsWith('GET')) {
      const status = statuses.shift();
      if (status instanceof Error) throw status;
      return {data: {status}};
    }
    return {data: {id: 42, page_url: 'https://example.test'}};
  }};
  return {calls, args: {core, github, context: {repo: {owner: 'o', repo: 'r'}, sha: 'abc'},
    artifactId: '123', wait: async () => {}}};
}

const httpError = status => Object.assign(Error(`HTTP ${status}`), {status});
const routes = (calls, route) => calls.filter(([r]) => r === route);

test('publishes the upload receipt, without relying on a second artifact listing', async () => {
  const {args, calls} = fixture(['syncing_files', 'succeed']);
  await deploy(args);
  assert.deepEqual(calls.map(([key]) => key), [
    'POST /repos/{owner}/{repo}/pages/deployments',
    'GET /repos/{owner}/{repo}/pages/deployments/{deployment_id}',
    'GET /repos/{owner}/{repo}/pages/deployments/{deployment_id}', 'page_url']);
  assert.deepEqual(calls[0][1], {owner: 'o', repo: 'r', artifact_id: 123, pages_build_version: 'abc', oidc_token: 'oidc'});
  assert.equal(calls[1][1].deployment_id, 42);
  assert.equal(calls.at(-1)[1], 'https://example.test');
});

for (const [label, statuses, success, posts] of [
  ['service failure heals', ['deployment_failed', 'succeed'], true, 2],
  ['second failure remains red', ['deployment_failed', 'deployment_failed'], false, 2],
  ['bad content', ['deployment_content_failed'], false, 1],
  ['external cancellation', ['deployment_cancelled'], false, 1],
  ['lost deployment', ['deployment_lost'], false, 1],
]) test(label, async () => {
  const {args, calls} = fixture(statuses);
  if (success) await deploy(args); else await assert.rejects(deploy(args), /Pages:/);
  assert.equal(calls.filter(([r]) => r.startsWith('POST')).length, posts);
});

test('the retry resubmits the same upload receipt', async () => {
  const {args, calls} = fixture(['deployment_failed', 'succeed']);
  await deploy(args);
  const creates = routes(calls, create);
  assert.equal(creates.length, 2);
  assert.deepEqual(creates[1][1], creates[0][1]);
});

test('failed status reads are tolerated up to the action error budget', async () => {
  const {args, calls} = fixture([httpError(503), httpError(404), ...Array(7).fill(httpError(502)), 'succeed']);
  await deploy(args);
  assert.equal(routes(calls, create).length, 1);
  assert.equal(routes(calls, cancelRoute).length, 0);
  assert.equal(calls.at(-1)[1], 'https://example.test');
});

test('a deployment is cancelled before the step fails on status read errors', async () => {
  const {args, calls} = fixture(Array(10).fill(httpError(403)));
  await assert.rejects(deploy(args), /HTTP 403/);
  assert.equal(routes(calls, create).length, 1);
  assert.equal(routes(calls, cancelRoute).length, 1);
});

test('a timeout may resubmit only after the service confirms cancellation', async () => {
  for (const [afterCancel, ok] of [
    [['deployment_cancelled'], true],
    // The first reads after a cancel can still show the old state.
    [['syncing_files', httpError(502), 'deployment_cancelled'], true],
    [['syncing_files', 'syncing_files', 'syncing_files', 'deployment_cancelled'], false],
  ]) {
    const {args, calls} = fixture(['syncing_files', ...afterCancel, 'succeed']);
    let t = 0;
    args.now = () => t;
    args.wait = async () => { t += 600_000; };
    if (ok) await deploy(args); else await assert.rejects(deploy(args), /Timeout reached; deployment status syncing_files/);
    assert.equal(routes(calls, cancelRoute).length, 1);
    assert.equal(routes(calls, create).length, ok ? 2 : 1);
  }
});
