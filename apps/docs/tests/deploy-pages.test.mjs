import assert from 'node:assert/strict';
import test from 'node:test';
import deploy from '../scripts/deploy-pages.cjs';

function fixture(statuses) {
  const calls = [];
  const core = {getIDToken: async () => 'oidc', info() {}, setOutput: (...v) => calls.push(v)};
  const github = {request: async (route, payload) => {
    calls.push([route, payload]);
    if (route.startsWith('GET')) return {data: {status: statuses.shift()}};
    return {data: {id: 42, page_url: 'https://example.test'}};
  }};
  return {calls, args: {core, github, context: {repo: {owner: 'o', repo: 'r'}, sha: 'abc'},
    artifactId: '123', wait: async () => {}}};
}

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
