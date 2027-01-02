// actions/deploy-pages discovers the artifact by name even when this job just uploaded it.
// The two list responses can disagree. Submit the uploader's artifact_id to Pages directly.
const deployments = '/repos/{owner}/{repo}/pages/deployments';
const deployment = `${deployments}/{deployment_id}`;
const waitFor = ms => new Promise(resolve => setTimeout(resolve, ms));
const terminal = new Set(['succeed', 'deployment_failed', 'deployment_content_failed',
  'deployment_cancelled', 'deployment_lost']);
// actions/deploy-pages@368f825 defaults: timeout, reporting interval and backoff, error_count.
const TIMEOUT = 600_000;
const INTERVAL = 5000;
const MAX_INTERVAL = 30_000;
const BACKOFF = 1.5;
const MAX_STATUS_ERRORS = 10;
// The status read right after a cancel can still show the old state. Read it a few more times,
// at the same backoff, before deciding the cancellation is unconfirmed.
const CANCEL_CHECKS = 3;

async function attempt({github, context, core, artifactId, wait = waitFor, now = Date.now}) {
  const id = Number(artifactId);
  if (!/^\d+$/.test(artifactId) || !Number.isSafeInteger(id) || id < 1) throw Error('Missing or invalid Pages upload receipt');
  const {data} = await github.request(`POST ${deployments}`, {...context.repo, artifact_id: id,
    pages_build_version: context.sha, oidc_token: await core.getIDToken()});
  const params = {...context.repo, deployment_id: data.id || data.status_url?.split('/').pop() || context.sha};
  let live = true;
  const cancel = () => {
    live = false;
    return github.request(`POST ${deployment}/cancel`, params);
  };
  const interrupted = () => { cancel().finally(() => process.exit(1)); };
  process.once('SIGINT', interrupted);
  process.once('SIGTERM', interrupted);
  // Like the action, any failed status read is tolerated until the error budget is spent.
  let errors = 0;
  const readStatus = async () => {
    let status;
    try {
      ({data: {status}} = await github.request(`GET ${deployment}`, params));
    } catch (error) {
      errors += 1;
      core.warning(`Pages status request failed (${errors}/${MAX_STATUS_ERRORS}): ${error.status ?? error.message}`);
      if (errors >= MAX_STATUS_ERRORS) throw error;
      return undefined;
    }
    if (terminal.has(status)) live = false;
    core.info(`Pages deployment ${params.deployment_id}: ${status}`);
    return status;
  };
  let delay = INTERVAL;
  const pause = async () => {
    await wait(delay);
    delay = Math.min(MAX_INTERVAL, delay * BACKOFF);
  };
  try {
    const deadline = now() + TIMEOUT;
    while (now() < deadline) {
      await pause();
      const status = await readStatus();
      if (status === 'succeed') {
        core.setOutput('page_url', data.page_url);
        return;
      }
      if (status === 'deployment_failed') return status;
      if (terminal.has(status)) throw Error(`Pages: ${status}`);
    }
    await cancel();
    // A successful cancel request is not a terminal status. Never race a still-live deploy.
    delay = INTERVAL;
    let status;
    for (let check = 0; check < CANCEL_CHECKS && !terminal.has(status); check += 1) {
      await pause();
      status = await readStatus();
    }
    if (status === 'deployment_cancelled') return 'timeout (cancellation confirmed)';
    if (status === 'deployment_failed') return status;
    if (status === 'succeed') {
      core.setOutput('page_url', data.page_url);
      return;
    }
    throw Error(`Pages: Timeout reached; deployment status ${status}`);
  } catch (error) {
    // As the action does, never leave a deployment running behind a red step.
    if (live) await cancel();
    throw error;
  } finally {
    process.off('SIGINT', interrupted);
    process.off('SIGTERM', interrupted);
  }
}

module.exports = async function deploy(options) {
  const reason = await attempt(options);
  if (!reason) return;
  options.core.info(`Pages: ${reason}; retrying the same artifact once`);
  const failure = await attempt(options);
  if (failure) throw Error(`Pages: ${failure} after two attempts`);
};
