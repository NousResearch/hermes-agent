// actions/deploy-pages discovers the artifact by name even when this job just uploaded it.
// The two list responses can disagree. Submit the uploader's artifact_id to Pages directly.
const deployments = '/repos/{owner}/{repo}/pages/deployments';
const deployment = `${deployments}/{deployment_id}`;
const waitFor = ms => new Promise(resolve => setTimeout(resolve, ms));
const terminal = new Set(['succeed', 'deployment_failed', 'deployment_content_failed',
  'deployment_cancelled', 'deployment_lost']);

module.exports = async function deploy({github, context, core, artifactId, wait = waitFor, now = Date.now}) {
  const id = Number(artifactId);
  if (!/^\d+$/.test(artifactId) || !Number.isSafeInteger(id) || id < 1) throw Error('Missing or invalid Pages upload receipt');
  const {data} = await github.request(`POST ${deployments}`, {...context.repo, artifact_id: id,
    pages_build_version: context.sha, oidc_token: await core.getIDToken()});
  const params = {...context.repo, deployment_id: data.id || data.status_url?.split('/').pop() || context.sha};
  const cancel = () => github.request(`POST ${deployment}/cancel`, params);
  const interrupted = () => { cancel().finally(() => process.exit(1)); };
  process.once('SIGINT', interrupted);
  process.once('SIGTERM', interrupted);
  try {
    const deadline = now() + 600_000;
    let delay = 5000;
    while (now() < deadline) {
      await wait(delay);
      delay = Math.min(30_000, delay * 1.5);
      let status;
      try {
        ({data: {status}} = await github.request(`GET ${deployment}`, params));
      } catch (error) {
        if (![429, 500, 502, 503, 504].includes(error.status)) throw error;
        core.info(`Pages status request returned HTTP ${error.status}`);
        continue;
      }
      core.info(`Pages deployment ${params.deployment_id}: ${status}`);
      if (status === 'succeed') {
        core.setOutput('page_url', data.page_url);
        return;
      }
      if (terminal.has(status)) throw Error(`Pages: ${status}`);
    }
    await cancel();
    throw Error('Pages: Timeout reached, aborting!');
  } finally {
    process.off('SIGINT', interrupted);
    process.off('SIGTERM', interrupted);
  }
};
