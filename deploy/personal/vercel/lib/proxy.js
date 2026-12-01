const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const response = (status, body) => Response.json(body, {
  status, headers: { 'Cache-Control': 'no-store' }
});
const fail = (status, error) => response(status, { error });

function httpsOrigin(raw) {
  const url = new URL(raw);
  if (url.protocol !== 'https:' || url.username || url.password ||
      url.pathname !== '/' || url.search || url.hash) {
    throw new Error('Invalid HTTPS origin');
  }
  return url.origin;
}

function readConfig(env) {
  const names = ['SUPABASE_URL', 'SUPABASE_PUBLISHABLE_KEY', 'AGENT_OWNER_ID',
    'HERMES_API_ORIGIN', 'HERMES_API_KEY', 'CF_ACCESS_CLIENT_ID', 'CF_ACCESS_CLIENT_SECRET'];
  if (names.some(name => !env[name]?.trim()) || !UUID.test(env.AGENT_OWNER_ID) ||
      env.HERMES_API_KEY.length < 32) throw new Error('Missing configuration');
  return { ...env, supabase: httpsOrigin(env.SUPABASE_URL), hermes: httpsOrigin(env.HERMES_API_ORIGIN) };
}

function validMessages(messages) {
  return Array.isArray(messages) && messages.length >= 1 && messages.length <= 20 &&
    messages.at(-1)?.role === 'user' &&
    messages.every(m => m && ['user', 'assistant'].includes(m.role) &&
      typeof m.content === 'string' && m.content.trim().length > 0 && m.content.length <= 4000);
}

export function createHandler({ env = process.env, fetchImpl = globalThis.fetch } = {}) {
  return async function handler(request) {
    if (request.method !== 'POST') return fail(405, 'Method not allowed');
    const jwt = request.headers.get('authorization')?.match(/^Bearer (\S+)$/i)?.[1];
    const key = request.headers.get('idempotency-key');
    if (!jwt) return fail(401, 'Authentication required');
    if (!key || !UUID.test(key)) return fail(400, 'UUID Idempotency-Key required');
    let config;
    try { config = readConfig(env); } catch { return fail(503, 'Proxy not configured'); }
    try {
      const auth = await fetchImpl(config.supabase + '/auth/v1/user', {
        headers: { apikey: config.SUPABASE_PUBLISHABLE_KEY, Authorization: 'Bearer ' + jwt },
        redirect: 'error', signal: AbortSignal.timeout(5000)
      });
      if (auth.status === 401 || auth.status === 403) return fail(401, 'Invalid session');
      if (!auth.ok) return fail(503, 'Authentication unavailable');
      const user = await auth.json();
      if (user.id !== config.AGENT_OWNER_ID) return fail(403, 'Owner only');
    } catch { return fail(503, 'Authentication unavailable'); }

    let input;
    try {
      const raw = await request.text();
      if (Buffer.byteLength(raw, 'utf8') > 100000) return fail(413, 'Payload too large');
      input = JSON.parse(raw);
    } catch { return fail(400, 'Invalid JSON'); }
    if (!validMessages(input?.messages)) return fail(400, 'Invalid messages');

    // Never forward client-provided model, provider, tools, headers or URL.
    // No automatic retries: Hermes can execute side effects even if HTTP times out.
    try {
      const upstream = await fetchImpl(config.hermes + '/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer ' + config.HERMES_API_KEY,
          'CF-Access-Client-Id': config.CF_ACCESS_CLIENT_ID,
          'CF-Access-Client-Secret': config.CF_ACCESS_CLIENT_SECRET,
          'Idempotency-Key': key
        },
        body: JSON.stringify({
          model: 'hermes-agent', stream: false,
          messages: input.messages.map(({ role, content }) => ({ role, content }))
        }),
        redirect: 'error', signal: AbortSignal.timeout(48000)
      });
      if (!upstream.ok) {
        if (upstream.status === 409) return fail(409, 'Hermes admission conflict');
        if (upstream.status === 429) return fail(429, 'Hermes rate limited');
        return fail(502, 'Hermes unavailable; execution status may be unknown');
      }
      const result = await upstream.json();
      const choice = result.choices?.[0];
      if (!choice || typeof choice.message?.content !== 'string') {
        return fail(502, 'Invalid Hermes result; execution status may be unknown');
      }
      return response(200, {
        content: choice.message.content,
        finish_reason: choice.finish_reason ?? 'unknown'
      });
    } catch {
      return fail(504, 'Hermes request interrupted; execution may still be running');
    }
  };
}
