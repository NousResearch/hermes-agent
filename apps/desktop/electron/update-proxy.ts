/** Disable proxy variables explicitly: child helpers may merge env over process.env. */
export function withoutProxyEnv(baseEnv: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const env = { ...baseEnv }

  for (const key of new Set([...Object.keys(env), 'http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'])) {
    if (/^(http|https|all)_proxy$/i.test(key)) {
      env[key] = ''
    }
  }

  return env
}

export function hasProxyEnv(env: NodeJS.ProcessEnv): boolean {
  return Object.entries(env).some(([key, value]) => /^(http|https|all)_proxy$/i.test(key) && Boolean(value))
}

export function isGitNetworkError(output: string): boolean {
  // A response from GitHub or the proxy is not a transport failure.
  if (/\b(?:http(?: error| status(?: code)?)?\s+|returned error:\s*|connect tunnel failed,\s*response\s+)[45]\d\d\b/i.test(output)) {
    return false
  }

  // The Python source checker reports API timeouts in both branch and release checks.
  if (/(?:^|:\s+)api\.github\.com did not answer within \d+ seconds\.?\s*$/i.test(output)) {
    return true
  }

  return /\b(?:could not resolve (?:host|proxy)|failed to connect|connection timed out|connection reset|network is unreachable|proxyconnect|tls|ssl|operation timed out)\b/i.test(output)
}
