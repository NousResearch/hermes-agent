/**
 * Ported from https://github.com/abundantbeing/hermes-browser-extension
 * (MIT License), upstream commit 438460d460e67855d1183f6fc7a149292f3f722f
 * (privateNetworkHost from extension/lib/common.mjs, host policy from
 * extension/lib/page-script-host-policy.mjs).
 */

/** True when a hostname resolves to a private/LAN/loopback address. */
export function privateNetworkHost(host = ''): boolean {
  const name = String(host || '').toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
  if (!name) return false;
  if (name === 'localhost' || name.endsWith('.localhost') || name === '::1') return true;
  if (/^(fc|fd)[0-9a-f]{2}:|^fe80:/.test(name)) return true;
  const ipv4 = name.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
  if (ipv4) {
    const [a, b] = [Number(ipv4[1]), Number(ipv4[2])];
    return a === 127 || a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
      || (a === 100 && b >= 64 && b <= 127) || (a === 169 && b === 254);
  }
  if (/\.(local|lan|internal|home\.arpa|ts\.net)$/.test(name)) return true;
  return !name.includes('.') && !name.includes(':');
}

export function isLoopbackHost(host = ''): boolean {
  const name = String(host || '').toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
  return name === 'localhost' || name.endsWith('.localhost') || name === '::1' || name === '127.0.0.1'
    || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(name);
}

export function isPrivateNetworkUrl(value = ''): boolean {
  try {
    const url = new URL(String(value || ''));
    return privateNetworkHost(url.hostname);
  } catch {
    return false;
  }
}

export type PageScriptDecision = { inject: boolean; reason: string };

/**
 * Whether page scripts / page-context capture may run on a URL. Private and
 * loopback hosts are refused unless the user explicitly opted in; an
 * excluded-origin always wins over the private opt-in.
 */
export function pageScriptPolicyForUrl(
  value = '',
  { allowPrivateOptIn = false, excludedOrigins = [] as string[] } = {},
): PageScriptDecision {
  let url: URL;
  try {
    url = new URL(String(value || ''));
  } catch {
    return { inject: false, reason: 'invalid-url' };
  }
  if (!['http:', 'https:', 'file:'].includes(url.protocol)) return { inject: false, reason: 'scheme' };
  const origin = url.protocol === 'file:' ? 'file://' : url.origin;
  if (excludedOrigins.includes(origin)) return { inject: false, reason: 'excluded-origin' };
  if (isLoopbackHost(url.hostname)) {
    return allowPrivateOptIn ? { inject: true, reason: 'loopback-opt-in' } : { inject: false, reason: 'loopback' };
  }
  if (privateNetworkHost(url.hostname)) {
    return allowPrivateOptIn ? { inject: true, reason: 'private-network-opt-in' } : { inject: false, reason: 'private-network' };
  }
  return { inject: true, reason: 'public' };
}
