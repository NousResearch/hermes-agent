import { describe, expect, it } from 'vitest';
import {
  isLoopbackHost,
  isPrivateNetworkUrl,
  pageScriptPolicyForUrl,
  privateNetworkHost,
} from './private-host';

describe('privateNetworkHost', () => {
  it('flags loopback, RFC1918, link-local, CGNAT, ULA and mDNS-style names', () => {
    for (const host of ['127.0.0.1', '10.0.0.5', '172.16.0.1', '172.31.9.9', '192.168.1.1', '169.254.1.1', '100.64.0.1', 'localhost', 'printer.local', 'nas.lan', 'fd00::1', 'fe80::1', '::1']) {
      expect(privateNetworkHost(host)).toBe(true);
    }
  });

  it('accepts public hosts', () => {
    for (const host of ['example.com', '8.8.8.8', '1.1.1.1', '172.32.0.1', '11.0.0.1']) {
      expect(privateNetworkHost(host)).toBe(false);
    }
  });
});

describe('isLoopbackHost / isPrivateNetworkUrl', () => {
  it('detects loopback names', () => {
    expect(isLoopbackHost('localhost')).toBe(true);
    expect(isLoopbackHost('127.0.0.1')).toBe(true);
    expect(isLoopbackHost('example.com')).toBe(false);
  });

  it('classifies full urls', () => {
    expect(isPrivateNetworkUrl('http://192.168.0.10/admin')).toBe(true);
    expect(isPrivateNetworkUrl('https://example.com')).toBe(false);
    expect(isPrivateNetworkUrl('garbage')).toBe(false);
  });
});

describe('pageScriptPolicyForUrl', () => {
  it('refuses loopback and private hosts by default', () => {
    expect(pageScriptPolicyForUrl('http://127.0.0.1:8642/')).toEqual({ inject: false, reason: 'loopback' });
    expect(pageScriptPolicyForUrl('http://192.168.1.20/')).toEqual({ inject: false, reason: 'private-network' });
  });

  it('allows them only with an explicit opt-in', () => {
    expect(pageScriptPolicyForUrl('http://127.0.0.1:8642/', { allowPrivateOptIn: true }).inject).toBe(true);
    expect(pageScriptPolicyForUrl('http://10.0.0.8/', { allowPrivateOptIn: true }).inject).toBe(true);
  });

  it('allows public http/https', () => {
    expect(pageScriptPolicyForUrl('https://example.com/page')).toEqual({ inject: true, reason: 'public' });
  });

  it('never injects on non-web schemes or excluded origins', () => {
    expect(pageScriptPolicyForUrl('chrome://extensions').inject).toBe(false);
    expect(pageScriptPolicyForUrl('https://example.com', { excludedOrigins: ['https://example.com'] }))
      .toEqual({ inject: false, reason: 'excluded-origin' });
    expect(pageScriptPolicyForUrl('not a url').inject).toBe(false);
  });
});
