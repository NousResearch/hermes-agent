import { expect, test } from 'vitest'

import { retryTransient, transientSignature } from '../scripts/build/transient-failures.mjs'

// Lines copied from canary logs: each one failed a leg that a fresh request would have passed.
const TRANSIENT = [
  'HTTPError: Response code 618 (jwt:expired) for https://release-assets.githubusercontent.com/github-production-release-asset/65527128/a46f',
  'Invoke-WebRequest : Error 618 jwt:expired',
  "stderr: 'gh: Server Error (HTTP 502)\\n'",
  'cause: HTTP status server error (504 Gateway Timeout) for url',
  'curl: (22) The requested URL returned error: 503',
  'TimeoutError: The read operation timed out',
  'E: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/noble/Packages  Error reading from server. Remote end closed connection [IP: 104.20.28.246 80]',
  'error is Error Domain=NSURLErrorDomain Code=-1005 "The network connection was lost."',
  // The shapes the same faults take elsewhere: Windows PowerShell 5.1 and 7, requests, Windows
  // sockets, git over HTTPS, and undici (Node's fetch, which @electron/get downloads through).
  'Invoke-WebRequest : The remote server returned an error: (503) Server Unavailable.',
  'Response status code does not indicate success: 502 (Bad Gateway).',
  'requests.exceptions.HTTPError: 503 Server Error: Service Unavailable for url: https://x',
  'ConnectionResetError: [WinError 10054] An existing connection was forcibly closed by the remote host',
  'Invoke-WebRequest : No such host is known.',
  'error: RPC failed; curl 56 GnuTLS recv error (-9): Error decoding the received TLS packet.',
  'TypeError: fetch failed [cause]: SocketError: other side closed',
  'ConnectTimeoutError: Connect Timeout Error (attempted address: github.com:443, timeout: 10000ms) code: UND_ERR_CONNECT_TIMEOUT',
  // curl and PowerShell 5.1 print only the status code, never jwt:expired (install.sh's pinned
  // uv download, the Windows driver's downloads).
  'curl: (22) The requested URL returned error: 618',
  // A truncated transfer (install.sh's pinned uv archive served short).
  'curl: (18) transfer closed with 21474836 bytes remaining to read',
  'Invoke-WebRequest : The remote server returned an error: (618).',
  // A macOS runner whose network went away (rc.2-v1.0.2): a connect that never completes, from
  // curl (install.sh's pinned uv), Python's urllib (the PM's downloads) and uv.
  "curl: (28) Failed to connect to releases.astral.sh port 443 after 225015 ms: Couldn't connect to server",
  'TimeoutError: [Errno 60] Operation timed out',
  'network request failed (<urlopen error timed out>); giving up',
  'Caused by: error sending request for url (https://files.pythonhosted.org/packages/x.whl)',
  // An HTTP/2 stream cut mid-body (the Windows acceptance download).
  'Invoke-WebRequest : The response ended prematurely, with at least 52428800 additional bytes expected.',
]

// Lines from deterministic canary failures: a retry only doubles the time to the same red.
const DETERMINISTIC = [
  'Error: locator.evaluate: Timeout 30000ms exceeded.',
  'E2E ASSERTION FAILED: installed source has changes other than the generated install marker',
  'connect ECONNREFUSED 127.0.0.1:41923',
  'AssertionError: plugin dirs with no discovered profile: [\'google\']',
  'Error: node 22.23.4 violates >=26',
  // The same shapes against the leg's own loopback backend are product failures.
  "curl: (7) Failed to connect to 127.0.0.1 port 41923 after 0 ms: Couldn't connect to server",
  'curl: (28) Operation timed out after 2001 milliseconds with 0 bytes received',
  'error sending request for url (http://127.0.0.1:8642/v1/chat/completions)',
  'TimeoutError: page.waitForSelector: Timeout 30000ms exceeded.',
]

test('failure text names a transient fault only when a fresh request could pass', () => {
  for (const line of TRANSIENT) expect(transientSignature(`noise before\n${line}\nnoise after`), line).toBe(line)
  for (const line of DETERMINISTIC) expect(transientSignature(line), line).toBeNull()
})

test('an Error is judged by its message, its code and its cause chain', () => {
  const reset = Object.assign(new Error('request to the asset host failed'), { code: 'ECONNRESET' })
  expect(transientSignature(reset)).toBe('ECONNRESET')
  const wrapped = new Error('desktop dependency preparation failed', {
    cause: new Error('Response code 618 (jwt:expired) for https://release-assets.githubusercontent.com/x'),
  })
  expect(transientSignature(wrapped)).toContain('jwt:expired')
  expect(transientSignature(new Error('Prepared get-windows is missing its macOS helper'))).toBeNull()

  const looping = new Error('download failed')
  looping.cause = new Error('socket hang up', { cause: looping })
  expect(transientSignature(looping)).toContain('socket hang up')
  const members = new AggregateError([new Error('x'), Object.assign(new Error('y'), { code: 'EAI_AGAIN' })], 'all failed')
  expect(transientSignature(members)).toBe('EAI_AGAIN')
})

/** @param {unknown[]} outcomes */
function operationFailing(outcomes) {
  let calls = 0
  return {
    get calls() { return calls },
    run: async () => {
      const outcome = outcomes[calls++]
      if (outcome instanceof Error) throw outcome
      return outcome
    },
  }
}

test('a transient failure is retried after the configured delay and the later result returned', async () => {
  const op = operationFailing([new Error('Response code 618 (jwt:expired)'), new Error('socket hang up'), 'kit'])
  const waits = []
  const logs = []
  const result = await retryTransient(op.run, {
    label: 'Acquiring packaging tools', attempts: 3, delaysMs: [5, 7],
    wait: async ms => { waits.push(ms) }, log: message => logs.push(message),
  })
  expect(result).toBe('kit')
  expect(op.calls).toBe(3)
  expect(waits).toEqual([5, 7])
  expect(logs[0]).toMatch(/^Acquiring packaging tools: transient failure \(Response code 618 \(jwt:expired\)\); retrying/)
})

test('a deterministic failure is thrown at once, and the last transient one after the final attempt', async () => {
  const deterministic = new Error('Windows bundle tool is not a file: C:/kit/makeappx.exe')
  const once = operationFailing([deterministic, 'never reached'])
  await expect(retryTransient(once.run, { label: 'x', wait: async () => {}, log: () => {} })).rejects.toBe(deterministic)
  expect(once.calls).toBe(1)

  const last = new Error('Response code 503')
  const always = operationFailing([new Error('Response code 502'), last])
  await expect(retryTransient(always.run, { label: 'x', attempts: 2, wait: async () => {}, log: () => {} })).rejects.toBe(last)
  expect(always.calls).toBe(2)
})
