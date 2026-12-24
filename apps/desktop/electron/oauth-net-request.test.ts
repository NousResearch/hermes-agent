/**
 * Tests for OAuth-session Electron net.request helpers.
 *
 * Run with: node --test electron/oauth-net-request.test.ts
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { setJsonRequestHeaders } from './oauth-net-request'

test('setJsonRequestHeaders does not set Electron-restricted Content-Length', () => {
  const headers: Array<[string, string]> = []

  const request = {
    setHeader(name, value) {
      headers.push([name, value])
    }
  }

  setJsonRequestHeaders(request)

  assert.deepEqual(headers, [['Content-Type', 'application/json']])
  assert.equal(
    headers.some(([name]) => name.toLowerCase() === 'content-length'),
    false
  )
})
