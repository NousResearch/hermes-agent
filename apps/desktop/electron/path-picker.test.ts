import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { test, vi } from 'vitest'

import { resolvePickerStartPath } from './path-picker'

const downloads = tmpdir()

test('resolvePickerStartPath uses Downloads only when the caller requests the fallback', async () => {
  const downloadsPath = vi.fn(() => downloads)

  assert.equal(await resolvePickerStartPath({ fallbackToDownloads: true }, downloadsPath), downloads)
  assert.equal(await resolvePickerStartPath({}, downloadsPath), undefined)
  assert.equal(downloadsPath.mock.calls.length, 1)
})

test('resolvePickerStartPath keeps an explicit default path ahead of Downloads', async () => {
  const downloadsPath = vi.fn(() => downloads)

  assert.equal(
    await resolvePickerStartPath({ defaultPath: join(downloads, 'project'), fallbackToDownloads: true }, downloadsPath),
    join(downloads, 'project')
  )
  assert.equal(downloadsPath.mock.calls.length, 0)
})

test('resolvePickerStartPath rejects non-string and blank defaults before choosing a fallback', async () => {
  for (const defaultPath of [{ invalid: true }, 42, '', '   ']) {
    assert.equal(await resolvePickerStartPath({ defaultPath, fallbackToDownloads: true }, () => downloads), downloads)
    assert.equal(await resolvePickerStartPath({ defaultPath }, () => downloads), undefined)
  }
})

test('resolvePickerStartPath leaves native dialog behavior intact when Downloads cannot be resolved', async () => {
  assert.equal(await resolvePickerStartPath({ fallbackToDownloads: true }, () => ''), undefined)
  assert.equal(
    await resolvePickerStartPath({ fallbackToDownloads: true }, () => {
      throw new Error('Downloads unavailable')
    }),
    undefined
  )
})

test('resolvePickerStartPath omits a Downloads path that no longer exists', async () => {
  const missing = join(downloads, randomUUID())
  assert.equal(await resolvePickerStartPath({ fallbackToDownloads: true }, () => missing), undefined)
})
