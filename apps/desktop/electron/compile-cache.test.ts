import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { enableMainCompileCache } from './compile-cache'
import {
  applyDesktopIdentity,
  PRODUCT_IDENTITY,
  type ProductIdentity,
  resolveIdentityUserData
} from './product-identity'

const makeIdentity = (overrides: Partial<ProductIdentity>): ProductIdentity => ({
  ...PRODUCT_IDENTITY,
  appNamePascal: 'Hermes',
  artifactNamePascal: 'Hermes',
  displayName: 'Hermes',
  light: false,
  token: '',
  ...overrides
})

const stable = makeIdentity({})
const light = makeIdentity({ appNamePascal: 'HermesLight', displayName: 'Hermes Light', light: true })
const canary = makeIdentity({ appNamePascal: 'HermesCanary', displayName: 'Hermes Canary', token: 'canary' })

test('enableMainCompileCache uses HERMES_DESKTOP_USER_DATA_DIR without calling app.getPath', () => {
  const calls: Array<string | undefined> = []
  const override = path.join(os.tmpdir(), 'hermes-ud-override')
  const app = {
    getPath(): string {
      throw new Error('must not touch appData/userData when HERMES_DESKTOP_USER_DATA_DIR is set')
    }
  }
  const dir = enableMainCompileCache(app, light, { HERMES_DESKTOP_USER_DATA_DIR: override }, c => calls.push(c))
  assert.equal(dir, path.join(path.resolve(override), 'v8-compile-cache'))
  assert.deepEqual(calls, [dir])
})

test('enableMainCompileCache matches applyDesktopIdentity for Light, canary, and HERMES_DATA_DIR_SUFFIX', () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'hermes-cc-'))
  try {
    const appData = path.join(root, 'appData')
    const defaultUserData = path.join(root, 'appData', 'Hermes')
    for (const [identity, env, expectedBase] of [
      [stable, {}, defaultUserData],
      [stable, { HERMES_DATA_DIR_SUFFIX: '-dev' }, `${defaultUserData}-dev`],
      [light, {}, path.join(appData, 'HermesLight')],
      [light, { HERMES_DATA_DIR_SUFFIX: '-dev' }, `${path.join(appData, 'HermesLight')}-dev`],
      [canary, {}, path.join(appData, 'HermesCanary')]
    ] as const) {
      let applied: string | null = null
      const app = {
        getPath: (name: 'appData' | 'userData') => (name === 'appData' ? appData : defaultUserData),
        setPath: (_name: 'userData', value: string) => {
          applied = value
        },
        setName: () => undefined
      }
      assert.equal(resolveIdentityUserData(app, identity, env), expectedBase)
      assert.equal(
        enableMainCompileCache(app, identity, env, c => c),
        path.join(expectedBase, 'v8-compile-cache')
      )
      applyDesktopIdentity(app, identity, env)
      if (identity !== stable || Object.keys(env).length > 0) {
        assert.equal(applied, expectedBase)
      } else {
        assert.equal(applied, null)
      }
    }
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('enableMainCompileCache skips caching when final directory is unknown, relative, or enable throws', () => {
  const calls: Array<string | undefined> = []
  const record = (c?: string) => calls.push(c)

  assert.equal(enableMainCompileCache({ getPath: () => '' }, stable, {}, record), null)
  assert.equal(enableMainCompileCache({ getPath: () => '' }, light, { HERMES_DATA_DIR_SUFFIX: '-dev' }, record), null)
  assert.equal(enableMainCompileCache({ getPath: () => 'relative/dir' }, stable, {}, record), null)
  assert.equal(
    enableMainCompileCache(
      {
        getPath: () => {
          throw new Error('no appData')
        }
      },
      light,
      {},
      record
    ),
    null
  )
  assert.equal(
    enableMainCompileCache({ getPath: () => path.join(os.tmpdir(), 'hermes-ud') }, stable, {}, () => {
      throw new Error('EACCES')
    }),
    null
  )
  assert.deepEqual(calls, [])
})
