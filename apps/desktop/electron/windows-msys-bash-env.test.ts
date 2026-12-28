import assert from 'node:assert/strict'

import { test } from 'vitest'

import { applyWindowsMsysBashEnvDefaults } from './windows-msys-bash-env'

test('applyWindowsMsysBashEnvDefaults sets both MSYS opt-outs on Windows when unset', () => {
  const env: NodeJS.ProcessEnv = { FOO: 'bar' }
  const result = applyWindowsMsysBashEnvDefaults(env, true)

  assert.equal(result, env)
  assert.equal(env.MSYS_NO_PATHCONV, '1')
  assert.equal(env.MSYS2_ARG_CONV_EXCL, '*')
  assert.equal(env.FOO, 'bar')
})

test('applyWindowsMsysBashEnvDefaults preserves an existing MSYS_NO_PATHCONV on Windows', () => {
  const env: NodeJS.ProcessEnv = { MSYS_NO_PATHCONV: '0' }
  applyWindowsMsysBashEnvDefaults(env, true)

  assert.equal(env.MSYS_NO_PATHCONV, '0')
  assert.equal(env.MSYS2_ARG_CONV_EXCL, '*')
})

test('applyWindowsMsysBashEnvDefaults preserves an existing MSYS2_ARG_CONV_EXCL on Windows', () => {
  const env: NodeJS.ProcessEnv = { MSYS2_ARG_CONV_EXCL: '/custom' }
  applyWindowsMsysBashEnvDefaults(env, true)

  assert.equal(env.MSYS_NO_PATHCONV, '1')
  assert.equal(env.MSYS2_ARG_CONV_EXCL, '/custom')
})

test('applyWindowsMsysBashEnvDefaults preserves both existing MSYS opt-outs on Windows', () => {
  const env: NodeJS.ProcessEnv = { MSYS_NO_PATHCONV: '', MSYS2_ARG_CONV_EXCL: '/FO' }
  applyWindowsMsysBashEnvDefaults(env, true)

  assert.equal(env.MSYS_NO_PATHCONV, '')
  assert.equal(env.MSYS2_ARG_CONV_EXCL, '/FO')
})

test('applyWindowsMsysBashEnvDefaults is a no-op off Windows', () => {
  const env: NodeJS.ProcessEnv = { FOO: 'bar' }
  const result = applyWindowsMsysBashEnvDefaults(env, false)

  assert.equal(result, env)
  assert.deepEqual(env, { FOO: 'bar' })
})
