import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { test } from 'vitest'
import { appExecutionAliasApplications, appExecutionAliasExtensions, appendGuiAliasApplications, xmlAttribute } from './before-build.mjs'
import { stageDesktopLaunchers } from './write-build-stamp.mjs'

test('one MSIX extension consumes the launchers declared by the payload', () => {
  const names = ['custom-cli', 'another-cli']
  const xml = appExecutionAliasExtensions(names)
  assert.equal((xml.match(/<uap5:Extension\b/g) ?? []).length, 1)
  for (const name of names) assert.ok(xml.includes(`Alias="${name}.exe"`))
  assert.ok(xml.includes('custom-cli.exe'))
  assert.ok(!xml.includes('windows.service'))
  assert.ok(!xml.includes('desktop6:Service'))
  assert.equal(appExecutionAliasExtensions([]), '')
})

test('manifest fragments escape every interpolated attribute value', () => {
  const xml = appExecutionAliasApplications(['odd"&<name'], { appNamePascal: 'Hermes', displayName: 'Hermes & "Friends" <beta>' })
  const values = [...xml.matchAll(/="([^"]*)"/g)].map((m) => m[1].replace(/&#\d+;/g, ''))
  assert.ok(values.length > 0 && values.every((v) => !/[&<>"']/.test(v)), xml)
  assert.ok(xml.includes('DisplayName="Hermes &#38; &#34;Friends&#34; &#60;beta&#62;"'))
  assert.ok(xml.includes('Alias="odd&#34;&#38;&#60;name.exe"'))
  assert.equal(xmlAttribute('plain-name'), 'plain-name')
})

test('GUI gateway launchers get dedicated hidden alias applications and qualify per channel', () => {
  const base = '<Package><Applications><Application Id="Hermes" /></Applications></Package>'
  const identity = { appNamePascal: 'HermesCanary', displayName: 'Hermes Canary' }
  const once = appendGuiAliasApplications(base, ['hermes-canary-gateway'], identity)
  assert.ok(once.includes('Id="HermesCanaryGw0"'))
  assert.ok(once.includes('Executable="app\\resources\\agent-payload\\bin\\hermes-canary-gateway.exe"'))
  assert.ok(once.includes('Alias="hermes-canary-gateway.exe"'))
  assert.ok(once.includes('AppListEntry="none"'))
  assert.equal(appendGuiAliasApplications(once, ['hermes-canary-gateway'], identity), once)

  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'gui-launchers-'))
  try {
    fs.mkdirSync(path.join(root, 'bin'), { recursive: true })
    fs.writeFileSync(path.join(root, 'bin', 'hermes.exe'), 'cli')
    fs.writeFileSync(path.join(root, 'bin', 'hermes-gateway.exe'), 'gui')
    fs.writeFileSync(
      path.join(root, 'manifest.json'),
      JSON.stringify({
        target: 'win32-x64',
        launchers: ['hermes'],
        guiLaunchers: ['hermes-gateway'],
        runtime: { commands: { hermes: 'bin/hermes.exe' }, guiCommands: { 'hermes-gateway': 'bin/hermes-gateway.exe' } }
      })
    )
    const staged = stageDesktopLaunchers(root, { cliName: 'hermes-canary' })
    assert.deepEqual(staged.guiLaunchers, ['hermes-canary-gateway'])
    assert.equal(staged.runtime.guiCommands['hermes-gateway'], 'bin/hermes-canary-gateway.exe')
    assert.ok(fs.existsSync(path.join(root, 'bin', 'hermes-canary-gateway.exe')))
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})
