import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { patchOverlayState, resetOverlayState, SENSITIVE_PROMPTS } from '../app/overlayStore.js'
import { PromptZone } from '../components/appOverlays.js'

const mounted: Array<() => void> = []
afterEach(() => {
  for (const unmount of mounted.splice(0)) { unmount() }
  resetOverlayState()
})

const settle = () => new Promise(resolve => setTimeout(resolve, 25))

it.each(SENSITIVE_PROMPTS)('%s: text typed for a replaced request is not submitted to the new one', async key => {
  const submit = vi.fn()
  const noop = () => {}
  const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: noop, setRawMode: noop, unref: noop })
  const card = { backend: '', displayName: '', envVar: '', hint: '', origin: '', prompt: '', site: '' }

  const type = async (...chunks: string[]) => {
    for (const chunk of chunks) {
      stdin.write(chunk)
      await settle()
    }
  }

  patchOverlayState({ [key]: { ...card, requestId: 'srq-old' } })

  const instance = renderSync(
    <PromptZone
      cols={80}
      onApprovalChoice={noop}
      onApprovalTell={noop}
      onApprovalType={noop}
      onClarifyCancel={noop}
      onClarifyQuestionAnswer={noop}
      onSecretSubmit={submit}
      onSudoSubmit={submit}
      onVaultCodeSubmit={submit}
      onVaultSaveLoginSubmit={submit}
      onVaultUnlockSubmit={submit}
    />,
    { patchConsole: false, stderr: stream() as never, stdin: stdin as never, stdout: stream() as never }
  )

  mounted.push(() => { instance.unmount(); instance.cleanup() })
  await settle()

  // Save login asks for the identifier first: leave the old card on its password step.
  const steps = key === 'vaultSaveLogin' ? ['user', 'pass'] : ['pass']
  await type(...steps.flatMap(step => [`old-${step}`, '\r']).slice(0, -1))
  expect(submit).not.toHaveBeenCalled()

  patchOverlayState({ [key]: { ...card, requestId: 'srq-new' } })
  await settle()
  await type(...steps.flatMap(step => [`new-${step}`, '\r']))

  expect(submit.mock.calls).toEqual([steps.map(step => `new-${step}`)])
})
