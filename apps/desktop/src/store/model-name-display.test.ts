import { afterEach, describe, expect, it } from 'vitest'

import { $fullModelNames, setFullModelNamesFromConfig } from './model-name-display'

describe('setFullModelNamesFromConfig', () => {
  afterEach(() => setFullModelNamesFromConfig(false))

  it('accepts booleans, quoted booleans and 1', () => {
    setFullModelNamesFromConfig(true)
    expect($fullModelNames.get()).toBe(true)

    setFullModelNamesFromConfig('true')
    expect($fullModelNames.get()).toBe(true)

    setFullModelNamesFromConfig(1)
    expect($fullModelNames.get()).toBe(true)
  })

  it('defaults off for a missing or false key', () => {
    setFullModelNamesFromConfig(false)
    expect($fullModelNames.get()).toBe(false)

    setFullModelNamesFromConfig(undefined)
    expect($fullModelNames.get()).toBe(false)

    setFullModelNamesFromConfig('false')
    expect($fullModelNames.get()).toBe(false)
  })
})
