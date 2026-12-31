// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'
import { $pluginRecords, dropPlugin } from '@/contrib/plugins-store'
import { Slot } from '@/contrib/react/slot'
import { registry } from '@/contrib/registry'
import { loadRuntimePlugin, unloadRuntimePlugin } from '@/contrib/runtime-loader'
import { routeBlobImportsToDataUrls } from '@/contrib/runtime-loader.test-helpers'

import * as sdk from '../index'
import { sdkImportMap } from '../runtime'
import { defineStatus } from '../status'

// Only substitute the URL transport. Node links the actual generated ESM shims.
let restoreBlobs: () => void
beforeEach(() => {
  restoreBlobs = routeBlobImportsToDataUrls()
  // Real blob URLs are unique. Without a fragment Node can reuse another
  // test file's cached shim (and its old host) in a shared Vitest worker.
  const createUrl = vi.mocked(URL.createObjectURL)
  const dataUrl = createUrl.getMockImplementation()!
  createUrl.mockImplementation(blob => `${dataUrl(blob)}#${crypto.randomUUID()}`)
})

afterEach(() => {
  restoreBlobs()
  cleanup()
  for (const id of ['legacy-status', 'typed-status', 'refused']) {
    unloadRuntimePlugin(id)
    dropPlugin(id)
  }
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('disk plugin SDK imports', () => {
  // `hermes plugins validate` refuses every other import (hermes_cli/plugin_validate_desktop.py): a module added
  // here has to be allowed there too.
  it('offers the modules that validate allows', () => {
    expect(Object.keys(sdkImportMap()).sort()).toEqual([
      '@hermes/plugin-sdk',
      '@hermes/plugin-sdk/status',
      'react',
      'react/jsx-dev-runtime',
      'react/jsx-runtime'
    ])
  })

  it('keeps the barrel and all three React entry points live', async () => {
    const capture = vi.fn()
    vi.stubGlobal('captureLegacySdk', capture)
    const source = `
      import sdk, { host, STATUSBAR_AREAS } from '@hermes/plugin-sdk'
      import React from 'react'
      import { jsx } from 'react/jsx-runtime'
      import { jsxDEV } from 'react/jsx-dev-runtime'
      export default { id: 'legacy-status', register(ctx) {
        globalThis.captureLegacySdk(sdk, host, React.createElement, jsxDEV)
        ctx.register({ id: 'old', area: STATUSBAR_AREAS.left, render: () => jsx('span', { children: 'legacy' }) })
      } }
    `
    expect(await loadRuntimePlugin(source, 'legacy-status')).toBe('legacy-status')
    const [barrel, host, create, jsxDEV] = capture.mock.calls[0]
    expect(barrel).toBe(sdk)
    expect(host).toBe(sdk.host)
    expect(create).toBe(createElement)
    expect(jsxDEV).toBeTypeOf('function')
    render(createElement(Slot, { area: sdk.STATUSBAR_AREAS.left }))
    expect(screen.getByText('legacy')).toBeTruthy()
  })

  it('loads a status-only shim and retires its contribution on unload', async () => {
    const source = `
      import { defineStatus } from '@hermes/plugin-sdk/status'
      export default defineStatus({ id: 'typed-status', label: 'Connected', side: 'right', order: 42 })
    `
    expect(await loadRuntimePlugin(source, 'typed-status')).toBe('typed-status')
    const url = sdkImportMap()['@hermes/plugin-sdk/status']
    const status = await import(/* @vite-ignore */ url)
    expect(status.default).not.toHaveProperty('host')
    expect(status.defineStatus).toBe(defineStatus)
    expect(registry.getArea(sdk.STATUSBAR_AREAS.right)).toContainEqual(
      expect.objectContaining({ id: 'typed-status:chip', order: 42, source: 'plugin:typed-status' })
    )
    render(createElement(Slot, { area: sdk.STATUSBAR_AREAS.right }))
    expect(screen.getByText('Connected').tagName).toBe('SPAN')
    act(() => unloadRuntimePlugin('typed-status'))
    expect(screen.queryByText('Connected')).toBeNull()
  })

  it('keeps the label and click availability live until the plugin is unloaded', () => {
    const label = sdk.atom('Sync')
    const available = sdk.atom(false)
    const onClick = vi.fn(() => label.set('Synced'))
    const onDispose = vi.fn()
    const plugin: sdk.HermesPlugin = defineStatus({
      id: 'typed-status',
      side: 'left',
      label,
      available,
      onClick,
      onDispose
    })
    const disposers: Array<() => void> = []
    plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose)))
    try {
      render(createElement(Slot, { area: sdk.STATUSBAR_AREAS.left }))
      const button = screen.getByRole('button', { name: 'Sync' })
      fireEvent.click(button)
      expect(onClick).not.toHaveBeenCalled()
      act(() => available.set(true))
      fireEvent.click(button)
      expect(onClick).toHaveBeenCalledTimes(1)
      expect(button.textContent).toBe('Synced')
      expect(onDispose).not.toHaveBeenCalled()
    } finally {
      act(() => disposers.forEach(dispose => dispose()))
    }
    expect(onDispose).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('button', { name: 'Synced' })).toBeNull()
  })

  it.each([
    '@hermes/plugin-sdk/internal',
    '@hermes/plugin-sdk/private',
    '@hermes/plugin-sdk/status/more',
    '@/app/chat',
    'another-package',
    'constructor'
  ])('refuses %s before evaluating the module', async specifier => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const source = `import '${specifier}'; export default { id: 'refused', register() {} }`
    expect(await loadRuntimePlugin(source, 'refused')).toBeNull()
    expect($pluginRecords.get().refused?.error).toContain(`unsupported import: ${specifier}`)
  })
})
