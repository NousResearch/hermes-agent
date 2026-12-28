// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type I18nConfigClient, I18nProvider } from '@/i18n'
import { useI18n } from '@/sdk'

// Plugins built against the SDK read the language-config status off `useI18n`.
function StatusProbe() {
  const { configLoadError, isLoadingConfig, t } = useI18n()

  return (
    <p data-testid="status">{`${t.language.label}|${String(isLoadingConfig)}|${configLoadError?.message ?? ''}`}</p>
  )
}

afterEach(cleanup)

describe('SDK useI18n', () => {
  it('still reports isLoadingConfig and configLoadError beside the strings', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockRejectedValue(new Error('config down')),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <StatusProbe />
      </I18nProvider>
    )

    expect(screen.getByTestId('status').textContent).toBe('Language|true|')
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('Language|false|config down'))
  })
})
