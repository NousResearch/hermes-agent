// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setRuntimeI18nLocale } from '@/i18n'
import { $notifications, dismissNotification } from '@/store/notifications'

import { showCrashRecoveryNotices } from './crash-recovery-notice'

const NOTICE_ID = 'crash-recovery-previous-run-unclean'

function shown() {
  return $notifications.get().find(item => item.id === NOTICE_ID)
}

beforeEach(() => {
  setRuntimeI18nLocale('en')
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    takeCrashRecoveryNotices: vi.fn(async () => [
      { kind: 'previous-run-unclean', startedAt: null, version: null }
    ])
  }
})

afterEach(() => {
  setRuntimeI18nLocale('en')
  $notifications.set([])
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('crash recovery notice', () => {
  it('re-resolves every string when the saved locale arrives after mount', async () => {
    await showCrashRecoveryNotices()

    expect(shown()?.title).toBe("Hermes didn't close normally last time")
    expect(shown()?.action?.label).toBe('Open logs')

    setRuntimeI18nLocale('ru')

    const ru = shown()

    expect(ru?.title).toBe('В прошлый раз Hermes завершил работу некорректно')
    expect(ru?.message).toContain('Возможные причины')
    expect(ru?.action?.label).toBe('Открыть журналы')
    expect(ru?.secondaryAction?.label).toBe('Получить помощь')
  })

  it('stops re-emitting once the notice is dismissed', async () => {
    await showCrashRecoveryNotices()

    dismissNotification(NOTICE_ID)
    expect(shown()).toBeUndefined()

    setRuntimeI18nLocale('ru')

    expect(shown()).toBeUndefined()
  })
})