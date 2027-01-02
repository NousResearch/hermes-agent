import { persistString, storedString } from '@/lib/storage'

const COOLDOWN_MS = 24 * 60 * 60 * 1000

interface ToastSnooze {
  clear: () => void
  isActive: () => boolean
  start: () => void
}

/** Keeps a toast the user closed away for a day, across restarts. */
export function toastSnooze(key: string): ToastSnooze {
  return {
    clear: () => persistString(key, null),
    isActive: () => {
      const until = Number(storedString(key) || 0)

      return Number.isFinite(until) && Date.now() < until
    },
    start: () => persistString(key, String(Date.now() + COOLDOWN_MS))
  }
}
