// Notification settings types used by every desktop locale.
export interface NotificationSettingsTranslations {
  title: string
  intro: string
  enableAll: string
  enableAllDesc: string
  focusedHint: string
  kinds: Record<
    'approval' | 'backgroundDone' | 'credits' | 'inbox' | 'input' | 'plugin' | 'turnDone' | 'turnError',
    { label: string; description: string }
  >
  browserPermission: {
    title: string
    allow: string
    states: Record<'default' | 'denied' | 'granted' | 'insecure' | 'unsupported', string>
  }
  phonePresence: {
    title: string
    description: string
    unsupported: string
    disconnected: string
    watchingComputer: (time: string) => string
    watchingWindow: (time: string) => string
    watchingWindowNoInput: string
  }
  test: string
  testTitle: string
  testBody: string
  testSent: string
  testUnsupported: string
  route: {
    title: string
    desktop: Record<'notShown' | 'shown' | 'shownButOff', string>
    phone: Record<'held' | 'mayAlert' | 'notReported', string>
    phoneUnconfirmed: string
  }
  muteSoundsTitle: string
  muteSoundsDesc: string
  completionSoundTitle: string
  completionSoundDesc: string
  completionSoundPreview: string
  completionSoundVolumeTitle: string
  completionSoundVolumeDesc: string
}
