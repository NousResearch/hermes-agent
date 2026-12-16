// Notification settings copy used when the desktop locale loads.
export const enNotifications = {
  title: 'Notifications',
  intro: 'OS notifications (not in-app toasts). Per device.',
  enableAll: 'Enable notifications',
  enableAllDesc: 'Off silences every notification below.',
  focusedHint: 'Completion alerts only fire while Hermes is in the background.',
  kinds: {
    approval: {
      label: 'Approval needed',
      description: 'A command is waiting for you to approve or reject it.'
    },
    input: {
      label: 'Input needed',
      description: 'Hermes asked a question or needs a password or secret.'
    },
    turnDone: {
      label: 'Response ready',
      description: 'A turn finished while Hermes was in the background.'
    },
    turnError: {
      label: 'Turn failed',
      description: 'Background turn errors.'
    },
    backgroundDone: {
      label: 'Background task finished',
      description: 'A backgrounded terminal command completed.'
    },
    inbox: {
      label: 'Scheduled job results',
      description: 'A scheduled job finished and its result is in the Inbox.'
    },
    credits: {
      label: 'Credit alerts',
      description: 'Credit access is paused or restored.'
    },
    plugin: {
      label: 'Plugin notifications',
      description: 'A desktop plugin sent a notification while Hermes was in the background.'
    }
  },
  browserPermission: {
    title: 'Browser notifications',
    allow: 'Allow',
    states: {
      default:
        'Show alerts from this browser while the tab is in the background. Until you allow it, only the tab title flashes.',
      granted: 'Allowed. Alerts show while this tab is in the background; the tab title flashes too.',
      denied: "Blocked in this browser's site settings. The tab title still flashes.",
      insecure: 'Needs HTTPS, such as Tailscale serve. Over plain HTTP the tab title still flashes.',
      unsupported: 'This browser cannot show notifications. The tab title still flashes.'
    }
  },
  phonePresence: {
    title: 'This computer for phone notifications',
    description: 'What this window tells Hermes about you being here. A phone notification plugin decides what to do with it.',
    unsupported: 'Phone notifications are not affected by activity on this backend.',
    disconnected: 'Not connected.',
    watchingComputer: (time: string) => `While a conversation is open in this window, Hermes is told when you last used this computer. Last input ${time} ago.`,
    watchingWindow: (time: string) => `While a conversation is open in this window, Hermes is told when you last used this window. Last input ${time} ago.`,
    watchingWindowNoInput: 'While a conversation is open in this window, Hermes is told when you last used this window. No input seen yet.'
  },
  test: 'Send test notification',
  testTitle: 'Hermes',
  testBody: 'Notifications are working.',
  testSent: 'Test sent. If nothing appears, check your OS notification permissions and Focus/Do Not Disturb.',
  testUnsupported: 'This system does not support native notifications.',
  route: {
    title: 'Where alerts land',
    desktop: {
      shown: 'This computer: shown. Real alerts appear while Hermes is in the background or the chat is not on screen.',
      shownButOff: 'This computer: the test was shown, but notifications are off, so real alerts will not appear here.',
      notShown: 'This computer: not shown. This system does not support native notifications.'
    },
    phone: {
      held: 'Phone: You are active on this computer, so a phone notification plugin that follows activity would hold its alert.',
      mayAlert: 'Phone: You look away from this computer, so a phone notification plugin may alert.',
      notReported: 'Phone: unknown. This window is not telling Hermes whether you are here right now.'
    },
    phoneUnconfirmed: 'Hermes cannot confirm a phone is paired or received anything.'
  },
  muteSoundsTitle: 'Mute interface sounds',
  muteSoundsDesc:
    'Silences automatic completion, wake-word and thinking cues, haptic feedback, and OS notification sounds. Sound previews and spoken replies still play.',
  completionSoundTitle: 'Completion Sound',
  completionSoundDesc: 'Plays when an agent turn finishes. Pick a preset and preview it here.',
  completionSoundPreview: 'Preview',
  completionSoundVolumeTitle: 'Completion sound volume',
  completionSoundVolumeDesc: 'Adjusts how loud the turn-end completion sound plays.'
}
