import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
import type { FirstTimeSplashPlace } from '@/store/first-time-splash'
import type { PortalAccent } from '@/store/portal-accent'

import type { Artwork } from '../redesign/artwork'

/** The redesign's first-run surfaces for someone new to Hermes (Figma "Prod - Desktop" › Onboarding,
 *  01 Discover & sign in): the first-time splash and its "Make it yours" step, its tray entries, the
 *  empty chat's heading, the sidebar's sign-up card, and the reply to a message held
 *  until sign up. Only the redesign renders them. The destinations' names (Chats, Agents, ...) are the
 *  rail's own labels (renamed-names.ts). */
export interface FirstTimeCopy {
  splash: {
    eyebrow: string
    title: string
    subtitle: string
    /** The rows' list, for assistive tech. */
    listLabel: string
    /** Connections is the redesign's word for the rail's Capabilities destination; the other three
     *  places are named by the rail itself (renamed-names.ts). */
    placeNames: { connections: string }
    lines: Record<FirstTimeSplashPlace, { line: string; example: string }>
    /** Under the rows: the way to the second step. */
    style: { title: string; line: string; action: string }
    /** The second step. */
    theme: {
      eyebrow: string
      title: string
      subtitle: string
      back: string
      color: string
      colors: Record<PortalAccent, string>
      artwork: { title: string; selected: string; names: Record<Artwork, string> }
    }
    ready: string
    footnote: string
    signUp: string
    lookAround: string
    start: string
    /** Under the first step's way on, only with a cloud machine connected: that machine's web app,
     *  opened in the person's own browser. */
    webApp: { title: string; body: string; open: string; dismiss: string }
  }
  tray: {
    signUp: { title: string; description: string; action: string }
    meet: { title: string; description: string; action: string }
    checkIn: { title: string; description: string; action: string }
  }
  landing: {
    /** Over a newcomer's empty chat: the agent's name in the one-line heading. */
    title: string
    /** The same heading where sign up is required: it names the hosted Portal instead. */
    titlePortal: string
    /** In the composer while sign up is required. */
    signUp: string
    /** The composer's resting text before a first task, and after. */
    placeholderIdeas: string
    placeholderRetired: string
    /** After a first finished task (C4, C5): the heading; the line every newcomer's heading carries. */
    back: string
    subtitleRetired: string
    /** Back after a long stay away (C8). */
    awayTitle: string
    awayLine: string
  }
  /** "How's Hermes going so far?" (Onboarding C7 18677:28705) on the new chat's landing. */
  checkIn: {
    eyebrow: string
    title: string
    subtitle: string
    /** The suggestions' list, for assistive tech. */
    listLabel: string
    video: string
    videoLine: string
    weekly: string
    weeklyLine: string
    tour: string
    tourLine: string
    try: string
    open: string
    goingWell: string
    couldBeBetter: string
    dismiss: string
  }
  /** "Want the developer view?" (Onboarding C6 18677:28595), offered in a chat about code. */
  developerView: {
    eyebrow: string
    title: string
    body: string
    preview: string
    previewLine: string
    turnOn: string
    notNow: string
    settingsNote: string
  }
  /** The card at the foot of the chat sidebar while sign up is required. */
  account: { title: string; body: string }
  held: {
    /** Who said what, for assistive tech. */
    you: string
    hermes: string
    /** When the held message was sent: it is always the moment before. */
    justNow: string
    title: string
    body: string
    signUp: string
  }
  /** "Let's try signing in again" (Onboarding 18732:33066, 18695:19224): sign up came back without
   *  signing the visitor in. */
  recovery: {
    eyebrow: string
    title: string
    /** With a message held, and without one. */
    subtitleHeld: string
    subtitle: string
    /** The rows' list, for assistive tech. */
    listLabel: string
    account: string
    accountLine: string
    unverified: string
    request: string
    saved: string
    opening: string
    openingLine: string
    waiting: string
    tryAgain: string
    otherEmail: string
    expired: string
    requestNew: string
  }
}

const en: FirstTimeCopy = {
  splash: {
    eyebrow: 'Hermes Agent',
    title: 'Welcome to Hermes',
    subtitle: 'Give it a task. It learns how you work and keeps going while you’re away.',
    listLabel: 'What Hermes does',
    placeNames: { connections: 'Connections' },
    lines: {
      chats: {
        line: 'Don’t just ask, assign.',
        example: 'e.g. “research my 5 biggest competitors, compare their pricing, cite sources”'
      },
      agents: {
        line: 'A team of experts. Each one gets smarter over time.',
        example: 'e.g. a research agent that knows your industry'
      },
      routines: {
        line: 'Set it once. Hermes keeps checking.',
        example: 'e.g. a table for 2 opening up, a sold-out item back in stock'
      },
      connections: {
        line: 'Connect your everyday apps.',
        example: 'e.g. “check my gmail, add the meeting to my calendar, post the notes in slack and create tasks in Linear”'
      }
    },
    style: {
      title: 'Select your style',
      line: 'Theme and choose your Hermes artwork.',
      action: 'Make it yours'
    },
    theme: {
      eyebrow: 'Your Hermes',
      title: 'Make it yours',
      subtitle: 'Give it a task. It learns how you work and keeps going while you’re away.',
      back: 'Back',
      color: 'Color',
      colors: {
        blue: 'Blue',
        violet: 'Violet',
        pink: 'Pink',
        red: 'Red',
        orange: 'Orange',
        yellow: 'Yellow',
        green: 'Green',
        cyan: 'Cyan'
      },
      artwork: {
        title: 'Make it beautiful',
        selected: 'Selected',
        names: {
          ascend: 'Ascend',
          cathedral: 'Cathedral',
          forest: 'Forest',
          angel: 'Angel',
          sword: 'Sword',
          throne: 'Throne',
          lattice: 'Lattice',
          wing: 'Wing',
          karborn: 'Karborn',
          vanilla: 'Vanilla'
        }
      }
    },
    ready: 'Ready to get started?',
    footnote: 'Click anywhere in the nav to close. Find this again in notifications.',
    signUp: 'Sign up',
    lookAround: 'Look around',
    start: 'Let’s get to work',
    webApp: {
      title: 'Hermes works in your browser too',
      body: 'Open your cloud machine’s agents from any browser, even your phone.',
      open: 'Open in browser',
      dismiss: 'Dismiss'
    }
  },
  tray: {
    signUp: {
      title: 'Ready to get started?',
      description: 'Your own Hermes, set up in about a minute.',
      action: 'Sign up to start'
    },
    meet: {
      title: 'Meet Hermes',
      description: 'See what your agent can do.',
      action: 'Open'
    },
    checkIn: {
      title: 'How’s Hermes going so far?',
      description: 'Keep going with what works, or try something new.',
      action: 'Open'
    }
  },
  landing: {
    title: 'Welcome to Hermes Agent',
    titlePortal: 'Welcome to Hermes Portal',
    signUp: 'Sign up to start',
    placeholderIdeas: 'Give Hermes a task',
    placeholderRetired: 'Give your agent a task',
    back: 'Welcome back.',
    subtitleRetired: 'What would you like your agent to work on?',
    awayTitle: 'Good to see you again.',
    awayLine: 'Your chats and Library are here whenever you need them.',
  },
  account: {
    title: 'Create an Account',
    body: 'Access 200+ cutting-edge models and built-in tools.'
  },
  held: {
    you: 'You',
    hermes: 'Hermes',
    justNow: 'Just now',
    title: 'I can do that',
    body: 'Sign up and I’ll start on it right away. Your own agent will be ready in about a minute.',
    signUp: 'Sign up to start'
  },
  recovery: {
    eyebrow: 'Sign in / Recovery',
    title: 'Let’s try signing in again',
    subtitleHeld: 'The sign-in window closed before we could finish. Your request is still saved.',
    subtitle: 'The sign-in window closed before we could finish.',
    listLabel: 'Where signing in stands',
    account: 'Your account',
    accountLine: 'One account for Hermes and Nous',
    unverified: 'Unverified',
    request: 'Your request',
    saved: 'Saved',
    opening: 'Opening Hermes',
    openingLine: 'This should only take a moment',
    waiting: 'Waiting',
    tryAgain: 'Try again',
    otherEmail: 'Use another email',
    expired: 'Email link expired?',
    requestNew: 'Request a new one.'
  },
  checkIn: {
    eyebrow: 'Return visit / Check in',
    title: 'How’s Hermes going so far?',
    subtitle: 'Keep going with what works, or try something new.',
    listLabel: 'Things to try',
    video: 'Turn a video into a page',
    videoLine: 'A useful way to save what you learn',
    weekly: 'Keep me updated weekly',
    weeklyLine: 'Let a routine follow a topic for you',
    tour: 'Show me around again',
    tourLine: 'Reopen the product introduction',
    try: 'Try',
    open: 'Open',
    goingWell: 'Going well',
    couldBeBetter: 'Could be better',
    dismiss: 'Dismiss'
  },
  developerView: {
    eyebrow: 'Contextual offer / Code detected',
    title: 'Want the developer view?',
    body: 'Watch your agent work: the terminal, files and diffs it uses, beside the conversation.',
    preview: 'See the work as it happens',
    previewLine: 'Terminal, files and diffs alongside the conversation',
    turnOn: 'Turn on developer view',
    notNow: 'Not now',
    settingsNote: 'Change this anytime in Settings.'
  }
}
async function loadFirstTimeCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<FirstTimeCopy> {
  const mod = await import('./first-time-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const firstTimeCopy = redesignCopyLazy('firstTime', en, loadFirstTimeCopyLocale)

export function useFirstTimeCopy(): FirstTimeCopy {
  return firstTimeCopy(useI18n().locale)
}
