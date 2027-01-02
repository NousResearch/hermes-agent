import type { Translations } from '@/i18n'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { isLocalGatewayTarget } from '@/lib/gateway-autostart'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { hostHas } from '@/lib/host-capabilities'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { NATIVE_NOTIFICATION_KINDS } from '@/store/native-notifications'
import { canUseQuickEntry } from '@/store/quick-entry'
import { $connection } from '@/store/session'
import { $portalShell, PORTAL_SHELL_RELEASE_ENABLED } from '@/store/shell-variant'
import { TRANSLUCENCY_SUPPORTED } from '@/store/translucency'

import { appearanceAdvancedCopy, type AppearanceAdvancedCopy } from './appearance-advanced-copy'
import { appearanceOverviewCopy } from './appearance-overview-copy'
import type { AppearanceSubpageId } from './appearance-subpages'
import { appearanceThemeCopy } from './appearance-theme-copy'
import { nativeHostOnly } from './other-subpages'
import type { SettingsView } from './types'

interface SettingCopy {
  description?: string
  label: string
}

export interface SettingDefinition {
  /** Rows that only exist on some platforms stay out of search, where a hit would scroll to nothing. */
  available?: (portal: boolean) => boolean
  copy: (t: Translations, portal: boolean, locale: string) => SettingCopy
  /** Extra localized keywords (such as the classic label of a renamed row) merged at search time. */
  extraKeywords?: (t: Translations, portal: boolean) => readonly string[]
  keywords: readonly string[]
  /** The child page the row lives on; omitted when the view has no subpages. */
  subpage?: string
}

// A control whose only effect is in the native app. The redesign (`portal`) leaves a dead one out of
// the Webapp, on the page and in search alike; classic keeps every row it has always drawn.
const nativeControl = (works: () => boolean) => (portal: boolean) => !portal || works()

export const NATIVE_CONTROL_OFFERED = {
  /** Links leave a browser tab for another tab whatever this says; only the app has a pane to keep them in. */
  alwaysExternalLinks: nativeControl(() => hostHas('inAppLinks')),
  /** F12 is blocked in the main process; the Webapp's bridge has no such member. */
  disableF12: nativeControl(() => Boolean(window.hermesDesktop?.setDisableF12)),
  /** The power-save blocker lives in the main process, likewise. */
  keepAwake: nativeControl(() => Boolean(window.hermesDesktop?.setKeepAwake)),
  /** Content blocking runs in the main process; the Webapp has no `<webview>` to filter. */
  previewUblock: () => Boolean(window.hermesDesktop?.previewUblock),
  /** The Marketplace is searched by the main process; the Webapp's bridge answers every query with nothing. */
  themeMarketplace: nativeControl(() => !isBrowserHostedDesktop())
}

// Same gate as the row itself (`useGatewayAutostartShown`): a remote window never gets a hit for it.
const gatewayAutostartSearchable = () =>
  Boolean(window.hermesDesktop?.gatewayService) && isLocalGatewayTarget($connection.get())

type AppearanceCopy = Translations['settings']['appearance']
type TitledKey = { [K in keyof AppearanceCopy]: K extends `${infer Base}Title` ? Base : never }[keyof AppearanceCopy]

// Most Appearance rows read `<key>Title` / `<key>Desc` straight from the
// appearance catalog; a Desc that is a formatter (uiScale) is left to the row.
const appearanceCopy =
  <K extends TitledKey>(key: K) =>
  (t: Translations): SettingCopy => {
    const catalog: Record<string, unknown> = t.settings.appearance
    const description = catalog[`${key}Desc`]

    return {
      label: t.settings.appearance[`${key}Title`],
      description: typeof description === 'string' ? description : undefined
    }
  }

const appearanceSetting = (subpage: AppearanceSubpageId, keywords: readonly string[], key: TitledKey) =>
  ({ subpage, keywords, copy: appearanceCopy(key) }) satisfies SettingDefinition

/** The redesign's rows carry their own names (appearance-advanced-copy.ts); `groups` is a heading map. */
type AdvancedRowKey = {
  [K in keyof AppearanceAdvancedCopy]: AppearanceAdvancedCopy[K] extends readonly [string, string] ? K : never
}[keyof AppearanceAdvancedCopy]

const advancedRowCopy = (row: AdvancedRowKey, locale: string): SettingCopy => {
  const [label, description] = appearanceAdvancedCopy(locale)[row]

  return { label, description }
}

/** A row the redesign renames: the redesign's words under the portal shell, the catalog's in classic.
 *  In portal mode the localized classic label is merged into keywords so searching either name works
 *  in every locale. */
const redesignedAppearanceSetting = (
  subpage: AppearanceSubpageId,
  keywords: readonly string[],
  key: TitledKey,
  row: AdvancedRowKey
) =>
  ({
    subpage,
    keywords,
    extraKeywords: (t, portal) => (portal ? [appearanceCopy(key)(t).label] : []),
    copy: (t, portal, locale) => (portal ? advancedRowCopy(row, locale) : appearanceCopy(key)(t))
  }) satisfies SettingDefinition

/**
 * The manifest of every hand-built settings row — the ones that are not a
 * config-schema field, a credential, or a plugin (those index themselves from
 * backend metadata). A key becomes the row's deep-link id
 * (`<view>.<kebab-case>`), its subpage routes that id, and its copy + keywords
 * feed the command palette — so a row cannot exist without being searchable,
 * and search cannot point at a row that is not there.
 *
 * List *items* (an archived chat, a saved connection, a credential) are not
 * settings and do not belong here; their pages own their own deep links.
 */
export const SETTINGS_MANIFEST = {
  appearance: {
    language: {
      subpage: 'general',
      keywords: ['locale'],
      copy: t => ({ label: t.language.label, description: t.language.description })
    },
    introSplash: redesignedAppearanceSetting(
      'general',
      ['splash', 'intro', 'welcome', 'screen', 'wordmark', 'empty chat', 'new chat'],
      'introSplash',
      'welcome'
    ),
    modelPricing: redesignedAppearanceSetting(
      'general',
      ['price', 'cost', 'tokens', 'model picker', 'cache'],
      'modelPricing',
      'pricing'
    ),
    resumeLastSession: appearanceSetting(
      'general',
      ['resume', 'reopen', 'launch', 'startup', 'last chat', 'session'],
      'resumeLastSession'
    ),
    // The overview's one switch answers both rows; its words are search terms for either.
    tips: appearanceSetting(
      'general',
      ['tips', 'hints', 'coach marks', 'onboarding', 'help', 'guided', 'tours', 'tips & guided tours'],
      'tips'
    ),
    tours: appearanceSetting(
      'general',
      ['tour', 'tours', 'walkthrough', 'guide', 'guided', 'onboarding', 'help', 'tips', 'tips & guided tours'],
      'tours'
    ),
    theme: appearanceSetting('theme', ['color mode', 'skin', 'light', 'dark'], 'theme'),
    uiScale: redesignedAppearanceSetting(
      'typography',
      ['zoom', 'size', 'ui scale', 'interface scale', 'interface', 'ui'],
      'uiScale',
      'interfaceScale'
    ),
    // The overview draws this as "Text size"; classic keeps its percentage row's name.
    chatTextScale: {
      ...appearanceSetting(
        'typography',
        ['chat', 'text', 'font', 'size', 'scale', 'zoom', 'text size'],
        'chatTextScale'
      ),
      extraKeywords: (t, portal) => (portal ? [appearanceCopy('chatTextScale')(t).label] : []),
      copy: (t, portal, locale) => {
        if (!portal) {
          return appearanceCopy('chatTextScale')(t)
        }

        const overview = appearanceOverviewCopy(locale)

        return { label: overview.size, description: overview.sizeDescription }
      }
    },
    chatFont: appearanceSetting('typography', ['font', 'typeface', 'family', 'text'], 'chatFont'),
    terminalFont: appearanceSetting(
      'typography',
      ['font', 'monospace', 'nerd font', 'glyphs', 'shell'],
      'terminalFont'
    ),
    simplifiedAgents: {
      subpage: 'general',
      available: () => PORTAL_SHELL_RELEASE_ENABLED,
      keywords: ['redesign', 'interface', 'classic', 'layout', 'agents', 'sidebar', 'bots'],
      copy: t => ({ label: t.simplifiedAgents.title, description: t.simplifiedAgents.description })
    },
    interfaceMode: {
      subpage: 'window-layout',
      keywords: [
        'simple',
        'advanced',
        'mode',
        'interface',
        'interface mode',
        'simple mode',
        'advanced mode',
        'switch to simple mode',
        'switch to advanced mode',
        'turn on simple mode',
        'turn off simple mode',
        'chrome',
        'minimal',
        'focus',
        'layout'
      ],
      extraKeywords: t => [
        t.interfaceMode.title,
        t.interfaceMode.simple.label,
        t.interfaceMode.advanced.label,
        t.interfaceMode.actions.switchToSimple,
        t.interfaceMode.actions.switchToAdvanced
      ],
      copy: t => ({ label: t.interfaceMode.title, description: t.interfaceMode.hint })
    },
    // One id, two rows: classic's session list density, the redesign's Spacing.
    sessionDensity: {
      subpage: 'window-layout',
      keywords: ['sidebar', 'sessions', 'session', 'list', 'session list density', 'compact', 'comfortable', 'density'],
      extraKeywords: (t, portal) => (portal ? [appearanceCopy('sessionDensity')(t).label] : []),
      copy: (t, portal, locale) => {
        if (!portal) {
          return appearanceCopy('sessionDensity')(t)
        }

        const [label, description] = appearanceAdvancedCopy(locale).density

        return { label, description }
      }
    },
    tabStrip: {
      ...appearanceSetting('window-layout', ['tabs', 'tab bar', 'strip'], 'tabStrip'),
      // Portal decides its built-in zone strips itself; only classic exposes this global default.
      available: portal => !portal
    },
    appActions: {
      ...appearanceSetting(
        'window-layout',
        ['titlebar', 'settings gear', 'layout', 'HUD', 'left', 'right', 'tabs'],
        'appActions'
      ),
      // The portal band owns its tools; classic's titlebar is the only one this row moves.
      available: portal => !portal
    },
    minimizeToTray: {
      subpage: 'window-layout',
      keywords: ['tray', 'background', 'minimize', 'dock', 'taskbar', 'menu bar'],
      available: () => Boolean(window.hermesDesktop?.minimizeToTray),
      copy: t => ({ label: t.settings.config.minimizeToTrayTitle, description: t.settings.config.minimizeToTrayDesc })
    },
    translucency: {
      ...appearanceSetting('window-layout', ['opacity', 'transparent', 'glass', 'blur'], 'translucency'),
      available: () => TRANSLUCENCY_SUPPORTED
    },
    backdrop: appearanceSetting('window-layout', ['background', 'blur'], 'backdrop'),
    fileBrowser: appearanceSetting(
      'window-layout',
      ['file browser', 'files', 'file tree', 'explorer', 'right sidebar', 'panel', 'startup'],
      'fileBrowser'
    ),
    edgeHoverReveal: {
      subpage: 'window-layout',
      keywords: [
        'edge',
        'hover',
        'reveal',
        'sidebar',
        'sidebars',
        'hidden',
        'pane',
        'panes',
        'overlay',
        'files',
        'file browser',
        'mouse',
        'pointer'
      ],
      copy: t => ({
        label: t.settings.appearance.edgeHoverRevealTitle,
        description: t.settings.appearance.edgeHoverRevealDesc
      })
    },
    composerAutopredict: appearanceSetting(
      'chat-display',
      [
        'autopredict',
        'auto predict',
        'autocomplete',
        'auto complete',
        'autosuggest',
        'auto suggest',
        'ghost',
        'ghost text',
        'predict',
        'prediction',
        'suggest',
        'suggestion',
        'suggestions',
        'history',
        'prompt history',
        'composer',
        'inline',
        'typeahead',
        'prompt',
        'next message',
        'tab',
        'right arrow'
      ],
      'composerAutopredict'
    ),
    composerPopout: appearanceSetting(
      'window-layout',
      ['composer', 'floating', 'drag', 'popout', 'pop out', 'dock', 'lock', 'peel', 'input'],
      'composerPopout'
    ),
    userBubble: redesignedAppearanceSetting(
      'chat-display',
      ['user', 'opacity', 'transparent', 'transparency', 'message', 'bubble'],
      'userBubble',
      'bubble'
    ),
    textDirection: redesignedAppearanceSetting(
      'chat-display',
      ['rtl', 'ltr', 'right to left', 'left to right', 'bidi', 'arabic', 'hebrew', 'persian', 'align'],
      'textDirection',
      'textDirection'
    ),
    hideThreadTimeline: redesignedAppearanceSetting(
      'chat-display',
      ['thread', 'conversation', 'timeline', 'bars', 'rail', 'navigation', 'hide'],
      'hideThreadTimeline',
      'timeline'
    ),
    reactions: redesignedAppearanceSetting(
      'chat-display',
      ['emoji', 'tapback', 'react', 'reactions'],
      'reactions',
      'reactions'
    ),
    vibeHearts: {
      ...redesignedAppearanceSetting(
        'chat-display',
        ['hearts', 'vibe', 'celebrate', 'confetti', 'fun'],
        'vibeHearts',
        'vibeHearts'
      ),
      // The portal redesign dropped vibe hearts entirely, so its search must not offer the dead row.
      available: portal => !portal
    },
    toolView: redesignedAppearanceSetting(
      'chat-display',
      ['tool display', 'tool call display', 'tool calls', 'tools', 'technical'],
      'toolView',
      'toolCalls'
    ),
    hideCodeDiffs: redesignedAppearanceSetting(
      'chat-display',
      ['code', 'diff', 'patch', 'file edits', 'inline', 'added', 'removed'],
      'hideCodeDiffs',
      'hideCodeDiffs'
    ),
    reasoningCollapsed: redesignedAppearanceSetting(
      'chat-display',
      ['thinking', 'reasoning', 'collapse', 'expand', 'chain of thought', 'by default'],
      'reasoningCollapsed',
      'collapseThinking'
    ),
    turnWorkFold: redesignedAppearanceSetting(
      'chat-display',
      ['fold', 'worked for', 'work log', 'tool rows', 'narration', 'transcript'],
      'turnWorkFold',
      'turnWorkFold'
    ),
    embeds: redesignedAppearanceSetting(
      'chat-display',
      ['external content', 'privacy', 'inline embeds', 'inline', 'embeds', 'link previews', 'links', 'previews'],
      'embeds',
      'linkPreviews'
    ),
    // Redesign-only rows: the portal draws them, so classic never offers a hit that would scroll to nothing.
    readingWidth: {
      subpage: 'window-layout',
      keywords: ['reading', 'width', 'comfortable', 'wide', 'full', 'column', 'chat', 'layout', 'measure'],
      available: portal => portal,
      copy: (_t, _portal, locale) => advancedRowCopy('readingWidth', locale)
    },
    sidebarStyle: {
      subpage: 'general',
      keywords: ['sidebar', 'view', 'default', 'compact', 'extra compact', 'dense', 'agents', 'cramped', 'layout'],
      available: portal => portal,
      copy: (_t, _portal, locale) => {
        const theme = appearanceThemeCopy(locale)

        return { label: theme.sidebarView, description: theme.sidebarViews.cards[1] }
      }
    },
    artwork: {
      subpage: 'general',
      keywords: ['artwork', 'art', 'background', 'wallpaper', 'canvas', 'visual', 'paint'],
      available: portal => portal,
      copy: (_t, _portal, locale) => {
        const overview = appearanceOverviewCopy(locale)

        return { label: overview.artwork, description: overview.artworkDescription }
      }
    },
    pet: {
      subpage: 'pet',
      keywords: ['pet', 'mascot', 'petdex', 'companion', 'buddy'],
      copy: t => ({ label: t.settings.appearance.pet.chooseTitle, description: t.settings.appearance.pet.chooseDesc })
    }
  },
  chat: {
    attachmentSize: {
      subpage: 'attachments',
      keywords: ['attachment', 'image', 'preview', 'upload', 'file size', 'limit', 'MB'],
      copy: t => ({ label: t.settings.config.attachmentSizeTitle, description: t.settings.config.attachmentSizeDesc })
    }
  },
  advanced: {
    keepAwake: {
      subpage: 'desktop',
      keywords: ['sleep', 'awake', 'caffeinate', 'idle', 'overnight', 'power', 'while working', 'turn'],
      available: () => NATIVE_CONTROL_OFFERED.keepAwake($portalShell.get()),
      copy: t => ({ label: t.settings.config.keepAwakeTitle, description: t.settings.config.keepAwakeDesc })
    },
    disableF12: {
      subpage: 'desktop',
      keywords: ['devtools', 'developer tools', 'f12', 'inspector', 'debug'],
      available: () => NATIVE_CONTROL_OFFERED.disableF12($portalShell.get()),
      copy: t => ({ label: t.settings.config.disableF12Title, description: t.settings.config.disableF12Desc })
    },
    alwaysExternalLinks: {
      subpage: 'desktop',
      keywords: ['link', 'links', 'open', 'browser', 'default browser', 'system browser', 'in-app browser', 'web'],
      available: () => NATIVE_CONTROL_OFFERED.alwaysExternalLinks($portalShell.get()),
      copy: t => ({
        label: t.settings.config.alwaysExternalLinksTitle,
        description: t.settings.config.alwaysExternalLinksDesc
      })
    },
    previewUblock: {
      subpage: 'desktop',
      keywords: ['ublock', 'ad', 'ads', 'adblock', 'ad blocker', 'tracker', 'content blocking', 'preview'],
      available: NATIVE_CONTROL_OFFERED.previewUblock,
      copy: t => ({
        label: t.settings.config.previewUblockTitle,
        description: t.settings.config.previewUblockDescription
      })
    },
    quickEntry: {
      subpage: 'desktop',
      keywords: ['quick entry', 'global shortcut', 'spotlight', 'summon', 'prompt anywhere'],
      available: canUseQuickEntry,
      copy: t => ({ label: t.settings.quickEntry.enabledTitle, description: t.settings.quickEntry.enabledDesc })
    },
    quickEntryShortcut: {
      subpage: 'desktop',
      keywords: ['quick entry', 'shortcut', 'hotkey', 'keybind', 'chord'],
      available: canUseQuickEntry,
      copy: t => ({ label: t.settings.quickEntry.shortcutTitle, description: t.settings.quickEntry.shortcutDesc })
    }
  },
  keybinds: {
    hudModifier: {
      subpage: 'hud-gesture',
      keywords: ['HUD', 'summon', 'modifier', 'tap', 'Ctrl', 'Alt', 'Command', 'Option'],
      available: () => Boolean(window.hermesDesktop?.hudModifier),
      copy: t => ({ label: t.settings.hudModifier.title, description: t.settings.hudModifier.description })
    },
    screenshot: {
      subpage: 'screen-capture',
      keywords: ['screenshot', 'screen capture', 'window', 'attach', 'command keys'],
      available: () => Boolean(window.hermesDesktop?.screenshot),
      copy: t => ({ label: t.settings.screenshot.enabledTitle, description: t.settings.screenshot.enabledDesc })
    }
  },
  notifications: {
    enableAll: {
      subpage: 'alerts',
      keywords: ['notifications', 'alerts', 'native', 'banner', 'mute', 'do not disturb'],
      copy: t => ({ label: t.settings.notifications.enableAll, description: t.settings.notifications.enableAllDesc })
    },
    ...Object.fromEntries(
      NATIVE_NOTIFICATION_KINDS.map(kind => [
        `kind-${kind}`,
        {
          subpage: 'alerts',
          keywords: ['notification', 'alert', kind],
          copy: (t: Translations) => ({
            label: t.settings.notifications.kinds[kind].label,
            description: t.settings.notifications.kinds[kind].description
          })
        } satisfies SettingDefinition
      ])
    ),
    browserPermission: {
      subpage: 'alerts',
      keywords: ['notifications', 'browser', 'permission', 'allow', 'tab', 'flash'],
      available: () => hostHas('browserNotifications'),
      copy: t => ({
        label: t.settings.notifications.browserPermission.title,
        description: t.settings.notifications.browserPermission.states.default
      })
    },
    phonePresence: {
      subpage: 'alerts',
      keywords: ['phone', 'mobile', 'push', 'active', 'away', 'idle', 'presence', 'quiet'],
      copy: t => ({
        label: t.settings.notifications.phonePresence.title,
        description: t.settings.notifications.phonePresence.description
      })
    },
    muteSounds: {
      subpage: 'sounds',
      keywords: ['mute', 'silence', 'quiet', 'sound', 'chime', 'wake', 'haptics'],
      copy: t => ({
        label: t.settings.notifications.muteSoundsTitle,
        description: t.settings.notifications.muteSoundsDesc
      })
    },
    completionSound: {
      subpage: 'sounds',
      keywords: ['sound', 'chime', 'ding', 'audio', 'done', 'complete', 'mute', 'off', 'none', 'silence'],
      copy: t => ({
        label: t.settings.notifications.completionSoundTitle,
        description: t.settings.notifications.completionSoundDesc
      })
    },
    completionSoundVolume: {
      subpage: 'sounds',
      keywords: ['volume', 'loudness', 'quiet', 'sound', 'audio', 'chime', 'notification'],
      copy: t => ({
        label: t.settings.notifications.completionSoundVolumeTitle,
        description: t.settings.notifications.completionSoundVolumeDesc
      })
    }
  },
  sessions: {
    autoArchive: {
      subpage: 'archived',
      keywords: ['archive', 'stale', 'cleanup', 'old chats', 'days', 'after'],
      copy: t => ({ label: t.settings.sessions.autoArchiveTitle, description: t.settings.sessions.autoArchiveDesc })
    }
  },
  gateway: {
    connectionMode: {
      available: nativeHostOnly,
      subpage: 'connection',
      keywords: [
        'machine',
        'machines',
        'connection',
        'local',
        'cloud',
        'remote',
        'ssh',
        'url',
        'token',
        'host',
        'port',
        'key'
      ],
      copy: t => ({ label: t.settings.gateway.modeTitle, description: t.settings.gateway.intro })
    },
    keychainEncryption: {
      available: nativeHostOnly,
      subpage: 'connection',
      keywords: ['keychain', 'encrypt', 'secrets', 'secure storage', 'plain text'],
      copy: t => ({
        label: t.settings.gateway.keychainEncryptionTitle,
        description: t.settings.gateway.keychainEncryptionDesc
      })
    },
    diagnostics: {
      available: nativeHostOnly,
      subpage: 'connection',
      keywords: ['diagnostics', 'logs', 'debug', 'report', 'troubleshoot'],
      copy: t => ({ label: t.settings.gateway.diagnostics, description: t.settings.gateway.diagnosticsDesc })
    },
    gatewayAutostart: {
      available: portal => !portal && gatewayAutostartSearchable(),
      subpage: 'connection',
      keywords: ['login', 'startup', 'boot', 'autostart', 'background', 'service', 'gateway', 'mobile', 'routines'],
      copy: t => ({ label: t.gatewayAutostart.title, description: t.gatewayAutostart.tooltip })
    }
  },
  system: {
    gatewayAutostart: {
      available: portal => portal && gatewayAutostartSearchable(),
      keywords: ['login', 'startup', 'boot', 'autostart', 'background', 'service', 'gateway', 'mobile', 'routines'],
      copy: t => ({ label: t.gatewayAutostart.title, description: t.gatewayAutostart.tooltip })
    }
  },
  about: {
    updates: {
      // A Webapp served by Hermes Cloud renders no Updates section.
      available: () => !servedByHermesCloud(),
      subpage: 'updates',
      keywords: ['update', 'auto update', 'download', 'release', 'version'],
      copy: t => ({ label: t.settings.about.updates })
    }
  }
} as const satisfies Record<string, Record<string, SettingDefinition>>

export type ManifestViewKey = keyof typeof SETTINGS_MANIFEST

/** Manifest keys that are config sections route as `config:<key>`; the rest are views of their own. */
const CONFIG_SECTION_KEYS: readonly ManifestViewKey[] = ['appearance', 'chat', 'advanced']

export const manifestView = (key: ManifestViewKey): SettingsView =>
  CONFIG_SECTION_KEYS.includes(key) ? `config:${key}` : (key as SettingsView)

const manifestKeyForView = (view: SettingsView): ManifestViewKey | undefined => {
  const key = view.startsWith('config:') ? view.slice('config:'.length) : view

  return Object.hasOwn(SETTINGS_MANIFEST, key) ? (key as ManifestViewKey) : undefined
}

const kebab = (key: string) => key.replace(/[A-Z]/g, c => `-${c.toLowerCase()}`)

/** The deep-link id of a manifest row: `settingId('appearance', 'tips') === 'appearance.tips'`. */
export const settingId = (view: ManifestViewKey, key: string) => `${view}.${kebab(key)}`

/** Notification kinds are generated from the store's kind list, so their ids are looked up by kind. */
export const notificationKindSettingId = (kind: (typeof NATIVE_NOTIFICATION_KINDS)[number]) =>
  settingId('notifications', `kind-${kind}`)

type SettingIds = { readonly [V in ManifestViewKey]: { readonly [K in keyof (typeof SETTINGS_MANIFEST)[V]]: string } }

/** `SETTING_IDS.appearance.tips === 'appearance.tips'` — the id a row carries and a palette hit targets. */
export const SETTING_IDS = Object.fromEntries(
  (Object.keys(SETTINGS_MANIFEST) as ManifestViewKey[]).map(view => [
    view,
    Object.fromEntries(Object.keys(SETTINGS_MANIFEST[view]).map(key => [key, settingId(view, key)]))
  ])
) as SettingIds

/** The DOM id a settings row carries so a deep link can scroll to and flash it. */
export const settingElementId = (id: string) => `setting-field-${id}`

const definitions = (view: ManifestViewKey): Record<string, SettingDefinition> => SETTINGS_MANIFEST[view]

/** The manifest row behind a deep-link id on a view, if the view owns one. */
export function settingDefinition(view: SettingsView, id: string): SettingDefinition | undefined {
  const key = manifestKeyForView(view)

  if (!key) {
    return undefined
  }

  const [settingKey] = Object.entries(SETTING_IDS[key]).find(([, candidate]) => candidate === id) ?? []

  return settingKey ? definitions(key)[settingKey] : undefined
}

export interface SettingSearchTarget extends SettingCopy {
  id: string
  keywords: string[]
  view: SettingsView
}

/** Every manifest row the command palette can land on right now, copy resolved. */
export function settingSearchTargets(
  t: Translations,
  portal: boolean = $portalShell.get(),
  locale: string = getRuntimeI18nLocale()
): SettingSearchTarget[] {
  return (Object.keys(SETTINGS_MANIFEST) as ManifestViewKey[]).flatMap(viewKey =>
    Object.entries(definitions(viewKey))
      .filter(([, setting]) => setting.available?.(portal) ?? true)
      .map(([key, setting]) => ({
        id: SETTING_IDS[viewKey][key as keyof (typeof SETTING_IDS)[typeof viewKey]],
        keywords: [...setting.keywords, ...(setting.extraKeywords?.(t, portal) ?? [])],
        view: manifestView(viewKey),
        ...setting.copy(t, portal, locale)
      }))
  )
}
