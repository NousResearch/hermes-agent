import { applyDocumentLocale, isRecord } from '@hermes/shared/i18n'
import {
  createContext,
  type ReactNode,
  startTransition,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { getHermesConfigRecord, type HermesConfigRecord, retainConfigReadOrigin, saveHermesConfig } from '@/hermes'
import { usePortalPresentation } from '@/store/shell-presentation'

import { isBundledLocale, TRANSLATIONS } from './catalog'
import {
  DEFAULT_LOCALE,
  isRtlLocale,
  isSupportedLocaleValue,
  localeConfigValue,
  normalizeLocale,
  resolveInitialLocale
} from './languages'
import {
  $appLocaleVersion,
  hasRegisteredTranslations,
  normalizeLocaleId,
  resolveTranslations,
  shellWordingFor
} from './registry'
import { $requestedLocale, setRuntimeI18nLocale } from './runtime'
import type { Locale, Translations } from './types'

export interface I18nConfigClient {
  getConfig: () => Promise<HermesConfigRecord>
  saveConfig: (config: HermesConfigRecord) => Promise<{ ok: boolean }>
}

const defaultConfigClient: I18nConfigClient = {
  getConfig: () => {
    if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
      return Promise.resolve({})
    }

    // Merged defaults make an unset language indistinguishable from saved English.
    // Older backends ignore the option and keep returning English as before.
    return getHermesConfigRecord(undefined, { includeDefaults: false })
  },
  saveConfig: config => {
    if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
      return Promise.resolve({ ok: true })
    }

    // No explicit scope: saveHermesConfig resolves the record's captured read
    // origin itself (resolveConfigWriteScope), and withConfigDisplayLanguage
    // retains that origin onto the derived record.
    return saveHermesConfig(config, undefined, { preserveLanguage: true })
  }
}

export function getConfigDisplayLanguage(config: HermesConfigRecord): unknown {
  return isRecord(config.display) ? config.display.language : undefined
}

export function withConfigDisplayLanguage(config: HermesConfigRecord, locale: Locale): HermesConfigRecord {
  const display = isRecord(config.display) ? config.display : {}

  return retainConfigReadOrigin(
    {
      ...config,
      display: {
        ...display,
        language: localeConfigValue(locale)
      }
    },
    config
  )
}

function toError(error: unknown): Error {
  return error instanceof Error ? error : new Error(String(error))
}

export interface I18nContextValue {
  isSavingLocale: boolean
  locale: Locale
  saveError: Error | null
  setLocale: (next: Locale) => Promise<void>
  t: Translations
}

/** The language read of the window's config owner, re-run on every agent
 *  switch. A context of its own: in the translated value it re-rendered every
 *  `useI18n` consumer (the whole window) twice per switch for no visible change. */
export interface I18nConfigStatus {
  configLoadError: Error | null
  isLoadingConfig: boolean
}

const I18nContext = createContext<I18nContextValue>({
  isSavingLocale: false,
  locale: DEFAULT_LOCALE,
  saveError: null,
  setLocale: async () => {},
  t: TRANSLATIONS.en
})

const I18nConfigStatusContext = createContext<I18nConfigStatus>({ configLoadError: null, isLoadingConfig: false })

export interface I18nProviderProps {
  children: ReactNode
  configClient?: I18nConfigClient | null
  initialLocale?: unknown
  /** Make a picked language renderable (install its pack, load its catalog)
   *  before the switch. Rejects when it cannot; the pick then fails. */
  ensureLocale?: (locale: Locale) => Promise<void>
  /** Reconcile when the window's config owner changes, without remounting its children. */
  scopeKey?: string
}

/**
 * `$appLocaleVersion`, applied as a transition. Every bump hands each `useI18n`
 * consumer (the whole window) a new value, and an agent switch bumps twice — its
 * backend packs drop, then re-register — so urgent work such as the opened
 * chat's transcript paints first instead of queueing behind both re-renders.
 */
function useLocaleRegistryVersion(): number {
  const [version, setVersion] = useState(() => $appLocaleVersion.get())

  useEffect(() => {
    setVersion($appLocaleVersion.get())

    return $appLocaleVersion.listen(next => startTransition(() => setVersion(next)))
  }, [])

  return version
}

export function I18nProvider({
  children,
  configClient = defaultConfigClient,
  ensureLocale,
  initialLocale,
  scopeKey
}: I18nProviderProps) {
  const [locale, setLocaleState] = useState<Locale>(() => normalizeLocale(initialLocale))
  const [isLoadingConfig, setIsLoadingConfig] = useState(false)
  const [isSavingLocale, setIsSavingLocale] = useState(false)
  const [configLoadError, setConfigLoadError] = useState<Error | null>(null)
  const [saveError, setSaveError] = useState<Error | null>(null)
  const localeRef = useRef(locale)
  // An explicit pick beats a late read in its own scope, not in other profiles.
  const userLocaleRef = useRef(false)
  const scopeGenerationRef = useRef(0)
  // Registered languages (plugin packs, backend `.desktop.yaml`) change the
  // catalog without a locale change; the version keys re-resolution.
  const registryVersion = useLocaleRegistryVersion()
  // The shell picks the wording (classic vs the redesign overlay); a toggle flip re-resolves `t`.
  const shell = shellWordingFor(usePortalPresentation())
  // The language THIS scope's config asked for (what $requestedLocale was last
  // set to from here). A ref, not the atom: another provider's or an earlier
  // scope's ask must never be promoted into this one.
  const requestedRef = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    localeRef.current = locale
    setRuntimeI18nLocale(locale)
    // A saved language whose pack has not arrived (or is not installed) paints
    // English: the document must say so, or an `ar` choice lays English out RTL.
    const rendered = isBundledLocale(locale) || hasRegisteredTranslations(locale) ? locale : DEFAULT_LOCALE
    applyDocumentLocale(rendered, isRtlLocale(rendered))
  }, [locale, registryVersion])

  // A saved `display.language` the app could not render at read time (`pl`
  // before its pack arrived) is parked in $requestedLocale; the moment a
  // registration makes it renderable, promote it — unless the user has since
  // picked something else in this scope.
  useEffect(() => {
    const requested = requestedRef.current

    if (!requested || userLocaleRef.current || !isSupportedLocaleValue(requested)) {
      return
    }

    const next = normalizeLocale(requested)

    if (next !== localeRef.current) {
      setLocaleState(next)
    }
  }, [registryVersion])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- scope-local request generation and user intent, not an atom mirror
  useEffect(() => {
    scopeGenerationRef.current += 1
    userLocaleRef.current = false
    requestedRef.current = null
    setSaveError(null)
    setIsSavingLocale(false)

    if (!configClient) {
      return
    }

    let cancelled = false
    let retryTimer: ReturnType<typeof setTimeout> | null = null
    let retryCount = 0

    // The desktop races its own backend at startup: the renderer mounts before
    // the backend is ready, so the first /api/config call can time out. We keep
    // the established permanent-failure contract — a rejected config load
    // settles on English so the UI stays usable — but bounded retries recover
    // transient startup failures, applying the persisted display.language once
    // the backend comes up.
    const MAX_LOCALE_RETRIES = 10
    const LOCALE_RETRY_DELAY_MS = 3_000

    const loadLocale = () => {
      setIsLoadingConfig(true)
      setConfigLoadError(null)

      return configClient
        .getConfig()
        .then(async config => {
          if (cancelled || userLocaleRef.current) {
            return
          }

          const saved = getConfigDisplayLanguage(config)

          // Publish the raw ask even when it names a language only a pack
          // can render; the backend-pack sync fetches that pack by this id.
          requestedRef.current = typeof saved === 'string' && saved.trim() ? normalizeLocaleId(saved) : null
          $requestedLocale.set(requestedRef.current)

          // A saved choice needs no machine probe and always takes precedence.
          if (isSupportedLocaleValue(saved)) {
            setLocaleState(normalizeLocale(saved))

            return
          }

          // Keep inference unsaved so OS language changes apply on the next boot
          // until the user explicitly picks a language. The saved ask is checked
          // again after the probe: its pack may have arrived in the meantime.
          const machineProfile = await window.hermesDesktop?.getMachineProfile?.().catch(() => null)

          if (!cancelled && !userLocaleRef.current) {
            setLocaleState(resolveInitialLocale(requestedRef.current, machineProfile?.locale))
          }
        })
        .catch(error => {
          if (cancelled || userLocaleRef.current) {
            return
          }

          setConfigLoadError(toError(error))
          setLocaleState(DEFAULT_LOCALE)

          if (retryCount < MAX_LOCALE_RETRIES) {
            retryCount += 1
            retryTimer = setTimeout(() => {
              loadLocale()
            }, LOCALE_RETRY_DELAY_MS)
          }
        })
        .finally(() => {
          if (!cancelled) {
            setIsLoadingConfig(false)
          }
        })
    }

    loadLocale()

    return () => {
      cancelled = true
      scopeGenerationRef.current += 1

      if (retryTimer) {
        clearTimeout(retryTimer)
      }
    }
  }, [configClient, initialLocale, scopeKey])

  const setLocale = useCallback(
    async (next: Locale) => {
      const previousLocale = localeRef.current
      const generation = scopeGenerationRef.current

      const previousUserChoice = userLocaleRef.current
      const previousRequested = requestedRef.current
      setSaveError(null)
      setIsSavingLocale(true)

      try {
        // Install + load first: switching before the pack lands would paint
        // English under the new language's name, or nothing on failure.
        if (ensureLocale && next !== DEFAULT_LOCALE) {
          await ensureLocale(next)
        }

        if (generation !== scopeGenerationRef.current) {
          return
        }

        userLocaleRef.current = true
        setLocaleState(next)
        requestedRef.current = next
        $requestedLocale.set(next)

        if (!configClient) {
          return
        }

        const latestConfig = await configClient.getConfig()
        const result = await configClient.saveConfig(withConfigDisplayLanguage(latestConfig, next))

        if (!result.ok) {
          throw new Error('Failed to save language')
        }
      } catch (error) {
        const nextError = toError(error)

        // The write still belongs to the GET's captured origin, but its late
        // outcome must not roll another profile's chrome back to this one.
        if (generation === scopeGenerationRef.current) {
          userLocaleRef.current = previousUserChoice
          requestedRef.current = previousRequested
          $requestedLocale.set(previousRequested)
          setLocaleState(previousLocale)
          setSaveError(nextError)
        }

        throw nextError
      } finally {
        if (generation === scopeGenerationRef.current) {
          setIsSavingLocale(false)
        }
      }
    },
    [configClient, ensureLocale]
  )

  const value = useMemo<I18nContextValue>(
    () => ({
      isSavingLocale,
      locale,
      saveError,
      setLocale,
      t: resolveTranslations(locale, shell)
    }),
    // `registryVersion` is the registry's change token: a pack landing after
    // first paint re-resolves `t` without a locale change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [isSavingLocale, locale, registryVersion, saveError, setLocale, shell]
  )

  const status = useMemo<I18nConfigStatus>(
    () => ({ configLoadError, isLoadingConfig }),
    [configLoadError, isLoadingConfig]
  )

  return (
    <I18nConfigStatusContext.Provider value={status}>
      <I18nContext.Provider value={value}>{children}</I18nContext.Provider>
    </I18nConfigStatusContext.Provider>
  )
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext)
}

export function useI18nConfigStatus(): I18nConfigStatus {
  return useContext(I18nConfigStatusContext)
}

/** The plugin SDK's `useI18n` shape: strings plus config status, as before the
 *  two contexts split. App code keeps the cheaper `useI18n`. */
export type I18nContextWithConfigStatus = I18nConfigStatus & I18nContextValue

export function useI18nWithConfigStatus(): I18nContextWithConfigStatus {
  const value = useI18n()
  const status = useI18nConfigStatus()

  return useMemo(() => ({ ...value, ...status }), [value, status])
}
