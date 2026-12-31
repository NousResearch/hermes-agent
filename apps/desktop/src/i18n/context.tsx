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

import { takeBootConfig } from './boot-language'
import { EN_CATALOG } from './catalog'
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
  loadLocaleCopy,
  normalizeLocaleId,
  resetLazyCatalogs,
  resolveTranslations,
  shellWordingFor
} from './registry'
import { $requestedLocale, setRuntimeI18nLocale } from './runtime'
import { LOCALE_HINT_STORAGE_KEY, startupLocale } from './startup-locale'
import type { Locale, Translations } from './types'

export { LOCALE_HINT_STORAGE_KEY } from './startup-locale'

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
    const read = () => getHermesConfigRecord(undefined, { includeDefaults: false })

    // The Webapp already made the first of these reads while the app was downloading.
    return takeBootConfig()?.then(early => early ?? read()) ?? read()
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

function writeLocaleHint(locale: Locale): void {
  try {
    window.localStorage.setItem(LOCALE_HINT_STORAGE_KEY, locale)
  } catch {
    // Quota or private mode: the hint is best-effort, nothing else depends on it.
  }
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
  t: EN_CATALOG
})

const I18nConfigStatusContext = createContext<I18nConfigStatus>({ configLoadError: null, isLoadingConfig: false })

export interface I18nProviderProps {
  children: ReactNode
  configClient?: I18nConfigClient | null
  initialLocale?: unknown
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
  initialLocale,
  scopeKey
}: I18nProviderProps) {
  // First frame without the async config read: an explicit prop (tests,
  // embedded windows), then the stored hint, then the browser language. All
  // are guesses the config read below confirms or corrects moments later.
  const [locale, setLocaleState] = useState<Locale>(() =>
    initialLocale !== undefined
      ? normalizeLocale(initialLocale)
      : startupLocale()
  )

  const [isLoadingConfig, setIsLoadingConfig] = useState(false)
  const [isSavingLocale, setIsSavingLocale] = useState(false)
  const [configLoadError, setConfigLoadError] = useState<Error | null>(null)
  const [saveError, setSaveError] = useState<Error | null>(null)
  // The locale last asked for; `locale` follows once its copy is in memory.
  const localeRef = useRef(locale)
  // An explicit pick beats a late read in its own scope, not in other profiles.
  const userLocaleRef = useRef(false)
  const scopeGenerationRef = useRef(0)
  // Registered languages (plugin packs, backend `.desktop.yaml`) change the
  // catalog without a locale change; the version keys re-resolution.
  const registryVersion = useLocaleRegistryVersion()
  // The shell picks the wording (classic vs the redesign overlay); a toggle flip re-resolves `t`.
  const shell = shellWordingFor(usePortalPresentation())

  // A shell switch may need a chunk whose import already gave up: let it ask again.
  useEffect(() => {
    resetLazyCatalogs()
  }, [shell])

  // Keep the current language on screen until the next one's chunk settles, so `t`, the runtime
  // locale and the document's lang/dir change in one commit (non-React translators read the copy at
  // that moment and are not told when a chunk lands later). A newer ask wins over a late chunk.
  const applyLocale = useCallback((next: Locale) => {
    localeRef.current = next
    const pending = loadLocaleCopy(next)

    if (!pending) {
      setLocaleState(next)

      return
    }

    void pending.then(() => {
      if (localeRef.current === next) {
        // A transition, like the registry bump it lands with: one repaint, not two.
        startTransition(() => setLocaleState(next))
      }
    })
  }, [])

  // The language THIS scope's config asked for (what $requestedLocale was last
  // set to from here). A ref, not the atom: another provider's or an earlier
  // scope's ask must never be promoted into this one.
  const requestedRef = useRef<null | string>(null)

  useEffect(() => {
    setRuntimeI18nLocale(locale)
    applyDocumentLocale(locale, isRtlLocale(locale))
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
      applyLocale(next)
    }
  }, [applyLocale, registryVersion])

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
            const next = normalizeLocale(saved)
            applyLocale(next)
            writeLocaleHint(next)

            return
          }

          // Keep inference unsaved so OS language changes apply on the next boot
          // until the user explicitly picks a language. The saved ask is checked
          // again after the probe: its pack may have arrived in the meantime.
          const machineProfile = await window.hermesDesktop?.getMachineProfile?.().catch(() => null)

          if (!cancelled && !userLocaleRef.current) {
            applyLocale(resolveInitialLocale(requestedRef.current, machineProfile?.locale))
          }
        })
        .catch(error => {
          if (cancelled || userLocaleRef.current) {
            return
          }

          setConfigLoadError(toError(error))
          applyLocale(DEFAULT_LOCALE)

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
  }, [applyLocale, configClient, initialLocale, scopeKey])

  const setLocale = useCallback(
    async (next: Locale) => {
      const previousLocale = localeRef.current
      const generation = scopeGenerationRef.current

      userLocaleRef.current = true
      setSaveError(null)
      // An explicit pick retries a chunk a transient failure stopped importing.
      resetLazyCatalogs()
      applyLocale(next)
      requestedRef.current = next
      $requestedLocale.set(next)

      if (!configClient) {
        return
      }

      setIsSavingLocale(true)

      try {
        const latestConfig = await configClient.getConfig()
        const result = await configClient.saveConfig(withConfigDisplayLanguage(latestConfig, next))

        if (!result.ok) {
          throw new Error('Failed to save language')
        }

        // Only a pick that persisted counts as authoritative for the next
        // first paint; a rolled-back one leaves the previous hint in place.
        writeLocaleHint(next)
      } catch (error) {
        const nextError = toError(error)

        // The write still belongs to the GET's captured origin, but its late
        // outcome must not roll another profile's chrome back to this one.
        if (generation === scopeGenerationRef.current) {
          applyLocale(previousLocale)
          setSaveError(nextError)
        }

        throw nextError
      } finally {
        if (generation === scopeGenerationRef.current) {
          setIsSavingLocale(false)
        }
      }
    },
    [applyLocale, configClient]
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
