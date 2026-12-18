import type { PluginLocaleBundles } from '@hermes/plugin-sdk'

const BOTS_LOCALES_SEED_KEY = Symbol.for('hermes.botsLocalesSeed')

export interface BotsLocalesSeed {
  nonEn: PluginLocaleBundles
  redesign: PluginLocaleBundles
}

export function getBotsLocalesTestSeed(): BotsLocalesSeed | undefined {
  return (globalThis as unknown as Record<symbol, BotsLocalesSeed | undefined>)[BOTS_LOCALES_SEED_KEY]
}

/** Test-only hook called by Vitest setup without importing `./i18n` or `@hermes/plugin-sdk` at runtime,
 *  so per-test `vi.mock('@hermes/plugin-sdk')` factories still intercept `i18n.ts`. */
export function seedBotsLocalesForTest(nonEn: PluginLocaleBundles, redesign: PluginLocaleBundles): void {
  ;(globalThis as unknown as Record<symbol, BotsLocalesSeed>)[BOTS_LOCALES_SEED_KEY] = { nonEn, redesign }
}
