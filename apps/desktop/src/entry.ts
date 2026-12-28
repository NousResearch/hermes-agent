// Renderer entry. The whole app (every store that reads localStorage when its
// module evaluates) enters through the dynamic import below, so nothing can
// read a shared preference before this machine's store hydrated it (#145213),
// in the production chunk graph and in dev's unbundled ESM alike. Keep this
// file's static imports free of app modules.
import { showBootFailure } from './lib/boot-failure'
import { bootRenderer } from './lib/ui-preferences/boot'

void bootRenderer(async () => {
  // Warm a non-English bundled locale in parallel with main evaluation without
  // pulling unused catalogs into the cold-start chunk (#174028).
  const preferred =
    typeof navigator !== 'undefined' && typeof navigator.language === 'string'
      ? navigator.language.trim().toLowerCase().replace(/_/g, '-')
      : ''

  if (preferred && preferred !== 'en' && !preferred.startsWith('en-')) {
    const [{ isBundledLocale, loadBundledLocale }] = await Promise.all([import('./i18n/catalog')])
    const candidate = isBundledLocale(preferred) ? preferred : preferred.split('-')[0]

    if (isBundledLocale(candidate) && candidate !== 'en') {
      void loadBundledLocale(candidate)
    }
  }

  return import('./main')
}).catch(showBootFailure)
