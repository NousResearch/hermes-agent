import { ptOverrides } from './pt'
import { registerAppLocale } from './registry'

// Register the PT-PT catalog through the app-locale registry rather than extending
// BundledLocale: the redesigned shell has independent bundled dictionaries.
// A registered locale inherits their English copy and can layer pack translations.
registerAppLocale('pt', {
  endonym: 'Português (Europeu)',
  englishName: 'Portuguese (European)',
  translations: ptOverrides
})
