import { expect, it } from 'vitest'

import { resolveSpellCheckerLanguages } from './spellcheck-languages'

const available = ['de-DE', 'en', 'en-GB', 'en-US', 'es', 'es-MX', 'fr-FR', 'pt', 'pt-BR', 'pt-PT']

it.each([
  [['pt-BR', 'pt', 'en-US', 'en'], 'pt-BR', ['pt-BR', 'en-US']],
  [['de_DE.UTF-8', 'en_US'], 'en-US', ['de-DE', 'en-US']],
  [['es-AR'], 'es-AR', ['es']],
  [['fr'], 'fr', ['fr-FR']],
  [[], 'en-GB', ['en-GB']],
  [['C'], 'xx', ['en-US']]
])('OS languages %j with locale %s load %j', (preferred, locale, expected) => {
  expect(resolveSpellCheckerLanguages({ available, locale, preferred })).toEqual(expected)
})
