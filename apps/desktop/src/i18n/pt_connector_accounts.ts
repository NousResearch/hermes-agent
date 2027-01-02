import type { Translations } from './types'

export const ptConnectorAccounts: Translations['connectorsPage']['accounts'] = {
  heading: 'Contas',
  count: (count: number) => `${count} conta${count === 1 ? '' : 's'}`,
  addAnother: 'Adicionar outra conta',
  aliasLabel: 'Nome da conta',
  aliasHint: 'Letras minúsculas, números e hífens, até 32. Por exemplo trabalho ou casa.',
  aliasInvalid: 'Use letras minúsculas, números e hífens, começando com uma letra ou um número.',
  aliasTaken: 'Esse nome já está em uso.',
  add: 'Conectar',
  rename: 'Renomear',
  renameLabel: (name: string) => `Novo nome para ${name}`,
  renameGone: 'Essa conta não está mais lá. Ela foi removida ou substituída por uma reconexão.',
  remove: 'Remover',
  removeTitle: (app: string, name: string) => `Remover a conta ${name} do ${app}?`,
  removeBody: 'O Hermes para de agir como esta conta. As suas outras contas continuam conectadas.',
  retiredCount: (count: number) => `${count} substituída(s)`,
  status: {
    expired: 'Acesso expirado',
    failed: 'Não foi possível conectar',
    inactive: 'Inativa',
    pending: 'Aguardando o login',
    retired: 'Substituída por uma reconexão',
    revoked: 'Acesso revogado'
  }
}
