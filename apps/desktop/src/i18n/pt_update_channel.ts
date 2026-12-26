import type { UpdateChannelCopy } from './types_update_channel'

export const ptUpdateChannel: UpdateChannelCopy = {
  title: 'Canal de atualização',
  backendTitle: 'Canal de atualização do backend',
  description:
    'Stable instala apenas releases publicados. Canary acompanha builds de preview noturnos. Cada commit segue a branch main conforme as mudanças chegam.',
  stable: 'Versões estáveis',
  main: 'Cada commit',
  stableConfirmTitle: 'Mudar para versões estáveis?',
  stableConfirmBody:
    'O Hermes vai passar para a última versão publicada, que pode ser mais antiga que o código que você roda agora. Dados escritos por código mais novo podem não ser lidos corretamente, então faça um backup antes.',
  stableConfirm: 'Mudar para estável',
  failed: 'Não foi possível mudar o canal de atualização',
  detailsLabel: 'Canal',
  branch: (b: string) => `Branch: ${b}`,
  change: 'Alterar',
  latestRelease: (v: string) => `Você está na última versão estável (${v}).`,
  rollbackTitle: (v: string) => `Voltar para a versão ${v}`,
  rollbackBody: (v: string) =>
    `Este build é mais novo que a versão ${v}. Instalá-lo faz o Hermes voltar para essa versão.`,
  heldBody: (v: string) =>
    `Este build é mais novo que a versão ${v}. Suas sessões já usam um runtime de gateway que a versão ${v} não consegue abrir, então o Hermes fica neste build até sair uma versão mais nova.`,
  rollbackAction: (v: string) => `Reverter para ${v}`,
  allChanges: 'Ver todas as mudanças',
  packagedStableDescription:
    'Este pacote segue as versões Stable. Instale o Canary lado a lado para testar builds de preview noturnos sem substituir este app.',
  packagedStoreDescription:
    'A Microsoft Store gerencia as atualizações deste build Stable. O Canary é uma instalação lado a lado separada para testar builds de preview noturnos.',
  packagedCanaryDescription:
    'Este pacote segue os builds de preview noturnos do Canary. Instale o Stable lado a lado se você também quiser versões publicadas.',
  packagedChannelDescription: (c: string) =>
    `Este pacote é compilado para o canal ${c}. Instale o Stable lado a lado se você também quiser versões publicadas.`,
  aboutCanary: 'Sobre o Canary',
  downloadCanary: 'Baixar Canary',
  downloadStable: 'Baixar Stable'
}
