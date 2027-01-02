import type { GatewayGroupOpenCopy, SkillDeepLinkCopy } from './types_deep_links'

export const ptSkillDeepLink: SkillDeepLinkCopy = {
  installTitle: (name: string) => `Instalar “${name}”?`,
  installDescription: 'Esta skill estará disponível em novas sessões. Instale apenas fontes que você confia.',
  installTo: 'Instalar em',
  thisComputer: 'Este computador',
  installing: 'Instalando…',
  installComplete: (name: string) => `“${name}” instalada`,
  destinationChanged: 'O destino mudou. Feche esta caixa de diálogo e abra o link de instalação novamente.',
  installed: 'Instalada',
  source: 'Fonte'
}

export const ptGatewayGroupOpen: GatewayGroupOpenCopy = {
  opening: 'Abrindo chat em grupo…',
  lookupFailed: 'Não foi possível consultar este grupo no gateway. Tente novamente.',
  missing: 'Este chat em grupo não existe mais.'
}
