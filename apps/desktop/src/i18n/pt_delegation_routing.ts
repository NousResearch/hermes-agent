import type { DelegationRoutingTranslations } from './types_delegation_routing'

export const ptDelegationRouting: DelegationRoutingTranslations = {
  title: 'Roteamento',
  settingsTitle: 'Padrões de subagentes',
  intro: 'Como cada subagente recebe seu modelo.',
  modes: {
    default: {
      label: 'Padrão',
      description: 'Todos os subagentes rodam no modelo de subagente abaixo.'
    },
    model_map: {
      label: 'Rotas de modelo',
      description: 'Nomeie alguns modelos. O agente escolhe um para cada subagente.'
    },
    profile_routes: {
      label: 'Rotas de perfil',
      description: 'Os subagentes rodam como um dos seus perfis, com o próprio modelo, skills e chaves.'
    }
  },
  inUse: 'Em uso',
  plugin: 'Plugin',
  pluginMissing: 'Rotas de modelo e Rotas de perfil vêm do plugin Advanced Delegation.',
  pluginDisabled: 'O Advanced Delegation está instalado, mas desativado para este perfil.',
  pluginNotLoaded:
    'O Advanced Delegation está ativado, mas o Hermes ainda não o carregou. Reinicie o Hermes para concluir.',
  installPlugin: 'Instalar plugin',
  installUnavailable:
    'O Advanced Delegation ainda não está no catálogo de plugins. Instale-o em Capacidades › Plugins.',
  enablePlugin: 'Ativar',
  enableFailed: 'Não foi possível ativar o Advanced Delegation',
  modeFailed: 'Não foi possível alterar o roteamento de subagentes',
  loadFailed: 'Não foi possível carregar o roteamento de subagentes',
  blockedPill: 'Inativo',
  blockedDetail:
    'Este modo está salvo, então o Hermes recusa todos os subagentes em vez de usar o Padrão silenciosamente.',
  blockedMissing: 'Os subagentes não iniciarão até que o Advanced Delegation esteja instalado.',
  blockedDisabled: 'Os subagentes não iniciarão até que o Advanced Delegation esteja ativado para este perfil.',
  blockedNotLoaded:
    'Os subagentes não iniciarão até que o Hermes carregue o Advanced Delegation. Reinicie o Hermes para concluir.',
  blockedUnavailable: label =>
    `Os subagentes não iniciarão até que ${label} possa rodar aqui. O plugin dele informa que não pode.`,
  blockedUnregistered: name =>
    `Os subagentes não iniciarão até que um plugin que forneça “${name}” esteja instalado e ativado.`,
  thirdPartyDescription: 'Vem de um plugin. As configurações dele ficam nesse plugin.',

  modelRoutesTitle: 'Rotas de modelo',
  modelRoutesEmpty: 'Ainda não há rotas. Até você adicionar uma, os subagentes usam o modelo do agente principal.',
  addRoute: 'Adicionar rota',
  editRoute: 'Editar',
  makeDefault: 'Tornar padrão',
  deleteRoute: 'Excluir',
  defaultBadge: 'Padrão',
  routeActions: name => `Ações para ${name}`,
  deleteConfirmTitle: name => `Excluir a rota “${name}”?`,
  deleteConfirmBody: 'Os subagentes não poderão mais escolhê-la.',
  deleteConfirmNextDefault: name => `É a rota padrão, então “${name}” se torna a padrão.`,
  deleteConfirmAction: 'Excluir rota',
  saveFailed: 'Não foi possível salvar as rotas',
  baseUrlRoute: url => `endpoint ${url}`,

  dialogNew: 'Nova rota de modelo',
  dialogEdit: 'Editar rota de modelo',
  dialogDesc: 'O agente lê o nome e a descrição para decidir qual rota um subagente segue.',
  nameLabel: 'Nome',
  namePlaceholder: 'ex.: fast',
  nameHint: 'Curto, sem espaços. O agente escolhe as rotas por este nome.',
  descriptionLabel: 'Quando usar',
  descriptionPlaceholder: 'ex.: Barato e rápido: consultas, resumos, edições simples.',
  descriptionHint: 'Uma linha que o agente lê antes de escolher.',
  providerLabel: 'Provedor',
  providerPlaceholder: 'Escolha um provedor',
  modelLabel: 'Modelo',
  effortLabel: 'Esforço de raciocínio',
  effortInherit: 'Padrão do subagente',
  tierLabel: 'Velocidade',
  tierNormal: 'Normal',
  tierFast: 'Rápida',
  tierUltrafast: 'Ultrarrápida',
  tierHint: 'Apenas em modelos que a oferecem.',
  daybreakLabel: 'Daybreak',
  daybreakOff: 'Desativado',
  daybreakOn: 'Ativado',
  daybreakHint: 'Acesso confiável da OpenAI com salvaguardas reduzidas, apenas para esta rota.',
  daybreakUnlisted: 'Este modelo não está listado para o Daybreak na sua conta. Desative-o ou escolha outro modelo.',
  daybreakNeedsPlugin: 'Seu plugin Advanced Delegation ainda não roda rotas do Daybreak. Atualize-o ou desative isto.',
  contextLabel: 'Contexto',
  contextStandard: 'Padrão',
  contextExtended: (size: string) => `Estendido (${size})`,
  contextHint: 'Uma janela de contexto maior apenas para esta rota; usa mais do seu plano por turno.',
  optional: 'opcional',
  errors: { required: 'Obrigatório', spaces: 'Sem espaços', duplicate: 'Outra rota já usa este nome' },
  saveRoute: 'Salvar rota',
  createRoute: 'Adicionar rota',

  profileRoutesTitle: 'Perfis com os quais os subagentes podem rodar',
  profileRoutesHint: 'Cada perfil marcado traz o próprio modelo, skills, persona e chaves.',
  profileDescriptionPlaceholder: 'Quando usar (opcional)',
  profileDefault: 'Padrão',
  profileEmpty: 'Ainda não há outros perfis. Crie um pela barra de perfis.',
  profileMissing: name => `${name} (o perfil não existe mais)`,

  inactiveTitle: 'Não usado neste modo',
  inactiveModelMap: route =>
    `As rotas de modelo escolhem o modelo de cada subagente. Subagentes que não escolhem rota usam “${route}”.`,
  inactiveProfiles: profile =>
    `As rotas de perfil escolhem o perfil de cada subagente. Subagentes que não escolhem perfil rodam como “${profile}”.`,
  inactiveModelMapNoDefault:
    'As rotas de modelo escolhem o modelo de cada subagente. Subagentes que não escolhem rota usam o modelo do agente principal.',
  inactiveProfilesNoDefault:
    'As rotas de perfil escolhem o perfil de cada subagente. Subagentes que não escolhem perfil usam o modelo do agente principal.',
  inactivePlugin: label => `${label} decide o modelo de cada subagente, então esta configuração não se aplica.`,
  useDefault: 'Mudar para Padrão'
}
