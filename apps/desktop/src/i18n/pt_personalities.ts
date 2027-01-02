import type { PersonalitiesTranslations } from './types_personalities'

export const ptPersonalities: PersonalitiesTranslations = {
  custom: 'Personalizada…',
  edit: 'Editar',
  delete: 'Excluir',
  createTitle: 'Nova personalidade',
  editTitle: name => `Editar ${name}`,
  dialogDescription: 'Salva no agente ao qual estas configurações se aplicam. Novos chats a usam enquanto ela estiver selecionada.',
  name: 'Nome',
  namePlaceholder: 'ex.: poeta',
  nameHint: 'Uma palavra: letras, números, - ou _. Troque para ela em qualquer chat com /personality.',
  description: 'Descrição',
  descriptionPlaceholder: 'Uma nota curta exibida nas listas de personalidades',
  optional: 'opcional',
  systemPrompt: 'Prompt do sistema',
  systemPromptPlaceholder: 'Descreva como o Hermes deve falar e se comportar.',
  errors: {
    nameRequired: 'Digite um nome.',
    nameInvalid: 'Use uma palavra: letras, números, - ou _.',
    nameTaken: 'Já existe uma personalidade com este nome.',
    promptRequired: 'Digite um prompt do sistema.'
  },
  cancel: 'Cancelar',
  create: 'Criar',
  save: 'Salvar',
  deleteTitle: name => `Excluir a personalidade ${name}?`,
  deleteDescription: 'Se ela estiver selecionada, os novos chats voltam a não ter personalidade.',
  deleteUnsupported:
    'Este agente não pode excluir personalidades daqui: o Hermes dele é mais antigo, ou um gerenciador de pacotes gerencia a configuração dele. Remova a entrada onde a configuração fica guardada.'
}
