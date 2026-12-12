import type { PersonalitiesTranslations } from './types_personalities'

export const esPersonalities: PersonalitiesTranslations = {
  custom: 'Personalizada…',
  edit: 'Editar',
  delete: 'Eliminar',
  createTitle: 'Nueva personalidad',
  editTitle: name => `Editar ${name}`,
  dialogDescription:
    'Se guarda en el agente al que se aplican estos ajustes. Los chats nuevos la usan mientras esté seleccionada.',
  name: 'Nombre',
  namePlaceholder: 'p. ej. poet',
  nameHint: 'Una palabra: letras, números, - o _. Cámbiala en cualquier chat con /personality.',
  description: 'Descripción',
  descriptionPlaceholder: 'Una nota breve para las listas de personalidades',
  optional: 'opcional',
  systemPrompt: 'Prompt del sistema',
  systemPromptPlaceholder: 'Describe cómo debe hablar y comportarse Hermes.',
  errors: {
    nameRequired: 'Escribe un nombre.',
    nameInvalid: 'Usa una sola palabra: letras, números, - o _.',
    nameTaken: 'Ya existe una personalidad con este nombre.',
    promptRequired: 'Escribe un prompt del sistema.'
  },
  cancel: 'Cancelar',
  create: 'Crear',
  save: 'Guardar',
  deleteTitle: name => `¿Eliminar la personalidad ${name}?`,
  deleteDescription: 'Si está seleccionada, los chats nuevos vuelven a no tener personalidad.',
  deleteUnsupported:
    'Este agente no puede eliminar personalidades desde aquí: su Hermes es más antiguo o un gestor de paquetes administra su configuración. Quita la entrada donde se guarda su configuración.'
}
