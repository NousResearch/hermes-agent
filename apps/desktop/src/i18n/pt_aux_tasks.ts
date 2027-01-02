import type { AuxTaskCopyMap } from './types_aux_tasks'

export const ptAuxTasks: AuxTaskCopyMap = {
  vision: { label: 'Visão', hint: 'Análise de imagens' },
  compression: { label: 'Compressão', hint: 'Compactação de contexto' },
  approval: { label: 'Aprovação', hint: 'Auto-aprovação inteligente' },
  mcp: { label: 'MCP', hint: 'Roteamento de ferramentas MCP' },
  title_generation: { label: 'Geração de título', hint: 'Títulos de sessão' },
  review: { label: 'Revisão', hint: 'Subagente revisor do /review' },
  voice_chat: { label: 'Chat por voz', hint: 'Respostas faladas do modo de voz' },
  triage_specifier: { label: 'Especificador de triagem', hint: 'Detalhamento de specs do Kanban' },
  kanban_decomposer: { label: 'Decompositor do Kanban', hint: 'Decomposição de tarefas' },
  profile_describer: { label: 'Descritor de perfis', hint: 'Descrições automáticas de perfil' },
  curator: { label: 'Curador', hint: 'Revisão de uso de skills' }
}
