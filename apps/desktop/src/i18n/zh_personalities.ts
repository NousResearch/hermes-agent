import type { PersonalitiesTranslations } from './types_personalities'

export const zhPersonalities: PersonalitiesTranslations = {
  custom: '自定义…',
  edit: '编辑',
  delete: '删除',
  createTitle: '新建个性',
  editTitle: name => `编辑 ${name}`,
  dialogDescription: '保存到这些设置所应用的智能体。选中时，新对话会使用它。',
  name: '名称',
  namePlaceholder: '例如 poet',
  nameHint: '一个词：字母、数字、- 或 _。可在任意对话中用 /personality 切换。',
  description: '描述',
  descriptionPlaceholder: '在个性列表中显示的简短说明',
  optional: '可选',
  systemPrompt: '系统提示词',
  systemPromptPlaceholder: '描述 Hermes 应如何说话和行事。',
  errors: {
    nameRequired: '请输入名称。',
    nameInvalid: '请使用一个词：字母、数字、- 或 _。',
    nameTaken: '已存在同名个性。',
    promptRequired: '请输入系统提示词。'
  },
  cancel: '取消',
  create: '创建',
  save: '保存',
  deleteTitle: name => `删除个性 ${name}？`,
  deleteDescription: '如果它已被选中，新对话将恢复为无个性。',
  deleteUnsupported:
    '此智能体无法在这里删除个性：它的 Hermes 版本较旧，或其配置由包管理器管理。请在保存其配置的位置移除该条目。',
  responseStyle: {
    title: '回复风格',
    scope: p => `应用于 ${p} · 仅限新对话`,
    reset: '重置',
    resetLabel: '将回复风格重置为默认',
    updateRequired: '请更新 Hermes 以使用回复风格。此版本会保存设置，但不会应用到对话。',
    levels: { less: '更少', default: '默认', more: '更多' },
    traits: {
      warmth: { label: '亲和力', hint: '回复听起来有多友好、多亲切' },
      enthusiasm: { label: '热情', hint: '回复表现出的活力与热情' },
      formatting: { label: '格式', hint: '回复使用标题和列表的程度' },
      emoji: { label: '表情符号', hint: '回复使用表情符号的频率' }
    }
  }
}
