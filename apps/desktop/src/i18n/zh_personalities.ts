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
  deleteUnsupported: '删除需要此智能体使用更新版本的 Hermes。请更新，或从其 config.yaml 中移除该条目。'
}
