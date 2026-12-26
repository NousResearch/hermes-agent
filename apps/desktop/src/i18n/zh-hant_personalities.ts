import type { PersonalitiesTranslations } from './types_personalities'

export const zhHantPersonalities: PersonalitiesTranslations = {
  custom: '自訂…',
  edit: '編輯',
  delete: '刪除',
  createTitle: '新增個性',
  editTitle: name => `編輯 ${name}`,
  dialogDescription: '儲存到這些設定所套用的代理。選取時，新對話會使用它。',
  name: '名稱',
  namePlaceholder: '例如 poet',
  nameHint: '一個詞：字母、數字、- 或 _。可在任何對話中用 /personality 切換。',
  description: '描述',
  descriptionPlaceholder: '在個性清單中顯示的簡短說明',
  optional: '選填',
  systemPrompt: '系統提示詞',
  systemPromptPlaceholder: '描述 Hermes 應如何說話與行事。',
  errors: {
    nameRequired: '請輸入名稱。',
    nameInvalid: '請使用一個詞：字母、數字、- 或 _。',
    nameTaken: '已有同名的個性。',
    promptRequired: '請輸入系統提示詞。'
  },
  cancel: '取消',
  create: '建立',
  save: '儲存',
  deleteTitle: name => `刪除個性 ${name}？`,
  deleteDescription: '如果它已被選取，新對話會恢復為無個性。',
  deleteUnsupported:
    '此代理無法在這裡刪除個性：它的 Hermes 版本較舊，或其設定由套件管理員管理。請在儲存其設定的位置移除該項目。',
  responseStyle: {
    title: '回覆風格',
    scope: p => `套用至 ${p} · 僅限新對話`,
    reset: '重設',
    resetLabel: '將回覆風格重設為預設',
    updateRequired: '請更新 Hermes 以使用回覆風格。此版本會儲存設定，但不會套用到對話。',
    levels: { less: '較少', default: '預設', more: '較多' },
    traits: {
      warmth: { label: '親和力', hint: '回覆聽起來有多友善、多親切' },
      enthusiasm: { label: '熱情', hint: '回覆展現的活力與熱情' },
      formatting: { label: '格式', hint: '回覆使用標題和清單的程度' },
      emoji: { label: '表情符號', hint: '回覆使用表情符號的頻率' }
    }
  }
}
