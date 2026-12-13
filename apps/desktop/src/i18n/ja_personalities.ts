import type { PersonalitiesTranslations } from './types_personalities'

export const jaPersonalities: PersonalitiesTranslations = {
  custom: 'カスタム…',
  edit: '編集',
  delete: '削除',
  createTitle: '新しいパーソナリティ',
  editTitle: name => `${name} を編集`,
  dialogDescription: 'この設定の適用先のエージェントに保存されます。選択中は新しいチャットで使われます。',
  name: '名前',
  namePlaceholder: '例: poet',
  nameHint: '1語で: 英数字、- または _。どのチャットでも /personality で切り替えられます。',
  description: '説明',
  descriptionPlaceholder: 'パーソナリティ一覧に表示される短いメモ',
  optional: '任意',
  systemPrompt: 'システムプロンプト',
  systemPromptPlaceholder: 'Hermes の話し方とふるまいを書いてください。',
  errors: {
    nameRequired: '名前を入力してください。',
    nameInvalid: '1語で入力してください: 英数字、- または _。',
    nameTaken: 'この名前のパーソナリティはすでにあります。',
    promptRequired: 'システムプロンプトを入力してください。'
  },
  cancel: 'キャンセル',
  create: '作成',
  save: '保存',
  deleteTitle: name => `パーソナリティ ${name} を削除しますか?`,
  deleteDescription: '選択中の場合、新しいチャットはパーソナリティなしに戻ります。',
  deleteUnsupported:
    'このエージェントではここからパーソナリティを削除できません。Hermes が古いか、設定がパッケージマネージャーで管理されています。設定が保存されている場所からエントリを削除してください。'
}
