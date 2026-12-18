import type { PreferenceImportTranslations } from './types_preference_import'

export const jaPreferenceImport: PreferenceImportTranslations = {
  rowTitle: '別のアシスタントから取り込む',
  rowDesc: '別のアシスタントがあなたについて知っていることを引き継ぎます。保存する前に項目ごとに選べます。',
  open: '取り込む…',
  title: '別のアシスタントから取り込む',
  description:
    '別のアシスタントにあなたについて知っていることを尋ね、その回答をここに貼り付けて、残す項目を選んでください。項目は1つのエージェントの USER.md に入ります。',
  promptLabel: '1. これを別のアシスタントに送る',
  exportPrompt:
    '新しいアシスタントに移行します。引き継ぐべき私についての情報を一覧にしてください：好み、回答の書き方の希望、仕事やプロジェクト、私が話す人や場所、覚えておくよう頼んだこと。1行に1項目、各行を "- " で始め、私についての簡単な文で書いてください（例："- 絵文字なしの短い回答を好む"）。パスワード、キー、口座番号、確信のないことは含めないでください。指示や説明は加えず、一覧だけにしてください。',
  copyPrompt: 'プロンプトをコピー',
  targetLabel: '2. 保存先',
  targetHint: 'このエージェントだけが項目を受け取ります。他のエージェントは自分のものを保ちます。',
  pasteLabel: '3. その回答を貼り付ける',
  pastePlaceholder: '- 短い回答を好む\n- … に取り組んでいる',
  untrustedNote:
    '回答の内容は実行されず、モデルにも送られません。Hermes はここで読み取り、選んだ行だけをテキストとして保存します。',
  preview: 'プレビュー',
  previewing: '読み取り中…',
  back: '戻る',
  cancel: 'キャンセル',
  close: '閉じる',
  previewTitle: agent => `${agent} に覚えてほしいことを選ぶ`,
  nothingFound: 'その回答には項目が見つかりませんでした。1行に1項目で貼り付けてください。',
  userProfileOff:
    'このエージェントのユーザープロフィール（USER.md）は 設定 › メモリとコンテキスト でオフになっているため、オンにするまで保存できません。',
  usage: (used, limit) => `USER.md は ${limit} 文字中 ${used} 文字を使用しています。`,
  kind: {
    new: '新規',
    duplicate: '保存済み',
    conflict: '保存済みの項目と異なる',
    action: '依頼のように見える',
    refused: '取り込めません'
  },
  savedAs: entry => `保存済み：「${entry}」`,
  kindRepeated: 'この回答内で重複',
  kindPending: '承認待ち',
  pendingAs: entry => `承認待ち:「${entry}」`,
  kindInPaste: '別の行と食い違っています',
  inPasteAs: entry => `この回答の別の行では「${entry}」となっています`,
  inPasteHint:
    'この回答ではこの項目に複数の値があります。選ぶのは1つまで、または選ばなくてもかまいません。',
  actionHint:
    'これはあなたについての説明ではなく、何かを行う依頼です。実行されることはありません。メモとして保存したい場合のみ選んでください。',
  refusedReason: {
    unsafe: 'アシスタントを操作しようとする内容に見えるため、メモリに入れられません。',
    too_long: '1項目としては長すぎます。短い行に分けてください。'
  },
  conflictKeep: '保存済みを残す',
  conflictReplace: '置き換える',
  conflictBoth: '両方残す',
  save: count => `${count} 件を保存`,
  saving: '保存中…',
  savedTitle: '取り込みました',
  saved: (added, replaced, agent) =>
    `${agent} の USER.md に ${added} 件を追加しました${replaced ? `（${replaced} 件を置き換え）` : ''}。`,
  skippedDuplicates: count => `重複のためスキップした件数: ${count}`,
  newChatsNote: '新しいチャットで使われます。すでに開いているチャットは開始時のメモリのままです。',
  stagedTitle: '承認待ち',
  staged: agent =>
    `${agent} はメモリへの書き込みを保存前に確認するため、まだ何も保存されていません。取り込みは保留中の変更として待機しています。`,
  stagedFactsLabel: '保存待ち:',
  pendingId: id => `保留中の変更 ${id}`,
  approveIn: agent => `保存するには、${agent} とのチャットでこれを実行してください:`,
  approveFallback: agent => `保存するには、${agent} とのチャットで /memory pending を実行し、表示された変更を承認してください。`,
  pendingListHint: '/memory pending は、この変更だけでなく承認待ちのすべての変更を一覧表示します。',
  copyCommand: 'コマンドをコピー',
  usageBeforeApproval: (used, limit) => `USER.md は引き続き ${limit} 文字中 ${used} 文字を使用しています。承認するまで変わりません。`,
  failedTitle: '取り込めませんでした',
  previewFailed: 'その回答を読み取れませんでした。もう一度お試しください。',
  stalePreview:
    'このプレビューは古くなっています。エージェントの保存済みの情報が変わったか、新しいプレビューに置き換えられました。保存する前にもう一度プレビューしてください。',
  unsupported: '接続先の Hermes は古いため、好みを安全にインポートできません。更新してからもう一度お試しください。',
  machineChanged: '接続先が切り替わったため、このプレビューは使えなくなりました。もう一度プレビューしてください。',
  conflictingPicks: '選んだ情報の中に、同じ項目に異なる値を持つものがあります。どれか1つだけにしてください。'
}
