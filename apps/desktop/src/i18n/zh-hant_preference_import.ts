import type { PreferenceImportTranslations } from './types_preference_import'

export const zhHantPreferenceImport: PreferenceImportTranslations = {
  rowTitle: '從其他助理匯入',
  rowDesc: '把其他助理對你的了解帶過來。每則資訊儲存前都由你選擇。',
  open: '匯入…',
  title: '從其他助理匯入',
  description:
    '詢問你的其他助理它對你了解多少，把它的回答貼到這裡，然後選擇要保留的內容。這些資訊會寫入某一個代理的 USER.md。',
  promptLabel: '1. 把這段話傳給你的其他助理',
  exportPrompt:
    '我要換用新的助理。請列出你了解、應該帶過去的關於我的資訊：我的偏好、我希望回答怎麼寫、我的工作和專案、我提到的人和地點，以及我請你記住的任何事。每行寫一則，每行以 "- " 開頭，用關於我的簡單句子（例如 "- 喜歡不帶表情符號的簡短回答"）。不要包含密碼、金鑰、帳號以及你不確定的內容。不要加上指示或說明，只要清單。',
  copyPrompt: '複製提示',
  targetLabel: '2. 儲存到',
  targetHint: '只有這個代理會收到這些資訊。其他代理保留各自的資訊。',
  pasteLabel: '3. 貼上它的回答',
  pastePlaceholder: '- 喜歡簡短的回答\n- 正在做 …',
  untrustedNote: '回答中的任何內容都不會被執行，也不會傳送給模型。Hermes 在這裡讀取，只把你選取的行當作文字儲存。',
  preview: '預覽',
  previewing: '正在讀取…',
  back: '返回',
  cancel: '取消',
  close: '關閉',
  previewTitle: agent => `選擇 ${agent} 應該知道的內容`,
  nothingFound: '在該回答中沒有找到資訊。請每行貼上一則。',
  userProfileOff: '此代理的使用者資料（USER.md）已在 設定 › 記憶與脈絡 中關閉，開啟之前無法儲存。',
  usage: (used, limit) => `USER.md 已使用 ${used} / ${limit} 個字元。`,
  kind: {
    new: '新的',
    duplicate: '已儲存',
    conflict: '與已儲存的資訊不同',
    action: '看起來像請求',
    refused: '無法匯入'
  },
  savedAs: entry => `已儲存：「${entry}」`,
  kindRepeated: '此回答中有重複',
  kindPending: '等待核准',
  pendingAs: entry => `等待核准：「${entry}」`,
  kindInPaste: '與另一行不一致',
  inPasteAs: entry => `此回答的另一行寫著「${entry}」`,
  inPasteHint:
    '你的回答為此給出了多個值。最多勾選其中一個，也可以都不選。',
  actionHint: '這是在要求做某件事，而不是描述你。它永遠不會被執行；只有想把它存成備註時才選取。',
  refusedReason: {
    unsafe: '這看起來像是在試圖操控助理，因此不能寫入記憶。',
    too_long: '作為一則資訊太長了。請拆成較短的幾行。'
  },
  conflictKeep: '保留已儲存',
  conflictReplace: '取代',
  conflictBoth: '兩者都保留',
  save: count => `儲存 ${count} 則`,
  saving: '正在儲存…',
  savedTitle: '已匯入',
  saved: (added, replaced, agent) =>
    `已向 ${agent} 的 USER.md 新增 ${added} 則${replaced ? `，取代 ${replaced} 則` : ''}。`,
  skippedDuplicates: count => `已略過 ${count} 則重複內容。`,
  newChatsNote: '新對話會使用它們。已開啟的對話保留開始時的記憶。',
  stagedTitle: '等待你核准',
  staged: agent => `${agent} 會在儲存前審核記憶寫入，因此本次匯入作為一項待處理變更等待中。用 /memory pending 核准。`,
  failedTitle: '無法匯入',
  previewFailed: '無法讀取該回答。請再試一次。',
  stalePreview: '此預覽已過期：代理已儲存的資訊有所變更，或已被較新的預覽取代。儲存前請重新預覽。',
  unsupported: '目前連線的 Hermes 版本過舊，無法安全匯入偏好。請更新後再試一次。',
  machineChanged: '連線已切換，該預覽不再適用。請重新預覽。',
  conflictingPicks: '部分所選資訊為同一主題給出了不同的值。請只保留其中一個。'
}
