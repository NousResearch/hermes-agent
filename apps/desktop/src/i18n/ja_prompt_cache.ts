import type { PromptCacheCopy } from "./types_prompt_cache";

export const jaPromptCache: PromptCacheCopy = {
  live: "キャッシュ有効",
  cold: "キャッシュ切れ",
  liveTitle: (until) =>
    `プロンプトキャッシュは ${until} まで有効です — 次のメッセージで再利用され、安く速く始まります`,
  coldTitle:
    "プロンプトキャッシュは期限切れです — 次のメッセージはプロンプト全体を通常料金で再処理します",
  toggle: "プロンプトキャッシュ",
  unknown: "キャッシュ",
  unknownTitle:
    "このルートはプロンプトキャッシュの有効期間を示しません — 開くと直近のミスを確認できます",
  retentionUnknown: (retention, readTokens) =>
    `${retention} の保持期間を報告。期限は不明${readTokens == null ? " · キャッシュ読み取りは未報告" : ` · 直近のキャッシュ読み取り: ${readTokens.toLocaleString()} トークン`}`,
  retentionKnown: (retention, readTokens) =>
    `${retention} の保持期間を報告${readTokens == null ? " · キャッシュ読み取りは未報告" : ` · 直近のキャッシュ読み取り: ${readTokens.toLocaleString()} トークン`}`,
  missHeading: "直近のキャッシュミス",
  missNone: "このチャットではまだキャッシュミスはありません。",
  missReplyUnreported: "直近の応答はキャッシュ読み取りを報告しませんでした。",
  missUnreported:
    "このプロバイダーはキャッシュ読み取りを報告しないため、ミスを確認できません。",
  missCounts: (expected, surprises) =>
    `想定内の再構築 ${expected} 回 · 想定外のミス ${surprises} 回`,
  missLastTokens: (read, written) =>
    `読み取り ${read} · 書き込み ${written} トークン（プロバイダー報告）`,
  missWriteUnknown: "未報告",
  missWritten: (tokens) =>
    `想定外のミスで ${tokens} トークンを書き込み（プロバイダー報告）`,
  missRecached: (tokens) =>
    `約 ${tokens} トークンがキャッシュから読まれず（Hermes の推定）`,
  scopeMain: "範囲：このチャット。キープアライブは数えません。",
  scopeChild: "範囲：このサブエージェント。キープアライブは数えません。",
  missChildren: (expected, surprises) =>
    `サブエージェント：想定内 ${expected} 回 · 想定外 ${surprises} 回`,
  missCause: {
    compaction: "コンパクション",
    route_change: "モデルまたはルートの切り替え",
    new_session: "新しいセッション",
    tools_changed: "ツール一覧が変更された",
    system_changed: "システムプロンプトが変更された",
    history_changed: "以前のメッセージが変更された",
    effort_changed: "推論の強度が変更された",
    thinking_changed: "思考モードが変更された",
    expired: "キャッシュの期限切れ",
    upstream_changed: "別のアップストリームが応答",
    scope_changed: "キャッシュのスコープが変更された",
    unexplained: "Hermes 側の変更は見つかりません",
  },
  missConfidence: {
    expected: "想定内",
    likely: "可能性が高い",
    possible: "可能性あり",
    unknown: "原因不明",
  },
};
