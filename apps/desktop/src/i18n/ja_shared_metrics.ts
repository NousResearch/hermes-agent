export const jaSharedMetrics = {
  consentTitle: '利用統計を共有しますか？',
  dialogTitle: '利用統計',
  consentBody:
    'Hermes は使われ方を集計できます：セッションの長さ、実行されたモデルとツール、何かが失敗したタイミング。メッセージ、ファイル、パス、エラーテキストは一切記録しません。',
  whatIsCollected: '集計される内容',
  collectedActivity: 'セッション：長さ、結果、エラーの種類、1 日あたりのアクティブ時間',
  collectedModels: '使用モデル、トークン合計、Welcome または Portal の経路、再試行と代替経路。インストールのきっかけ、中断したタスク、メトリクスの送信状況も含みます',
  collectedNames: '機能：使用した組み込みツール、コマンド、アプリの領域、変更またはオフにした設定',
  collectedMilestones: 'セットアップ：完了したステップ、プロバイダーの接続、スキル・プラグイン・ジョブの数',
  collectedReliability: 'アプリの状態：クラッシュ、起動と応答の速さ、アップデート、メッセージングの接続、種類ごとの接続先ゲートウェイの数、そのサインインと起動の方法、接続できたかどうか',
  collectedUsage: 'エージェントの品質：失敗した編集、壊れたツール呼び出し、抜け出せないループ、タスクごとのコスト',
  collectedMachine: 'マシン：OS、RAM の範囲、GPU の種類、Hermes のバージョン、ローカルモデルの使用',
  sending:
    '共有すると、Hermes はこのプロファイル用のランダムな ID とともに 1 日 1 回 Nous に統計を送信します。Hermes がインストールされたことを示す 1 回限りの記録を除き、オプトイン前の統計が送信されることはありません。この設定はいつでも設定画面で変更できます。',
  readDocs: '詳細を読む',
  share: 'Nous と共有する',
  off: '共有しない',
  saveFailed: '選択を保存できませんでした',
  sendLabel: '利用統計を Nous と共有する',
  sendDesc:
    '件数のみを、このプロファイル用のランダムな ID を付けて 1 日 1 回送信します。メッセージ、ファイル、パス、エラーテキストは一切含みません。',
  unavailable: 'この設定を変更するには Hermes バックエンドを更新してください。',
  stripBody: '件数のみ。メッセージやファイルは一切含みません。',
  stripReaskBody:
    '改めてお尋ねします：以前のバージョンでは、この質問が表示される前に「今はしない」が保存されることがありました。',
  stripChoices: { share: 'Nous と共有', off: '今はしない' },
  stripDetails: '詳細',
  dataUse: {
    title: 'モデルプロバイダーによるデータ利用',
    intro: '利用統計は Hermes 自体のみが対象です。オフにしても、モデルプロバイダーによるチャットの扱いは変わりません。',
    chats: '利用統計に含まれるチャットとファイル',
    chatsValue: '一切含まれません',
    training: 'モデルの学習',
    retention: '保持',
    notByDefault: '既定では学習に使われません',
    trains: 'プロバイダーのモデル学習に使われます',
    depends: '上流のプロバイダーとアカウント設定によります',
    unknown: '不明: このルートでは未確認',
    days: (days: number) => `既定で最大 ${days} 日間保持`,
    source: 'プロバイダーのポリシー',
    controls: 'アカウントのプライバシー設定',
    noRoute: 'このエージェントにはモデルが設定されていません。',
    unverified: 'このエンドポイントには確認済みのポリシーがありません。'
  }
}
