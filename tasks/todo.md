# tasks/todo.md — tts-hub (共通音声読み上げ)

<!-- 2026-12-02 Orca worker (task_fee389e49cd3) が追記。既存行は保持 (追記のみ)。 -->

## tts-hub: 共通音声読み上げ (Edge TTS + AivisSpeech、月額 0 円・日本語)

- [x] 調査: Hermes 既存 TTS (tools/tts_tool.py, speech/command_provider.py, tts.provider: edge) の契約把握
- [x] 調査: gateway 実環境 (venv: installs/a03da430d66db379/environments/e3562a09.../venv, Python 3.14.9, edge_tts 未導入, aiohttp あり, pip なし / uv 管理)
- [x] 調査: 現 config 実測 (HermesHome=C:/Users/tk/AppData/Local/hermes, tts.provider: openai, voice.auto_tts: false, stt.language: en + stt.local.language: 日本語)
- [x] 調査: AivisSpeech Engine 1.3.0 (stable, 2026-11-29) の公式リリース・ライセンス (本体 LGPL-3.0, クレジット不要, モデル別規約は AIVM メタデータ)
- [x] テスト環境構築: worktree .venv (pm.build_env --group dev --group test)
- [ ] TDD: tests/tts_hub/ を先に書いて赤確認 (整形・機密判定・モード・フォールバック・キャッシュ LRU・ロック)
- [ ] 実装: tts_hub/ パッケージ (CLI: speak/stop/pause/resume/status/voices/sample/mode/set/generate + aivis start/stop)
- [ ] edge_tts を gateway venv へ導入 (pip freeze 前後バックアップ、追加は edge-tts + 依存のみ)
- [ ] tts-hub 専用 venv 作成 (C:/Users/tk/AppData/Local/hermes/tts-hub/venv, edge-tts のみ)
- [ ] AivisSpeech Engine 1.3.0 展開・127.0.0.1 で起動・CPU モード実測 (GPU 触らない)
- [ ] 実機検証 1: Edge 日本語声の生成と再生 (ja-JP-NanamiNeural / KeitaNeural, 小音量・短文)
- [ ] 実機検証 2: AivisSpeech ローカル再生 / 2 Bot で別の声
- [ ] 実機検証 3: モード 6 種 + Bot 単位上書き / フォールバック注入 / 機密文は Edge 接続ゼロ (テストで固定)
- [ ] 実機検証 4: 2 プロセス同時 speak で直列化 / urgent 割り込み / 永続化
- [ ] 実機検証 5: リソース実測 (GPU メモリ前後, CPU/RAM, キャッシュ容量, プロセス残留なし)
- [ ] 既存 Hermes テストの前後件数比較 (tts/speech 関連)
- [ ] docs/tts-hub.md (操作・設定・運用/復旧・利用規約と出典・Edge の性質・既知の制限)
- [ ] config 適用スクリプト (scratch, バックアップ付き・冪等・元に戻せる) — config.yaml は書き換えない
- [ ] UI モック (ui-mock-first, 実装はしない) + visual-report ローカル URL
- [ ] commit → push → PR (マージしない)
- [ ] worker_done 1 回

### 判断メモ (自律で決めた点・後で veto 可能)
- AivisSpeech はエディタアプリでなく **Engine 単体** (AivisSpeech-Engine 1.3.0 stable) を採用: ボット用途は HTTP API で十分・より軽量 (220MB)・安定版がプロジェクト自身「1.0.0 はバグ多い、1.1.0 以降を推奨」と明記しているため最新安定の 1.3.0。
- 公式チェックサムは提供されていないため、アーカイブ整合は 7z t で検証し、出典 URL とファイルサイズを記録。


### レビュー節 (2026-12-02 実施結果)
- 単体テスト: tests/tts_hub 72 passed (テスト先行・赤確認のあと実装)
- 既存テスト前後同一: 6 failed / 595 passed / 46 skipped (失敗はベースライン由来・悪化なし)
- scripts/check: 23 項目のうち shims のみ FAIL (LF/CRLF の既存差分・本件と無関係)・health/ruff は修正済みで OK
- 実機検証 9/9: Edge 日本語声 (七海/圭太)・Aivis (コハク/まお)・2Bot別声・モード6種・Edge失敗注入→Aivis切替・機密はEdge接続ゼロ・2プロセス直列+urgent割込み3.7秒・永続化・GPU不変 (14,498→14,472 MiB)・アイドル停止でpid消滅
- edge-tts 7.3.1 を gateway venv へ追加 (差分 +edge-tts +tabulate のみ・freeze 前後を保存)
- AivisSpeech Engine 1.3.0 (公式stable・7z整合検証・チェックサムは公式提供なし) を C:/Users/tk/AppData/Local/hermes/tts-hub/AivisSpeech-Engine へ導入・既定モデル (コハク/まお, ACML 1.0) は起動時に公式 API から自動導入を確認
- 成果物の永続コピー: C:/Users/tk/.visual-report/work/r-20261202-tts-hub-kyoutu-onsei/deliverables/ (適用スクリプト・freeze・検証スクリプト)
- PR: https://github.com/NousResearch/hermes-agent/pull/162893 (マージしない)
- UI はモックのみ・未承認 (mock-tts-hub-settings.html)・承認前に実装しない
