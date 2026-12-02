# tts-hub — Hermes 共通音声読み上げ

Bot プロファイルごとに使える、月額 0 円・日本語の読み上げハブ。メインに **Edge TTS** (Microsoft の無料ニューラル音声・API キー不要)、予備と機密文に **AivisSpeech Engine** (ローカル・CPU・無料) を使う。Hermes 本体は改変せず、既存の `tts.providers.<name>: {type: command}` 拡張点に載せる。

- コード: リポジトリの `tts_hub/` パッケージ (`python -m tts_hub` または `tts_hub/run.py`)
- データ: HermesHome 配下の `tts-hub/` (全プロファイル共通 1 か所)
- テスト: `tests/tts_hub/` (72 件)

## 仕組み

```
Hermes (Bot プロファイル)                     tts-hub
  config.yaml: tts.provider: tts-hub    →   generate サブコマンド
  tts.providers.tts-hub.command:              1) 原文から読み上げ専用テキストを整形 (原文は不変)
    "…python.exe …/tts_hub/run.py             2) 機密判定 (原文に対して)
     generate --profile <bot> …"              3) モードで読み上げ分を選択
                                             4) エンジン決定: 機密/always_local → AivisSpeech のみ
                                                通常 → Edge → 失敗なら AivisSpeech
                                             5) キャッシュ (機密はしない) → 音声ファイル
再生は Hermes 側が行う。単独で鳴らすときは `speak` サブコマンド (ffplay・プロセス間で 1 本ずつ)。
```

## インストール構成 (この PC での実績)

| 要素 | 場所 | 備考 |
|---|---|---|
| tts_hub コード | リポジトリ `tts_hub/` | stdlib + `edge_tts` のみ |
| 実行 venv | `C:\Users\tk\AppData\Local\hermes\tts-hub\venv` | Python 3.14.9 + edge-tts 7.3.1 |
| gateway venv にも edge-tts | `…\installs\a03da430d66db379\environments\e3562a09…\venv` | Hermes 内蔵の `tts.provider: edge` を使う場合に必要 (追加は edge-tts 7.3.1 + tabulate 0.10.0 のみ・freeze 前後を保存) |
| AivisSpeech Engine 1.3.0 | `…\hermes\tts-hub\AivisSpeech-Engine\Windows-x64\run.exe` | 公式リリースの 7z (220.5MB)・CPU 推論・既定モデルは起動時に AivisHub から自動導入 |
| 共有設定 | `…\hermes\tts-hub\config.json` | `tts-hub set` / `mode` で更新 |
| キャッシュ | `…\hermes\tts-hub\cache\` | LRU 200MB・7 日 |
| エラーログ | `…\hermes\tts-hub\errors.log` | 1MB x 3 ローテーション・本文は書かない (文字数と判定のみ) |

## CLI

```
python -m tts_hub speak "テキスト" --profile default [--urgent] [--volume-adjust-db -6]
python -m tts_hub stop | pause | resume
python -m tts_hub status [--json]
python -m tts_hub voices [--engine edge|aivis]
python -m tts_hub sample [--profile P] [--engine E]     # 短い固定文を小音量で試聴
python -m tts_hub mode [--profile P] [OFF|MANUAL|AUTO|SUMMARY|REPORT|NOTIFICATION]
python -m tts_hub set profile:<bot>:voice ja-JP-KeitaNeural
python -m tts_hub set global:aivis:idle_stop_seconds 300
python -m tts_hub generate --profile <bot> --input <file> --output <file> --format mp3
python -m tts_hub aivis start | stop
```

`generate` が Hermes の command provider から呼ばれる入口。`speak` は CLI からの直接再生。

## 設定 (`tts-hub/config.json`)

```jsonc
{
  "global": {
    "mode": "MANUAL",                      // 全体の既定モード
    "engine_order": ["edge", "aivis"],     // 通常文のフォールバック順
    "edge":   {"voice": "ja-JP-NanamiNeural", "timeout_seconds": 8},
    "aivis":  {"base_url": "http://127.0.0.1:10101",
               "engine_path": "…\\tts-hub\\AivisSpeech-Engine\\Windows-x64\\run.exe",
               "cpu_num_threads": 4, "start_timeout_seconds": 240,
               "idle_stop_seconds": 300, "default_speaker": "コハク"},
    "playback": {"volume_db": -6.0, "ffplay_path": ""},
    "cache": {"enabled": true, "max_bytes": 209715200, "ttl_days": 7}
  },
  "profiles": {
    "default":             {"engine": "edge", "voice": "ja-JP-NanamiNeural", "aivis_speaker": "コハク", "aivis_style": "ノーマル", "mode": "MANUAL", …},
    "manga-name-director": {"engine": "edge", "voice": "ja-JP-KeitaNeural",   "aivis_speaker": "まお",   "aivis_style": "ノーマル", "mode": "MANUAL", …}
  }
}
```

- **新規 Bot は登録 1 行で足せる。** 未登録プロファイルは既定割当 (Edge・ja-JP-NanamiNeural・MANUAL) で動く。
- `always_local: true` にすると、その Bot は原文の内容にかかわらず AivisSpeech だけを使う。
- 辞書: `tts-hub/dictionary.json` に `{"Hermes": "ヘルメス"}` 形式 (最長一致で置換)。

## モード

| モード | 動く内容 |
|---|---|
| OFF | 読み上げない (無音ファイルを返して正常終了) |
| MANUAL (既定) | 全文。Hermes 側は `voice.auto_tts: false` のまま・明示的に呼ばれたときだけ鳴る |
| AUTO | 全文 (Hermes の `voice.auto_tts: true` と組み合わせて自動読み上げ) |
| SUMMARY | 冒頭 3 文 (規則ベース・LLM 不使用) |
| REPORT | 作業報告らしい文だけ (完了/失敗/テスト/ビルド… のキーワード) |
| NOTIFICATION | 緊急・重要・エラー系の文だけ |

全体設定と Bot 単位 (`profiles.<bot>.mode`) の両方。Bot 単位が勝つ。

## 機密の扱い (最重要)

- **Edge TTS は非公式の Microsoft オンラインエンドポイントにテキストを送る。** 仕様は予告なく変わりうる。鍵・トークン・パスワード・秘密鍵・メール・電話番号・郵便番号/住所らしい文字列・`op://`・`.env` の語・代入形 (`password: …`) を検知したら、**AivisSpeech (ローカル) のみ**で処理し、Edge には 1 回も接続しない (単体テストで「接続試行ゼロ」を固定)。
- AivisSpeech も使えない場合は、**読み上げを静かにスキップする** (無音を返し、`errors.log` に記録・呼び出し元は止まらない)。
- `always_local` フラグ・手動指定でも同じ経路になる。機密文はキャッシュしない。
- 判定は保守的 (誤検知でローカルに倒れるのは安全側)。整形後の読み上げテキストからは URL・パス類が落ちるため、秘密値がそのまま読まれることさらに少ない。

## 障害時の挙動と復旧

| 症状 | 起きること | 復旧 |
|---|---|---|
| Edge の障害/タイムアウト (既定 8 秒) | AivisSpeech に自動フォールバック | そのまま使える。`errors.log` に 1 行 |
| AivisSpeech も失敗 | 無音でスキップ・テキスト回答は継続 | `tts-hub aivis start` で手動起動を試す |
| AivisSpeech エンジンが重い/暴走 | — | `tts-hub aivis stop`。次回の aivis 要求で自動再起動 |
| 再生が鳴りっぱなし/止まらない | — | `tts-hub stop` (pid+イメージ名を確認してから kill する) |
| キャッシュの肥満 | LRU 200MB・7 日で自動削除 | 緊急時は `tts-hub/cache/` を消してよい (自動再構築) |
| config.json を壊した | 既定値で動く (壊れたファイルは無視) | バックアップから復元、または `mode`/`set` で再作成 |
| gateway venv の依存更新で edge-tts が消える | PM 同期が edge-tts を外す可能性 | 正典は `hermes pm install --extra edge-tts`。tts-hub 専用 venv は影響なし |

**運用の要点:** gateway・desktop・Hermes 本体プロセスは再起動しなくてよい (tts_hub は別プロセス)。config.yaml の反映はバックアップ付き適用スクリプトで haru が行う。AivisSpeech は必要なときだけ起動し、`idle_stop_seconds` (既定 300 秒) の無人で自動停止する。リッスンは 127.0.0.1 のみ・GPU は触らない (CPU 4 スレッド上限)。

## Hermes への組み込み (config.yaml の差分)

各プロファイルの config.yaml に追加する (適用は同梱スクリプトで):

```yaml
tts:
  provider: tts-hub
  providers:
    tts-hub:
      type: command
      command: "<tts-hub venv の python.exe> <リポジトリ>/tts_hub/run.py generate --profile <このプロファイル名> --input {input_path} --output {output_path} --format {format}"
      timeout: 300
      voice_compatible: true
voice:
  auto_tts: true   # AUTO で鳴らすプロファイルだけ。MANUAL のままなら false
```

- 既存の `tts` 設定・`voice.auto_tts` の挙動は、`tts-hub` を選んだプロファイルでだけ変わる。
- `timeout: 300` は AivisSpeech のコールドスタート (モデルロード約 30 秒) を吸収する値。

## 利用規約の要点と出典 (一次情報)

| 対象 | 要点 | 出典 |
|---|---|---|
| AivisSpeech / AivisSpeech Engine 本体 | LGPL-3.0。個人・法人・商用・非商用を問わず自由、クレジット表記は不要 (任意推奨) | リポジトリ LICENSE と README「AivisSpeech Engine は無料で利用できますか?」節 (github.com/Aivis-Project/AivisSpeech-Engine) |
| 音声モデル「コハク」v1.1.0 (公式既定モデル) | ACML 1.0。利用・複製・改変・再配布可 (個人/商用どちらも)。禁止: 話者のなりすまし・名誉毀損・政治/宗教勧誘・詐欺等。クレジットは任意 (する場合は「AivisSpeech: コハク」)。AI 学習/再配布: ACML の条件に従う限り可 | api.aivis-project.com/v1/aivm-models/22e8ed77-94fe-4ef2-871f-a86f94e9a579 + モデルファイル内蔵の ACML 全文 (Aivis-Project/ACML ACML-1.0.md) |
| 音声モデル「まお」v1.2.0 (公式既定モデル) | 同上 (「AivisSpeech: まお」) | api.aivis-project.com/v1/aivm-models/a59cb814-0083-4369-8542-f51a29e72af7 + 同上 |
| Edge TTS | Microsoft のサービスを非公式に利用する edge-tts ライブラリ経由。課金なし・キー不要。**規約上の位置づけは公式 API ではない**ため商用等の依存には使わない。本構成では機密を送らない設計 | github.com/mon5termind/edge-tts (ライブラリ) |

個人利用の範囲 (自 PC の Bot 読み上げ) では、クレジット表記は不要、モデル利用は ACML 1.0 の禁止事項に触れない用途で問題ないと判断。**読めなかった条件は「未確認」:** ACML 全文の商用細部は確認済みだが、話者 (CV ねゆたろ氏) 個別の追加要望は AivisHub のモデルページ記載のみが情報源で、本報告時点では詳細ページの全部を読めていない → 公開・配布に使う前に要確認。非公式エンドポイント利用の Microsoft 側規約解釈は未確認 (個人利用の範囲でリスク受容)。

## 既知の制限

- SUMMARY は LLM 要約でなく規則ベース (冒頭 3 文)。賢い要約は後続課題。
- モード OFF でも Hermes の provider 契約上は無音ファイル (0.2 秒) を返す。
- AivisSpeech のスタイル ID はモデル再インストールで変わる可能性 → プロファイルはスタイル「名前」で指定する設計にしてある (実行時に /speakers から解決)。
- 公式チェックサムは AivisSpeech Engine のリリースに提供されていない → 導入は 7z 整合検証 + 出典 URL + サイズで記録。
- edge-tts の gateway venv への手動追加は、将来の `hermes pm` 同期で消えうる (正典は `--extra edge-tts`)。
- 再生の stop/pause/resume は ffplay を対象に pid+イメージ名で管理。Windows 前提 (POSIX もフォールバック実装はあり)。
- 機密判定は規則ベース。未知の形式の秘密は検知できない可能性 → 重要な Bot には `always_local: true` を推奨。
