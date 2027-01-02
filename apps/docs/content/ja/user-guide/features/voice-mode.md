---
sidebar_position: 10
title: "ボイスモード"
description: "Hermes Agent とのリアルタイム音声会話 — CLI、Telegram、Discord（DM、テキストチャンネル、ボイスチャンネル）"
---

# ボイスモード

Hermes Agent は、CLI とメッセージングプラットフォームの両方で完全な音声インタラクションをサポートします。マイクを使ってエージェントに話しかけ、音声による返答を聞き、Discord のボイスチャンネルでライブの音声会話を行えます。

推奨設定や実際の利用パターンを含む実践的なセットアップ手順については、[Hermes でボイスモードを使う](../../guides/use-voice-mode-with-hermes.md)を参照してください。

ハンズフリーでのセッション開始 — 「hey hermes」（または任意のフレーズ）と話しかけて、CLI、TUI、デスクトップアプリで新しい音声セッションを開く — については、[ウェイクワード](./wake-word.md)を参照してください。

## 前提条件

音声機能を使う前に、以下を確認してください:

1. **Hermes Agent がインストール済みであること** — インストールスクリプト経由（[インストール](../../getting-started/installation.md)を参照）
2. **LLM プロバイダーが設定済みであること** — `hermes model` を実行するか、`~/.hermes/.env` に希望するプロバイダーの認証情報を設定する
3. **動作するベースセットアップがあること** — `hermes` を実行し、音声を有効化する前にエージェントがテキストに応答することを確認する

:::tip
`~/.hermes/` ディレクトリとデフォルトの `config.yaml` は、初めて `hermes` を実行したときに自動的に作成されます。API キー用の `~/.hermes/.env` のみ手動で作成する必要があります。
:::

:::tip[Nous Portal で両方をカバー]
有料の [Nous Portal](./tool-gateway.mdx) サブスクリプションは、LLM（手順 2）**と**、Tool Gateway 経由の OpenAI TTS の両方を提供します — 別途 OpenAI キーは不要です。新規インストールでは、`hermes setup --portal` で両方を一度に設定できます。
:::

## 概要

| 機能 | プラットフォーム | 説明 |
|---------|----------|-------------|
| **インタラクティブボイス** | CLI | Ctrl+B を押して録音、エージェントが無音を自動検出して応答 |
| **自動ボイス返信** | Telegram、Discord | エージェントがテキスト応答とあわせて音声を送信 |
| **ボイスチャンネル** | Discord | ボットが VC に参加し、ユーザーの発話を聞き取り、返答を話す |

## 要件

### Python パッケージ

ボイスプロバイダーの設定には `hermes tools` を使います。不足している組み込み機能の依存関係は、`security.allow_lazy_installs` とターゲットの依存関係サポートに従って PM 経由で導入されます。選択した依存関係の環境が変わった場合は、Hermes を再起動してください。

バンドル版アプリには、サポートされるエンジンの依存関係が含まれています。Docker には厳選されたサブセットが含まれ、オンデマンドのインストールは無効になっています。署名済みのペイロードやシステムの Python を pip で変更しないでください。手動の開発環境では、[開発環境のセットアップ](../../developer-guide/contributing.md#development-setup)で必要なエクストラを選択してください。

| エクストラ | パッケージ | 必要な用途 |
|-------|----------|-------------|
| `voice` | `sounddevice`、`numpy` | CLI のマイクと再生 |
| `whisper` | `faster-whisper` | オプションの Whisper モデル |
| `messaging` | `discord.py[voice]`, `python-telegram-bot`, `aiohttp` | Discord & Telegram ボット |
| `tts-premium` | `elevenlabs` | ElevenLabs TTS プロバイダー |

ローカルの音声認識（speech-to-text）に追加のエクストラは必要ありません。そのエンジンである TinyASR は、すべてのプラットフォームで Hermes に付属しています。オプションの Whisper モデルは Intel macOS では利用できず、Windows ARM64 では `base` のみです。`all` エクストラは、すべての音声エンジンやウェイクエンジンを意味するわけではありません。

NeuTTS は別のオプションのランタイムで、初回使用時にモデルをダウンロードします。その依存関係を署名済みのアプリやシステムの Python にインストールしないでください。

:::info
`discord.py[voice]` は **PyNaCl**（音声暗号化用）と **opus バインディング**を自動的にインストールします。これは Discord ボイスチャンネルのサポートに必要です。
:::

### システム依存関係

```bash
# macOS
brew install portaudio ffmpeg opus
brew install espeak-ng   # for NeuTTS

# Ubuntu/Debian
sudo apt install portaudio19-dev ffmpeg libopus0
sudo apt install espeak-ng   # for NeuTTS
```

| 依存関係 | 目的 | 必要な用途 |
|-----------|---------|-------------|
| **PortAudio** | マイク入力と音声再生 | CLI ボイスモード |
| **ffmpeg** | 音声フォーマット変換（MP3 → Opus、PCM → WAV） | すべてのプラットフォーム |
| **Opus** | Discord 音声コーデック | Discord ボイスチャンネル |
| **espeak-ng** | Phonemizer バックエンド | ローカル NeuTTS プロバイダー |

### API キー

`~/.hermes/.env` に追加します:

```bash
# Speech-to-Text — local provider needs NO key at all
# The local engine comes with Hermes; no STT API key is needed.
GROQ_API_KEY=your-key                 # Groq Whisper — fast, free tier (cloud)
VOICE_TOOLS_OPENAI_KEY=your-key       # OpenAI Whisper — paid (cloud)

# Text-to-Speech (optional — Edge TTS and NeuTTS work without any key)
ELEVENLABS_API_KEY=***           # ElevenLabs — premium quality
# VOICE_TOOLS_OPENAI_KEY above also enables OpenAI TTS
```

:::tip
ボイスモードは STT に **API キーゼロ**で動作します。あなたの言語用のローカルモデル（約 35 MB）は初回使用時に自動的にダウンロードされます。
:::

初回のダウンロードは通常 `huggingface.co` から行われます。ネットワーク上でこのホストが利用できない場合は、Hermes を起動するシェルまたはサービスで、アクセス可能なミラーを export してください:

```bash
HF_ENDPOINT=https://your-hugging-face-mirror.example
HF_HUB_DISABLE_XET=1
```

Xet を無効にすると、ミラー使用時に Xet の別の CAS ホストで発生する認証エラーを回避できます。モデルがキャッシュされた後は、Hermes はオンラインでのリビジョン確認なしにそのスナップショットをロードします。

---

## CLI ボイスモード

ボイスモードは **クラシック CLI**（`hermes chat`）と **TUI**（`hermes --tui`）の両方で利用できます。動作はどちらも同一です — 同じスラッシュコマンド、同じ VAD 無音検出、同じハルシネーションフィルター。共有ゲートウェイに接続した TUI は、返答が完了してから読み上げます（クラシック CLI は最初の文から話し始めます）。`voice.auto_tts` が設定されている場合は `/voice on` でこれが有効になり、`/voice tts` で切り替えられ、録音キーで読み上げ中の返答を打ち切れます。TUI はさらにクラッシュフォレンジックログを `~/.hermes/logs/` に転送するため、特殊なオーディオバックエンドでのプッシュトゥトークの失敗を、静かに消えるのではなく完全なスタックトレースとともに報告できます。

### クイックスタート

CLI を起動してボイスモードを有効化します:

```bash
hermes                # Start the interactive CLI
```

次に、CLI 内で以下のコマンドを使います:

```
/voice          Toggle voice mode on/off
/voice on       Enable voice mode
/voice off      Disable voice mode
/voice tts      Toggle TTS output
/voice status   Show current state
```

### 仕組み

1. `hermes` で CLI を起動し、`/voice on` でボイスモードを有効化する
2. **Ctrl+B を押す** — ビープ音（880Hz）が鳴り、録音が開始される
3. **話す** — ライブのオーディオレベルバーが入力を表示: `● [▁▂▃▅▇▇▅▂] ❯`
4. **話すのをやめる** — 3 秒間の無音の後、録音が自動的に停止する
5. **ビープ音が 2 回**鳴り（660Hz）、録音終了を確認する
6. 音声は Whisper で文字起こしされ、エージェントに送信される
7. TTS が有効な場合、エージェントの返答が音声で読み上げられる
8. 録音が **自動的に再開される** — キーを押さずにもう一度話せる

このループは、録音中に **Ctrl+B** を押す（連続モードを終了）か、3 回連続で発話が検出されないまで続きます。

:::tip
録音キーは `~/.hermes/config.yaml` の `voice.record_key` で設定できます（デフォルト: `ctrl+b`）。
:::

### マイクとスピーカーの選択 [#choosing-the-microphone-and-speaker]

デフォルトでは、ボイスモードはシステムのデフォルトの入力デバイスと出力デバイスを使います。別のデバイスを選ぶには、`/voice status` を実行します。使用中のデバイスが表示され、すべてのオーディオデバイスが番号付きで一覧表示されます。その後、`~/.hermes/config.yaml` でいずれかのデバイスを設定します:

```yaml
voice:
  input_device: "USB Microphone"   # device number, or part of its name; null = system default
  output_device: 3                 # used for beeps, the thinking sound and spoken replies
```

この設定は、クラシック CLI と TUI、およびデスクトップの音声キャプチャ（ディクテーションとボイスチャット）における、プッシュトゥトークの録音、バージインの聞き取り、全二重リスナーに適用されます。デスクトップでは、`input_device` はブラウザが一覧表示するデバイスと、正確な ID または名前の一部で照合されます — `/voice status` の数値のデバイス ID は CLI/TUI 専用です — 接続されていないマイクの場合は、通知とともにシステムのデフォルトにフォールバックします。実行中のデスクトップの通話も変更に追従します: `input_device` が設定されていない場合は、新しいシステムのデフォルトに移ります（ヘッドホンを着けてそのまま話し続けられます。ミュートしていた場合はミュートのままです）。選択したマイクが通話中に取り外された場合は、デフォルトに引き継がれます。Linux でシステムのデフォルトが仮想デバイスの場合は、これを設定してください: アプリは仮想シンクのモニターから録音できず、無音しか聞こえません。それぞれのデバイスは自身のサンプルレートで録音するため、16 kHz を拒否するマイクでも動作します。Windows では、すべてのデバイスがオーディオシステム（MME、DirectSound、WASAPI、WDM-KS）ごとに 1 回ずつ、複数回表示されます。単純な名前で十分で、Hermes はシステムのデフォルトと同様に MME のエントリを開きます。設定した名前に一致するデバイスがない場合、`/voice status` は理由とともに `NOT FOUND` と表示します。ウェイクワードには独自の `wake_word.input_device` があります。macOS では Hermes は `afplay` で音声を再生するため（PortAudio の出力ではメディアライブラリの許可プロンプトが表示されます）、`output_device` は録音にのみ適用されます。それ以外の環境では、MP3/OGG の返答は ffmpeg でデコードされるため、選択したスピーカーでも再生されます。

### CLI での Grok Voice [#grok-voice-in-the-cli]

`voice.voice_chat_mode: grok-live` を設定すると、クラシック CLI（`hermes chat`）の `/voice on` は、プッシュトゥトークの代わりに xAI の Grok Voice とのライブ通話を開きます。[デスクトップのライブエンジン](#desktop-live-voice-engines-gpt-live-grok-voice-gemini-live-elevenlabs-realtime)と同じエンジン、ペルソナ、引き継ぎツールです。会話そのもの（挨拶、お礼、「聞こえてる？」、実行中のタスクの進み具合）は Grok が受け持ちます。質問や依頼はすべて、開いているセッションでの通常の Hermes のターンになり（そのツール、承認、メモリを使います）、Hermes の回答は一字一句そのまま読み上げられます。あなたの言葉（`🎙`）と音声が話す内容（`🔊`）は、その都度表示されます。

```yaml
voice:
  voice_chat_mode: grok-live   # auto stays on push-to-talk in the CLI
  grok_live:
    voice: ara                 # ara | eve | rex | sal | leo
    full_duplex: false         # true = mic stays hot while it speaks (wear headphones)
    idle_pause_seconds: 120    # pause listening after this much silence (0 = never)
```

xAI の認証情報（`XAI_API_KEY`、`hermes auth add xai`、または `voice.grok_live.api_key`）と `voice` エクストラ（sounddevice、numpy、websockets）が必要です。聞き取りは継続的に行われます: **Ctrl+B** で一時停止と再開ができ（話している途中の音声も打ち切られます）、アイドル状態の通話中に Ctrl+C を押すと通話が終了し、停止フレーズを話すとボイスチャットが終了します。接続できない通話（認証情報がない、キーが拒否された）は、理由を示してプッシュトゥトークにフォールバックします。`auto` では CLI はプッシュトゥトークのままなので、アップグレードによって従量課金のライブ通話が始まることはありません。TUI（`hermes --tui`）はプッシュトゥトークのままです。

### 返答のガイダンス [#response-guidance]

返答が読まれるのではなく聞かれる場合、Hermes はその 1 つのメッセージに短い注記を追加し、声に出して話すように答えるようモデルに指示します: 短い 1 〜 3 文で、マークダウン、リスト、表、コードブロックは使わず、数値はそれぞれ 1 つの単位系で 1 回だけ述べ、URL は読み上げず（長い内容には「詳細はチャットにあります」と伝えます）、これから何をするかの予告はせず（待ち時間は音声での受け答えがすでに補っています）、回答から始める返答です。適用対象は次のとおりです:

- CLI、TUI、またはデスクトップの音声会話での、音声によるターン
- 返答が音声として送られるメッセージングチャット（`/voice tts`、ボイスメッセージに対する `/voice on`、またはチャットに `/voice` モードがない場合の `voice.auto_tts`）

入力によるターンとテキストのみのチャットは変わりません。この注記はユーザーメッセージに付加され、システムプロンプトには入らないため、プロンプトキャッシュには影響しません。ディクテーションを入力と同じように動作させるには、この注記をオフにします:

```yaml
voice:
  concise_responses: false
```

これによって、音声認識、言語のヒント、編集可能な文字起こし、TTS、ツールの使用、`auxiliary.voice_chat` のモデルルート、会話履歴が変わることはありません。

デスクトップの音声会話では、モデルが何も話さないうちに静かになった場合（ツールが開始した、または約 0.7 秒が経過した場合）、Hermes 自身が短い一言（「Checking that now.」、「Working on it.」、「One moment.」）を話すので、聞こえたことが分かります。これらの一言は、会話の開始時に（また、TTS プロバイダーや音声の変更後に再度）あなたの TTS 音声で合成されるため、合成を待たずに必要な瞬間に再生されます。アプリ自体の言語にかかわらず、あなたが話す言語（アプリの対応言語とイタリア語）に従います。これは 1 ターンにつき最大 1 回で、モデルが話し始めた後に行われることはありません。その一言の後、返答がないままツールが 4 秒を超えて実行され続けると、実行中の内容に応じた短い進捗の一言（「Searching the web.」、「Reading that page.」、「Running a command.」、「Still working on it.」）が、最大で 10 秒に 1 回流れます。話しかければ、他の返答と同様に打ち切られます。長い回答は全体が読み上げられません: ボイスチャットは最初の約 60 語（リストの場合は導入部と最初の項目、表やコードの場合は導入部）を話し、その後「The full answer is in the chat.」と言います。ライブエンジンも同様で、音声が 1 〜 2 文で締めくくります（「あと 3 つあります。完全な比較はチャットにあります」）。ターンの実行中に話しかけても、その作業が破棄されることはありません: ちょっとした質問（「12 の 2 乗は？」）や「進み具合はどう？」は、実行中のターンに注記として渡され、エージェントは短い 1 文で答えてから作業を続けます。ターンを中断するのはキャンセル（「stop」、「cancel that」、「never mind」）だけです。エージェントランタイム自身のステータス行（「Operation interrupted: …」）が読み上げられることはありません。読み上げに失敗した場合（例えば TTS プロバイダーがキーを拒否した場合）、ボイスストリップにその旨（「Can't speak replies: ElevenLabs rejected the key.」）が表示され、返答はテキストとしてチャットに残ります。

### 音声の指示 [#voice-instructions]

すべての音声会話で Hermes にどう話してほしいかを、自分の言葉で伝えられます。指示は音声による各ターンに付加され（上記の返答のガイダンスの後に置かれるため、食い違う場合は指示が優先されます）、すべてのライブエンジン（GPT-Live、Grok Voice、Gemini Live、ElevenLabs Realtime）のライブペルソナにも追加されます。入力したメッセージに付くことはありません。

```yaml
voice:
  instructions: "I speak English, sometimes Indonesian. Always reply in English."
```

答える言語、読み上げてほしい詳しさ、名前の発音などに使ってください。`voice.instructions` は `concise_responses: false` の場合も適用されます。`voice.gpt_live.instructions`、`voice.grok_live.instructions`、`voice.gemini_live.instructions`、`voice.elevenlabs_live.instructions` は、エンジンごとの追加指示として残ります。デスクトップアプリでは、どちらの設定も **Settings → Voice → Conversation** にあります。

### 無音検出

2 段階のアルゴリズムで発話が終わったタイミングを検出します:

1. **発話確認** — RMS しきい値（200）を超えるオーディオが少なくとも 0.3 秒間続くのを待ちます。音節間の短い途切れは許容されます
2. **終了検出** — 発話が確認されると、3.0 秒間継続して無音になった時点でトリガーされます

15 秒間まったく発話が検出されない場合、録音は自動的に停止します。

`silence_threshold` と `silence_duration` はどちらも `config.yaml` で設定できます。また、`voice.beep_enabled: false` で録音開始/停止のビープ音を無効化できます。

### 音声でボイスチャットを終了する

**「stop」** とだけ話すと、ハンズフリーで音声会話を終了できます。繰り返しても（「Stop. Stop.」）、Hermes に呼びかけても（「Hey Hermes, stop」）機能します。一致判定は意図的に厳格です: 発話全体（大文字と小文字の違いと句読点は無視）が設定されたフレーズである必要があるため、「stop doing that and try X instead」のような発話は通常どおりエージェントに届きます。フレーズのリストは `config.yaml` の `voice.stop_phrases` でカスタマイズでき（例: `["stop", "goodbye hermes"]`）、`[]` に設定すると無効になります。フレーズはどの言語でも構いません（例: `stt.language: ru` と組み合わせた `["отбой", "стоп"]`）。デスクトップアプリも同じリストに従います。`voice.stop_phrases` がデフォルトのままの場合は、いくつかの英語の追加フレーズ（「goodbye」、「never mind」、「cancel」など）も受け付けますが、カスタマイズしたリストはそれらを置き換えます。ボイスチャットは、3 回連続で無音のサイクル（発話が検出されない）が続いた場合にも自動的に終了します。

ボイスチャット中に停止フレーズだけを **入力** した場合も、すべてのサーフェス（CLI、TUI、デスクトップ）で同じように動作します: そのメッセージはエージェントに送信されず、ボイスチャットを終了します。ボイスチャット以外では、入力された「stop」は通常のメッセージです。

### 部屋の雑音はターンにならない [#room-noise-is-not-a-turn]

Whisper やクラウドの音声認識エンジンは、誰も話していない録音に対して文を書き出すことがよくあります。マイクがハンズフリーで開いている場合（デスクトップのボイスチャット、CLI と TUI のボイスモード、Discord のボイスチャンネル）、Hermes は、どのエンジンが文字起こしをするかにかかわらず、まずローカルエンジンに付属する音声検出器で録音を確認します。発話が含まれない録音は破棄され、Hermes は聞き取りを続けます。設定は不要です: 検出器（約 6 MB）と、`ffmpeg` がないマシンでの `ffmpeg` は、話しかけているエージェントで `security.allow_lazy_installs` がオフになっていない限り、初めて必要になったときにバックグラウンドでダウンロードされます。

- 録音が破棄されるのは、明らかに「誰も話していない」場合だけです。検出器がない場合、または 2 秒以内に判定できない場合、録音は通常どおり文字起こしされます。
- 自分で終了したターン（録音キー、ボイスチャットボタン、ミュート）は常に文字起こしされます。ディクテーション、ボイスノート、オーディオファイルも同様です。
- テレビや他の人の声も発話なので、ターンになることがあります。部屋を離れるときは、マイクをミュートするか通話を終了してください。

### ライブ文字起こし（ストリーミング STT）

`stt.streaming: true` を設定すると、話し終えた後ではなく話している最中に文字起こしが行われます。話している間に途中のテキストが表示され（クラシック CLI と TUI の入力プレースホルダー、およびデスクトップのディクテーションピル）、全体のアップロードを待つことなく、話し終えた時点で文字起こしが完了しています。

```yaml
stt:
  provider: openai        # or xai, elevenlabs
  streaming: true
  openai:
    streaming_model: gpt-live-transcribe   # the default; the one OpenAI model that streams text mid-utterance
```

| プロバイダー | ライブエンドポイント | 備考 |
|---|---|---|
| `openai` | Realtime 文字起こしセッション | 自分の `OPENAI_API_KEY` が必要。Nous が管理するオーディオゲートウェイはファイルの文字起こしのみ対応 |
| `xai` | `wss://api.x.ai/v1/stt` | `XAI_API_KEY` が必要（Grok の OAuth ログインはライブ STT には使われません） |
| `elevenlabs` | Scribe v2 realtime | `ELEVENLABS_API_KEY` |
| プラグイン | `TranscriptionProvider.streaming_capable` | プラグインは `open_stream_session()` でオプトイン |

ライブ文字起こしは、CLI と TUI のボイスモード、およびデスクトップのディクテーションに対応します。ローカルの文字起こし、Groq、Mistral、DeepInfra、Gemini は引き続きファイル経由の方式を使います。ライブセッションを開けない場合や録音中に失敗した場合は、Hermes が通常どおり録音を文字起こしするため、これを有効にしても録音が失われることはありません。

**デスクトップのボイスチャット** は、`stt.streaming` がなくても独自にストリーミングします: `voice.streaming_stt`（デフォルトは `auto`）は、上記の STT プロバイダーにライブの通信経路と認証情報がある場合に、音声による各ターンをストリーミングするため、話し終えるのとほぼ同時に文字起こしが完了します。`on` ではディクテーションもストリーミングされ、`off` ではボイスチャットが録音クリップの経路に戻ります。ストリーミング中、ターン終了までの待機時間はライブの文字起こしに従います: 話した内容が完結しているように読める場合（文末の句読点、質問、コマンド）は `voice.endpoint_ms`（デフォルトは `600`）、途切れている間（「and」、「um」、「the」、または単独の「stop」）は最大で `voice.endpoint_max_ms`（デフォルトは `1400`）です。`voice.silence_duration` を変更している場合は、引き続き固定の待機時間になります。話した停止フレーズがチャットを終了するのは、その後に何も続かない場合だけです: 「Stop. Actually, what time is it in Tokyo?」は返答を中断して新しい質問をします。

**話している最中のライブの言葉（デスクトップ）。** ボイスチャット、ライブ通話、ディクテーションでは、話している内容がその場で、音声コントロールの上に淡い色の斜体で、マイクの小さな波形の隣に表示されます。この言葉は表示専用です: エージェントに届く文字起こしは表示がない場合と同じで、メッセージ（または通話の「You said」の行）がチャットに現れた瞬間に消えます。言葉の出どころは次のとおりです: ライブエンジン自身の文字起こし（GPT-Live と Grok は話している最中に送ります。Gemini Live は話し終えてから文字起こしを送るため、話している間は波形を表示します）、ボイスチャットとストリーミングされるディクテーションでは上記の STT の通信経路、ライブの通信経路を持たないプロバイダーでは、ホストがそれまでに話した内容を約 0.7 秒ごとに文字起こしし直したものです。この再文字起こしは、`voice.streaming_stt` が `off` でない限り、ローカルの Whisper（`local`、`local_command`。消費するのは CPU のみで、7 〜 13 秒の文に対して最終的な文字起こしの約 4 〜 8 倍の CPU です）で有効です。有料のバッチ API では毎回オーディオが再課金されるため（最終的な文字起こしの約 2 〜 4 倍の分数）、ストリーミングにオプトインした後（`voice.streaming_stt: on`、またはディクテーションの場合は `stt.streaming: true`）にのみ実行されます。

### ストリーミング TTS

TTS が有効な場合、エージェントはテキストを生成しながら **文単位で** 返答を話します — 応答全体を待つ必要はありません。これは **すべての TTS プロバイダー** で動作します:

1. テキストのデルタを完全な文にバッファリングします（最小 20 文字）
2. Markdown 書式、絵文字、`<think>` ブロックを除去します
3. 文ごとに音声をリアルタイムで再生します — チャンク化された PCM API を持つプロバイダー（ElevenLabs、OpenAI）は最初の単語までの時間を最短にするために生のオーディオをストリーミングし、それ以外のすべてのプロバイダー（デフォルトの Edge を含む）は文が完成するたびにその文を合成して再生します

同じパイプラインが、クラシック CLI、TUI、デスクトップアプリで動作します。デスクトップの音声会話では、モデルが生成する返答テキストが返答ごとの音声 WebSocket に **ライブで** 送られるため、音声の再生と生成が並行します — 返答ごとに 1 つのソケットと 1 つのオーディオクロックを使い、文ごとの接続の切れ目はありません。

### デスクトップのリモート接続: クライアント直結の音声（最短経路）

Hermes Desktop が **リモートマシン** に接続されている場合、オーディオをそのマシン経由で中継する必要はまったくありません。音声セッションの開始時に、デスクトップは認証済みの REST チャンネル（`GET /api/audio/voice-config`）を通じて、アクティブなエージェントの解決済み STT/TTS 設定（プロバイダー、モデル、言語/音声、認証情報）をマシンから取得し、その後プロバイダーを **直接** 呼び出します:

- **ディクテーション / 音声入力:** マイクの録音はデスクトップからエージェントの STT プロバイダーに直接送られ、結果の *テキスト* がプロンプトとしてマシンに送信されます。ボイスチャットの録音は、[誰かが話したかどうか](#room-noise-is-not-a-turn)を確認するためだけにマシンにも送信されます。あなたの言葉が低速な接続を待つことはありません。
- **音声による返答:** 返答テキストはすでにチャットソケット経由でデスクトップにストリーミングされているため、デスクトップはエージェントの TTS プロバイダーでローカルに合成して再生します — マシンとの接続が音声の返答を運ぶことはありません。

クライアント側で設定するものはありません: 話しかけているエージェントが、マシン自身が処理した場合とまったく同じように、プロバイダーとキーの唯一の情報源になります。キーはセッションの間だけデスクトップのメモリに保持され、クライアントのディスクに書き込まれることはありません。

マシン上でしか実行できないプロバイダー（ローカルの文字起こし、`edge` TTS、コマンドプロバイダー、プラグイン）は、このエンドポイントを持たない古いバックエンドと同様に、自動的に中継経路（`/api/audio/transcribe` と音声 WebSocket）にフォールバックします。Webapp（ブラウザで動作するデスクトップ UI）は常に中継します: ブラウザのタブはクロスオリジンリクエストを許可しないプロバイダー（Nous が管理するオーディオなど）を呼び出せず、キーはホスト上に留まります。すべてのプロバイダーで中継を強制するには、**Settings → Voice → Conversation → Call Voice Providers Directly** をオフにするか、次のように設定します:

```yaml
voice:
  client_direct: false
```

クライアント直結の対応状況: OpenAI 互換の形式による OpenAI（Nous が管理するオーディオを含む）、Groq、Mistral、DeepInfra、xAI Grok STT、ElevenLabs STT + TTS。OAuth で設定された xAI は中継のままです（OAuth のベアラートークンはサーバー側で更新されるため）。

### デスクトップ: ライブ音声エンジン（GPT-Live、Grok Voice、Gemini Live、ElevenLabs Realtime） [#desktop-live-voice-engines-gpt-live-grok-voice-gemini-live-elevenlabs-realtime]

上記の連鎖ループは、デスクトップのボイスチャットを構成する方法の 1 つです。それ以外の方法では、STT → ターン → TTS の連鎖全体を **1 つの全二重の音声対音声モデル** — 「口」 — に置き換え、Hermes は「頭脳」のままです。ライブモデルは話しながら聞き取り、割り込みと背景ノイズを自ら処理し、あなたが話している間は静かにして（「うんうん」といった相づちはなく、文の途中の間が依頼の終わりとみなされることもありません）、会話そのものだけを受け持ちます: 挨拶、お礼、「聞こえてる？」、「どのくらい進んだ？」（別のタスクを始めずに、タスクの進捗から答えます）、そしてどの依頼のことかの確認です。質問や依頼はすべて（事実、計算、すでに話した内容への追加の質問、ツールやファイル、アカウント、アプリ、メモリが必要なもの、最新の情報、作業の開始やステアリング）Hermes に *委譲* されるため、1 つの頭脳がそのメモリとツールを使って答えます。待ち時間は即座の受け答えが補います。Hermes は通常どおり — セッションで選択されているモデルとプロバイダー、フルツールセット、メモリ、承認を使って — 回答します。

| エンジン | `voice_chat_mode` | 必要なもの | Hermes の回答の話され方 |
|---|---|---|---|
| OpenAI GPT-Live（Nous クレジットでは `gpt-live-1.2`、キーでは `gpt-live-1.1`、WebRTC） | `gpt-live` | ChatGPT へのサインイン（`hermes auth add openai-codex`）と OpenAI API キー（`OPENAI_API_KEY` / `VOICE_TOOLS_OPENAI_KEY` / `voice.gpt_live.api_key`）のいずれかまたは両方、もしくは有料の Nous アカウント | 音声が話します。Hermes の言い回し、名前、数値を保つよう指示されます。ChatGPT ではプランの音声利用枠、キーでは 1 分あたり $0.05、Nous クレジットでは秒単位 |
| xAI Grok Voice（`wss://api.x.ai/v1/realtime`） | `grok-live` | SuperGrok / X Premium+ へのサインイン（`hermes auth add xai-oauth`）、`XAI_API_KEY`、または `voice.grok_live.api_key` | ストリーミングされるとおりに一字一句そのまま話されます |
| Google Gemini Live（制約付き WebSocket） | `gemini-live` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `voice.gemini_live.api_key` | 音声が話します。一字一句そのまま話すよう指示されます |
| ElevenLabs Realtime（`wss://api.elevenlabs.io/v1/convai/realtime`、OpenAI Realtime プロトコル） | `elevenlabs-live` | `ELEVENLABS_API_KEY`（ElevenLabs の TTS/STT が使うキー）または `voice.elevenlabs_live.api_key` | 音声は各文を一字一句そのまま話すよう求められます。1 分あたり $0.08 にモデルのトークンを加えた料金が、ElevenLabs プランのクレジットから支払われます。通話は ElevenLabs の 10 分のセッション上限で終了し、通知に **Call again** が表示されます |

```yaml
voice:
  voice_chat_mode: auto         # auto (new installs) | chained | gpt-live | grok-live | gemini-live | elevenlabs-live
  greeting: true                # the voice says "Hey, what can I do?" when a call connects
  gpt_live:
    auth: auto                  # auto (ChatGPT sign-in, then the API key, then a paid Nous account last) | subscription | api_key | nous
    model: ""                   # unset: gpt-live-1.2 on Nous credits, gpt-live-1.1 on an OpenAI key; a set model
                                #   (gpt-live-1.2 | gpt-live-1.1 | gpt-live-1, deprecated) applies to both; a
                                #   ChatGPT sign-in always runs gpt-live-1.1-codex
    voice: cedar                # cedar, marin, quartz, ripple, vesper, willow, stone, gleam, meridian, …
    instructions: ""            # optional extra persona sentences (tone, pace, language)
  grok_live:
    auth: auto                  # auto (SuperGrok / X Premium+ sign-in first, then the API key) | subscription | api_key
    model: grok-voice-latest
    voice: ara                  # ara, eve, rex, sal, leo
    instructions: ""
  gemini_live:
    model: gemini-3.8-live      # any bidiGenerateContent model your key lists
    voice: Kore                 # Kore, Laomedeia, Puck, Charon, Aoede, …
    instructions: ""
    google_search: false        # let Gemini ground answers itself instead of asking Hermes
    turn_detection: balanced    # patient | balanced | snappy
  elevenlabs_live:
    model: eleven_realtime_v1_mini  # eleven_realtime_v1_mini (fastest) | eleven_realtime_v1_max (reasons first)
    voice: brian                # an ElevenLabs Realtime voice name
    instructions: ""
```

`auto` は、**話しかけているプロファイルで** キーが解決できる最初のエンジンを、GPT-Live、Grok Voice、Gemini Live の順にマウントし、どれも解決できない場合は連鎖モードにフォールバックします。有料アクセスのある Nous アカウントにサインインすると GPT-Live が使用可能になるため、ChatGPT へのサインインも OpenAI キーもない場合（またはそれらが通話を受けられない場合）、`auto` は Nous クレジットで GPT-Live をマウントします。これは、Nous へのサインインで Nous が音声認識と音声合成のデフォルトになるのと同じ仕組みです。ElevenLabs Realtime が `auto` で選ばれることはありません（多くのプロファイルは音声合成のためだけに ElevenLabs のキーを持っています）。明示的に選択してください。新規インストールのデフォルトは `auto` です。エンジンを一度も選んでいない既存の設定はアップグレード時に `chained` に固定されるため、求めていないのにライブ音声モデルの課金が始まることはありません。コンポーザーの音声メニューには、`auto` が選ぶエンジンを示しつつすべてのエンジンが一覧表示され、キーのないものはグレー表示になります。Settings → Voice → **Call Type** も同じ切り替えです。再設計された Desktop と Webapp では、**Call Type** の下の行に、通話ボタンが何を開始するかが表示されます。エンジンの **Set up** を選ぶと、通話の種類を変えずに、そのアカウント、モデル、音声、指示を確認できます。設定済みのエンジンは自動的に開き、音声設定を検索するとそのエンジンが開きます。キーがないまま明示的に選択されたエンジンは、通知とともに連鎖モードにフォールバックします。キーが存在しても、ベンダーがそれを受け付ける証明にはなりません: `auto` のエンジンがセッションを拒否した場合（キーの拒否、アクセス権のないアカウント、ベンダーの障害）、その通話はキーのある次のエンジン、その後に連鎖モードへと移り、どのエンジンをなぜ使ったかが 1 つの通知で示されます。明示的に選んだエンジンが入れ替えられることはありません: その失敗はベンダーの理由とともに報告されます。

Grok Voice、Gemini Live、ElevenLabs Realtime は、自分の xAI、Google、ElevenLabs のアカウントで動作します。GPT-Live は、自分の ChatGPT へのサインインまたは OpenAI キー、もしくは有料の Nous アカウントのクレジットで動作します（[Nous クレジットでの GPT-Live](#gpt-live-on-nous-credits)を参照）。連鎖ループは Nous だけでも動作します（Nous が管理する音声認識と音声合成）。音声メニューでは、認証情報のないエンジンに、そのベンダーのキーの位置で **Settings → Providers → API keys** を開く行が表示され、GPT-Live と Grok Voice にはサインインの行も表示されます。

#### サブスクリプションか API キーか [#subscription-or-api-key]

GPT-Live と Grok Voice は、コンシューマー向けサブスクリプションへのサインイン（GPT-Live は ChatGPT、Grok Voice は `hermes auth add xai-oauth` による SuperGrok / X Premium+）または自分の API キーのどちらかで動作します。エンジンごとに `voice.gpt_live.auth` と `voice.grok_live.auth` で選びます:

| `auth` | 使用するもの | 認証情報が通話を受けられない場合（拒否、利用枠の使い切り、キーの拒否、サーバーエラー、接続なし） |
|---|---|---|
| `auto`（デフォルト） | まずサインイン、次に API キー。GPT-Live では最後に有料の Nous アカウント | 通話は次の認証情報に移り（API キーは分単位の課金。GPT-Live ではその次に Nous クレジットで、秒単位の課金）、その旨が通知されます |
| `subscription` | サインインのみ | 通話は開始されません。通知に **Use <vendor> API key** が表示され、エンジンを `api_key` に切り替えられます |
| `api_key` | API キーのみ（`voice.<engine>.api_key`、なければ環境変数/Keys ページのキー） | ベンダーのエラー |
| `nous`（GPT-Live のみ） | Nous クレジットのみ | ゲートウェイの理由（下記参照） |

`auth: auto`（デフォルト）の場合、GPT-Live はまず自分の認証情報、つまり ChatGPT へのサインイン、次に OpenAI キーで動作し、最後に Nous アカウント（有料アクセス）で動作します。前の認証情報が通話を受けられない場合（ChatGPT が拒否した、または音声利用枠を使い切った、OpenAI がキーを拒否した、またはクォータが尽きた、サーバーエラー、接続なし）、通話は両者の名前と理由を示す通知とともに次の認証情報に移ります。そのため、自分の認証情報が失敗した ChatGPT プランやキーのユーザーは、Nous クレジット（秒単位の課金）で話し続けられます。最後の認証情報である Nous も通話を受けられない場合、通話はゲートウェイの理由とともに失敗します。明示的な選択が移ることはありません: `auth: subscription`、`api_key`、`nous` は理由とともに失敗し、`api_key` で拒否された OpenAI キーは報告されるだけで、置き換えられることはありません。

デスクトップアプリの **Settings → Voice → Conversation** では、エンジンピッカーの下に、各ライブエンジンのサインインとキー（接続済みかどうか。**Sign in** ボタンと **Add API key** ボタン付き）、上記の選択肢、次の通話で使われる認証情報が表示されます。ステータスルートもエンジンごとに同じ内容（`auth`、`credentials.subscription`、`credentials.api_key`、`source`）を報告しますが、認証情報そのものが報告されることはありません。Gemini Live にサブスクリプションの選択肢はありません: Live API を対象とする Google のプランはないため（他のアプリでの Google AI プランは、テキストモデルのみの試験提供です）、常に Gemini API キーが必要です。ElevenLabs Realtime も同様に ElevenLabs API キーでのみ動作し、そのプランのクレジットに課金されます。

**Desktop と Hermes は一緒に更新してください。** 音声エンジン、エンジンごとのサインインとキーの行、`auth` の選択肢は、ローカルかリモートかを問わず、アプリが通信する Hermes バックエンドが提供します。アプリより古いバックエンドでは、エンジンピッカーの下にアカウントの行が表示されず、まだ知らないエンジン（ElevenLabs Realtime など）を開始できません。そのマシンで `hermes update` を実行してください。

仕組み: ベンダーのキーがマシンの外に出ることはありません。GPT-Live では、マシンがデスクトップの WebRTC オファーをセッションと交換します（`POST /api/audio/voice-live/session`）。Grok Voice、Gemini Live、ElevenLabs Realtime では、ペルソナと引き継ぎツール（`ask_hermes`、`steer_hermes`、`cancel_hermes`）を固定した短命のトークンを発行し、デスクトップがそのトークンでベンダーに接続します。トークンは音声ボタンにカーソルを合わせた時点で事前に取得されるため、通話はそれを待たずに始まります。各委譲は、開いているチャットでの通常のターンになります（バブルにはあなたが話した内容が表示されます。直近の音声でのやり取りは、システムプロンプトではなくターンごとの注記としてモデル入力に含まれるため、返答は読み上げやすい文章になります）。`steer_hermes` は、すでに実行中のターンの方向を変えます。音声は、引き継ぎの内容を短く言い直して受け答えし（「I'll grab the top three stories from Hacker News.」）、Hermes の作業中も会話を続けます: 雑談は自ら受け持ち、ちょっとした質問は、そのタスクを止めたり再開し直したりせずに Hermes に送られます（音声は受け答えするだけです）。GPT-Live の質問は実行中のタスクに注記として加わり、Grok Voice、Gemini Live、ElevenLabs Realtime はタスクの結果の直後に質問します。また、変更やキャンセルは声に出して確認します。ツールのアクティビティは控えめなコンテキストとして音声に渡されるため、尋ねれば何が起きているかを教えてくれます。誰も話さないままタスクが 12 秒続くと、そのコンテキストから短い進捗の一言が 1 回話され、その後は最大で 20 秒に 1 回、あなたが話している間を避けて話されます。回答は文単位でストリーミングされて返されますが、あなたの声に重なることはありません: あなたが話している間、または音声が今尋ねられたことに答えている間、残りの回答は静かになるのを待ちます（その間に新しいことを依頼した場合は破棄されます）。通話を切っても、委譲されたターンは止まりません: チャットで最後まで実行されます。ターンが、あなたに何かを尋ねるため（確認の質問）または許可を求めるため（コマンド、フォルダー、サイトの承認）に止まると、ライブか連鎖かを問わず、すべてのデスクトップのボイスチャットがそれを 1 回声に出して尋ね（「Which table should I book? Your options: 1, 7 pm; 2, 8 pm.」 / 「Hermes wants to run …. Should it go ahead? Say yes or no.」）、あなたの次の言葉がその答えになります: 名前や位置による選択（「the second one」、「option 3」、「the last」）、または承認に対する「yes / go ahead」や「no / don't」です。画面上のカードは通常どおり機能します。停止フレーズを話すと会話が終了します。

ChatGPT サブスクリプションでの GPT-Live: OpenAI キーがない場合、GPT-Live はプロファイルの ChatGPT へのサインイン（ChatGPT モデルが使うのと同じもの）を使い、`gpt-live-1.1-codex`（Codex アプリが送信する ID）として、ChatGPT 自身の音声通話エンドポイントを通じて動作します。音声メニューの「Sign in with ChatGPT」の行でそのサインインを開始できます。`auth: auto` の場合、OpenAI キーがあってもサインインが使われます。ChatGPT が通話を受けられないとき、つまり拒否した、プランの週次の音声利用枠を使い切った（ChatGPT は 429「Voice is unavailable until usage resets…」と応答します）、エラーになった、または到達できないときは、キーが（その次に、有料の Nous アカウントでは Nous クレジットが）引き継ぎます。このエンドポイントには独自の音声カタログ（`sol`、`arbor`、`breeze`、`cove`、`ember`、`juniper`、`maple`、`spruce`、`vale`）があります。`cedar` のような API 専用の `voice.gpt_live.voice` は省かれ、ChatGPT のデフォルトの音声が話します。OpenAI キーまたは Nous クレジットでの通話は、ChatGPT から引き継いだものも含めて、そのカタログの音声を `cedar` に置き換えます。保存された設定はそのまま残ります。ステータスルートは、使用中の認証情報を報告します（`source`: `voice.gpt_live.api_key`、`OpenAI API key`、`ChatGPT subscription`、または `Nous subscription`）。

#### Nous クレジットでの GPT-Live [#gpt-live-on-nous-credits]

有料アクセス（サブスクリプションまたは購入済みクレジット）のある Nous アカウントにサインインしている場合、GPT-Live は Nous ツールゲートウェイ（`tool-gateway.<your tool gateway domain>/api/passthrough/openai-live`）を通じて動作し、Nous クレジットに秒単位で課金されます。ChatGPT へのサインインや OpenAI キーは不要です。`voice_chat_mode: auto` と `voice.gpt_live.auth: auto`（どちらもデフォルト）の場合、ChatGPT へのサインインも OpenAI キーも持っていなければ、サインインするとすぐに通話ボタンが Nous 上の GPT-Live を開始するようになり、Settings → Voice には GPT-Live が *Ready: signed in to Nous* と表示されます。どちらかを持っている場合はそれらが先に使われ、受けられないときに Nous が通話を受けます。あなたの選択は維持されます: `chained`、別のエンジン、または `auth: subscription`/`api_key` に固定された設定が、サインインによって変更されることはありません。無料の Nous アカウントでは使用できず、通話ボタンはボイスチャット（Nous の音声認識と音声合成）のままです。セッションはキーで開くものと同じ API セッションで、`voice.gpt_live.model` が別のモデルを指定していない限り `gpt-live-1.2` を使います（`cedar` や `marin` などの API の音声、同じ `session.*` データチャンネルイベント、クライアントへの委譲）。Nous のログイン情報は、キーと同様にマシンに留まります。通話を切ると、マイクと音声が即座に停止し、セッションに終了が伝えられ、通話を開いた Nous のログインを使ってゲートウェイに 1 回だけ終了が要求されます（そのため、通話中に Nous アカウントを切り替えても終了できます）。ゲートウェイが確認しなかった終了要求はリトライされません: 閉じられていないセッションはゲートウェイ自身が約 5 分以内に精算するため、終了が届かなかった場合のコストは最大でも数分の課金です。期限切れの Nous ログインは、通話の開始時に更新されるものとして表示されます（ステータスがログインを更新することはありません）。通話時に更新され、アカウントに有料アクセスがないことが判明した場合は、その旨が表示されます。クレジットが続く限り固定のセッション上限はありませんが、OpenAI は 1 つのセッションを 2 時間で終了します。`gpt-live-1.2` はライブ動画も受け取れますが、Nous ゲートウェイはまだその課金に対応しておらず、動画を提示する通話を拒否します。Hermes の通話は音声のみです。

ゲートウェイが通話を拒否した場合、通知に理由が示されます: **402** は Nous クレジットの不足（チャージするか、OpenAI キーを追加してください）、**403** はアカウントに有料アクセスがないこと（無料アカウントでは使用できません）、**429** はアカウントで開いているライブ通話が多すぎることを表します。ステータスルートは、`credentials.nous`（有料の Nous アカウントで GPT-Live を実行できること）と、次の通話でそれが使われる場合は `source: "Nous subscription"` を報告しますが、トークンは報告しません。

これらのモードでサポートされないもの: 音声認識と音声合成用の、Nous が管理するオーディオプロキシ（Nous クレジットでの GPT-Live は独自のゲートウェイルートを使います）、CLI/TUI（`/voice` は連鎖ループのまま）、`tts` ツール（引き続き `tts.provider` を使います）。

### ボイスチャットモデル [#voice-chat-model]

音声によるターンは、入力するときとは別の（通常はより高速な）モデルで実行できます。`voice_chat` 補助スロットを、デスクトップの Settings → Models → Auxiliary models、`hermes model` → Auxiliary models、または config.yaml で設定します:

```yaml
auxiliary:
  voice_chat:
    provider: openrouter          # "auto" = the session's model (default)
    model: google/gemini-3-flash-preview   # empty with a provider = that provider's fast model
    reasoning_effort: none        # default: reasoning off on voice turns ("" = the session's)
```

音声ターンでは、スロットが `auto` のままでセッションのモデルが回答する場合も含めて、デフォルトで推論がオフになります: 熟考した返答よりも、素早い音声の返答のほうが重要だからです。推論をオフにできないモデル（gpt-6-astra、思考が必須の Claude、カタログで必須とされているルート）には、代わりに受け付けられる最低のレベルが使われます。また、実行時に無効化を拒否したルートは、次の音声ターンのために記憶されます。GPT-Live、Grok Voice、Gemini Live が Hermes にタスクを引き継ぐ場合、その委譲は、セッション自身のモデル（ボイスチャットモデルではありません）で同じ effort を使って実行されます。次に入力したターンでは、再びセッションの effort が送られます。

コスト: ネイティブの Anthropic では、思考の設定が異なる音声ターンと入力ターンは別々のメッセージキャッシュの名前空間を使うため、切り替えのたびに会話のプレフィックスが書き直されます。任意のレベルを設定するか、`""` を設定すると、音声ターンと委譲でセッションの思考設定を継承します（キャッシュの名前空間は 1 つになり、返答は遅くなります）。

これは、CLI と TUI のボイスモード、デスクトップの音声会話、メッセージングプラットフォームのボイスノートなど、すべての連鎖型の音声ターンに適用されます。音声ターンはフルツールセットを持ち、変わるのは回答するモデルだけです。次に入力したメッセージはセッションのモデルに戻り、ターン後のメモリとスキルのレビューも同様です。使用量は `voice_chat` タスクとして記録されるため、セッションは選択したモデルを自身のモデルとして保持します。

音声モデルが圧縮を強制することはありません: 会話がすでにそのコンテキストウィンドウより大きい場合、そのターンはセッションのモデルで実行され、一度だけその旨の通知が表示されます。ライブ音声エンジンはこのスロットを無視します。そこでは音声レイヤー自体がすでに高速なモデルであり、実際の作業はセッションのモデルに委譲されるためです。

### 割り込み（バージイン）

エージェントのターン中、いつでも割り込めます — マイクは話し終えた瞬間から返答の再生が完全に終わるまで有効なままです（全二重）:

- **考え中に割り込む** — 連続ボイスモードでは、LLM の生成中（音声が再生される前）に話すと進行中のターンが中断され、割り込んだ発話が次のメッセージになります。実行中のターンに対して入力するのと同じです。
- **話をさえぎる** — エージェントの返答の再生中に話すと、話し始めた瞬間に再生が止まり、話した内容が送信されます。検出器はターン開始時の *静かな室内* に対してノイズフロアを調整するため（再生音そのものに対しては調整しません）、スピーカーからの音漏れで聞こえなくなることはなく、通常の発話で確実にトリガーされます。
- **入力するか録音キーを押す** — 新しいメッセージを送信するか、プッシュトゥトークのキーを押すと、すべてのサーフェスで即座に再生が止まります。
- **「stop」と話す** — 停止フレーズは両方のフェーズで機能します: 生成中はターンを中断し、かつボイスチャットを終了します。再生中は音声を止めてチャットを終了します。

調整（config.yaml）: `voice.barge_in: false` で無効になります。`voice.barge_in_threshold_multiplier`（デフォルト `3.0`）は、静かな室内のフロアに対する発話トリガーの倍率で、低いほど感度が上がります。デスクトップアプリは再生フェーズのトリガーにもこの倍率を適用するため、返答に割り込めない静かな Bluetooth ヘッドセットでは、例えば `1.5` を使えます。`voice.barge_in_grace_seconds`（デフォルト `0.5`）は、再生開始直後のトリガーを抑制します。`HERMES_VOICE_DEBUG=1` を設定すると、ライブ調整用にブロックごとの VAD 診断情報（調整されたフロア、RMS、トリガーの判定）が stderr にストリーミングされます。

エージェントは割り込まれたことを **認識** します: 次のメッセージには、音声での返答が途中で切られたことをモデルに伝える短い注記が含まれるため、気づかないままでいるのではなく、自然に反応したり（「失礼な！」）、中断したところから続けたりできます。

### ハルシネーションフィルター

Whisper は無音や背景ノイズから幻のテキスト（"Thank you for watching"、"Subscribe" など）を生成することがあります。エージェントは、複数言語にわたる 26 種類の既知のハルシネーションフレーズのセットと、繰り返しのバリエーションを捕捉する正規表現パターンを使ってこれらをフィルタリングします。

---

## ゲートウェイのボイス返信（Telegram & Discord）

メッセージングボットをまだセットアップしていない場合は、プラットフォーム別のガイドを参照してください:
- [Telegram セットアップガイド](../messaging/telegram.md)
- [Discord セットアップガイド](../messaging/discord.md)

メッセージングプラットフォームに接続するためにゲートウェイを起動します:

```bash
hermes gateway        # Start the gateway (connects to configured platforms)
hermes gateway setup  # Interactive setup wizard for first-time configuration
```

### Discord: チャンネル vs DM

ボットは Discord で 2 つのインタラクションモードをサポートします:

| モード | 話し方 | メンション必須 | セットアップ |
|------|------------|-----------------|-------|
| **ダイレクトメッセージ（DM）** | ボットのプロフィールを開く → 「メッセージ」 | 不要 | すぐに動作 |
| **サーバーチャンネル** | ボットがいるテキストチャンネルに入力 | 必要（`@botname`） | ボットをサーバーに招待する必要あり |

**DM（個人利用に推奨）:** ボットとの DM を開いて入力するだけ — @メンションは不要です。ボイス返信とすべてのコマンドはチャンネルと同様に動作します。

**サーバーチャンネル:** ボットは @メンションされたときのみ応答します（例: `@hermesbyt4 hello`）。メンションのポップアップでは、同名のロールではなく **ボットユーザー** を選択してください。

:::tip
サーバーチャンネルでメンション必須を無効化するには、`~/.hermes/.env` に追加します:
```bash
DISCORD_REQUIRE_MENTION=false
```
または、特定のチャンネルをフリーレスポンス（メンション不要）に設定します:
```bash
DISCORD_FREE_RESPONSE_CHANNELS=123456789,987654321
```
:::

### コマンド

これらは Telegram と Discord（DM とテキストチャンネル）の両方で動作します:

```
/voice          Toggle voice mode on/off
/voice on       Voice replies only when you send a voice message
/voice tts      Voice replies for ALL messages
/voice off      Disable voice replies
/voice status   Show current setting
```

### モード

| モード | コマンド | 動作 |
|------|---------|----------|
| `off` | `/voice off` | テキストのみ（デフォルト） |
| `voice_only` | `/voice on` | ボイスメッセージを送信したときのみ返答を話す |
| `all` | `/voice tts` | すべてのメッセージに返答を話す |

ボイスモードの設定はゲートウェイの再起動をまたいで保持されます。

### プラットフォーム別の配信

| プラットフォーム | フォーマット | 備考 |
|----------|--------|-------|
| **Telegram** | ボイスバブル（Opus/OGG） | チャット内でインライン再生。必要に応じて ffmpeg が MP3 → Opus に変換 |
| **Discord** | ネイティブボイスバブル（Opus/OGG） | ユーザーのボイスメッセージのようにインライン再生。ボイスバブル API が失敗した場合はファイル添付にフォールバック |

---

## Discord ボイスチャンネル

最も没入感のある音声機能: ボットが Discord のボイスチャンネルに参加し、ユーザーの発話を聞き取り、その発話を文字起こしし、エージェントで処理し、ボイスチャンネルで返答を話します。

### セットアップ

#### 1. Discord ボットの権限

テキスト用に Discord ボットをすでにセットアップしている場合（[Discord セットアップガイド](../messaging/discord.md)を参照）、音声権限を追加する必要があります。

[Discord Developer Portal](https://discord.com/developers/applications) → あなたのアプリケーション → **Installation** → **Default Install Settings** → **Guild Install** に移動します:

**既存のテキスト権限に以下の権限を追加します:**

| 権限 | 目的 | 必須 |
|-----------|---------|----------|
| **Connect** | ボイスチャンネルに参加 | はい |
| **Speak** | ボイスチャンネルで TTS 音声を再生 | はい |
| **Use Voice Activity** | ユーザーの発話を検出 | 推奨 |

**更新後の権限整数:**

| レベル | 整数 | 含まれる内容 |
|-------|---------|----------------|
| テキストのみ | `309237763136` | チャンネル表示、メッセージ送信、履歴読み取り、埋め込み、添付、スレッド、リアクション、公開スレッドの作成 |
| テキスト + 音声 | `309240908864` | 上記すべて + Connect、Speak |

更新後の権限 URL で **ボットを再招待** します:

```
https://discord.com/oauth2/authorize?client_id=YOUR_APP_ID&scope=bot+applications.commands&permissions=309240908864
```

`YOUR_APP_ID` を Developer Portal のアプリケーション ID に置き換えてください。

:::warning
ボットがすでに参加しているサーバーに再招待しても、ボットを削除せずに権限が更新されます。データや設定が失われることはありません。
:::

#### 2. 特権ゲートウェイインテント

[Developer Portal](https://discord.com/developers/applications) → あなたのアプリケーション → **Bot** → **Privileged Gateway Intents** で、3 つすべてを有効にします:

| インテント | 目的 |
|--------|---------|
| **Presence Intent** | ユーザーのオンライン/オフラインステータスを検出 |
| **Server Members Intent** | `DISCORD_ALLOWED_USERS` のユーザー名を数値 ID に解決（条件付き） |
| **Message Content Intent** | チャンネルのテキストメッセージ内容を読み取り |

**Message Content Intent** は必須です。**Server Members Intent** は `DISCORD_ALLOWED_USERS` リストでユーザー名を使う場合にのみ必要です — 数値ユーザー ID を使う場合はオフのままで構いません。ボイスチャンネルの SSRC → user_id マッピングは、音声 websocket 上の Discord の SPEAKING オペコードから得られるため、Server Members Intent は **不要** です。

#### 3. Opus コーデック

ゲートウェイを実行するマシンに Opus コーデックライブラリがインストールされている必要があります:

```bash
# macOS (Homebrew)
brew install opus

# Ubuntu/Debian
sudo apt install libopus0
```

ボットは以下からコーデックを自動的にロードします:
- **macOS:** `/opt/homebrew/lib/libopus.dylib`
- **Linux:** `libopus.so.0`

#### 4. 環境変数

```bash
# ~/.hermes/.env

# Discord bot (already configured for text)
DISCORD_BOT_TOKEN=your-bot-token
DISCORD_ALLOWED_USERS=your-user-id

# The local engine comes with Hermes; no STT API key is needed.
# GROQ_API_KEY=your-key            # Alternative: cloud-based, fast, free tier

# TTS — optional. Edge TTS and NeuTTS need no key.
# ELEVENLABS_API_KEY=***      # Premium quality
# VOICE_TOOLS_OPENAI_KEY=***  # OpenAI TTS / Whisper
```

### ゲートウェイの起動

```bash
hermes gateway        # Start with existing configuration
```

ボットは数秒以内に Discord でオンラインになるはずです。

### コマンド

ボットがいる Discord のテキストチャンネルで以下を使います:

```
/voice join      Bot joins your current voice channel
/voice channel   Alias for /voice join
/voice leave     Bot disconnects from voice channel
/voice status    Show voice mode and connected channel
```

:::info
`/voice join` を実行する前に、自分がボイスチャンネルに入っている必要があります。ボットはあなたがいるのと同じ VC に参加します。
:::

### 仕組み

ボットがボイスチャンネルに参加すると、次のことを行います:

1. 各ユーザーのオーディオストリームを個別に **聞き取る**
2. **無音を検出** — 少なくとも 0.5 秒の発話の後、1.5 秒の無音で処理がトリガーされる
3. Whisper STT（ローカル、Groq、または OpenAI）で音声を **文字起こし** する
4. エージェントパイプライン全体（セッション、ツール、メモリ）で **処理** する
5. TTS でボイスチャンネルに返答を **話す**

### ボイスチャンネルでの Grok Voice [#grok-voice-in-voice-channels]

`voice.grok_live.discord: true` を設定すると、`/voice join` は、録音 → STT → エージェント → TTS のループの代わりに Grok Voice を通話に参加させます: Grok Voice はチャンネルで会話し、実際の作業は紐付けられたテキストチャンネルのセッションのターンとして Hermes に引き継ぎ、その後 Hermes の回答を話します。参加時の返信には動作しているパイプラインの名前が示され、Grok Voice を完全に失った通話は、テキストチャンネルへの注記とともに従来の文字起こしにフォールバックします。

```yaml
voice:
  grok_live:
    discord: true
    require_wake_name: auto      # auto: with 2+ people in the call, start or end with a wake name
    wake_names: []               # extra names; the bot's own name and "Hermes" always count
    discord_text_mirror: false   # true: also post Hermes' answers to the text channel
```

チャンネルに 2 人以上いる場合、作業を開始できるのはウェイク名で始まるか終わる発話（「Hermes, check the build」）だけなので、周囲の会話で作業が始まることはありません。引き継ぎはデフォルトで音声のみです（テキストチャンネルに `[Voice]` のエコーやツール進捗のバブルは表示されません）。どちらの場合も、セッション履歴には全文が残ります。この音声には、通話のために自動的にインストールされるボイスミキサーと、ゲートウェイホスト上の xAI の認証情報が必要です。

### テキストチャンネル連携

ボットがボイスチャンネルにいるとき:

- 文字起こしがテキストチャンネルに表示されます: `[Voice] @user: あなたが話した内容`
- エージェントの応答はチャンネルにテキストとして送信され、かつ VC で読み上げられます
- テキストチャンネルは `/voice join` が実行されたチャンネルです
- 別のテキストチャンネルから `/voice join` を実行すると、バインドがそちらに移ります。移動前に取得された発話は、文字起こし中かまだ終わっていないかにかかわらず破棄され、新しいチャンネルには投稿されません

### エコー防止

ボットは TTS 返答を再生している間、オーディオリスナーを自動的に一時停止し、自分自身の出力を聞き取って再処理することを防ぎます。

### アクセス制御

`DISCORD_ALLOWED_USERS` または `DISCORD_ALLOWED_ROLES` で許可されたユーザーのみが音声でやり取りできます。ロールは、話者が話すたびにチェックされます。それ以外のユーザーの音声は静かに無視されます。

```bash
# ~/.hermes/.env
DISCORD_ALLOWED_USERS=284102345871466496
```

---

## 設定リファレンス

### config.yaml

```yaml
# Voice recording (CLI). A Desktop take is transcribed in one piece of up to 25 MB, about two hours of speech.
voice:
  record_key: "ctrl+b"            # Key to start/stop recording
  max_recording_seconds: 120       # Maximum recording length (CLI, TUI, Desktop); 0 = no limit
  auto_tts: false                  # Enable automatic spoken replies in gateway chats
  auto_tts_mode: "all"             # "all" (legacy default) | "voice_only"
  concise_responses: true          # Brief, speakable replies when the reply is heard (CLI, TUI, Desktop, messaging)
  instructions: ""                 # Your own words for every voice conversation (spoken turns + every live engine)
  beep_enabled: true               # Play record start/stop beeps
  beep_volume: 0.3                 # Beep loudness, 0.0-1.0 (also the thinking sound's)
  thinking_sound: true             # Soft bubble sound while the agent works
  silence_threshold: 200           # RMS level (0-32767) below which counts as silence
  silence_duration: 3.0            # Seconds of silence before auto-stop
  streaming_stt: "auto"            # Desktop Voice Chat live STT: auto | on (also dictation) | off
  endpoint_ms: 600                 # Desktop Voice Chat hold once the live transcript reads finished
  endpoint_max_ms: 1400            # ...and while it trails off ("and", "um")
  stop_phrases: ["stop"]           # Saying one of these and nothing else ends the voice chat; [] disables

# Speech-to-Text
stt:
  enabled: true                     # set to false to skip auto-transcription —
                                    # the gateway still caches the audio file and
                                    # passes its path to the agent as part of the
                                    # inbound message, useful for custom pipelines
                                    # (diarization, alignment, archival, etc.).
                                    # When enabled, the agent gets the quoted
                                    # transcript followed by a
                                    # "[User sent audio: <path>]" line, so the
                                    # recording stays reachable after STT succeeds
  provider: "local"                  # "local" (free) | "groq" | "openai" | "mistral" | "xai" | "elevenlabs" | "deepinfra" | "gemini"; unset = autodetect
  language: "en"                     # global hint for every provider; set "" to auto-detect
  local:
    model: "tinyasr"                 # tinyasr, or a Whisper size: tiny, base, small, medium, large-v3, turbo
    language: ""                     # optional ISO-639-1 hint; blank = detected per clip (Whisper: stt.language)
  groq:
    language: ""                     # optional ISO-639-1 hint; blank = stt.language, then HERMES_LOCAL_STT_LANGUAGE, then auto-detect
  elevenlabs:
    model_id: "scribe_v2"            # scribe_v2 | scribe_v1
    language_code: ""                # ISO-639-3 hint ("eng", "spa"); blank = stt.language
    tag_audio_events: false          # mark (laughter), (applause) ... in the transcript
    diarize: false                   # label who is speaking
  # model: "whisper-1"              # Legacy: used when provider is not set

# Text-to-Speech
tts:
  provider: "edge"                 # "edge" (free) | "elevenlabs" | "openai" | "neutts" | "minimax" | "mistral" | "gemini" | "xai" | "deepinfra" | "kittentts" | "piper"
  edge:
    voice: "en-US-AriaNeural"      # 322 voices, 74 languages
  elevenlabs:
    voice_id: "pNInz6obpgDQGcFmaJgB"    # Adam
    model_id: "eleven_multilingual_v2"   # or eleven_v3, eleven_flash_v2_5, ... (Desktop Settings → Voice accepts any model id)
  openai:
    model: "gpt-4o-mini-tts"
    voice: ""                      # unset: marin (gpt-*-tts on OpenAI / Nous), alloy (tts-1, custom base_url)
    instructions: "Speak warmly and conversationally, at a natural, relaxed pace."  # gpt-*-tts models only
    base_url: "https://api.openai.com/v1"  # optional: override for self-hosted or OpenAI-compatible endpoints
    # The `text_to_speech` tool accepts an optional per-call `instructions`
    # argument (tone, emotion, pacing, accent, whispering) that is forwarded
    # to `gpt-4o-mini-tts` and to OpenAI-compatible voice-design servers
    # (e.g. Qwen3-TTS-VoiceDesign via oMLX). See OpenAI's voice-design guide:
    # https://platform.openai.com/docs/guides/text-to-speech
  neutts:
    ref_audio: ''
    ref_text: ''
    model: neuphonic/neutts-air-q4-gguf
    device: cpu
  deepinfra:
    model: ""                      # blank = the first text-to-speech model DeepInfra lists
    voice: "default"
```

プロバイダーの言語設定が空の場合は、環境変数を参照する前にグローバルの `stt.language` の値（デフォルト `"en"`）を継承します。自動検出の条件とコマンドバックエンドの制限については、[STT の言語解決](../configuration.mdx#speech-to-text-stt)を参照してください。

### 環境変数

```bash
# Speech-to-Text providers (local needs no key)
# The local engine comes with Hermes; no STT API key is needed.
GROQ_API_KEY=...                    # Groq Whisper (fast, free tier)
VOICE_TOOLS_OPENAI_KEY=...         # OpenAI Whisper (paid)

# STT advanced overrides (optional)
STT_GROQ_MODEL=whisper-large-v3-turbo    # Override default Groq STT model
STT_OPENAI_MODEL=whisper-1               # Override default OpenAI STT model
GROQ_BASE_URL=https://api.groq.com/openai/v1     # Custom Groq endpoint
STT_OPENAI_BASE_URL=https://api.openai.com/v1    # Custom OpenAI STT endpoint

# Text-to-Speech providers (Edge TTS and NeuTTS need no key)
ELEVENLABS_API_KEY=***             # ElevenLabs (premium quality)
# VOICE_TOOLS_OPENAI_KEY above also enables OpenAI TTS

# Discord voice channel
DISCORD_BOT_TOKEN=...
DISCORD_ALLOWED_USERS=...
```

### STT プロバイダー比較

| プロバイダー | モデル | 速度 | 品質 | コスト | API キー |
|----------|-------|-------|---------|------|---------|
| **Local** | `base` | 高速（CPU/GPU に依存） | 良好 | 無料 | 不要 |
| **Local** | `small` | 中程度 | より良い | 無料 | 不要 |
| **Local** | `large-v3` | 低速 | 最良 | 無料 | 不要 |
| **Groq** | `whisper-large-v3-turbo` | 非常に高速（約 0.5 秒） | 良好 | 無料枠 | 必要 |
| **Groq** | `whisper-large-v3` | 高速（約 1 秒） | より良い | 無料枠 | 必要 |
| **OpenAI** | `whisper-1` | 高速（約 1 秒） | 良好 | 有料 | 必要 |
| **OpenAI** | `gpt-4o-transcribe` | 中程度（約 2 秒） | 最良 | 有料 | 必要 |
| **OpenAI** | `gpt-transcribe` | 高速 | 最良 | 有料（$0.0045/分） | 必要 |
| **Mistral** | `voxtral-mini-latest` | 高速 | 良好 | 有料 | 必要 |
| **xAI** | `grok-voice-transcribe-2.0` | 高速 | 最良 | 有料（バッチで $0.10/時間） | 必要 |

プロバイダーの優先順位（自動フォールバック）: **local** > **groq** > **openai**

### 長時間の録音とアップロードの制限 [#long-recordings-and-upload-limits]

クラウドプロバイダーは 1 回のリクエストに上限を設けています: OpenAI と Groq は 25 MB、Mistral は 500 MB（60 分）、xAI は 500 MB、Gemini は 70 MB、ElevenLabs は 5 GB 弱まで受け付けます。一部の OpenAI モデルには、リクエストあたりの実質的な長さの制限もあります: `gpt-4o-transcribe` と `gpt-4o-mini-transcribe` は約 7.5 分（出力の上限が 2,000 トークンのため）、`whisper-1` は 10 分（各リクエストがデフォルトの 60 秒のタイムアウト内に終わるようにするため）です。ボイスノート、音声の添付ファイル、ボイスモードの録音がアクティブなプロバイダーの制限を超えている場合、Hermes はまずコンパクトな 16 kHz モノラル AAC に再エンコードし、ほとんどの録音を 1 回のリクエストに収めます。それでも大きすぎる場合は、Hermes が無音の箇所で分割し、各部分を順番に文字起こししてテキストを結合します。ローカルプロバイダーにはアップロードの制限がなく、分割されることはありません。どちらのステップにも ffmpeg が必要です。

### TTS プロバイダー比較

| プロバイダー | 品質 | コスト | レイテンシ | キー必須 |
|----------|---------|------|---------|-------------|
| **Edge TTS** | 良好 | 無料 | 約 1 秒 | 不要 |
| **ElevenLabs** | 非常に良い | 有料 | 約 2 秒 | 必要 |
| **OpenAI TTS** | 良好 | 有料 | 約 1.5 秒 | 必要 |
| **NeuTTS** | 良好 | 無料 | CPU/GPU に依存 | 不要 |

NeuTTS は上記の `tts.neutts` 設定ブロックを使用します。

`openai` では、`text_to_speech` ツールがオプションの `instructions` 引数を受け付け、`gpt-4o-mini-tts` の voice-design 機能（口調、感情、ペース、アクセント、ささやき声）を利用できます。同じフィールドは、`tts.openai.base_url` で指定した OpenAI 互換の voice-design サーバー（例: oMLX 経由の Qwen3-TTS-VoiceDesign）にもルーティングされます。

---

## トラブルシューティング

### 「No audio device found」（CLI）

PortAudio がインストールされていません:

```bash
brew install portaudio    # macOS
sudo apt install portaudio19-dev  # Ubuntu
```

Linux デスクトップ上の Docker 内で Hermes を実行している場合、コンテナはホストのオーディオソケットにもアクセスする必要があります。PulseAudio/PipeWire 互換のセットアップについては、[Docker オーディオブリッジ](../docker.md#optional-linux-desktop-audio-bridge)の注記を参照してください。

### Discord サーバーチャンネルでボットが応答しない

ボットはサーバーチャンネルでデフォルトで @メンションを必要とします。以下を確認してください:

1. `@` を入力し、同名の **ロール** ではなく **ボットユーザー**（#ディスクリミネーター付き）を選択する
2. または代わりに DM を使う — メンションは不要
3. または `~/.hermes/.env` で `DISCORD_REQUIRE_MENTION=false` を設定する

### ボットが VC に参加するが私の声を聞き取らない

- あなたの Discord ユーザー ID が `DISCORD_ALLOWED_USERS` に含まれているか確認する
- Discord でミュートになっていないか確認する
- ボットはオーディオをマッピングする前に Discord からの SPEAKING イベントを必要とします — 参加後数秒以内に話し始めてください

### ボットが私の声を聞き取るが応答しない

- STT が利用可能か確認する: `hermes tools` → Speech-to-Text を実行する（ローカルはキー不要）か、`GROQ_API_KEY` / `VOICE_TOOLS_OPENAI_KEY` を設定する
- LLM モデルが設定され、アクセス可能か確認する
- ゲートウェイログを確認する: `tail -f ~/.hermes/logs/gateway.log`

### ボットがテキストでは応答するがボイスチャンネルでは応答しない

- TTS プロバイダーが失敗している可能性があります — API キーとクォータを確認する
- Edge TTS（無料、キー不要）がデフォルトのフォールバックです
- TTS エラーがないかログを確認する

### Whisper がでたらめなテキストを返す

ハルシネーションフィルターがほとんどのケースを自動的に捕捉します。それでも幻の文字起こしが発生する場合:

- より静かな環境を使う
- 設定の `silence_threshold` を調整する（高いほど感度が下がる）
- 別の STT モデルを試す
