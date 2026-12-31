
import { REASONING_EFFORTS } from '@hermes/shared'

import {
  Box,
  Brain,
  Globe,
  type IconComponent,
  Lock,
  MessageCircle,
  Mic,
  Monitor,
  Moon,
  Palette,
  Sun,
  Wrench
} from '@/lib/icons'
import type { ThemeMode } from '@/themes/context'

// Single source of truth for built-in personality names lives in
// lib/personalities (mirrors hermes_cli/personality.py BUILTIN_PERSONALITIES).
export { BUILTIN_PERSONALITIES } from '@/lib/personalities'

import { defineFieldCopy } from './field-copy'
import type { DesktopConfigSection } from './types'

// Provider group definitions used to fold raw env-var names like
// ``XAI_API_KEY`` into a single "xAI" card with a friendly label, short
// description, and signup URL. Membership is determined by longest
// prefix match (see ``providerGroup`` in helpers.ts) so more specific
// prefixes (``MINIMAX_CN_``) correctly beat their general parents
// (``MINIMAX_``). New providers should be added here so they get their
// own card in Settings → Keys instead of being lumped into "Other".
interface ProviderPrefix {
  prefix: string
  name: string
  /** Optional one-line tagline shown beneath the group name. */
  description?: string
  /** Optional canonical signup/console URL surfaced from the card header. */
  docsUrl?: string
  /** Lower numbers float to the top of the providers list. */
  priority: number
}

export const EMPTY_SELECT_VALUE = '__hermes_empty__'
export const CONTROL_TEXT = 'text-xs'

export const PROVIDER_GROUPS: ProviderPrefix[] = [
  {
    prefix: 'NOUS_',
    name: 'Nous Portal',
    description: 'Hosted Hermes & Nous-trained models',
    docsUrl: 'https://portal.nousresearch.com',
    priority: 0
  },
  {
    prefix: 'FIREWORKS_',
    name: 'Fireworks AI',
    description: 'OpenAI-compatible direct model API',
    docsUrl: 'https://app.fireworks.ai/settings/users/api-keys',
    // Slot #2 — mirrors CANONICAL_PROVIDERS (after Nous, ahead of OpenRouter).
    // Same numeric priority as OpenRouter; name sort puts Fireworks first.
    priority: 1
  },
  {
    prefix: 'OPENROUTER_',
    name: 'OpenRouter',
    description: 'Aggregator for hundreds of frontier models',
    docsUrl: 'https://openrouter.ai/keys',
    priority: 1
  },
  {
    prefix: 'ANTHROPIC_',
    name: 'Anthropic',
    description: 'Claude API access (Sonnet, Opus, Haiku)',
    docsUrl: 'https://console.anthropic.com/settings/keys',
    priority: 2
  },
  {
    prefix: 'XAI_',
    name: 'xAI',
    description: 'Grok models (use OAuth for SuperGrok / Premium+)',
    docsUrl: 'https://console.x.ai/',
    priority: 3
  },
  {
    prefix: 'GOOGLE_',
    name: 'Gemini',
    description: 'Google AI Studio (Gemini 1.5 / 2.0 / 2.5)',
    docsUrl: 'https://aistudio.google.com/app/apikey',
    priority: 4
  },
  { prefix: 'GEMINI_', name: 'Gemini', priority: 4 },
  {
    prefix: 'DEEPSEEK_',
    name: 'DeepSeek',
    description: 'Direct DeepSeek API (V3.x, R1)',
    docsUrl: 'https://platform.deepseek.com/api_keys',
    priority: 5
  },
  {
    prefix: 'DASHSCOPE_',
    name: 'DashScope (Qwen)',
    description: 'Alibaba Cloud DashScope — Qwen and multi-vendor models',
    docsUrl: 'https://modelstudio.console.alibabacloud.com/',
    priority: 6
  },
  { prefix: 'HERMES_QWEN_', name: 'DashScope (Qwen)', priority: 6 },
  {
    prefix: 'GLM_',
    name: 'GLM / Z.AI',
    description: 'Zhipu GLM-4.6 and Z.AI hosted endpoints',
    docsUrl: 'https://z.ai/',
    priority: 7
  },
  { prefix: 'ZAI_', name: 'GLM / Z.AI', priority: 7 },
  { prefix: 'Z_AI_', name: 'GLM / Z.AI', priority: 7 },
  {
    prefix: 'KIMI_',
    name: 'Kimi / Moonshot',
    description: 'Moonshot Kimi K2 / coding endpoints',
    docsUrl: 'https://platform.moonshot.cn/',
    priority: 8
  },
  {
    prefix: 'KIMI_CN_',
    name: 'Kimi (China)',
    description: 'Moonshot China endpoint',
    docsUrl: 'https://platform.moonshot.cn/',
    priority: 9
  },
  {
    prefix: 'MINIMAX_',
    name: 'MiniMax',
    description: 'MiniMax-M2 and Hailuo international endpoints',
    docsUrl: 'https://www.minimax.io/',
    priority: 10
  },
  {
    prefix: 'MINIMAX_CN_',
    name: 'MiniMax (China)',
    description: 'MiniMax mainland China endpoint',
    docsUrl: 'https://www.minimaxi.com/',
    priority: 11
  },
  {
    prefix: 'HF_',
    name: 'Hugging Face',
    description: 'Inference Providers — 20+ open models via router.huggingface.co',
    docsUrl: 'https://huggingface.co/settings/tokens',
    priority: 12
  },
  {
    prefix: 'OPENCODE_ZEN_',
    name: 'OpenCode Zen',
    description: 'Pay-as-you-go access to curated coding models',
    docsUrl: 'https://opencode.ai/auth',
    priority: 13
  },
  {
    prefix: 'OPENCODE_GO_',
    name: 'OpenCode Go',
    description: '$10/month subscription for open coding models',
    docsUrl: 'https://opencode.ai/auth',
    priority: 14
  },
  {
    prefix: 'NVIDIA_',
    name: 'NVIDIA NIM',
    description: 'build.nvidia.com or your own local NIM endpoint',
    docsUrl: 'https://build.nvidia.com/',
    priority: 15
  },
  {
    prefix: 'OLLAMA_',
    name: 'Ollama Cloud',
    description: 'Cloud-hosted open models from ollama.com',
    docsUrl: 'https://ollama.com/settings',
    priority: 16
  },
  {
    prefix: 'LM_',
    name: 'LM Studio',
    description: 'Local LM Studio server (OpenAI-compatible)',
    docsUrl: 'https://lmstudio.ai/docs/local-server',
    priority: 17
  },
  {
    prefix: 'STEPFUN_',
    name: 'StepFun',
    description: 'StepFun Step Plan coding models',
    docsUrl: 'https://platform.stepfun.com/',
    priority: 18
  },
  {
    prefix: 'XIAOMI_',
    name: 'Xiaomi MiMo',
    description: 'MiMo-V2.5 and Xiaomi proprietary models',
    docsUrl: 'https://platform.xiaomimimo.com',
    priority: 19
  },
  {
    prefix: 'ARCEEAI_',
    name: 'Arcee AI',
    description: 'Arcee-hosted small + medium models',
    docsUrl: 'https://chat.arcee.ai/',
    priority: 20
  },
  { prefix: 'ARCEE_', name: 'Arcee AI', priority: 20 },
  {
    prefix: 'GMI_',
    name: 'GMI Cloud',
    description: 'GMI Cloud GPU + model serving',
    docsUrl: 'https://www.gmicloud.ai/',
    priority: 21
  },
  {
    prefix: 'AZURE_FOUNDRY_',
    name: 'Azure Foundry',
    description: 'Azure AI Foundry custom endpoints (OpenAI / Anthropic-compatible)',
    docsUrl: 'https://ai.azure.com/',
    priority: 22
  },
  {
    prefix: 'AWS_',
    name: 'AWS Bedrock',
    description: 'Authenticate via AWS profile + region',
    docsUrl: 'https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-regions.html',
    priority: 23
  }
]

// Prebuilt Gemini voices shared by Gemini TTS and Gemini Live voice chat.
const GEMINI_VOICES = [
  'Zephyr',
  'Puck',
  'Charon',
  'Kore',
  'Fenrir',
  'Leda',
  'Orus',
  'Aoede',
  'Callirrhoe',
  'Autonoe',
  'Enceladus',
  'Iapetus',
  'Umbriel',
  'Algieba',
  'Despina',
  'Erinome',
  'Algenib',
  'Rasalgethi',
  'Laomedeia',
  'Achernar',
  'Alnilam',
  'Schedar',
  'Gacrux',
  'Pulcherrima',
  'Achird',
  'Zubenelgenubi',
  'Vindemiatrix',
  'Sadachbia',
  'Sadaltager',
  'Sulafat'
]

// Schema-side select overrides for desktop-relevant enum fields whose
// backend schema only declares a string type.
export const ENUM_OPTIONS: Record<string, string[]> = {
  'agent.image_input_mode': ['auto', 'native', 'text'],
  'approvals.mode': ['manual', 'smart', 'off'],
  'code_execution.mode': ['project', 'strict'],
  // '' = inherit the agent's own effort; the rest is the shared scale. No model is known here, so
  // GPT-6.3 Astra's `persistent` mode is not offered (a saved one is kept by `enumOptionsFor`).
  'delegation.reasoning_effort': ['', ...REASONING_EFFORTS.filter(effort => effort !== 'persistent')],
  // NOTE: memory.provider is intentionally NOT listed here. Its options are
  // discovery-driven and served by the backend config schema (merged
  // per-request in web_server._schema_with_dynamic_provider_options), so
  // config-field consumes schema.options directly — a static list here would
  // shadow that and hide user-installed/pip providers (#49513).
  // terminal.backend is NOT listed either: the backend schema serves the built-ins plus every
  // installed plugin backend, and a static list here offered `singularity` (a catalog plugin) on
  // machines without it. host-gated-config-field.tsx dims the ones its probes say cannot run.
  'stt.elevenlabs.model_id': ['scribe_v2', 'scribe_v1'],
  'stt.local.model': ['tiny', 'base', 'small', 'medium', 'large-v3', 'turbo'],
  // Speech-to-text backends — kept in sync with BUILTIN_STT_PROVIDERS in
  // speech/transcription/settings.py (local_command is auto-detected, not picked).
  'stt.provider': ['local', 'groq', 'openai', 'nous', 'mistral', 'xai', 'elevenlabs', 'deepinfra', 'gemini'],
  // How the desktop voice conversation is wired — speech/voice/live.py owns the
  // full-duplex live branches (speech/voice/live_engines.py, delegating to Hermes).
  'voice.voice_chat_mode': ['auto', 'chained', 'gpt-live', 'grok-live', 'gemini-live', 'elevenlabs-live'],
  'voice.elevenlabs_live.model': ['eleven_realtime_v1_mini', 'eleven_realtime_v1_max'],
  'voice.gemini_live.model': [
    'gemini-3.8-live',
    'gemini-4-live',
    'gemini-3.1-flash-live-preview',
    'gemini-2.5-flash-native-audio-latest'
  ],
  // Mirrors speech/voice/live.py::GPT_LIVE_MODELS; empty = the route's own default.
  'voice.gpt_live.model': ['gpt-live-1.2', 'gpt-live-1.1', 'gpt-live-1'],
  'voice.grok_live.voice': ['eve', 'ara', 'rex', 'sal', 'leo'],
  'voice.gemini_live.voice': GEMINI_VOICES,
  'voice.gpt_live.voice': [
    'marin',
    'cedar',
    'quartz',
    'ripple',
    'vesper',
    'willow',
    'stone',
    'gleam',
    'meridian',
    'bossa',
    'tempo',
    'beacon',
    'delta',
    'cinder'
  ],
  // OpenAI TTS voices — the union across models (per the OpenAI TTS API
  // docs). Model-specific narrowing happens in enumOptionsFor():
  // tts-1 / tts-1-hd support 9 voices, gpt-realtime-* 10; gpt-4o-mini-tts supports all 13.
  // Free-input field — the list is suggestions, not a gate (FREE_INPUT_KEYS).
  'tts.openai.voice': [
    'alloy',
    'ash',
    'ballad',
    'cedar',
    'coral',
    'echo',
    'fable',
    'marin',
    'nova',
    'onyx',
    'sage',
    'shimmer',
    'verse'
  ],
  // Popular Edge neural voices (the full catalog is 400+ — free input).
  'tts.edge.voice': [
    'en-US-AriaNeural',
    'en-US-JennyNeural',
    'en-US-AndrewNeural',
    'en-US-BrianNeural',
    'en-US-GuyNeural',
    'en-GB-SoniaNeural'
  ],
  'tts.gemini.model': [
    'gemini-3.8-flash-tts',
    'gemini-3.8-flash-lite-tts',
    'gemini-2.5-flash-preview-tts',
    'gemini-2.5-pro-preview-tts'
  ],
  // Gemini TTS prebuilt voice set.
  'tts.gemini.voice': GEMINI_VOICES,
  'tts.xai.voice_id': ['eve'],
  'tts.minimax.model': ['speech-02-hd', 'speech-02-turbo'],
  'tts.mistral.model': ['voxtral-mini-tts-2603'],
  'tts.kittentts.model': [
    'KittenML/kitten-tts-nano-0.8-int8',
    'KittenML/kitten-tts-micro-0.8-int8',
    'KittenML/kitten-tts-mini-0.8-int8'
  ],
  'tts.kittentts.voice': ['Jasper'],
  'tts.piper.voice': ['en_US-lessac-medium', 'en_US-amy-medium', 'en_US-ryan-high', 'en_GB-alan-medium'],
  'tts.neutts.model': ['neuphonic/neutts-air-q4-gguf', 'neuphonic/neutts-air-q8-gguf', 'neuphonic/neutts-air'],
  'tts.phonon.model': [
    '31m-en',
    '40m-en',
    '40m-fr',
    '40m-de',
    '40m-es',
    '40m-pt',
    '40m-multilingual'
  ],
  'tts.phonon.voice': [
    // English (US) — female
    "Zoey",
    "Juniper",
    "Everly",
    "Harper",
    "Hadley",
    "Delia",
    // English (US) — male
    "Easton",
    "Micah",
    "Trevor",
    "Russell",
    "Preston",
    "Miles",
    // English (UK) — female
    "Maeve",
    "Freya",
    "Pippa",
    "Elodie-Rose",
    "Imogen",
    "Lottie",
    "Bryony",
    // English (UK) — male
    "Alfie",
    "Hugh",
    "Edwin",
    "Spencer",
    "Toby",
    "Teddy",
    // Spanish (Spain) — female
    "Noa",
    "Luc\u00eda-Sol",
    "Candela",
    "Celia",
    "Alba",
    "Alicia",
    "Nerea",
    // Spanish (Spain) — male
    "Marcos",
    "Borja",
    "Iker",
    "Nuno",
    "Izan",
    "Guillermo",
    // Spanish (Mexico) — female
    "Rebeca",
    "Regina",
    "Danae",
    "Azucena",
    "Jimena",
    "Ximena",
    // Spanish (Mexico) — male
    "Lalo",
    "Aldo",
    "Yael",
    "Ulises",
    "Leonel",
    "Nico",
    // German — female
    "Nele",
    "Jette",
    "Annika",
    "Jule",
    "Lotta",
    "Josefine",
    "Svea",
    // German — male
    "Anton",
    "Mirko",
    "Mats",
    "Henrik",
    "Leon",
    "Mika",
    // French — female
    "No\u00e9mie",
    "Coralie",
    "Tiphaine",
    "Ma\u00eblys",
    "Orianne",
    "Sol\u00e8ne",
    "Ninon",
    "Lilou",
    "H\u00e9l\u00e8ne",
    // French — male
    "Augustin",
    "Arnaud",
    "Jules",
    "Baptiste",
    "Lucien",
    "Marius",
    // Portuguese (Brazil) — female
    "Manuela-Lu",
    "Isadora",
    "D\u00e9bora",
    "Rafaela",
    "Clarice",
    "Fl\u00e1via",
    // Portuguese (Brazil) — male
    "Davi",
    "Igor",
    "Kau\u00e3",
    "Vitor",
    "Ot\u00e1vio",
    "Marcelo",
    // English — character voices
    "Captain Silas Blackwater",
    "Morwenna of the Deep",
    "Old Mortlake",
    "Azgorath",
    "Fennick the Young Elf",
    "The Thing Under the Stairs",
    "Vyrmathrax the Ancient",
    "Grub the Ogre",
    "Master Aldric",
    "The Snow Queen",
    "Sir Bramwell",
    "Fairy Godmother"
  ],
  // ptts weight formats. q8 (~64MB) is the shipped default; k-quants are smaller and rougher.
  'tts.phonon.quant': ['q8', 'q8k', 'q6k', 'q5k', 'q4k', 'f32'],
  // Word rewrites: all = numbers/currency/emails/urls/abbreviations + phones, times, dates;
  // default = the same without the last three; none = speak the text as written. A comma-separated
  // rule list is accepted too (free-input).
  'tts.phonon.rewrites': ['all', 'default', 'none'],
  'tts.phonon.lang': ['en', 'fr', 'de', 'es', 'pt'],
  'tts.phonon.device': ['auto', 'cpu'],
  // Ollama serves speech models over POST /v1/audio/speech; the daemon reports each model's
  // voices (Phonon's packages ship `default`). Tags mirror `ollama.com/library/phonon`.
  'tts.ollama.base_url': ['http://localhost:11434/v1'],
  'tts.ollama.model': [
    'phonon',
    'phonon:40m-en',
    'phonon:40m-fr',
    'phonon:40m-de',
    'phonon:40m-es',
    'phonon:40m-pt',
    'phonon:40m-multilingual'
  ],
  'tts.ollama.voice': ['default'],
  // Text-to-speech backends — kept in sync with the built-in source of truth
  // (agent/tts_registry.py::_BUILTIN_NAMES / tools/tts_tool.py::
  // BUILTIN_TTS_PROVIDERS). 'xai' is Grok TTS.
  'tts.provider': [
    'edge',
    'elevenlabs',
    'openai',
    'nous',
    'xai',
    'minimax',
    'mistral',
    'gemini',
    'neutts',
    'kittentts',
    'piper',
    'phonon',
    'ollama'
  ],
  // STT model lists mirror STT_MODEL_CATALOG in speech/transcription/settings.py.
  'stt.openai.model': ['whisper-1', 'gpt-4o-mini-transcribe', 'gpt-4o-transcribe', 'gpt-transcribe'],
  'stt.openai.streaming_model': [
    'gpt-live-transcribe',
    'gpt-transcribe',
    'gpt-4o-transcribe',
    'gpt-4o-mini-transcribe'
  ],
  'stt.groq.model': ['whisper-large-v3-turbo', 'whisper-large-v3'],
  'stt.mistral.model': ['voxtral-mini-latest', 'voxtral-mini-2602'],
  'stt.xai.model': ['grok-voice-transcribe-2.0', 'grok-voice-transcribe-1.0'],
  'stt.gemini.model': ['gemini-transcribe-1'],
  'stt.gemini.mode': ['verbatim', 'smart'],
  'tts.openai.model': ['gpt-4o-mini-tts', 'gpt-realtime-2.1-mini', 'tts-1', 'tts-1-hd'],
  'tts.elevenlabs.model_id': [
    'eleven_v3',
    'eleven_ttv_v3',
    'eleven_multilingual_v2',
    'eleven_turbo_v2',
    'eleven_turbo_v2_5',
    'eleven_flash_v2',
    'eleven_flash_v2_5'
  ],
  // NeuTTS local inference device.
  'tts.neutts.device': ['cpu', 'cuda', 'mps'],
  'updates.non_interactive_local_changes': ['stash', 'discard']
}

// Voice/model name fields render as a free-input combobox (Input + datalist)
// instead of a closed Select: providers accept custom voice IDs (ElevenLabs
// cloned voices, xAI custom voices, Edge's 400+ catalog) and ship new model
// names faster than this list updates. The ENUM_OPTIONS above become
// suggestions rather than a gate for these keys.
export const FREE_INPUT_KEYS = new Set([
  'tts.edge.voice',
  'voice.gpt_live.model',
  'voice.gpt_live.voice',
  'voice.grok_live.model',
  'voice.grok_live.voice',
  'voice.gemini_live.model',
  'voice.gemini_live.voice',
  'voice.elevenlabs_live.voice',
  'tts.openai.model',
  'tts.openai.voice',
  'tts.elevenlabs.voice_id',
  'tts.elevenlabs.model_id',
  'stt.openai.model',
  'stt.groq.model',
  'stt.mistral.model',
  'stt.xai.model',
  'stt.deepinfra.model',
  'stt.gemini.model',
  'tts.gemini.model',
  'tts.gemini.voice',
  'tts.xai.voice_id',
  'tts.minimax.model',
  'tts.minimax.voice_id',
  'tts.mistral.model',
  'tts.mistral.voice_id',
  'tts.neutts.model',
  'tts.kittentts.model',
  'tts.kittentts.voice',
  'tts.piper.voice',
  'tts.phonon.model',
  'tts.phonon.voice',
  'tts.phonon.rewrites',
  'tts.phonon.lang',
  'tts.ollama.base_url',
  'tts.ollama.model',
  'tts.ollama.voice',
  'tts.deepinfra.model',
  'tts.deepinfra.voice'
])

export const FIELD_LABELS: Record<string, string> = defineFieldCopy({
  model: 'Default Model',
  modelContextLength: 'Main model context window (override)',
  fallbackProviders: 'Fallback Models',
  toolsets: 'Enabled Toolsets',
  timezone: 'Timezone',
  display: {
    personality: 'Personality',
    showReasoning: 'Reasoning Blocks'
  },
  desktop: {
    repoScanEnabled: 'Automatic Repository Discovery',
    repoScanRoots: 'Repository Discovery Roots',
    repoScanExcludePaths: 'Excluded Repository Paths'
  },
  agent: {
    maxTurns: 'Max Agent Steps',
    imageInputMode: 'Image Attachments',
    apiMaxRetries: 'API Retries',
    serviceTier: 'Service Tier',
    toolUseEnforcement: 'Tool-Use Enforcement'
  },
  terminal: {
    cwd: 'Working Directory',
    backend: 'Execution Backend',
    timeout: 'Command Timeout',
    persistentShell: 'Persistent Shell',
    envPassthrough: 'Environment Passthrough',
    dockerImage: 'Docker Image',
    singularityImage: 'Singularity Image',
    modalImage: 'Modal Image',
    daytonaImage: 'Daytona Image'
  },
  fileReadMaxChars: 'File Read Limit',
  toolOutput: {
    maxBytes: 'Terminal Output Limit',
    maxLines: 'File Page Limit',
    maxLineLength: 'Line Length Limit'
  },
  codeExecution: {
    mode: 'Code Execution Mode'
  },
  approvals: {
    mode: 'Approval Mode',
    timeout: 'Approval Timeout',
    mcpReloadConfirm: 'Confirm MCP Reloads'
  },
  commandAllowlist: 'Command Allowlist',
  security: {
    redactSecrets: 'Redact Secrets',
    allowPrivateUrls: 'Allow Private URLs'
  },
  browser: {
    allowPrivateUrls: 'Browser Private URLs',
    autoLocalForPrivateUrls: 'Local Browser For Private URLs',
    useRealProfile: 'Use My Real Browser Profile'
  },
  checkpoints: {
    enabled: 'File Checkpoints',
    maxSnapshots: 'Checkpoint Limit'
  },
  voice: {
    maxRecordingSeconds: 'Max Recording Length',
    clientDirect: 'Call Voice Providers Directly',
    autoTts: 'Read Responses Aloud',
    voiceChatMode: 'Call Type',
    instructions: 'Voice Instructions',
    conciseResponses: 'Short Spoken Replies',
    greeting: 'Greet on Connect',
    gptLive: {
      model: 'GPT-Live Model',
      voice: 'GPT-Live Voice',
      instructions: 'GPT-Live Persona'
    },
    grokLive: {
      model: 'Grok Voice Model',
      voice: 'Grok Voice Voice',
      instructions: 'Grok Voice Persona'
    },
    elevenlabsLive: {
      model: 'ElevenLabs Realtime Model',
      voice: 'ElevenLabs Realtime Voice',
      instructions: 'ElevenLabs Realtime Persona'
    },
    geminiLive: {
      model: 'Gemini Live Model',
      voice: 'Gemini Live Voice',
      instructions: 'Gemini Live Persona',
      googleSearch: 'Gemini Live Google Search',
      turnDetection: 'Gemini Live Turn Detection'
    }
  },
  stt: {
    enabled: 'Speech To Text',
    language: 'Spoken Language',
    echoTranscripts: 'Echo Transcripts',
    provider: 'Speech-To-Text Provider',
    streaming: 'Live Transcription',
    local: {
      model: 'Local Transcription Model',
      language: 'Transcription Language'
    },
    openai: {
      model: 'OpenAI STT Model',
      streamingModel: 'OpenAI Live Transcription Model'
    },
    groq: {
      model: 'Groq STT Model'
    },
    mistral: {
      model: 'Mistral STT Model'
    },
    xai: {
      model: 'xAI STT Model'
    },
    deepinfra: {
      model: 'DeepInfra STT Model'
    },
    gemini: {
      model: 'Gemini STT Model',
      mode: 'Gemini Transcription Mode'
    },
    elevenlabs: {
      modelId: 'ElevenLabs STT Model',
      languageCode: 'ElevenLabs Language',
      tagAudioEvents: 'Tag Audio Events',
      diarize: 'Speaker Diarization'
    }
  },
  tts: {
    provider: 'Text-To-Speech Provider',
    edge: {
      voice: 'Edge Voice'
    },
    openai: {
      model: 'OpenAI TTS Model',
      voice: 'OpenAI Voice'
    },
    elevenlabs: {
      voiceId: 'ElevenLabs Voice',
      modelId: 'ElevenLabs Model'
    },
    xai: {
      voiceId: 'xAI (Grok) Voice',
      language: 'xAI Language',
      speed: 'xAI Playback Speed',
      autoSpeechTags: 'xAI Auto Speech Tags',
      optimizeStreamingLatency: 'xAI Streaming Latency Optimization',
      sampleRate: 'xAI Sample Rate',
      bitRate: 'xAI Bit Rate'
    },
    minimax: {
      model: 'MiniMax TTS Model',
      voiceId: 'MiniMax Voice'
    },
    mistral: {
      model: 'Mistral TTS Model',
      voiceId: 'Mistral Voice'
    },
    gemini: {
      model: 'Gemini TTS Model',
      voice: 'Gemini Voice'
    },
    neutts: {
      model: 'NeuTTS Model',
      device: 'NeuTTS Device'
    },
    kittentts: {
      model: 'KittenTTS Model',
      voice: 'KittenTTS Voice'
    },
    piper: {
      voice: 'Piper Voice'
    },
    phonon: {
      model: 'Phonon Model',
      voice: 'Phonon Voice',
      quant: 'Phonon Weight Format',
      rewrites: 'Phonon Word Rewrites',
      lang: 'Phonon Text Language',
      device: 'Phonon Device',
      threads: 'Phonon CPU Threads'
    },
    ollama: {
      baseUrl: 'Ollama Base URL',
      model: 'Ollama Speech Model',
      voice: 'Ollama Voice'
    },
    deepinfra: {
      model: 'DeepInfra TTS Model',
      voice: 'DeepInfra Voice'
    }
  },
  memory: {
    memoryEnabled: 'Persistent Memory',
    userProfileEnabled: 'User Profile',
    memoryCharLimit: 'Memory Budget',
    userCharLimit: 'Profile Budget',
    provider: 'Memory Provider'
  },
  context: {
    engine: 'Context Engine'
  },
  compression: {
    enabled: 'Auto-Compression',
    threshold: 'Compression Threshold',
    codexGpt55Autoraise: 'Codex Compression Auto-Raise',
    targetRatio: 'Compression Target',
    protectLastN: 'Protected Recent Messages'
  },
  auxiliary: {
    compression: {
      timeout: 'Compression model timeout (s)'
    }
  },
  delegation: {
    model: 'Subagent Model',
    provider: 'Subagent Provider',
    maxIterations: 'Subagent Turn Limit',
    maxConcurrentChildren: 'Parallel Subagents',
    childTimeoutSeconds: 'Subagent Timeout',
    reasoningEffort: 'Subagent Reasoning Effort'
  },
  updates: {
    nonInteractiveLocalChanges: 'In-App Update Local Changes'
  }
})

export const FIELD_DESCRIPTIONS: Record<string, string> = defineFieldCopy({
  model: 'Used for new chats unless you pick a different model in the composer.',
  modelContextLength:
    "Overrides the detected context window of the MAIN chat model only (tokens). Leave at 0 to use the selected model's detected value. Does not affect auxiliary/MoA models.",
  fallbackProviders: 'Backup provider:model entries to try if the default model fails.',
  display: {
    personality: 'Default assistant style for new sessions.',
    showReasoning: 'Show reasoning sections when the backend provides them.'
  },
  desktop: {
    repoScanEnabled: 'Scan local folders for Git repositories to show in Projects.',
    repoScanRoots: 'Folders to scan. Leave empty to scan your home directory.',
    repoScanExcludePaths: 'Folders and their descendants to skip during repository discovery.'
  },
  timezone: 'IANA timezone identifier. Blank uses the system timezone.',
  browser: {
    useRealProfile:
      "Local browsing uses your real logins. Hermes copies your default browser's profile (cookies, logins, preferences) into a managed snapshot and drives it with its packaged Chromium — your live profile is never opened directly, and the copy is refreshed from it on each run. Also lets the agent open a local real-profile session on request even when a cloud browser backend is configured. Only Chromium browsers (Chrome, Edge, Brave, Brave Origin, Chromium) are supported; a non-Chromium default fails with a clear message. Off by default."
  },
  agent: {
    imageInputMode: 'Controls how image attachments are sent to the model.',
    maxTurns: 'Upper bound for tool-calling turns before Hermes stops a run.'
  },
  terminal: {
    cwd: 'Default project folder for tool and terminal work.',
    persistentShell:
      'SSH backend: keep exported variables between commands. Off starts each command from the login environment; the working directory always carries over.',
    envPassthrough: 'Environment variables to pass into tool execution.',
    dockerImage: 'Container image used when the execution backend is Docker.',
    singularityImage: 'Image used when the execution backend is Singularity.',
    modalImage: 'Image used when the execution backend is Modal.',
    daytonaImage: 'Image used when the execution backend is Daytona.'
  },
  codeExecution: {
    mode: 'How strictly code execution is scoped to the current project.'
  },
  fileReadMaxChars: 'Maximum characters Hermes can read from one file request.',
  approvals: {
    mode: 'How Hermes handles commands that need explicit approval.',
    timeout: 'How long approval prompts wait before timing out.'
  },
  security: {
    redactSecrets: 'Hide detected secrets from model-visible content when possible.'
  },
  checkpoints: {
    enabled: 'Create rollback snapshots before file edits.'
  },
  memory: {
    memoryEnabled: 'Save durable memories that can help future sessions.',
    userProfileEnabled: 'Maintain a compact profile of user preferences.',
    memoryCharLimit: 'What Hermes notes about its work and your setup. Counted in characters.',
    userCharLimit: 'What Hermes knows about you. Counted in characters.'
  },
  context: {
    engine: 'Strategy for managing long conversations near the context limit.'
  },
  compression: {
    enabled: 'Summarize older context when conversations get large.',
    codexGpt55Autoraise: 'Raise compression to 85% for supported ChatGPT Codex OAuth models.'
  },
  auxiliary: {
    compression: {
      timeout:
        'Seconds to wait for the auxiliary compression model per call (default 120). Raise for slow local models.'
    }
  },
  voice: {
    clientDirect:
      'When this app is connected to a remote Hermes backend, it calls the speech-to-text and text-to-speech providers itself with that backend\'s settings and key, instead of passing audio through the backend. Off relays all audio through the backend.',
    autoTts: 'Automatically speak assistant responses.',
    voiceChatMode:
      'Auto picks the first live voice below that can start (GPT-Live, then Grok Voice, then Gemini Live; a Nous sign-in with paid access makes GPT-Live ready), else Chained. Chained turns your speech into text for Hermes, then reads the reply aloud with the providers below. GPT-Live, Grok Voice and Gemini Live talk with one live voice model that hands real tasks to Hermes. GPT-Live runs on a ChatGPT sign-in, an OpenAI API key ($0.05 per minute for the voice layer) or a Nous account with paid access (its credits, billed per second; used last, when neither of the others is set up or can take the call), Grok Voice on a SuperGrok / X Premium+ sign-in or an xAI API key, and Gemini Live on a Gemini API key; the accounts below choose which one each uses. ElevenLabs Realtime is picked only when you choose it: it uses your ElevenLabs API key and plan credits ($0.08 per minute plus model tokens).',
    greeting: 'The live voice says a short hello ("Hey, what can I do?") as soon as a call connects.',
    instructions:
      'How Hermes should talk with you in every voice conversation, in your own words (language, detail, pronunciation). Sent with each spoken turn and added to the persona of every live voice; typed messages never see them.',
    conciseResponses:
      'Ask for a few short, speakable sentences (no tables or code blocks) when the reply will be read aloud. Turn off to treat dictation like typed input.',
    gptLive: {
      model:
        'OpenAI live voice model. Leave empty to use gpt-live-1.2 on Nous credits and gpt-live-1.1 on an OpenAI API key; a ChatGPT sign-in always uses its own model. gpt-live-1 is deprecated.',
      voice: 'Voice for GPT-Live mode. Custom voice IDs are accepted.',
      instructions:
        'Extra sentences for the live voice persona (tone, pace, language). Hermes keeps its own system prompt.'
    },
    grokLive: {
      model: 'xAI realtime voice model used for full-duplex voice chat.',
      voice: 'Voice for Grok Voice mode.',
      instructions:
        'Extra sentences for the Grok Voice persona (tone, pace, language). Hermes keeps its own system prompt.'
    },
    elevenlabsLive: {
      model: 'ElevenLabs Realtime model: Mini is the fastest and cheapest, Max reasons before it answers.',
      voice: 'Voice for ElevenLabs Realtime mode (an ElevenLabs Realtime voice name).',
      instructions: 'Extra sentences for the ElevenLabs voice persona (tone, pace, language). Hermes keeps its own system prompt.'
    },
    geminiLive: {
      model: 'Gemini Live native-audio model used for full-duplex voice chat.',
      voice: 'Voice for Gemini Live mode.',
      instructions:
        'Extra sentences for the Gemini Live voice persona (tone, pace, language). Hermes keeps its own system prompt.',
      googleSearch: 'Let Gemini Live answer current questions with its own Google Search instead of asking Hermes.',
      turnDetection: 'Voice activity detection sensitivity for Gemini Live turns.'
    }
  },
  tts: {
    xai: {
      voiceId: 'xAI voice ID (e.g. eve) or a custom voice ID.',
      language: 'Spoken language code (e.g. en, pt-BR) or "auto" for auto-detection.',
      speed: 'Playback speed. 0.7 = slower, 1.0 = normal, 1.5 = faster.',
      autoSpeechTags: 'Let an LLM insert expressive audio tags ([laughing], [sighs]) into the script before synthesis.',
      optimizeStreamingLatency: 'Latency vs. quality trade-off. 0 = best quality, 2 = lowest latency.',
      sampleRate: 'Audio sample rate in Hz. Higher = better quality, larger files.',
      bitRate: 'MP3 bitrate in bps. Only applies when codec is mp3.'
    },
    neutts: {
      device: 'Local inference device for NeuTTS.'
    },
    phonon: {
      model:
        'Phonon checkpoint: 31m-en (Apache 2.0) or a 40m language/multilingual model (CC BY-NC 4.0). A full hf:// repo id also works.',
      voice: 'Any of the 102 catalogue voices by name (e.g. Easton, Noémie) or by voice_id. "default" uses the checkpoint\'s own voice and downloads nothing extra.',
      quant: 'Weight format for the ptts runtime. q8 (~64MB) is the shipped default.',
      rewrites:
        'Which word rewrites run before synthesis. all (default) spells out numbers, currency, emails, URLs, abbreviations, phones, times and dates; default skips phones, times and dates; none speaks the text as written.',
      lang: 'Language used to normalize numbers, dates and currency before synthesis. Blank infers it from the checkpoint.',
      device: 'Inference backend. ptts 0.4.x ships CPU backends only.',
      threads: 'CPU threads for tensor ops. 0 uses the runtime default.'
    },
    ollama: {
      baseUrl: 'Root of the Ollama API (with or without /v1). Point it at another host to use a remote daemon.',
      model: 'Speech-capable model tag. Phonon\'s Ollama packages currently require an Apple Silicon host and Ollama 0.40.9+.',
      voice: 'A voice the pulled model reports via /api/show. Phonon ships "default".'
    }
  },
  stt: {
    enabled: 'Enable local or provider-backed speech transcription.',
    language:
      'The language you speak, sent to every transcription provider as a hint (en, es, …). Leave blank to let the provider auto-detect.',
    echoTranscripts: 'Post the raw 🎙️ transcript of voice messages back to the chat.',
    streaming: 'Show text while you speak (OpenAI, xAI, ElevenLabs). Falls back to the recording on any failure.',
    elevenlabs: {
      languageCode: 'Optional ISO-639-3 language code. Blank lets ElevenLabs auto-detect.'
    }
  },
  updates: {
    nonInteractiveLocalChanges:
      'When Hermes updates itself from the app (no terminal prompt), keep local source edits (stash) or throw them away (discard). Terminal updates always ask.'
  }
})

// Curated desktop config surface: only fields a user might tune from the app.
export const SECTIONS: DesktopConfigSection[] = [
  {
    id: 'model',
    label: 'Model',
    icon: Box,
    keys: [
      'model_context_length',
      'fallback_providers',
      'delegation.model',
      'delegation.provider',
      'delegation.max_iterations',
      'delegation.max_concurrent_children',
      'delegation.child_timeout_seconds',
      'delegation.reasoning_effort'
    ]
  },
  {
    id: 'chat',
    label: 'Chat',
    icon: MessageCircle,
    keys: ['display.personality', 'timezone', 'display.show_reasoning', 'agent.image_input_mode']
  },
  {
    id: 'appearance',
    label: 'Appearance',
    icon: Palette,
    keys: []
  },
  {
    id: 'workspace',
    label: 'Workspace',
    icon: Monitor,
    keys: [
      'terminal.cwd',
      'desktop.repo_scan_enabled',
      'desktop.repo_scan_roots',
      'desktop.repo_scan_exclude_paths',
      'code_execution.mode',
      'terminal.persistent_shell',
      'terminal.env_passthrough',
      'file_read_max_chars'
    ]
  },
  {
    id: 'safety',
    label: 'Safety',
    icon: Lock,
    keys: [
      'approvals.mode',
      'approvals.timeout',
      'approvals.mcp_reload_confirm',
      'command_allowlist',
      'security.redact_secrets',
      'security.allow_private_urls',
      'checkpoints.enabled'
    ]
  },
  {
    id: 'browser',
    label: 'Browser',
    icon: Globe,
    keys: ['browser.use_real_profile', 'browser.allow_private_urls', 'browser.auto_local_for_private_urls']
  },
  {
    id: 'memory',
    label: 'Memory & Context',
    icon: Brain,
    keys: [
      'memory.memory_enabled',
      'memory.user_profile_enabled',
      'memory.memory_char_limit',
      'memory.user_char_limit',
      'memory.provider',
      'context.engine',
      'compression.enabled',
      'compression.threshold',
      'compression.codex_gpt55_autoraise',
      'compression.target_ratio',
      'compression.protect_last_n',
      'auxiliary.compression.timeout'
    ]
  },
  {
    id: 'voice',
    label: 'Voice',
    icon: Mic,
    keys: [
      'voice.voice_chat_mode',
      'voice.greeting',
      'voice.instructions',
      'voice.concise_responses',
      'voice.gpt_live.model',
      'voice.gpt_live.voice',
      'voice.gpt_live.instructions',
      'voice.grok_live.model',
      'voice.grok_live.voice',
      'voice.grok_live.instructions',
      'voice.gemini_live.model',
      'voice.gemini_live.voice',
      'voice.gemini_live.instructions',
      'voice.gemini_live.google_search',
      'voice.gemini_live.turn_detection',
      'voice.elevenlabs_live.model',
      'voice.elevenlabs_live.voice',
      'voice.elevenlabs_live.instructions',
      'tts.provider',
      'stt.enabled',
      'stt.echo_transcripts',
      'stt.provider',
      'stt.language',
      'stt.streaming',
      'voice.auto_tts',
      'tts.edge.voice',
      'tts.openai.model',
      'tts.openai.voice',
      'tts.elevenlabs.voice_id',
      'tts.elevenlabs.model_id',
      'tts.xai.voice_id',
      'tts.xai.language',
      'tts.xai.speed',
      'tts.xai.auto_speech_tags',
      'tts.xai.optimize_streaming_latency',
      'tts.xai.sample_rate',
      'tts.xai.bit_rate',
      'tts.minimax.model',
      'tts.minimax.voice_id',
      'tts.mistral.model',
      'tts.mistral.voice_id',
      'tts.gemini.model',
      'tts.gemini.voice',
      'tts.neutts.model',
      'tts.neutts.device',
      'tts.kittentts.model',
      'tts.kittentts.voice',
      'tts.piper.voice',
      'tts.phonon.model',
      'tts.phonon.voice',
      'tts.phonon.quant',
      'tts.phonon.rewrites',
      'tts.phonon.lang',
      'tts.phonon.device',
      'tts.phonon.threads',
      'tts.ollama.base_url',
      'tts.ollama.model',
      'tts.ollama.voice',
      'tts.deepinfra.model',
      'tts.deepinfra.voice',
      'stt.local.model',
      'stt.local.language',
      'stt.openai.model',
      'stt.openai.streaming_model',
      'stt.groq.model',
      'stt.mistral.model',
      'stt.xai.model',
      'stt.deepinfra.model',
      'stt.gemini.model',
      'stt.gemini.mode',
      'stt.elevenlabs.model_id',
      'stt.elevenlabs.language_code',
      'stt.elevenlabs.tag_audio_events',
      'stt.elevenlabs.diarize',
      'voice.max_recording_seconds',
      'voice.client_direct'
    ]
  },
  {
    id: 'advanced',
    label: 'Advanced',
    icon: Wrench,
    keys: [
      'toolsets',
      'terminal.backend',
      'terminal.timeout',
      'terminal.docker_image',
      'terminal.singularity_image',
      'terminal.modal_image',
      'terminal.daytona_image',
      'tool_output.max_bytes',
      'tool_output.max_lines',
      'tool_output.max_line_length',
      'checkpoints.max_snapshots',
      'agent.max_turns',
      'agent.api_max_retries',
      'agent.service_tier',
      'agent.tool_use_enforcement',
      'updates.non_interactive_local_changes'
    ]
  }
]

export interface ModeOption {
  id: ThemeMode
  label: string
  icon: IconComponent
}

export const MODE_OPTIONS: ModeOption[] = [
  { id: 'light', label: 'Light', icon: Sun },
  { id: 'dark', label: 'Dark', icon: Moon },
  { id: 'system', label: 'System', icon: Monitor }
]
