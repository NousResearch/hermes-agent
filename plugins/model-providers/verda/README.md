# Verda Inference

Connect Hermes to Verda's OpenAI-compatible inference API.

## Setup

1. Enable the model you want to use in your Verda project and create an
   inference API key. See the [Verda quickstart](https://docs.verda.com/inference/quickstart/).
2. Run `hermes model` and select **Verda Inference**.
3. Enter your inference API key or set `VERDA_INFERENCE_API_KEY` in your environment.
4. Keep the default base URL, `https://inference.verda.com/v1`.
5. Select a model enabled for your project.

Hermes discovers available models through `/models`. If discovery is
unavailable, the picker falls back to the two model IDs listed below.
A model must be enabled in your Verda project before you can use it.

The default auxiliary model is `kimi-k3-1-pro`. Auxiliary requests to
this model require access to Kimi and incur normal Verda inference charges.

## Models and reasoning

| Model | Model ID | Default reasoning effort |
| --- | --- | --- |
| Kimi K3.1 Pro | `kimi-k3-1-pro` | `max` |
| DeepSeek V4.1 Flash 1017 | `deepseek-4-1-flash-1017` | `none` |

Both models support image input, tool calling, and a 1,048,576-token context
window. Hermes sends reasoning effort in the top-level `reasoning_effort`
field.

| Hermes setting | Value sent to Verda |
| --- | --- |
| Unset | Field omitted; Verda uses the model default |
| Disabled or `none` | `none` |
| `minimal`, `low`, or `medium` | `low` |
| `high` or `xhigh` | `high` |
| `max` or `ultra` | `max` |

See Verda's [OpenAI compatibility guide](https://docs.verda.com/inference/openai-compatibility/)
for API details.