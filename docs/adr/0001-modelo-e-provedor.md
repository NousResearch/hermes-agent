# ADR 0001 — Modelo e provedor

- **Status:** Proposto. O provedor e o modelo foram decididos pelo dono do repositório em 17/12/2026 (ver "Em aberto", itens resolvidos).
- **Data:** 2026-12-16
- **Revisão:** 2026-12-17, o provedor passou da Anthropic para a OpenAI, por decisão do dono. A versão de 2026-12-16 propunha Claude Sonnet 5.5 pela API da Anthropic
- **Fecha na spec:** ponto D (modelo) e ponto C (metas de custo e latência)
- **Relacionados:** [0006](0006-context-files-e-skills.md), [0008](0008-roteiros-de-conversa.md), [0012](0012-estrategia-de-avaliacao.md)

## Contexto

O modelo não faz conta (CA-19b) nem guarda estado (RNF-05). O que sobra para ele é o que mais pesa na conversa com a Dona Maria:

- chamar a tool certa, com os argumentos certos, em uma conversa longa e não linear (CA-22);
- transformar o modo de preparo de uma receita em uma lista completa de requisitos (CA-07b, CA-07c). Um requisito esquecido é o único jeito de a trava do CA-09 deixar passar um prato inviável;
- propor a correspondência entre ingrediente da receita e item da planilha, e saber quando perguntar (CA-11b);
- repassar o número que a tool devolveu sem alterá-lo, em português simples (RNF-02, RNF-04).

O Hermes aceita vários provedores, entre eles OpenAI com chave de API, Anthropic e OpenRouter ([providers](../../apps/docs/content/en/integrations/providers.md), [fallback-providers](../../apps/docs/content/en/user-guide/features/fallback-providers.md)). O avaliador precisa rodar com uma chave que consiga obter (CA-24).

O dono do repositório decidiu usar a chave de API da OpenAI. Antes disso foi considerado um modelo gratuito (ver "Alternativas consideradas").

## Decisão

Usar **GPT-6.2 Sol** (`gpt-6.2-sol`) pela **API da OpenAI** (provedor `openai-api` do Hermes), com o **OpenRouter** como provedor de fallback para o mesmo modelo. É o que está em `hermes_home/config.modelo.yaml`:

```yaml
model:
  provider: "openai-api"
  default: "gpt-6.2-sol"
fallback_providers:
  - provider: openrouter
    model: openai/gpt-6.2-sol
```

Motivos:

1. **O provedor é o da chave que o dono tem.** É a decisão de 17/12/2026.
2. **O erro caro é de julgamento, não de aritmética.** As contas estão em código. O que pode dar errado é o modelo pular um requisito ou inventar uma correspondência de ingrediente. Isso pede um modelo forte em uso de tools e em leitura de texto em português, não o mais barato. O `gpt-6.2-sol` é o modelo que o Hermes adota por padrão no provedor `openai-api` e custa o mesmo que o Sonnet 5.5 da proposta anterior.
3. **O topo de linha não se paga aqui.** A tarefa é uma conversa guiada, com tools bem definidas. Se os roteiros mostrarem requisitos esquecidos, trocar para `gpt-6.2-astra` é uma linha de configuração. Se mostrarem folga, `gpt-6-luna` custa vinte vezes menos.
4. **API direta em vez de intermediário.** Um salto a menos de rede, e cobrança e limites em um lugar só.
5. **O fallback cobre o avaliador que só tem chave do OpenRouter.** O Hermes usa o fallback em dois momentos: no início, quando o provedor principal não tem credencial utilizável, e durante a conversa, quando a API do principal falha. No primeiro caso ele avisa que trocou de provedor.

## Custo e latência

Preço por milhão de tokens, da tabela do Hermes (`agent/usage_pricing.py:330-334`), que cita a página do modelo na OpenAI:

| Modelo | Entrada | Saída | Entrada lida do cache |
|---|---|---|---|
| `gpt-6.2-sol` | US$ 2,00 | US$ 10,00 | US$ 0,10 |
| `gpt-6.2-astra` | US$ 8,00 | US$ 40,00 | US$ 0,40 |
| `gpt-6-luna` | US$ 0,10 | US$ 0,50 | US$ 0,01 |

Medido com o `gpt-6.2-sol` em 17/12/2026, em uma execução do roteiro `fumaca` que passou: dois turnos, com chamada de tool. Os números vêm das chamadas à API registradas no `agent.log` do perfil, uma linha por chamada:

| Medida (com `gpt-6.2-sol`) | Turno 1 | Turno 2 | Sessão |
|---|---|---|---|
| Chamadas ao modelo | 7 | 2 | 9 |
| Tokens de entrada, somando as chamadas | 55.676 | 36.995 | 92.671 |
| Entrada lida do cache | 39.606 (71%) | 32.634 (88%) | 72.240 (78%) |
| Tokens de saída | 707 | 68 | 775 |
| Tamanho do contexto na primeira e na última chamada | 4.607 → 16.052 | 16.588 → 20.407 | |
| Duração total (`duration_ms`) | 33,1 s | 3,4 s | 36,5 s |
| Tempo só nas chamadas ao modelo | cerca de 17 s | cerca de 3 s | |

O que esses números dizem:

- **O prompt inteiro tem 4.607 tokens** com este modelo (persona, regras e tools), contra 6.928 na medição com o Sonnet.
- **O contexto cresce com o resultado das tools.** No primeiro turno o agente consultou o estado, carregou a skill `conferir-despensa`, leu a planilha (37 itens) e consultou o estado de novo: o contexto passou de 4,6 mil para 16 mil tokens. A cada chamada seguinte esse contexto é reenviado, quase todo pelo cache.
- **Custo estimado da sessão de dois turnos: cerca de US$ 0,06.** Conta: 20.431 tokens de entrada fora do cache a US$ 2,00, 72.240 do cache a US$ 0,10 e 775 de saída a US$ 10,00, por milhão. Se a parte fora do cache for cobrada como escrita de cache (US$ 2,50), sobe para cerca de US$ 0,07. O valor cobrado pela OpenAI não foi conferido.
- **A meta de 10 s por turno sem busca foi cumprida no segundo turno e não no primeiro**, que fez sete chamadas ao modelo para ler a despensa.
- A duração do primeiro turno inclui a subida do gateway, que o executor reinicia a cada execução ([ADR 0008](0008-roteiros-de-conversa.md)).

A medição da proposta anterior (`claude-sonnet-5-5`, fatia 0, dois turnos sem chamada de tool) fica como registro:

| Medida (com `claude-sonnet-5-5`) | Turno 1 | Turno 2 |
|---|---|---|
| Tokens de entrada | 6.928 | 7.477 |
| Tokens de saída | 528 | 188 |
| Entrada lida do cache | 0 | 6.924 (93%) |
| Duração total (`duration_ms`) | 118 s | 3,3 s |

O primeiro turno inclui a subida a frio do gateway do Hermes. A versão de 2026-12-16 deste ADR registrou, a partir do log do perfil, 58 s até o agente ficar pronto e 6,0 s e 2,6 s de resposta do modelo; esse log não foi preservado.

**O que segura o custo e o tempo**, em ordem de efeito esperado:

1. **Cache de prompt.** O prompt de sistema e a lista de tools não mudam no meio da conversa, então a partir do segundo turno quase toda a entrada deve vir do cache. É também o motivo de a memória nativa ficar desligada e de as skills terem conjunto fixo ([ADR 0004](0004-memoria-do-hermes.md)).
2. **Poucas tools no prompt.** Só quatro toolsets ficam ligados ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)). Os 6.928 tokens do primeiro turno medido são o prompt inteiro, com persona, regras e tools.
3. **Skills carregadas sob demanda.** O procedimento de cada etapa só entra no contexto quando a conversa chega nela ([ADR 0006](0006-context-files-e-skills.md)).
4. **Limite de extração da web.** Cada página lida entra com até 15.000 caracteres ([ADR 0005](0005-busca-na-web.md)).
5. **Modelo intermediário para a consultora e modelo pequeno para a Dona Maria simulada** dos roteiros ([ADR 0008](0008-roteiros-de-conversa.md)).
6. **Gateway já de pé.** A subida a frio é paga uma vez; o gateway continua rodando entre chamadas.

**Metas propostas** (ponto C da spec). São um ponto de partida para ter com o que comparar, não uma estimativa calculada, e nenhuma foi validada:

| Meta | Valor proposto | Como medir |
|---|---|---|
| Custo de uma sessão completa (3 pratos aceitos) | até US$ 1,00 | Soma de `tokens` do registro `result` de cada turno no `--format stream-json`, multiplicada pelo preço do modelo |
| Tempo de resposta por turno sem busca na web | até 10 s | `duration_ms` do registro `result`, com o gateway já de pé |
| Tempo de resposta por turno com busca e leitura de receita | até 40 s | idem |

**Não medido ainda:** sessão completa, turno com busca na web e o custo cobrado de fato. A projeção para uma sessão completa não foi feita: dois turnos custaram cerca de US$ 0,06 e o contexto cresce a cada tool chamada, então a meta de US$ 1,00 precisa ser conferida em um roteiro longo.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Claude Sonnet 5.5 pela API da Anthropic | Era a proposta de 2026-12-16 e foi o modelo da fatia 0. O dono decidiu usar a chave da OpenAI. Voltar é mudança de configuração. |
| Modelo gratuito (`:free` do OpenRouter, NVIDIA Build, chave grátis do Gemini) | Considerado em 17/12/2026 e não testado. Os `:free` têm teto de requisições; o guia do próprio Hermes diz que a cota grátis do Gemini é pequena para sessões de agente, que fazem várias chamadas por turno ([google-gemini](../../apps/docs/content/en/guides/google-gemini.md)); e o risco do item 2 da decisão recai sobre modelos menores. |
| `gpt-6.2-astra` | Quatro vezes mais caro, sem necessidade demonstrada. Fica como plano B se os roteiros falharem em completude de requisitos. |
| `gpt-6-luna` | Vinte vezes mais barato, mas o risco está justamente na tarefa de julgamento. Serve para a Dona Maria simulada dos roteiros, onde o erro não custa nada. |
| OpenRouter como provedor principal | Facilita trocar de modelo, mas põe um intermediário no caminho principal. Fica como fallback. |
| Modelo local (Ollama, vLLM) | Custo zero de API, mas exige GPU do avaliador e tem uso de tools menos confiável. Contraria o setup em poucos comandos (RNF-06). |
| Modelos do Google | Viáveis. Não foram comparados em teste. Trocar é mudança de configuração, não de código. |

## Consequências

- O avaliador precisa de uma chave da OpenAI ou do OpenRouter. As duas estão em `hermes_home/.env.example` (RNF-07).
- Nada no código das tools depende do modelo. Trocar de modelo é editar `config.modelo.yaml`.
- As regras do `.hermes.md` e das skills foram escritas quando a proposta era o Sonnet 5.5. Com a troca, os roteiros rodam de novo.
- O `gpt-6.2-sol` não aceita desligar o raciocínio: um esforço `none` ou `minimal` vira `low`. O esforço em uso entra no tempo de resposta e ainda não foi medido.
- O custo em dólar pode sair do próprio Hermes: a tabela interna de preços tem entrada para `gpt-6.2-sol`, o que não acontecia com o `claude-sonnet-5-5`. Não foi conferido em execução.
- A fatia 0 rodou sem chave, com o login do Claude Code da máquina, que o Hermes adota quando o provedor é `anthropic`. Com o provedor `openai-api` esse caminho não é mais usado: sem `OPENAI_API_KEY` e sem `OPENROUTER_API_KEY`, a consultora para com mensagem de falta de chave (ver "Em aberto", item resolvido).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- `model.provider`, `model.default` e `fallback_providers` são as chaves reais (`hermes_cli/config_defaults.py:30-32`, `cli-config.yaml.example:87-122`).
- O provedor `openai-api` usa `https://api.openai.com/v1` e lê `OPENAI_API_KEY` (`hermes_cli/auth.py:184`). O `gpt-6.2-sol` é o primeiro do catálogo desse provedor (`hermes_cli/models_catalog_static.py:208-214`) e o padrão dele quando nenhum modelo é configurado ([providers](../../apps/docs/content/en/integrations/providers.md), seção "OpenAI GPT-6.2 Astra and Sol").
- A mesma seção da documentação diz que o modelo usa a API Responses para tools, aceita os esforços `low` a `max` e reduz `none` e `minimal` a `low`.
- O id do modelo no OpenRouter é `openai/gpt-6.2-sol` (`hermes_cli/models_catalog_static.py:28-47`).
- O fallback entra no início quando o provedor principal não tem credencial, e por turno em erro de API (`agent/agent_init_fallback.py:57-99`).
- A tabela de preços tem `gpt-6.2-sol`, `gpt-6.2-astra` e `gpt-6-luna` (`agent/usage_pricing.py:309-340`), e o provedor `openai-api` é lido com os preços de `openai` (`agent/usage_pricing.py:442`).
- O login emprestado do Claude Code vale para o provedor `anthropic` (`agent/anthropic_credentials.py:3-5` e `:899-904`).

Rodado:

Com `gpt-6.2-sol`, em 17/12/2026 (Windows 11):

- Sem `OPENAI_API_KEY`: a execução de falta de chave descrita em "Em aberto".
- Com a chave e a conta sem crédito: `.\consultora.ps1 chat -q "oi" --oneshot` foi recusado pela OpenAI (`You have no credits remaining`), em 21 s. O Hermes tentou o fallback e parou por falta da chave do OpenRouter.
- Com crédito: o mesmo comando respondeu em 24 s, em português, depois de chamar `consultar_estado` e `ler_despensa`.
- O roteiro `fumaca` passou nas cinco checagens (`consultora/var/roteiros/roteiro-fumaca-20261217-133322-006369/eventos.jsonl`). As chamadas à API estão em `consultora/var/roteiros/roteiro-fumaca-20261217-133322-006369/logs/agent.log`, nas linhas `API call #1` a `#9`, com `model=gpt-6.2-sol provider=openai-api`.

Com a proposta anterior:

- Na fatia 0 (Windows 11, 16/12/2026): a chamada com `claude-sonnet-5-5` funcionou, sem erro 400, usando a credencial do Claude Code da máquina. Os números da tabela de medição vêm dos registros `result` em `consultora/var/roteiros/roteiro-fumaca-20261216-184422-551644/eventos.jsonl`.

## Em aberto

Resolvido:

- **O modelo dentro da OpenAI** (decidido pelo dono em 17/12/2026): `gpt-6.2-sol`. No mesmo dia os roteiros `fumaca` e `despensa` e o checklist de conversa da fatia 1 passaram com ele ([plano](../plano-de-implementacao.md)). As alternativas eram `gpt-6.2-astra` e `gpt-6-luna`.

- **O que fazer com a credencial do Claude Code** (aberto em 2026-12-16). Deixa de se aplicar em 17/12/2026: o empréstimo é do provedor `anthropic`, que saiu da configuração. Evidência: `agent/anthropic_credentials.py:3-5` e a execução do item seguinte.
- **A primeira chamada com `gpt-6.2-sol`** (confirmado em 17/12/2026): responde, chama as tools do servidor MCP e leu 88% da entrada do cache no segundo turno. Evidência em "Evidências" e na tabela de medição.
- **O que acontece sem chave nenhuma** (confirmado em 17/12/2026, Windows 11). Com `OPENAI_API_KEY` e `OPENROUTER_API_KEY` vazias, em uma máquina com o Claude Code logado, `.\consultora.ps1 chat -q "oi" --oneshot` saiu com código 1 e nenhuma chamada a modelo. Saída: `Primary auth failed — switching to fallback: openrouter / openai/gpt-6.2-sol`, seguida de `No API key found for provider 'openrouter'`.

A confirmar rodando ou consultando:

- **Corrigir a soma de tokens do executor.** Em 17/12/2026 a regra do campo `tokens` ficou clara pelas execuções, sem leitura do código: ele não é por turno nem por sessão. Em `consultora/var/roteiros/roteiro-checklist-f1-20261217-185137-248689/`, os turnos 1 e 2 trouxeram a soma das chamadas do próprio turno (45.840 e 91.751, iguais à soma das linhas `API call` do `agent.log`), e os turnos 3, 4 e 5 vieram acumulados entre si (23.075, 69.883 e 147.559, quando as seis chamadas dos três somam 147.559). O acúmulo acompanha a numeração `API call #N` do log, que recomeça em alguns turnos e continua em outros. A fonte confiável é o `agent.log`; o total que o executor imprime pode contar chamadas mais de uma vez. Medição pelo log, no roteiro `despensa` (`consultora/var/roteiros/roteiro-despensa-20261217-184637-938441/`): dez chamadas, 137.640 tokens de entrada, 120.207 deles do cache (87%), 1.017 de saída, cerca de US$ 0,06 pela tabela deste ADR; primeiro turno em 69,2 s, com uma nova tentativa depois de `Our servers are currently overloaded`, e segundo em 7,7 s. Nas outras duas conversas do dia o primeiro turno levou 36 s e 39 s. Falta mudar o executor para somar pelo log e ajustar a linha "Como medir" da tabela de metas. O registro original deste item segue abaixo.
- **O campo `tokens` do registro `result` acumula a sessão.** Na execução de 17/12/2026 o `result` do segundo turno trouxe 92.671 tokens de entrada, que é a soma das nove chamadas dos dois turnos no `agent.log`. O executor soma o `tokens` de cada turno e por isso relatou 149.829, contando o primeiro turno duas vezes. Na medição com o Sonnet o campo parecia ser por turno. Falta ler no código do Hermes qual é a regra e corrigir a soma do executor e a linha "Como medir" da tabela de metas; até lá, a fonte dos tokens é o `agent.log`.
- **Preço do `gpt-6.2-sol`** na página da OpenAI, para conferir a tabela do Hermes.
- As três metas da tabela, na primeira execução completa dos roteiros.

## Como verificar

- `.\consultora.ps1 chat -q "oi" --oneshot` responde usando o modelo configurado.
- Os cinco cenários do RNF-09b passam com este modelo.
- As metas da tabela são comparadas com os números medidos nos roteiros, e a tabela é atualizada.
