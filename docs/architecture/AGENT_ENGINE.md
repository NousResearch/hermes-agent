# Agent Engine

Pacote `jarvis/internal/agent`. O motor recebe um **run** (uma execução dentro de uma sessão) e o leva
até um estado terminal ou de espera. Todo o estado que importa está no banco; a memória do processo
pode sumir a qualquer momento.

## Estados de um run

```text
queued ──► running ──► succeeded
   ▲          ├──────► failed
   │          ├──────► cancelled
   │          ├──────► waiting_approval ──(decisão)──► queued
   └──────────┘ fatia esgotada, processo morto (lease expirado)
```

Uma sessão tem no máximo um run ativo, garantido por índice único parcial, não por trava em memória.

## Uma passada do motor

1. Adquire o lease do run e recebe um token de cerca. Um heartbeat renova o lease; perdê-lo cancela
   o contexto.
2. Carrega sessão, transcrição e contadores (iterações e tokens já gastos continuam valendo).
3. Repara a cauda, se a execução anterior foi interrompida (ver abaixo).
4. Enquanto houver orçamento:
   1. aplica mensagens de `steer` pendentes como uma linha `user`;
   2. compacta se o contexto passou do limiar;
   3. monta o pedido: prompt de sistema gravado na sessão + mensagens + ferramentas da sessão;
   4. chama o provedor em streaming;
   5. sem tool calls: grava a resposta e termina;
   6. com tool calls: grava a mensagem do assistente **antes** de executar, valida, planeja, executa
      e grava cada resultado assim que termina.
5. Sem orçamento: uma última chamada sem ferramentas pede o fechamento, e o run termina com
   `stop_reason` explícito.

## Limites

| Limite | Padrão | Configuração |
|---|---:|---|
| Iterações por run | 50 | `JARVIS_AGENT_MAX_ITERATIONS` (teto rígido: 500) |
| Tokens por run | 2.000.000 | `JARVIS_AGENT_TOKEN_BUDGET` |
| Duração total de um run | 30 min | `JARVIS_AGENT_RUN_TIMEOUT` |
| Duração de uma fatia | sem limite | `JARVIS_AGENT_SLICE` (use ~50 s em serverless) |
| Paralelismo por lote | 8 | `JARVIS_AGENT_MAX_PARALLEL_TOOLS` |

O Hermes permite iterações ilimitadas; aqui não existe esse valor. Configurar zero ou negativo é erro
de inicialização.

## Retomada após interrupção

A última mensagem gravada diz o que falta. Se for um `assistant` com tool calls sem resultado, cada
chamada é resolvida pelo registro `tool_executions`:

| Registro | Ação |
|---|---|
| Não existe | A chamada nunca começou: executa |
| `succeeded` / `failed` | O resultado existe e só faltou a mensagem: reaproveita |
| `waiting_approval` | Consulta a decisão |
| `running`, ferramenta idempotente | Executa de novo |
| `running`, ferramenta com efeito | **Não executa.** Grava resultado `unknown` orientando a verificar o estado antes de repetir |

A última linha é a regra do Hermes (`session_rules/recovery.py`), agora aplicada por dados
estruturados e não por análise de texto.

## Portões contra loop

`guard.go` acompanha as chamadas do run (nome + argumentos canônicos + resultado):

- terceira chamada idêntica com resultado idêntico: a ferramenta não roda de novo e o resultado
  orienta a mudar de abordagem;
- terceira falha seguida da mesma ferramenta: aviso anexado ao resultado;
- oitava falha seguida em run sem supervisão: encerra;
- três respostas seguidas só com chamadas inválidas: encerra com `malformed_tool_calls`.

## Paralelismo

Mesmo planejador do Hermes (`planner.go`): segmentos ordenados, nunca atravessando uma barreira. Cada ferramenta
declara seu modo (`Exclusive`, `Shared` ou `Scoped`, com os recursos que lê e escreve). Os resultados
entram na transcrição na ordem das chamadas.

## Eventos

Um run publica `text_delta`, `reasoning_delta`, `stream_reset`, `tool_started`, `tool_finished`,
`approval_required`, `compacted` e `run_status`. Os deltas são efêmeros; os demais são gravados em
`run_events` com sequência, e um cliente que reconecta retoma do último `seq` que viu.
`stream_reset` avisa que o texto parcial de uma tentativa que falhou deve ser descartado.

## Invariantes testadas

1. O prompt de sistema de uma sessão não muda entre chamadas; só a compactação o reconstrói.
2. A lista de ferramentas é fixada na criação da sessão e enviada em ordem estável.
3. Toda tool call tem exatamente um resultado antes da próxima chamada ao modelo.
4. Nenhum run executa sem lease válido.
