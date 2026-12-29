# Arquitetura alvo em Go

O código fica em [`jarvis/`](../../jarvis), um módulo Go independente dentro do fork
([ADR 0001](../adr/0001-modulo-go-em-subdiretorio.md)). É um monólito modular: um repositório, um
esquema de banco e quatro binários que compartilham a mesma composição.

## Visão geral

```text
        cliente HTTP / CLI                         rede doméstica
              │                                         ▲
              ▼                                         │ só conexões de saída
┌──────────── cmd/api ────────────┐          ┌──── cmd/gateway ────┐
│ transport/http → endpoint (kit) │◄─────────┤ busca comandos      │
│        → api.Service            │  lease   │ executa e observa   │
└───────┬─────────────────────────┘ resultado└─────────────────────┘
        │ mesma composição (internal/app)
┌───────▼──────── cmd/worker ─────┐
│ tarefas · agendamentos · runs   │
└───────┬─────────────────────────┘
        ▼
┌─────────────── domínio ──────────────────┐      portas          adaptadores
│ agent  tools  memory  skills  tasks      │──► llm.Provider ──► openaicompat → nvidia, ollama
│ scheduler  devices  permissions          │──► *Store       ──► repository/postgres (pgx)
└──────────────────────────────────────────┘    gateway.Driver ► computer, host, http
```

## Regras de dependência

1. Pacotes de domínio não importam `transport`, `repository`, Go kit nem pgx.
2. A interface pertence a quem consome. `agent` declara o que precisa de armazenamento;
   `repository/postgres` implementa.
3. Go kit aparece só em `internal/api` (endpoints e middlewares) e `internal/transport/http`.
4. Particularidades de fornecedor ficam em `internal/llm/<fornecedor>`.
5. Toda a injeção é feita à mão em `internal/app`. Não há contêiner de DI nem registro por `init()`.

`internal/arch_test.go` verifica as regras 1, 3 e 4 a cada `go test`. `tests/` sobe os quatro binários e os
exercita juntos.

## Pacotes

| Pacote | Responsabilidade |
|---|---|
| `internal/agent` | Motor: loop, orçamento, portões contra loop, planejador de paralelismo, retomada |
| `internal/contextwindow` | Estimativa de tokens e compactação |
| `internal/llm` | Tipos neutros, porta `Provider`, taxonomia de erros |
| `internal/llm/openaicompat` | Protocolo chat-completions, SSE, montagem de tool calls |
| `internal/llm/nvidia`, `internal/llm/ollama` | Ajustes de cada fornecedor |
| `internal/llm/privacy` | Troca dados pessoais por marcadores antes do envio e os devolve na resposta |
| `internal/llm/resilient` | Retry, `Retry-After`, fallback e resfriamento de rota |
| `internal/tools` | `Tool`, `Registry`, `Executor` |
| `internal/tools/*` | Ferramentas: arquivos, terminal, web, navegador, tarefas do agente |
| `internal/identity` | Usuários, tokens e escopos |
| `internal/permissions` | Permissões, política, aprovações e auditoria |
| `internal/security` | Injeção, redação, conteúdo não confiável, SSRF |
| `internal/memory`, `internal/skills` | Memória com procedência; skills versionadas |
| `internal/subagents` | Delegação com atenuação |
| `internal/tasks`, `internal/scheduler` | Fila com lease; agendamentos |
| `internal/devices` | Registro de dispositivos, fila de comandos e ferramentas de dispositivo |
| `internal/gateway` | O processo da casa: cliente da API, drivers, Wake-on-LAN |
| `internal/api`, `internal/transport/http` | Serviço, endpoints Go kit, HTTP e SSE |
| `internal/repository/postgres` | Migrações e armazenamento |
| `internal/observability`, `internal/config`, `internal/app` | Telemetria, configuração, composição |
| `internal/apperr` | Erros com significado para o cliente: não encontrado, conflito, proibido |
| `internal/testdb`, `internal/testllm` | Só para testes: PostgreSQL descartável e provedor HTTP roteirizado |

Diferenças em relação à estrutura proposta no pedido, e o motivo:

- `internal/context` virou `internal/contextwindow`: evita sombrear o pacote padrão `context`, usado
  em toda assinatura.
- `planner`, `executor` e `lifecycle` são arquivos de `internal/agent`, não pacotes: compartilham o
  estado do turno e separá-los exigiria exportar esse estado.
- `memory/episodic`, `semantic` e `retrieval` são um pacote: um só esquema e uma só consulta híbrida.
- `tools/iot` não existe: ferramentas de dispositivo são adaptadores finos sobre `internal/devices`.

## Hospedagem

| Papel | Vercel | Servidor / Docker |
|---|---|---|
| API HTTP | `api/index.go` (mesmo handler) | `cmd/api` |
| Execução longa | Não. O run é fatiado: pausa no prazo e continua no worker | `cmd/worker` ou `JARVIS_EMBEDDED_WORKER=true` |
| Agendador | Não | `cmd/worker` |
| Banco | Neon, conexão com pool | Neon ou PostgreSQL local |
| Dispositivos | Gateway doméstico consulta a API | igual |

O motor não sabe onde está rodando. Ele recebe um `context.Context` e um prazo de fatia; quando o
prazo chega, grava o estado e devolve o run como `queued`
([ADR 0004](../adr/0004-runs-duraveis-e-retomaveis.md)).

## Consistência

O PostgreSQL é a fonte de verdade. Runs, tarefas e comandos de dispositivo usam lease com token de
cerca (*fencing*): quem perdeu o lease não consegue mais gravar
([ADR 0005](../adr/0005-fila-em-postgres-com-leases.md)). Entregas são "ao menos uma vez"; efeitos
colaterais são protegidos por chave de idempotência e pelo registro de execução de ferramentas.
