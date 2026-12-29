# Arquitetura atual do Hermes Agent

Análise feita sobre o commit `b0f071dd` (versão 1.0.6). Cada afirmação cita o arquivo onde o
comportamento está implementado; o que só foi encontrado na documentação do projeto está marcado
com _(doc)_.

## 1. Escala

| Área | Linhas de Python (sem testes) | Papel |
|---|---:|---|
| `hermes_cli/` | 421 mil | CLI, configuração, autenticação, atualização, kanban, dashboard |
| `agent/` | 221 mil | Loop, prompt, compactação, provedores, subagentes, memória |
| `gateway/` | 178 mil | Mensageria, API HTTP, entrega, pareamento |
| `tools/` | 106 mil | Ferramentas expostas ao modelo |
| `plugins/` | 86 mil | Provedores de modelo, plataformas de chat |
| `persistence/` | 64 mil | Armazenamento SQLite |
| `tui_gateway/` | 62 mil | JSON-RPC para TUI e Desktop |
| `cron/` | 26 mil | Agendador |
| `terminal_backends/` | 21 mil | Local, Docker, SSH, Modal, Daytona, Vercel Sandbox |
| `approval/` | 14 mil | Detecção de comandos perigosos e aprovação |

Os testes somam outros 2,26 milhões de linhas. Boa parte do código de produção é específica de
produto (atualizador, desktop, cobrança da Nous, temas), não do agente. Por isso a migração é guiada
por **comportamento do núcleo**, não por arquivo.

## 2. Pontos de entrada

| Entrada | Arquivo | Observação |
|---|---|---|
| CLI interativa | `cli.py` (`HermesCLI`) + `hermes_cli/main.py` | Mixins em `hermes_cli/cli_*_mixin.py` |
| Biblioteca | `run_agent.py` (`AIAgent.chat`, `run_conversation`) | Fachada; o corpo está em `agent/` |
| Gateway de mensagens | `gateway/run.py` | Um processo atende todos os perfis |
| API HTTP | `gateway/platforms/api_server.py` | `/v1/chat/completions`, `/v1/responses`, `/v1/runs` |
| Agendador | `cron/scheduler.py` | Tick dentro do gateway |
| ACP (editores) | `acp_adapter/` | VS Code, Zed, JetBrains |
| Lote | `batch_runner.py` | Geração de trajetórias |

## 3. Ciclo de vida e Agent Loop

`run_conversation` → `_run_conversation_turn` (`agent/conversation_loop.py`). O estado de um turno é
um único objeto, `_LoopState`, e cada fase é uma função em `agent/turn_*.py` que devolve um veredito
(`return` / `break` / `continue` / `ok`).

```text
lease do turno (turn_facade_lease.py)
 └ build_turn_context           mensagem do usuário, prompt de sistema, memória, compactação prévia
   └ enquanto allows_another_model_call()        (iteration_budget.py)
       ├ begin_iteration / prepare_iteration     consome orçamento, injeta avisos e steer
       ├ assemble_api_request                    monta mensagens + ferramentas
       ├ run_preflight_gate                      compacta se passou do limiar
       ├ _run_api_retry_loop                     chamada + classificação de erro + retry/fallback
       ├ normalize_model_response                truncamento, recusa, resposta vazia
       ├ tool_calls?  → run_tool_round           valida → executa → persiste
       └ texto?       → finish_text_response     portões de parada → fim
   └ finalize_turn               persiste, fecha a cauda da transcrição, hooks, revisão em segundo plano
```

Regras que o loop garante, e que o porte precisa manter:

- **Término.** O turno acaba quando a resposta não traz tool calls e nenhum portão pede continuação.
- **Orçamento.** `IterationBudget` por agente. O padrão do Hermes é **ilimitado**
  (`agent.max_turns: None`, `hermes_cli/config_defaults.py`); subagentes têm orçamento próprio.
- **Chamada de graça.** Ao esgotar o orçamento, há uma última chamada para produzir a resposta final.
- **Alternância estrita de papéis.** Nunca dois `user` ou dois `assistant` seguidos.
- **Prefixo estável.** O prompt de sistema e a lista de ferramentas não mudam durante a conversa; a
  única mutação permitida do contexto é a compactação (`agent/AGENTS.md`).

### Validação de tool calls (`agent/turn_tool_validation.py`)

- Nome desconhecido: tenta reparar; em lote misto só a chamada inválida recebe erro; três turnos
  seguidos sem nenhuma chamada válida encerram o turno.
- Argumentos que não são um objeto JSON: até três novas tentativas silenciosas, depois resultados de
  erro para o modelo; após duas rodadas de recuperação o turno falha com `malformed_tool_call`.
- Argumentos cortados no meio do stream nunca são executados.
- Se um irmão do lote pode ter efeito colateral, nada do lote roda quando há chamada malformada.

### Portões contra loops (`agent/tool_guardrails.py`)

Chamadas idênticas repetidas geram uma orientação ("steer") no resultado, falhas repetidas da mesma
ferramenta geram aviso, e ambientes sem supervisão encerram o turno. Há tetos por turno para buscas
na web e subagentes (50 cada).

## 4. Execução de ferramentas

- **Registro:** `tools/registry.py`. Cada módulo listado em `_TOOL_MODULES` chama
  `registry.register(name, toolset, schema, handler, check_fn, ...)` ao ser importado. `check_fn`
  decide a disponibilidade. Não há varredura de diretório.
- **Toolsets:** grupos de ferramentas (`tools/toolsets.py`) habilitados por plataforma.
- **Paralelismo:** `agent/tool_dispatch_helpers.py::_plan_tool_batch_segments` divide o lote em
  segmentos `parallel` e `sequential`. Leitores do mesmo caminho podem rodar juntos; um escritor
  conflita com qualquer sobreposição de caminho; ferramentas interativas são barreiras.
- **Ordem:** os resultados voltam ao modelo na ordem das chamadas, mas são gravados à medida que
  terminam.
- **Resultados grandes:** limite de 50 mil bytes / 2 mil linhas no contexto; o excedente vai para
  arquivo (`tools/results.py`).
- **Conteúdo não confiável:** `web_*`, `browser_*` e `mcp_*` são envolvidos em
  `<untrusted_tool_result>` com os delimitadores internos neutralizados.

## 5. Permissões e segurança

A política (`SECURITY.md` §2.2) é explícita: **a única fronteira contra um modelo adversarial é o
isolamento do sistema operacional**. O que existe dentro do processo são heurísticas em camadas:

| Camada | Arquivo |
|---|---|
| Bloqueio incondicional (`rm -rf /`, `mkfs`, `dd` em disco, fork bomb, desligamento) | `approval/detection/patterns.py` (`HARDLINE_PATTERNS`) |
| Padrões perigosos que pedem aprovação | `approval/detection/patterns.py` (`DANGEROUS_PATTERNS`) |
| Portão de decisão: sessão, permanente, guardião LLM, humano | `approval/gate.py` |
| Contextos sem humano negam por padrão (`cron_mode: deny`) | `approval/gate.py::_unattended_deny` |
| Detecção de prompt injection em três escopos | `approval/threat_patterns.py` |
| Redação de segredos em logs e resultados | `agent/redact.py` |
| Proteção de arquivos sensíveis | `agent/file_safety.py` |
| SSRF | `utils/url_safety.py` |

## 6. Provedores, erros e retry

- Perfis de provedor são plugins (`plugins/model-providers/<nome>/`). O da NVIDIA remove os campos
  `name`/`tool_name` das mensagens de ferramenta e usa `max_tokens` padrão de 16384.
- Modelos Moonshot/Kimi exigem um subconjunto mais estrito de JSON Schema
  (`agent/moonshot_schema.py`), e o Kimi K3 aceita apenas os esforços `low`, `high` e `max`
  (`agent/reasoning_effort.py`).
- `agent/error_classifier.py` converte qualquer falha em um `FailoverReason` com dicas de
  recuperação: repetir, comprimir, trocar credencial, usar fallback.
- Backoff: `min(base · 2^(n-1), teto)` mais jitter de até 50 % (`agent/retry_utils.py`); no loop,
  base 2 s e teto 60 s, com `Retry-After` tendo precedência. Três tentativas por padrão.
- Fallback: lista ordenada de provedores; o turno continua no provedor que responder.

## 7. Contexto e compactação

`agent/compaction/`. Limiar de 50 % da janela, elevado para 75 % em janelas menores que 512 mil
tokens. A sequência é: podar resultados antigos de ferramentas (sem LLM) → escolher as fronteiras sem
separar chamada e resultado → resumir com o modelo auxiliar em seções fixas (Goal, Constraints,
Completed Actions, Active State, Blocked, Key Decisions, ...) → manter cabeça e cauda. As linhas
antigas continuam no banco com `active`/`compacted` e seguem pesquisáveis. O resumo leva um prefixo
que o identifica como referência, não como pedido.

## 8. Memória

| Tipo | Implementação |
|---|---|
| Curta | Transcrição da sessão |
| Longa (curada) | `MEMORY.md` (2.200 caracteres) e `USER.md` (1.375), editados pela ferramenta `memory` em lotes atômicos; entram no prompt como instantâneo congelado no início da sessão |
| Episódica | `session_search`: FTS5 sobre todas as mensagens, sem LLM |
| Semântica | **Não existe no núcleo.** Vem de provedores externos (honcho, mem0) via `agent/memory_provider.py` |

O conteúdo gravado passa por varredura de ameaças no escopo mais rígido. Uma revisão em segundo plano
(`agent/background_review.py`) propõe memórias e skills depois do turno.

## 9. Skills

Markdown com frontmatter (`SKILL.md`). O prompt leva só um índice (nome e descrição curta) e o modelo
carrega o texto com `skill_view`. O agente cria e edita skills com `skill_manage`; há varredura
estática (`tools/skills_guard.py`), modo de aprovação de escrita e um curador que arquiva o que não é
usado (`agent/curator.py`).

## 10. Subagentes

`agent/subagents/`. `delegate_task` cria sessões filhas com contexto isolado. Os filhos nunca recebem
`delegate_task`, `clarify`, `memory`, `send_message` nem `cronjob_manage`
(`toolsets.py::DELEGATE_BLOCKED_TOOLS`); as ferramentas pedidas são intersectadas com as do pai.
Padrões: 10 filhos em paralelo, profundidade 1, resumo de até 24 mil caracteres, aprovações negadas
automaticamente.

## 11. Agendamentos e tarefas

- **Cron** (`cron/`): `30m`, `every 2h`, cron de 5 campos e ISO. O próximo disparo é avançado
  **antes** da execução (no máximo uma vez por slot), com janela de tolerância de metade do período
  (entre 2 min e 2 h) e uma única execução de recuperação para disparos perdidos. O job roda como
  agente novo, sem histórico, com cão de guarda de inatividade de 600 s.
- **Kanban** (`hermes_cli/kanban_db.py`): fila de trabalho durável com claim atômico, TTL de 15 min,
  heartbeat, dependências, chave de idempotência e bloqueio após 2 falhas seguidas.

## 12. Persistência e retomada

SQLite por perfil, acessado por `persistence_assembly.py`. Pontos relevantes:

- `sessions` com linhagem (`parent_session_id`), `messages` só de acréscimo, `session_admissions` com
  `request_id` idempotente, `worker_executions` com época do dono.
- Um lease de 300 s por sessão impede dois processos de rodarem o mesmo turno.
- Uma chamada interrompida por queda do processo recebe um resultado sintético dizendo que o efeito é
  **desconhecido** e que o estado deve ser verificado antes de repetir (`session_rules/recovery.py`).

## 13. Gateway, streaming e interrupção

- Mais de 20 plataformas de chat em `plugins/platforms/`, sobre `gateway/platforms/base.py`.
- Autorização por allowlist e pareamento por código (`gateway/pairing.py`).
- `/v1/runs` já oferece o modelo execução + eventos + aprovação + steer + stop.
- Streaming por callback de delta; a interrupção descarta a resposta parcial da chamada em curso.
- `steer`: texto do usuário inserido como mensagem `user` após o próximo resultado de ferramenta.
- Parada de emergência global (`agent/estop.py`): bloqueia trabalho novo, nunca mata o que está em
  andamento.

## 14. O que preservar e o que não portar

**Preservar:** término e orçamento, prefixo estável, alternância de papéis, planejador de
paralelismo, validação e limites de tool calls malformadas, taxonomia de erros, compactação que não
perde dados, memória curada com orçamento, efeito desconhecido na retomada, negação por padrão sem
humano, atenuação de permissões em subagentes, avanço do agendamento antes do disparo.

**Mudar de propósito:** orçamento de iterações ilimitado (a versão Go sempre tem teto); regex sobre
texto de shell (vira análise da árvore sintática); memória em arquivos (vira PostgreSQL com
procedência); registro por efeito colateral de import (vira composição explícita).

**Não portar:** atualizador, desktop/TUI, cobrança e portal da Nous, temas, geração de trajetórias e
os modos de API proprietários (Codex, Bedrock). Os adaptadores de chat ficam para depois do núcleo.
