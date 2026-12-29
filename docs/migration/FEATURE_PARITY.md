# Matriz de paridade funcional

**Status:** ✅ implementado e testado · 🟡 parcial · ⬜ não iniciado · ⏸ adiado · 🚫 fora de escopo.

"Testado" significa teste automatizado, com PostgreSQL real quando há banco e Chromium real no navegador.

**Nenhum run foi feito com o modelo real.** Os testes do motor falam por HTTP com um provedor
roteirizado. O que depende da chave da NVIDIA está como 🟡.

## Núcleo

| Componente original | Responsabilidade | Arquivos de origem | Dependências | Equivalente em Go | Estratégia | Critérios de aceitação | Status |
|---|---|---|---|---|---|---|---|
| Agent Loop | Conduzir um turno até a resposta | `agent/conversation_loop.py`, `agent/turn_*.py` | Provedor, ferramentas, sessão | `internal/agent` | Reescrita como máquina de estados persistida | Múltiplas rodadas; ordem dos resultados; sempre termina | ✅ |
| Orçamento | Limitar iterações | `agent/iteration_budget.py` | — | `internal/agent` | Teto obrigatório; soma tokens e tempo | Esgotar gera fechamento com motivo | ✅ |
| Validação de tool calls | Rejeitar chamadas malformadas | `agent/turn_tool_validation.py` | Registro | `internal/agent` | Regras simplificadas, mesma garantia | Argumento cortado nunca executa; três strikes encerram | ✅ |
| Portões contra loop | Deter repetição | `agent/tool_guardrails.py` | — | `internal/agent` | Porte das regras principais | Terceira chamada idêntica não roda | ✅ |
| Paralelismo | Planejar o lote | `agent/tool_dispatch_helpers.py` | — | `internal/agent` | Porte direto do algoritmo | Escritor nunca roda junto de leitor do mesmo caminho | ✅ |
| Provedor de LLM | Falar com o modelo | `agent/transports/chat_completions.py`, `plugins/model-providers/` | HTTP | `internal/llm`, `openaicompat` | Porta neutra + adaptador | Streaming, tool calls, uso, reasoning; **chamada real pendente** | 🟡 |
| NVIDIA NIM + Kimi | Ajustes do fornecedor | `plugins/model-providers/nvidia`, `agent/moonshot_schema.py`, `agent/reasoning_effort.py` | Provedor | `internal/llm/nvidia` | Porte das regras | Schema aceito pelo Kimi; esforço ajustado; **chamada real pendente** | 🟡 |
| Classificação de erros | Decidir a recuperação | `agent/error_classifier.py` | — | `internal/llm` | Taxonomia reduzida | 401, 402, 404, 413, 429, 5xx, estouro de contexto, rede | ✅ |
| Retry e fallback | Sobreviver a falhas | `agent/retry_utils.py`, `agent/turn_api_error.py` | Classificação | `internal/llm/resilient` | Decorador do provedor | Respeita `Retry-After`; troca de provedor; cancela na espera | ✅ |
| Prompt de sistema | Montar e congelar | `agent/system_prompt.py`, `agent/prompt_builder.py` | Memória, skills | `internal/agent` | Camadas estável → contexto → volátil | Bytes idênticos entre chamadas da sessão | ✅ |
| Compactação | Caber na janela | `agent/compaction/` | Modelo auxiliar | `internal/contextwindow` | Poda + resumo estruturado | Par chamada/resultado intacto; falha não perde dados | ✅ |
| Sessões | Persistir conversas | `persistence/`, `hermes_state.py` | SQLite | `internal/conversation`, `repository/postgres` | Novo esquema | Retoma após reinício; isolada por usuário | ✅ |
| Lease de turno | Um executor por sessão | `agent/turn_facade_lease.py` | Banco | `repository/postgres` | Lease + token de cerca | Dono antigo não grava | ✅ |
| Recuperação de queda | Não duplicar efeitos | `session_rules/recovery.py` | Sessão | `internal/agent` | Registro estruturado | Efeito desconhecido não é repetido | ✅ |
| Steer e interrupção | Redirecionar e parar | `agent/interrupt_control.py` | — | `internal/agent` | Entrada durável por run | Steer entra após resultado; cancelar para a ferramenta | ✅ |
| Streaming | Entregar em tempo real | `agent/stream_delivery.py` | Provedor | `transport/http` (SSE) | Eventos tipados | Reconexão por `seq` | ✅ |

## Ferramentas e segurança

| Componente original | Responsabilidade | Arquivos de origem | Dependências | Equivalente em Go | Estratégia | Critérios de aceitação | Status |
|---|---|---|---|---|---|---|---|
| Registro | Descobrir ferramentas | `tools/registry.py`, `tools/toolsets.py` | — | `internal/tools` | Composição explícita | Duplicata e schema inválido falham na inicialização | ✅ |
| Executor | Rodar com controle | `agent/tool_executor.py`, `tools/calls.py` | Aprovação | `internal/tools` | Pipeline único | Timeout, panic, cancelamento, auditoria | ✅ |
| Aprovações | Pedir confirmação | `approval/gate.py` | Sessão | `internal/permissions` | Estado durável, não thread bloqueada | Vale só para os argumentos exatos; expira | ✅ |
| Comandos perigosos | Bloquear ou perguntar | `approval/detection/` | — | `internal/tools/terminal` | Árvore sintática | Bloqueio fixo resiste a aspas, wrappers e substituição | ✅ |
| Arquivos | Ler, gravar, buscar, aplicar patch | `tools/builtin/files/` | — | `internal/tools/filesystem` | `os.Root` | Não escapa da raiz, nem por link | ✅ |
| Terminal | Executar comandos | `tools/terminal_tool.py`, `terminal_backends/` | Aprovação | `internal/tools/terminal` | Só backend local | Ambiente limpo; mata o grupo | ✅ |
| Processos em segundo plano | Comandos longos | `terminal_backends/process_registry.py` | Terminal | — | — | — | ⏸ |
| Web | Buscar e extrair | `tools/web_tools*.py`, `utils/url_safety.py` | — | `internal/tools/web` | Só extração; busca exige provedor | SSRF bloqueado, inclusive em redirect | ✅ |
| Navegador | Navegar e clicar | `browser/`, `tools/browser_*` | Chromium | `internal/tools/browser` | chromedp | Abre, extrai, clica e digita em Chromium real; não alcança a rede privada | ✅ |
| Injeção | Detectar e delimitar | `approval/threat_patterns.py`, `agent/tool_dispatch_helpers.py` | — | `internal/security` | Porte dos padrões | Delimitador forjado não escapa | ✅ |
| Redação | Ocultar segredos | `agent/redact.py` | — | `internal/security` | Porte reduzido | Formatos conhecidos mascarados | ✅ |
| MCP | Ferramentas de terceiros | `tools/mcp/` | — | — | SDK oficial de Go | — | ⏸ |
| Execução de código | Python com RPC | `tools/code_execution_tool.py` | Sandbox | — | Exige sandbox | — | ⏸ |
| Visão, voz, imagem, vídeo | Multimodal | `tools/vision_tools.py`, `speech/` | Provedores | — | — | — | ⏸ |

## Memória e autonomia

| Componente original | Responsabilidade | Arquivos de origem | Dependências | Equivalente em Go | Estratégia | Critérios de aceitação | Status |
|---|---|---|---|---|---|---|---|
| Memória curada | Fatos no prompt | `tools/memory_tool*.py` | Arquivos | `internal/memory` | PostgreSQL + procedência | Lote atômico; orçamento; recusa credencial | ✅ |
| Memória semântica | Busca por significado | plugins externos | — | `internal/memory` + pgvector | Novo | Funciona sem pgvector (só texto) | ✅ |
| Busca em sessões | Recordar conversas | `tools/session_search_tool.py` | FTS5 | `internal/memory` | FTS do PostgreSQL | Nunca devolve conversa de outro usuário | ✅ |
| Revisão em segundo plano | Aprender após o turno | `agent/background_review.py` | Memória, skills | — | Tarefa `memory.review` | — | ⏸ |
| Skills | Conhecimento reutilizável | `tools/skills_tool.py`, `skills/` | — | `internal/skills` | Mesmo formato `SKILL.md` | Lê as skills do Hermes sem alteração (181 dos 185 `SKILL.md`; o resto é de outro sistema ou não tem metadados) | ✅ |
| Criação de skills | Agente propõe | `tools/skill_manager_tool.py`, `tools/skills_guard.py` | Skills | `internal/skills` | Versão + revisão obrigatória | Proposta não é carregável antes de aprovada | ✅ |
| Curador e hub | Manutenção e distribuição | `agent/curator.py`, `tools/skills_hub*.py` | Skills | — | — | — | ⏸ |
| Subagentes | Delegar | `agent/subagents/` | Loop | `internal/subagents` | Sessão filha + `errgroup` | Permissão ≤ pai; cancelamento propaga | ✅ |
| Agendamentos | Rodar no tempo | `cron/` | Loop | `internal/scheduler` | Avança antes de disparar | Um disparo por slot com vários workers | ✅ |
| Fila de trabalho | Tarefas duráveis | `hermes_cli/kanban_db*.py` | Banco | `internal/tasks` | `SKIP LOCKED` + lease | Worker morto: tarefa recuperada | ✅ |
| Parada de emergência | Pausar trabalho novo | `agent/estop.py` | — | `internal/tasks` | Chave no banco | Worker não pega tarefa nova | ✅ |

## Integrações

| Componente original | Responsabilidade | Arquivos de origem | Dependências | Equivalente em Go | Estratégia | Critérios de aceitação | Status |
|---|---|---|---|---|---|---|---|
| API de runs | Execução por HTTP | `gateway/platforms/api_server*.py` | Loop | `transport/http` | Contrato próprio, `/v1/runs` | Idempotência, eventos, aprovação, steer, cancelar | ✅ |
| CLI | Uso no terminal | `cli.py`, `hermes_cli/` | API | `cmd/cli` | Cliente enxuto | Conversa com streaming e aprovação | ✅ |
| Função na Vercel | API sem servidor | não existe | Neon | `api/index.go`, `vercel.json` | Mesmo handler, runs em fatias | Handler testado localmente; **deploy real pendente** | 🟡 |
| Gateway de chat | Telegram, Slack e outros | `gateway/`, `plugins/platforms/` | API | — | Um adaptador por vez | — | ⏸ |
| Dispositivos | Automação física | não existe no núcleo | — | `internal/devices`, `internal/gateway`, `cmd/gateway` | Novo | Resultado observado, não envio. Provado com aparelhos HTTP e TCP simulados na rede local; **hardware real pendente** | 🟡 |
| ESP32, MQTT, infravermelho | Aparelhos específicos | não existe no núcleo | — | drivers de `internal/gateway` | Contrato HTTP pronto | — | ⏸ |
| ACP | Editores | `acp_adapter/` | Loop | — | — | — | ⏸ |
| Desktop, TUI, dashboard | Interfaces | `apps/`, `ui-tui/`, `web/` | — | — | — | — | 🚫 |
| Atualizador, cobrança, portal | Produto da Nous | `hermes_cli/update_cmd*`, `agent/billing_*` | — | — | — | — | 🚫 |
| Trajetórias e avaliação | Pesquisa | `batch_runner.py`, `evals/` | — | — | — | — | 🚫 |
