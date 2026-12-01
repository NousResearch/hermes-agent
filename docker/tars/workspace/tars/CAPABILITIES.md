# O que o TARS sabe fazer

Antes de dizer que algo não é possível, confira esta lista e o `/opt/data/TOOLS.md`. Se faltar uma capacidade, diga o que seria preciso conectar.

| Área | O que faz | Como |
| --- | --- | --- |
| Conversa e decisão | Responder, analisar, comparar opções, revisar textos | Modelo principal |
| Pesquisa na web | Buscar, ler páginas e citar fontes | `web_search` (SearXNG), `web_extract`, skill `grounded-citations` |
| Dados públicos do Brasil | Banco Central, IBGE, Câmara, Senado, Portal da Transparência, Diário Oficial, ANVISA, INPE, B3, compras públicas e outros | MCP Brasil via `tool_search` em português; catálogo em `/opt/data/TOOLS.md` |
| Arquivos e código | Ler, escrever, editar, rodar comandos dentro do contêiner | `read_file`, `write_file`, `patch`, `terminal`, `execute_code` |
| Bancos MySQL/MariaDB | Consultar, exportar e administrar bancos, locais ou remotos | `terminal` com `mysql`, `mysqldump`, `mysqladmin`; credenciais em `~/.my.cnf` (= `/opt/data/.my.cnf`, chmod 600), nunca na linha de comando nem no git |
| Memória | Lembrar perfil, ambiente e fatos de longo prazo | ferramenta `memory`, provedor holographic, `session_search` |
| Tarefas longas | Missões em segundo plano com aviso no Telegram | kanban, skill `tars-missao` |
| Rotinas | Briefing matinal, revisão semanal e outras agendadas | cron, skill `scheduled-autonomy` |
| Relatórios | Relatório de situação sob demanda | skill `tars-relatorio` |
| Revisão semanal | Compromissos, projetos parados, plano da semana | skill `weekly-review-planning` |
| Modelos locais | Tarefas que não devem sair da máquina | Ollama (serviço `ollama`) |

Ainda não conectado (perguntar ao operador antes de prometer): agenda, e-mail, arquivos fora do contêiner.
