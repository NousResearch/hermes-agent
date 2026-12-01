# Integrações do TARS

| Integração | Estado | Para quê | Observações |
| --- | --- | --- | --- |
| Telegram | Ativo | Canal principal e entrega das rotinas | Entrega das rotinas usa `TELEGRAM_HOME_CHANNEL` do `.env` |
| SearXNG | Ativo | Busca na web | Só busca: leia a página com `web_extract` antes de afirmar |
| MCP Brasil | Ativo | Dados públicos brasileiros (548 tools) | Achar com `tool_search` em português; apelidos em `docker/mcp-brasil/search-aliases.yaml` |
| Memória holographic | Ativa | Fatos de longo prazo, local | Não manda dados para fora da máquina |
| Ollama | Ativo | Modelos locais | Útil para dados sensíveis |
| OpenRouter | Ativo | Modelo principal | Chave no `.env`; nunca exibir |
| Agenda e e-mail | Não conectado | Briefing completo | Sem eles, o briefing traz só data, clima e prioridades |

Para conectar algo novo: proponha ao operador, explique o que muda e espere o OK. Credenciais são configuradas por ele, nunca pelo chat.
