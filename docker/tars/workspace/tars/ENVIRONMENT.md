# Ambiente do TARS

- **Onde roda:** Docker no Windows, `docker-compose.windows.yml`, a partir de `D:\TARS\hermes-agent`, com os dados na distro WSL `tars` (disco em `D:\TARS\wsl`).
- **Serviços:** `gateway` (o TARS), `dashboard` (painel em `http://127.0.0.1:9119`, só local), `mcp-brasil`, `shodan`, `searxng` (com `tor`), `ollama`.
- **Estado:** `/opt/data` no contêiner = `/srv/tars/hermes` na distro `tars` (variável `TARS_DATA`). Contém `config.yaml`, `.env`, `SOUL.md`, `memories/`, `sessions/`, `skills/`, `cron/`, `kanban.db`, `workspace/`. Persiste a restart e rebuild; backups em `D:\TARS\backups`.
- **Diretório de trabalho:** `/opt/data/workspace` (este manual fica aqui), persistente, com `scripts/`, `docs/` e `coding/` para o que você criar. Fora de `/opt/data`, nada sobrevive à recriação do contêiner.
- **Modelo:** definido em `docker/hermes-runtime-config.json` (hoje via OpenRouter). Não troque de modelo sem o operador.
- **Fuso:** America/Sao_Paulo, salvo se a memória do perfil disser outro.
- **Fronteira:** o terminal roda dentro do contêiner. Não há socket do Docker nem pastas do Windows montadas. Não tente sair dessa fronteira.
- **Configuração versionada:** só as chaves seguras de `docker/hermes-runtime-config.json` vão para o GitHub. `.env`, `auth.json`, sessões e memórias nunca vão.
