# ADR 0010 — A entrega é um fork do Hermes Agent

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto D
- **Relacionados:** [0002](0002-tools-como-servidor-mcp.md), [0006](0006-context-files-e-skills.md), [0007](0007-empacotamento-e-superficie-de-tools.md), [0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md)

## Contexto

O CA-24 pede que o repositório contenha "o Hermes Agent configurado com todas as customizações". O dono do repositório decidiu que a entrega é um fork do Hermes (`Shogo-miya/hermes-agent`), com os arquivos da consultora ao lado do código dele.

Isso tem três efeitos que as demais decisões precisam respeitar:

- a raiz do repositório já tem `AGENTS.md`, `README.md`, `.env.example`, `SOUL.md`, `skills/` e scripts de setup, todos do Hermes;
- a versão do Hermes deixa de ser uma coisa a fixar por fora;
- a consultora roda de dentro de um repositório de código, e o Hermes se comporta diferente nesse caso.

## Decisão

1. **O repositório da entrega é um fork do Hermes Agent.** O que é da consultora fica em lugares próprios: `docs/`, `.hermes.md`, `hermes_home/`, `consultora/` (servidor MCP, lançador e roteiros) e os quatro scripts `consultora.*` e `setup-consultora.*`.
2. **O código do Hermes não é alterado.** As customizações são configuração, arquivos de contexto, skills e o servidor MCP. Uma mudança no código do Hermes pede um ADR próprio, dizendo qual arquivo muda e por quê.
3. **A versão do Hermes é o commit do fork.** O fork partiu do commit `3276cd5b` da branch main do projeto original, de 16/12/2026. O README registra esse commit.
4. **O `README.md` da raiz é o da consultora.** O do Hermes é preservado como `README.hermes.md`, com um link no README da consultora. É o primeiro arquivo que o avaliador abre, e é ele que o CA-24 e o CA-25 pedem.
5. **O `AGENTS.md` da raiz tem duas partes:** o guia de desenvolvimento da consultora e, depois, o guia do Hermes como veio do projeto original ([ADR 0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md)).
6. **Nomes que já são do Hermes não são reaproveitados**, com a exceção do README (item 4) e do `AGENTS.md` (item 5):

| O que a consultora precisa | Já existe na raiz | Onde fica |
|---|---|---|
| Exemplo de variáveis de ambiente | `.env.example` | `hermes_home/.env.example` |
| Planilha da despensa | a pasta `data/` é ignorada pelo `.gitignore` | `docs/despensa_dona_maria.xlsx` |
| Persona | `SOUL.md` | `hermes_home/SOUL.md`, que é o que o Hermes lê |
| Skills | `skills/` (as que vêm com o Hermes) | `hermes_home/skills/cardapio/` |
| Scripts de setup | `setup-hermes.sh`, `setup-hermes.ps1` | `setup-consultora.sh`, `setup-consultora.ps1` |
| Script de conversa | o `hermes` do ambiente de desenvolvimento | `consultora.sh`, `consultora.ps1` |
| Código Python | os pacotes do Hermes (`agent/`, `tools/`, ...) | `consultora/`, projeto próprio com `pyproject.toml` e `uv.lock` |

Arquivos do Hermes alterados: `AGENTS.md` e `README.md` (este, renomeado e substituído). Nenhum outro.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Repositório só da consultora, com o Hermes instalado à parte | Mais leve de clonar e de ler, mas a versão do Hermes dependeria de um passo de instalação com commit fixado, e o avaliador não teria o Hermes configurado em um lugar só. Descartada pelo dono do repositório. |
| Fork com as tools escritas no core do Hermes | Rejeitada no [ADR 0002](0002-tools-como-servidor-mcp.md): código da consultora misturado ao do Hermes e conflito a cada sincronização. |
| Hermes como submódulo git de um repositório da consultora | Mantém as histórias separadas, mas o avaliador precisa clonar com submódulos, e um clone sem eles falha de um jeito pouco claro. |
| Perfil distribuível do Hermes (`hermes profile install <url>`) | O Hermes tem esse recurso, e ele aceita um repositório git ou uma pasta local. Não foi avaliado. Fica como opção se o fork se mostrar pesado demais. |
| README do Hermes mantido na raiz, com um aviso apontando para o da consultora | Menos diferença em relação ao original, mas o avaliador precisaria de um clique a mais para chegar ao que veio ver. |

## Consequências

- O avaliador clona um repositório grande, em que a maior parte dos arquivos é do Hermes. O README diz logo no começo onde está o que é da consultora.
- **O Hermes trata o fork como um projeto de programação.** Em sessão interativa dentro de um repositório de código, ele acrescenta ao prompt um resumo de trabalho de programação e um retrato do git. A configuração desliga isso ([ADR 0006](0006-context-files-e-skills.md)).
- **A documentação do Hermes está no próprio fork**, em `apps/docs/content/en/`, na versão do commit. Os ADRs apontam para ela, não para o site.
- **`pyproject.toml` do Hermes referencia `README.md`** como descrição do pacote. O arquivo continua existindo, agora com o texto da consultora; nada quebra, e a descrição do pacote não é usada na entrega.
- **O `scripts/check` do Hermes falha neste fork** em pelo menos um ponto: ele limita o `AGENTS.md` da raiz a 12.100 caracteres, e com as duas partes o arquivo tem cerca de 16.300. É aceito: a checagem protege o orçamento de contexto de quem desenvolve o Hermes, e a consultora não carrega esse arquivo.
- **Uma vez commitado, o código de `consultora/` passa a ser julgado pelas checagens do Hermes** (`ruff` e as regras de saúde de código), que varrem todo arquivo Python do repositório. O que elas apontam ainda não foi levantado.
- **A integração contínua do projeto original não roda no fork.** Os fluxos usam executores que o fork não tem, e as Actions vêm desligadas em um fork. Nenhuma falha de checagem bloqueia a entrega.
- **`HERMES_HOME` dentro do checkout é um caso que o instalador do Windows recusa**, porque as ferramentas baixadas iriam para dentro do repositório. O setup da consultora usa o caminho de desenvolvimento e aponta `HERMES_RUNTIME_DIR` para fora ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)).
- **Sincronizar com o projeto original é um merge**, com conflito esperado em `AGENTS.md` e `README.md`. Para a entrega do desafio, o fork fica parado no commit de partida.

## Evidências

Lido no código do fork (commit `3276cd5b`):

- Limite do `AGENTS.md` da raiz: `ROOT_MAX_CHARS = 12_100` (`scripts/ci/check_agents_md_size.py:27-28`).
- `readme = "README.md"` (`pyproject.toml:9`).
- A integração contínua roda em `pull_request` e em `push` para `main`, em executores `blacksmith-*` (`.github/workflows/ci.yaml`).
- O instalador do Windows recusa `HERMES_HOME` dentro do checkout (`scripts/install.ps1:348-363`).
- Postura de código em repositório de código (`hermes_cli/config_defaults.py:183-189`).
- `.gitignore` da raiz ignora `data/` (linha 36) e `.hermes/` (linha 203); não ignora `consultora/`, `hermes_home/`, `.hermes.md` nem `docs/*.xlsx`.

Rodado na fatia 0 (Windows 11, 16/12/2026):

- O caminho de desenvolvimento funcionou com `HERMES_HOME` em `hermes_home/` e `HERMES_RUNTIME_DIR` fora do checkout.
- `git check-ignore`: `consultora/`, `.hermes.md`, `hermes_home/config.modelo.yaml`, `hermes_home/SOUL.md` e os quatro scripts não são ignorados; `hermes_home/.env`, `hermes_home/config.yaml`, `consultora/.venv/` e `consultora/var/` são.
- O `AGENTS.md` da raiz tinha 11.988 caracteres no commit de partida e tem 16.716 bytes hoje.

## Em aberto

- **Decidir o que fazer com o resultado de `python scripts/check`**, que rodou em 17/12/2026 (Windows 11, branch `feat/fatia-1-despensa`) e terminou com `25 checks, FAILED` em onze:
  - `ruff`: seis apontamentos, todos em `consultora/tests/`. Cinco são `verbose-decimal-constructor` (`Decimal("30")` no lugar de `Decimal(30)`) e um é `useless-expression` (`turno.resultado` solto dentro de um `pytest.raises`, em `test_roteiros_eventos.py:55`). Nenhum em `consultora/cardapio/`, `consultora/roteiros/` ou `consultora/hermes_local.py`.
  - `health`: passou, com `no measured files changed`. As regras de saúde de código não medem os arquivos de `consultora/`.
  - `agents-md`: `AGENTS.md: 17739 chars > 12100 cap`, e sete cadeias raiz + área acima de 30.600. Já era esperado.
  - `dotenv-readers`, `profile-archives` e `backend-imports`: todos os apontamentos estão em `hermes_home/cache/` e `hermes_home/installs/`, que são o ambiente que o Hermes instala dentro do `HERMES_HOME`. Os arquivos não são versionados, mas as checagens varrem o disco. É consequência de o `HERMES_HOME` ficar dentro do checkout ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)).
  - `detached-spawns`, `profile-create-entry`, `tool-discovery`, `os-marker-fakes`, `shims` e `desktop-design-tokens`: `timed out after 900s`. A causa não foi investigada; a suspeita é a mesma varredura do `hermes_home/`, e a máquina ficou suspensa durante parte da execução.
  
  Decidido pelo dono em 17/12/2026 sobre o ruff: o `useless-expression` foi corrigido (`_ = turno.resultado`), e os cinco `Decimal("...")` ficam, porque os testes seguem a convenção de criar valor de dinheiro e de quantidade sempre a partir de texto. O ruff continua apontando esses cinco.

  Decidido pelo dono em 17/12/2026 sobre o `hermes_home/`: **aceitar que `scripts/check` não fica verde neste fork.** A alternativa, tirar o `hermes_home/` da varredura, mexeria em `scripts/`, que é código do Hermes, contra a decisão deste ADR. O que se aceita com isso: `scripts/check` deixa de servir como portão de qualidade do repositório inteiro, e o gancho de `pre-push` do Hermes não deve ser instalado, porque barraria todo push. A qualidade do código da consultora é conferida pelo `pytest` de `consultora/` e, quando for o caso, pelo `ruff` apontado só para `consultora/`. Nenhuma checagem bloqueia a entrega, porque a integração contínua do projeto original não roda no fork (Consequências, acima). Fica sem investigação a causa das seis checagens que estouraram o tempo.
- **Máquina limpa, Linux e macOS.** O setup só rodou no Windows, na máquina de desenvolvimento.
- O texto completo do README, com a justificativa de arquitetura que o CA-25 pede, fecha na fatia 7. Hoje ele é um resumo com os links.

## Como verificar

- Em uma máquina limpa, clonar o fork e seguir só o README leva a uma conversa funcionando (CA-24).
- `git diff 3276cd5b --stat` mostra, entre os arquivos que já existiam no Hermes, mudança só em `AGENTS.md` e `README.md`.
- `git status` depois de uma sessão completa não mostra arquivo novo fora do que os `.gitignore` cobrem.
