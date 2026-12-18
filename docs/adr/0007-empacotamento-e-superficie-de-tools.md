# ADR 0007 — Empacotamento, tools ligadas e entrada da planilha

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto A (como a planilha chega ao agente) e ponto D
- **Relacionados:** [0002](0002-tools-como-servidor-mcp.md), [0004](0004-memoria-do-hermes.md), [0010](0010-entrega-como-fork-do-hermes.md), [0011](0011-barreiras-contra-acao-indevida.md)

## Contexto

Três perguntas práticas:

1. **Como o avaliador sobe o agente igual ao da demo?** (CA-24, RNF-06, RNF-07). O Hermes guarda configuração, `SOUL.md`, skills, sessões e chaves em um diretório de dados, que a variável `HERMES_HOME` troca ([configuration](../../apps/docs/content/en/user-guide/configuration.mdx), [installation](../../apps/docs/content/en/getting-started/installation.md)). Não existe `config.yaml` por projeto. O repositório é um fork do Hermes ([ADR 0010](0010-entrega-como-fork-do-hermes.md)), então o código do Hermes já está no clone.
2. **Quais tools o modelo enxerga?** O Hermes vem com terminal, execução de código, edição de arquivos, navegador, delegação a subagentes e agendamento ([tools](../../apps/docs/content/en/user-guide/features/tools.md), [toolsets](../../apps/docs/content/en/reference/toolsets-reference.md)). A spec diz que número que não saiu de uma tool é defeito (CA-19b) e que o estado só muda por tool (RNF-05).
3. **Como a planilha chega ao agente?** (ponto A da spec; CA-01).

## Decisão

### 1. `HERMES_HOME` dentro do repositório, com um modelo de configuração

A pasta `hermes_home/` traz o que define o agente. Só estes arquivos são versionados:

```
hermes_home/
  config.modelo.yaml   # modelo, web, mcp_servers, memória, toolsets
  SOUL.md
  .env.example         # as chaves que o avaliador preenche
  .no-bundled-skills   # marcador: não copiar as skills que vêm com o Hermes
  skills/cardapio/     # as seis skills do ADR 0006
  .gitignore           # ignora todo o resto
```

- **O arquivo versionado é `config.modelo.yaml`, não `config.yaml`.** O Hermes reescreve o `config.yaml` em uso (acrescenta plugins padrão, reformata listas). O lançador copia o modelo para `config.yaml` a cada início; quem muda a configuração muda o modelo.
- **`hermes_home/.gitignore` ignora tudo e libera só a lista acima.** O Hermes grava muita coisa ali (`state.db`, `sessions/`, `logs/`, `auth.json`, `.env`, `installs/`, `profiles/`). O `.gitignore` do Hermes, na raiz, não foi alterado.
- **As ferramentas que o Hermes baixa ficam fora do repositório**, em `HERMES_RUNTIME_DIR` (`%LOCALAPPDATA%\consultora-cardapio\runtime` no Windows, `~/.local/share/consultora-cardapio/runtime` nos demais).

### 2. Dois scripts por sistema e um lançador

| Arquivo | O que faz |
|---|---|
| `setup-consultora.ps1`, `setup-consultora.sh` | Preparam o ambiente do Hermes pelo caminho de desenvolvimento (`setup-hermes` em modo só-runtime), instalam as dependências do servidor MCP em `consultora/.venv` pelo `uv.lock`, criam `hermes_home/.env` a partir do exemplo e gravam nele os quatro caminhos absolutos |
| `consultora.ps1`, `consultora.sh` | Abrem a conversa, ou repassam qualquer argumento ao `hermes` |
| `consultora/hermes_local.py` | O lançador: aponta `HERMES_HOME` e `HERMES_RUNTIME_DIR`, refaz o `config.yaml` a partir do modelo e roda o `hermes` da raiz do repositório, onde está o `.hermes.md` |

O avaliador clona, roda o script de setup, preenche as chaves em `hermes_home/.env` e roda o script de conversa.

### 3. Só as tools necessárias

Ficam ligados quatro toolsets:

| Toolset | Para quê |
|---|---|
| `cardapio` | Contas e estado ([ADR 0002](0002-tools-como-servidor-mcp.md)) |
| `web` | Buscar e ler receitas ([ADR 0005](0005-busca-na-web.md)) |
| `skills` | Carregar o procedimento de cada etapa ([ADR 0006](0006-context-files-e-skills.md)) |
| `clarify` | Fazer pergunta estruturada à usuária |

```yaml
platform_toolsets:
  cli: [web, skills, clarify, cardapio]
agent:
  coding_context: "off"
  disabled_toolsets: [terminal, file, code_execution, browser, delegation, cronjob,
                      memory, session_search, vision, image_gen, tts, todo,
                      computer_use, connections, kanban, video, video_gen, x_search,
                      mobile_device, a2a]
```

São duas camadas, e as duas são necessárias:

- **`platform_toolsets.cli` liga só o que está na lista** entre os toolsets do próprio Hermes, e restringe os servidores MCP aos nomeados. A plataforma `cli` vale para a conversa interativa e para `hermes chat -q`.
- **`agent.disabled_toolsets` é aplicada por último e vence qualquer outra configuração.** Ela é a única que segura toolset de plugin: um plugin ligado acrescenta o toolset dele mesmo que não esteja na lista acima. É o caso de `mobile_device`, do plugin de celular que o Hermes instala por padrão, com 16 tools que ficam ocultas até parear um aparelho.

Motivos para a superfície mínima:

- **Sem `terminal` e `code_execution`, o modelo não tem onde fazer conta por fora.** O CA-19b deixa de depender de instrução.
- **Sem `file`, o modelo não edita o JSON de estado nem a planilha.** A invariante do RNF-05a só pode ser quebrada por um defeito na tool, que é o que os testes cobrem. A planilha continua somente leitura (seção 5 da spec).
- **Menos tools, escolha mais certeira e prompt menor.** O modelo decide entre poucas opções, todas do domínio, e a lista de tools pesa menos em cada chamada ([ADR 0001](0001-modelo-e-provedor.md)).
- **Menos risco na máquina do avaliador.** O terminal do Hermes roda, por padrão, com o mesmo acesso do usuário.

O arquivo de resumo do cardápio (CA-23b) é escrito por uma tool do servidor MCP, com os números das tools, e não pelo modelo.

### 4. A planilha: caminho padrão configurável, com opção de indicar outro

A tool de leitura da despensa recebe um caminho opcional. Sem argumento, lê o caminho da variável `DESPENSA_XLSX`, cujo padrão é `docs/despensa_dona_maria.xlsx`. Se ela disser na conversa que o arquivo está em outro lugar, o agente passa o caminho e a tool valida que o arquivo existe e é um `.xlsx` com as abas `Despensa` e `Precos`.

Nos dois casos o agente confirma com ela o que leu (CA-01). A planilha é copiada para o estado na primeira leitura ([ADR 0003](0003-armazenamento-do-estado.md)); as contas seguintes usam o estado, não o arquivo.

### 5. Versões e segredos

- A versão do Hermes é o commit deste repositório ([ADR 0010](0010-entrega-como-fork-do-hermes.md)).
- As dependências do servidor MCP têm versão fixada em `consultora/uv.lock`, e o setup instala com `--frozen`.
- `hermes_home/.env.example` lista as três chaves que o avaliador preenche: `OPENAI_API_KEY`, `OPENROUTER_API_KEY` (opcional) e `TAVILY_API_KEY`. Os quatro caminhos (`CONSULTORA_DIR`, `CONSULTORA_PYTHON`, `ESTADO_PATH`, `DESPENSA_XLSX`) são gravados pelo setup. Nenhuma chave no repositório (RNF-07).

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Versionar o `config.yaml` direto | Era a primeira proposta. O Hermes reescreve o arquivo ao rodar, e o `git status` ficaria sujo depois de cada sessão. |
| Um `HERMES_HOME` fora do repositório, copiado pelo setup | O avaliador não veria a configuração ao lado do código, e uma mudança no repositório pediria rodar o setup de novo. |
| Script que copia os arquivos para o `~/.hermes` do avaliador | Mistura com a configuração pessoal dele e pode sobrescrever o que ele já tem. |
| Perfil do Hermes (`hermes profile create`) como forma de entrega | Isola bem, mas o perfil mora dentro do diretório de dados, fora do que é versionado. Perfis são usados só para isolar os roteiros ([ADR 0008](0008-roteiros-de-conversa.md)). |
| Imagem Docker com tudo pronto | Reproduz melhor, mas a conversa interativa no terminal e a planilha exigem montar volume e TTY. Boa opção futura. |
| Só a lista de `platform_toolsets`, sem a de bloqueio | Não segura toolset de plugin. |
| Só a lista de bloqueio | Um toolset que o Hermes venha a criar entraria ligado sem ninguém decidir. |
| Deixar todas as tools ligadas e proibir por instrução | É o que o RNF-00 rejeita: instrução é reforço, não garantia. |
| Planilha lida pelo modelo com tool de arquivo | Um `.xlsx` é binário, e a leitura com validação e decimal tem de ser código (CA-02, CA-03, RNF-01b). |

## Consequências

- Setup em três passos: script de setup, preencher as chaves, script de conversa.
- O `config.modelo.yaml` é a documentação viva das decisões dos ADRs 0001, 0002, 0004, 0005, 0006 e deste.
- O agente não consegue fazer nada fora do domínio (rodar comando, abrir arquivo, navegar). Se ela pedir algo assim, ele diz que não faz.
- **Dois limites da seleção por toolset.** O toolset `skills` traz junto a tool `skill_manage`, que cria e edita skills, e não há como tirar só ela; com `skills.write_approval: true` ([ADR 0004](0004-memoria-do-hermes.md)), o que ela escrever fica pendente. E em sessão de uma pergunta só o Hermes retira `clarify` por conta própria, então os roteiros rodam sem ela.
- **`hermes_home/installs/` guarda o ambiente Python do Hermes, com uma cópia inteira do código-fonte.** O git ignora, mas buscas no diretório e ferramentas que varrem o disco encontram tudo em dobro. Quem procura código do Hermes deve excluir `hermes_home/`.
- **O Hermes não restringe as permissões de `hermes_home/`** por ele estar dentro do diretório de instalação, e avisa no log. O `.env` com as chaves fica com a permissão padrão da pasta do usuário. É aceito para uma máquina de avaliação.
- **O Hermes instala plugins padrão no primeiro uso** (`google`, `hermes-mobile-app-connector`, `qqbot`, `weixin`), em segundo plano. Nenhum deles põe tool na conversa com a configuração acima.

## Evidências

Lido no código do fork (commit `3276cd5b`):

- `platform_toolsets.<plataforma>` como lista explícita, com nomes de servidor MCP (`tools/toolsets.py:985-1064`, `:1107-1128`); a plataforma é `cli` para toda superfície local (`gateway/session_policy.py:737-798`).
- Toolsets de plugin entram além da lista (`tools/toolsets.py:941-953`, `:1033-1034`).
- `agent.disabled_toolsets` existe (`hermes_cli/config_defaults.py:262`) e é aplicada por último (`tools/toolsets.py:1048-1054`).
- Os nomes de toolset usados existem (`tools/toolsets.py:91-245`); `a2a`, `kanban`, `video`, `video_gen` e `x_search` já vêm desligados (`tools/toolsets.py:731`).
- O toolset `skills` contém `skills_list`, `skill_view` e `skill_manage` (`tools/toolsets.py:120-124`); não há chave para desligar uma tool nativa isolada.
- Instalação de plugins padrão e gravação de `_default_plugins_installed` no `config.yaml` (`hermes_cli/default_plugins.py:315-387`); `security.allow_lazy_installs: false` desliga (`hermes_cli/default_plugins.py:294-308`).
- `HERMES_HOME` é respeitada em qualquer sistema (`hermes_constants.py:73-80`, `:249-256`). O modo só-runtime de `setup-hermes` instala o ambiente e sai, sem criar `.env` nem copiar skills (`setup-hermes.ps1:15`, `setup-hermes.sh:24`).
- A raiz do repositório não tem regra de `.gitignore` para `hermes_home/` nem para `consultora/`; quem ignora são os `.gitignore` de cada pasta. `data/` é ignorada na raiz (`.gitignore:36`), por isso a planilha está em `docs/`.

Rodado na fatia 0 (Windows 11, 16/12/2026):

- `hermes tools --summary` mostrou `CLI (4/23)`: `cardapio`, `Clarifying Questions`, `Skills`, `Web Search & Scraping`.
- `setup-hermes.ps1 -RuntimeOnly` saiu com 0, com `HERMES_HOME` dentro do checkout e `HERMES_RUNTIME_DIR` fora.
- Depois do primeiro comando, o `config.yaml` ganhou `_default_plugins_installed` e teve a lista de `disabled_toolsets` reformatada. Daí o modelo versionado.
- `git status` depois das sessões não mostrou arquivo novo dentro de `hermes_home/` nem de `consultora/`.
- `hermes_home/logs/errors.log`: `Not restricting permissions on ...\hermes_home: it is inside the hermes-agent install directory`.
- A planilha está em `docs/despensa_dona_maria.xlsx`.

Rodado na fatia 1 (Windows 11, 17/12/2026):

- A decisão 4 está implementada na tool `ler_despensa` (`consultora/cardapio/servidor.py`): caminho opcional, padrão em `DESPENSA_XLSX`, validação de arquivo, extensão, abas e colunas em `consultora/cardapio/planilha.py`. Caminho relativo indicado na conversa é recusado. Sem `DESPENSA_XLSX` o servidor sobe e a tool devolve erro pedindo o caminho. Cobertos por `consultora/tests/test_planilha.py` e `test_servidor.py`.
- `python consultora/hermes_local.py mcp test cardapio`: `✓ Connected (3283ms)`, `✓ Tools discovered: 4`.

## Em aberto

- ~~`hermes_home/.env.example` ainda não existe.~~ Resolvido em 17/12/2026: o arquivo foi criado com as três chaves da decisão 5, vazias. Evidência: `git check-ignore -v hermes_home/.env.example` mostra a regra `!.env.example`, e o `.env` local foi gerado a partir dele.
- ~~**Rodar de novo `tools --summary`** com `mobile_device`, `a2a` e `coding_context: "off"` na configuração.~~ Confirmado em 17/12/2026 (Windows 11): `python consultora/hermes_local.py tools --summary < /dev/null` imprime `CLI (4/23)` com `cardapio`, `Clarifying Questions`, `Skills` e `Web Search & Scraping`. O comando roda por script quando a entrada padrão está fechada; a versão anterior deste item dizia que ele exigia terminal interativo.
- **Onde a tool grava o arquivo de resumo do cardápio** (CA-23b). Proposta: variável `RESUMO_DIR`, com padrão na mesma pasta do estado. Decide-se na fatia 7.
- **`security.allow_lazy_installs: false`** evitaria a instalação de plugins que a consultora não usa. Não foi testado: pode impedir alguma instalação de que o Hermes precise no primeiro uso.
- **Linux e macOS.** `setup-consultora.sh` e `consultora.sh` foram escritos e não foram executados.
- **Máquina limpa.** O setup só rodou na máquina de desenvolvimento.

## Como verificar

- Em uma máquina limpa, seguir só o README leva a uma conversa funcionando.
- `.\consultora.ps1 tools --summary` lista apenas os quatro toolsets ligados.
- Pedir ao agente "roda um comando pra mim" ou "abre o arquivo de estado": ele não tem tool para isso.
- `git grep` por padrões de chave não encontra segredo; `hermes_home/.env` está ignorado.
- `git status` depois de uma sessão completa não mostra arquivo novo.
- Sem a planilha no caminho padrão, a tool devolve erro claro e o agente pede o caminho a ela (RNF-08).
