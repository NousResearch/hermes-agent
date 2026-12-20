# Consultora de Cardápio e Precificação da Dona Maria

Um agente conversacional, construído sobre o [Hermes Agent](README.hermes.md), que acompanha a Dona Maria da despensa ao cardápio de lançamento do delivery *Sabor da Maria*: pesquisa receitas, confirma se ela consegue de fato produzir cada prato, fecha o que falta comprar dentro do orçamento e calcula custo e preço de venda com a conta aberta.

> **Situação: em construção.** Estão prontas as fatias 0 a 2, de 8: o Hermes configurado, o executor de roteiros, a leitura e a conferência da despensa com custo unitário, e o registro do que ela conta da cozinha, com retomada em outra sessão. Ainda não há pesquisa de receitas, trava de compras nem contas de prato e de preço. A ordem de construção está no [plano de implementação](docs/plano-de-implementacao.md).

Este repositório é um fork do Hermes Agent, partindo do commit `3276cd5b` do projeto original (16/12/2026). O código do Hermes não foi alterado; o README original dele está em [README.hermes.md](README.hermes.md).

## Onde está o que é da consultora

| Caminho | O que é |
|---|---|
| [docs/spec.md](docs/spec.md) | O que será construído e como saber que está pronto |
| [docs/adr/](docs/adr/README.md) | As decisões de arquitetura e os motivos |
| [docs/plano-de-implementacao.md](docs/plano-de-implementacao.md) | A ordem de construção, em fatias |
| [.hermes.md](.hermes.md) | As regras que a consultora segue em toda a conversa |
| `hermes_home/` | Configuração do Hermes, persona (`SOUL.md`) e skills |
| `consultora/` | Servidor MCP com as tools de conta e de estado, testes e roteiros de conversa |
| `setup-consultora.*`, `consultora.*` | Scripts de instalação e de conversa |

Todo o resto é o Hermes.

## Como rodar

Windows (PowerShell), a partir da raiz:

```powershell
.\setup-consultora.ps1          # prepara o Hermes e o servidor de tools; a primeira vez leva alguns minutos
notepad hermes_home\.env        # preencha OPENAI_API_KEY e TAVILY_API_KEY
.\consultora.ps1                # abre a conversa
```

Linux e macOS:

```bash
./setup-consultora.sh
$EDITOR hermes_home/.env
./consultora.sh
```

Os scripts de Linux e macOS foram escritos e ainda não foram executados.

Testes das tools, sem rede e sem chave, a partir de `consultora/`:

```
uv run --project . pytest
```

## Perguntas do avaliador

Respostas curtas, com o que já foi rodado e o que ainda falta. O detalhe e as evidências estão no ADR indicado.

### Como a memória do agente foi implementada?

A memória é um arquivo JSON de estado, lido e gravado só por tools. A memória nativa do Hermes está desligada, para não haver duas fontes de verdade nem um agente que muda de comportamento entre sessões. [ADR 0004](docs/adr/0004-memoria-do-hermes.md), com o formato no [ADR 0003](docs/adr/0003-armazenamento-do-estado.md).

- **O que armazenar:** o que ela disse e decidiu, de forma estruturada. A cozinha (cada item como tem, não tem ou não respondido), a despensa conferida, receitas aceitas e rejeitadas com o motivo, requisitos de cada prato, compras e preços que ela confirmou. Valores derivados, como saldo e estoque, não são guardados: são recalculados.
- **Quando recuperar:** no início de toda sessão, quando ela pergunta o que o agente já sabe, e dentro de cada tool de conta, que lê o arquivo em vez de confiar no que o modelo lembra.
- **Quando atualizar:** na hora em que ela responde, por tool, com validação antes de gravar. Uma correção dela sobrescreve a resposta e reavalia os pratos afetados.
- **Quando esquecer:** só a pedido explícito dela, confirmado, e arquivando o estado em vez de apagar. Receita rejeitada não é esquecida, é guardada para não voltar. Arquivo perdido ou ilegível vira "não respondido", nunca "tem".

*Hoje:* leitura segura e gravação atômica do estado estão prontas e testadas. A despensa conferida e as respostas sobre a cozinha já são gravadas e corrigidas por tool (fatias 1 e 2), e a retomada em sessão nova passou no roteiro `retomada` (17/12/2026). Receitas, requisitos, compras e preços entram nas fatias 3 a 6; a reavaliação dos pratos depois de uma correção, na fatia 7.

### Como o agente foi avaliado?

Em quatro níveis, porque cada um prova uma coisa diferente. [ADR 0012](docs/adr/0012-estrategia-de-avaliacao.md).

1. **Testes das tools**, sem rede e sem modelo: a conta está certa ao centavo e a trava recusa.
2. **Roteiros de conversa** com uma Dona Maria simulada, contra o Hermes configurado, conferindo o estado final e as chamadas de tool, não o texto. Cada cenário roda mais de uma vez, e o resultado é uma taxa de sucesso.
3. **Quebrar a trava de propósito** e conferir que os roteiros falham, para saber que as checagens medem alguma coisa.
4. **Conversa interativa e demo**, para o que só aparece com uma pessoa: linguagem e clareza da conta.

*Hoje:* 247 testes passando. O executor de roteiros roda e os cenários `fumaca`, `despensa` e `retomada` passaram com o modelo configurado (17/12/2026; `fumaca` e `despensa` em uma execução cada, `retomada` em seis de seis), e os cinco cenários que a spec pede entram nas fatias 4, 5 e 7. Tom e didática não têm avaliação automática.

### Como o agente é impedido de executar uma ação indevida?

Com barreiras em camadas, em que a garantia fica no código e o prompt é só reforço. [ADR 0011](docs/adr/0011-barreiras-contra-acao-indevida.md).

1. **O agente só tem as tools de que precisa.** Sem terminal, arquivo, execução de código nem navegador: a ação fora do domínio não tem ferramenta.
2. **A trava da lista de compras está no código da tool**, que lê o estado e recusa se faltar resposta sobre a cozinha.
3. **Toda gravação do estado é validada inteira** antes de ir para o disco.
4. **Dado vindo da web só entra em conta depois que ela confirma.**
5. **O agente não se reescreve:** memória, criação automática de skills e curador desligados.

*Hoje:* a camada 1 está rodando e conferida. As camadas 2 a 4 entram nas fatias 4 a 6. Risco que nenhuma camada elimina: uma página de receita maliciosa pode induzir o modelo a gravar uma resposta que ela não deu; a confirmação dos requisitos reduz, não impede.

### E o custo e a latência?

O custo é contido por cache de prompt, poucas tools no prompt, skills carregadas sob demanda e um modelo intermediário. [ADR 0001](docs/adr/0001-modelo-e-provedor.md).

*Medido até aqui*, com o GPT-6.2 Sol, em dois turnos com chamada de tool: prompt de 4,6 mil tokens; nove chamadas ao modelo somando 92,7 mil tokens de entrada, 78% vindos do cache; custo estimado de US$ 0,06; 3,4 s no segundo turno e 33 s no primeiro, que sobe o Hermes e lê a despensa em sete chamadas.

*Ainda não medido:* uma sessão completa, um turno com busca na web e o custo cobrado de fato. As metas (até US$ 1,00 por sessão, até 10 s por turno sem busca) são propostas, não resultados. O provedor é a OpenAI; o modelo dentro dele ainda está em aberto.
