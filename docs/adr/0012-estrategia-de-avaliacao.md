# ADR 0012 — Como o agente é avaliado

- **Status:** Proposto
- **Data:** 2026-12-16
- **Fecha na spec:** RNF-09, RNF-09b, RNF-10, CA-26
- **Relacionados:** [0001](0001-modelo-e-provedor.md), [0008](0008-roteiros-de-conversa.md), [0011](0011-barreiras-contra-acao-indevida.md)

## Contexto

Há duas perguntas diferentes dentro de "o agente funciona?":

1. **A parte determinística está certa?** Contas, trava, invariante, leitura da planilha. Tem resposta exata e não depende de modelo.
2. **O agente, em uma conversa de verdade, se comporta como a spec pede?** Chama a tool certa, pergunta o que falta, não fala de compras antes da hora. Depende do modelo, varia entre execuções e não tem resposta exata.

A spec trata as duas em separado (RNF-09 e RNF-09b) e deixa fora do escopo um segundo modelo avaliando tom e didática. O [ADR 0008](0008-roteiros-de-conversa.md) decide como os roteiros rodam. Faltava dizer o que cada forma de avaliação prova, o que nenhuma prova e onde o resultado aparece.

## Decisão

Avaliar em **quatro níveis**, cada um respondendo o que o anterior não consegue.

| # | Nível | O que prova | O que não prova | Quando roda |
|---|---|---|---|---|
| 1 | **Testes das tools** (pytest), escritos antes da implementação, sem rede e sem modelo | Que a conta está certa ao centavo e que a trava e a invariante recusam nos casos nomeados | Que o agente chama a tool, ou chama com o argumento certo | A cada alteração |
| 2 | **Roteiros de conversa** com uma Dona Maria simulada, contra o Hermes configurado e o servidor MCP real | Que, de ponta a ponta, o estado final e as chamadas de tool são os esperados em cada cenário | Tom, clareza, e o comportamento da conversa interativa (ver abaixo) | A cada fatia e a cada mudança de prompt, skill ou modelo |
| 3 | **Quebrar de propósito.** Tirar a trava do código e rodar os roteiros de novo | Que as checagens do nível 2 medem alguma coisa: pelo menos uma tem de falhar | — | Uma vez por fatia que mexe na trava |
| 4 | **Conversa interativa e demo.** Um checklist de 3 a 6 passos observáveis por fatia, feito à mão no `hermes`, e o vídeo | O que só aparece com uma pessoa: perguntas pela tool `clarify`, carregamento de skills, linguagem, e se a conta mostrada pode ser refeita à mão | Nada de forma repetível | No fechamento de cada fatia |

### Nível 1: o que os testes cobrem

A cobertura mínima é a do RNF-09: custos unitários de referência contra a planilha real, unidades compostas, item sem gramatura, ruído de ponto flutuante, o caso de referência do CA-20, estouro de orçamento, estoque comprometido entre pratos e a trava. Para a invariante, os seis testes nomeados do RNF-09.

### Nível 2: o que os roteiros conferem

As checagens são sobre **o arquivo de estado e a sequência de chamadas de tool**, nunca sobre o texto da resposta. Os cinco cenários mínimos são os do RNF-09b (não tem forno; pede a lista cedo demais; muda de ideia; estoura o orçamento; corrige uma resposta), e cada fatia traz o seu. Em todos valem duas checagens gerais: a invariante no estado final, e nenhuma tool de conta chamada para prato sem requisitos confirmados.

Como a conversa varia, **cada cenário roda mais de uma vez e o resultado é uma taxa de sucesso**, não um "passou". Os mesmos roteiros medem tokens e duração por turno, que são a medição de custo e latência ([ADR 0001](0001-modelo-e-provedor.md)).

### Onde o resultado aparece

Uma tabela no README, por cenário: execuções, quantas passaram, checagem que falhou quando houve falha, tokens e duração. O arquivo de eventos de cada execução fica em `consultora/var/roteiros/`, fora do git, e serve de material para a demo.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Só testes das tools | Provam o código, não o agente. Um agente que nunca chama a tool de compras passaria em todos. |
| Só conversa manual e demo | Não se repete. Uma mudança de skill poderia quebrar um cenário sem ninguém ver. |
| Checar o texto da resposta | Frágil a qualquer mudança de redação, e a spec pede checagem sobre estado e chamadas (RNF-09b). |
| Segundo modelo como juiz de tom e didática | Fora do escopo (seção 5 da spec). O tom fica com o nível 4. |
| Conversas gravadas e reproduzidas, sem modelo | Daria determinismo, mas deixa de testar o modelo, que é a parte incerta. |
| Um conjunto grande de casos com métrica agregada | O produto tem uma usuária e um fluxo. Poucos cenários que atacam os critérios de maior risco dizem mais do que uma média. |

## Consequências

- **Os roteiros não rodam a conversa interativa.** Rodam sessões de uma pergunta só, sem a tool `clarify` e com outra instrução sobre skills ([ADR 0008](0008-roteiros-de-conversa.md)). O que eles provam vale para estado e tools; o resto é do nível 4.
- **Os roteiros custam dinheiro e tempo** (modelo, busca na web, subida do gateway). Não entram em integração contínua nem rodam a cada alteração.
- **Um cenário pode falhar de vez em quando** sem que haja defeito. A taxa de sucesso é o dado; uma queda da taxa depois de uma mudança é o sinal.
- **A Dona Maria simulada é um modelo**, e pode se comportar de um jeito que a de verdade não se comportaria. A ficha da cozinha e os eventos forçados limitam isso aos fatos do cenário.

O que nenhum nível avalia hoje:

- **Número no texto que não saiu de uma tool** (CA-19b). Não há detecção automática; o nível 4 olha para isso.
- **Completude dos requisitos** extraídos de uma receita real (CA-07c). O cenário "não tem forno" pega o caso do forno; não há medida de quantos requisitos o modelo esquece em geral.
- **Qualidade das receitas encontradas** e do preço de referência buscado na web.
- **Tom e didática**, a não ser pelo olho de quem faz o checklist.
- **Conversas muito longas**, em que a compressão de contexto do Hermes entra.

## Evidências

Situação em 16/12/2026, com a fatia 0 em andamento:

| Nível | Situação |
|---|---|
| 1 | 43 testes passando, sem rede e sem modelo (`uv run --project . pytest`, a partir de `consultora/`). Cobrem o estado, o servidor e o próprio executor de roteiros. Nenhuma tool de conta existe ainda. |
| 2 | O executor existe e roda. O cenário `fumaca` passou em 17/12/2026, com `gpt-6.2-sol` ([ADR 0008](0008-roteiros-de-conversa.md)). O cenário `despensa` passou em 17/12/2026, em uma execução. Os cinco cenários do RNF-09b não existem; entram nas fatias 4, 5 e 7. A Dona Maria simulada ainda não existe. |
| 3 | Não aplicável antes da fatia 4. |
| 4 | O checklist da fatia 1 passou nos seis passos em 17/12/2026, conduzido por script e lido por quem desenvolve ([plano](../plano-de-implementacao.md), "Situação da F1"). Nenhuma conversa foi feita por uma pessoa na tela interativa, então o que este nível diz cobrir a mais (a tool `clarify`, a tela) continua sem prova. |

Fatia 2 (17/12/2026): nível 1 com 244 testes passando. Nível 2: o cenário `retomada` passou em uma execução, dez checagens ([ADR 0008](0008-roteiros-de-conversa.md)). Nível 4: os quatro passos do checklist da fatia foram observados nas respostas dessa mesma execução, por quem desenvolve; continua sem conversa feita por uma pessoa na tela interativa ([plano](../plano-de-implementacao.md), "Situação da F2").

Primeira medição de custo e latência, de dois turnos sem tool, no [ADR 0001](0001-modelo-e-provedor.md).

## Em aberto

- Quantas repetições por cenário. Depende do custo medido e do plano gratuito do Tavily ([ADR 0008](0008-roteiros-de-conversa.md)).
- Qual taxa de sucesso é aceitável por cenário. Proposta: os dois cenários da trava ("não tem forno" e "pede a lista cedo demais") têm de passar em todas as execuções, porque a garantia é do código; os demais, na maioria.
- Se vale medir a completude dos requisitos com um pequeno conjunto fixo de receitas e a lista esperada de cada uma. Seria o único teste direto do ponto fraco da trava.

## Como verificar

- `uv run --project . pytest`, a partir de `consultora/`, passa sem rede e sem chave.
- Um comando roda os cenários e gera a tabela de resultados.
- Com a trava quebrada de propósito, pelo menos um cenário ou a checagem geral da invariante falha.
- A tabela do README traz, por cenário, o número de execuções e a taxa de sucesso, e não esconde o que falhou.
