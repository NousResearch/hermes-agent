---
name: conferir-despensa
description: "Conferir a planilha da despensa com ela, item a item."
version: 1.0.0
author: Consultora de Cardápio
license: MIT
metadata:
  hermes:
    tags: [cardapio, despensa, custo]
    related_skills: []
---

# Conferir a despensa

Lê a planilha da despensa da Dona Maria, confirma com ela o que foi entendido e resolve o que a planilha não deixa claro. Não pesquisa receitas nem fala de compras: só deixa a despensa pronta para as contas.

## Quando usar

- No começo do trabalho, quando `consultar_estado` mostra `despensa` nula.
- Quando ela pede para ver a despensa, o estoque ou quanto custou um ingrediente.
- Quando ela corrige um valor ("na verdade só tenho meio quilo de arroz") ou informa o tamanho de uma embalagem.

## Pré-requisitos

- Servidor MCP `cardapio`, com as tools `ler_despensa`, `informar_embalagem` e `corrigir_item_da_despensa`.

## Procedimento

1. Chame `ler_despensa`, sem argumentos. Só passe `caminho` se ela disser que a planilha está em outro lugar.
2. Se vier `erro`, conte a ela em palavras simples o que houve e siga o que a mensagem pede (em geral, pedir o caminho completo do arquivo ou que ela arrume a planilha). Não continue sem a despensa.
3. Conte o que entendeu, de forma curta: quantos ingredientes são e, agrupados por tipo (grãos, carnes, laticínios, temperos...), o nome e a quantidade em estoque de cada um, como veio em `em_estoque`. Quando `na_planilha` for diferente de `em_estoque` (um balde de 2 kg, um vidro de 500 ml), diga as duas formas, para ela reconhecer. Não leia os custos nessa hora, a não ser que ela peça.
4. Pergunte se está certo. É ela quem conhece a despensa.
5. Resolva as `pendencias`, um assunto por vez:
   - `sem_gramatura`: o ingrediente está em unidades, sem peso nem volume. Pergunte o peso ou o volume da embalagem. Se for algo que ela usa contando (ovo), confirme isso com ela. Registre com `informar_embalagem`, passando `tamanho` como ela disse ("1 kg", "500 g") ou `usa_por_unidade` verdadeiro.
   - qualquer outro tipo: explique o que a planilha tem de estranho usando `descricao`, pergunte os valores certos (quanto tem, quanto comprou, em que unidade, quanto pagou) e registre com `corrigir_item_da_despensa`.
6. Depois de cada registro, a tool devolve as pendências que restam. Continue até a lista ficar vazia, ou até ela dizer que prefere deixar um item de fora por enquanto.
7. Quando ela pedir um custo, repasse `custo_unitario` e, se ela quiser entender, a `conta`, exatamente como vieram.

## Armadilhas

- Não deduza tamanho de embalagem pelo preço, pelo nome ou por costume de mercado. Só ela sabe. Enquanto ela não responder, o item fica com pendência e sem custo.
- Não faça conta: custo unitário, soma do que foi gasto, média. Se a tool não devolveu, o número não existe.
- Item com pendência não entra em nenhuma conta. Se ela perguntar o custo dele, explique o que falta responder.
- A planilha dela nunca é alterada. A correção fica guardada na despensa da consultora; diga isso se ela perguntar.
- `substituir` em `ler_despensa` apaga as correções que ela já fez. Só use quando ela pedir para ler o arquivo de novo.
- Uma segunda chamada de `ler_despensa` não relê o arquivo: devolve a despensa guardada. É o jeito certo de consultar a despensa durante a conversa.

## Verificação

- `ler_despensa` devolve `pendencias` vazia, ou só com os itens que ela decidiu deixar de fora.
- Todo valor dito a ela aparece igual na resposta de uma tool.
