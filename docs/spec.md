# Spec — Consultora de Cardápio e Precificação da Dona Maria

> Origem: [desafio-senior-ai-engineer.md](desafio-senior-ai-engineer.md) · Dados: [despensa_dona_maria.xlsx](despensa_dona_maria.xlsx)
> Esta spec define o que será construído e como saber que está pronto. Decisões de arquitetura (modelo, busca, armazenamento do estado, skills) ficam fora dela.

## 1. Problema

Dona Maria está abrindo o delivery *Sabor da Maria*. Ela tem uma despensa já comprada, sabe quanto pagou por cada item e tem R$ 80,00 para complementos. Ela não sabe:

1. quais receitas consegue produzir com o que tem;
2. se tem utensílios, equipamentos e habilidades para cada prato;
3. quanto cobrar para ter lucro depois da taxa de 10% da plataforma.

O risco concreto é ela gastar o orçamento em ingredientes de um prato que depois descobre não conseguir cozinhar, ou vender abaixo do custo sem perceber.

**Resultado esperado:** ao fim da conversa, Dona Maria tem um cardápio de lançamento em que cada prato foi aceito por ela, é comprovadamente produzível na cozinha dela, cabe no orçamento e tem um preço de venda escolhido por ela com a conta aberta.

## 2. Usuários

| Usuário | Quem é | O que precisa |
|---|---|---|
| **Dona Maria** (primário) | Cozinheira experiente, primeira vez empreendendo. Não é técnica nem tem formação em finanças. Conversa em português, em linguagem do dia a dia. | Ser guiada sem jargão, ser perguntada sobre o que não lembrou de dizer, entender a conta e tomar ela mesma as decisões. |
| **Avaliador do desafio** (secundário) | Engenheiro(a) que vai clonar o repositório, ler o README e assistir à demo. | Subir o agente com poucos comandos, reproduzir o fluxo e encontrar as decisões de arquitetura justificadas. |

## 3. Critérios de aceite

**Dados de entrada**
- **CA-01** O agente lê `despensa_dona_maria.xlsx` (abas `Despensa` e `Precos`) e confirma à usuária o que entendeu: itens, quantidades, unidades.
- **CA-02** Para cada ingrediente, o custo unitário é `preço total pago ÷ quantidade comprada`, cruzando as duas abas pelo nome do ingrediente.
- **CA-02b** Unidades compostas são normalizadas para uma unidade base (kg, L ou un) antes do cálculo: `balde 2kg` → 2 kg, `un 500g` → 0,5 kg, `un 500ml` → 0,5 L. Referências com a planilha real: arroz R$ 24,90 ÷ 5 kg = R$ 4,98/kg; ovos R$ 24,00 ÷ 30 = R$ 0,80/un; alcaparras R$ 82,00 ÷ 2 kg = R$ 41,00/kg.
- **CA-02c** Quando a unidade não permite derivar custo por peso ou volume (cobertura de chocolate, `1 un` sem gramatura), o agente pergunta o tamanho da embalagem a ela antes de usar o ingrediente em qualquer conta. Não chuta.
- **CA-03** Inconsistências são relatadas e resolvidas com a usuária, nunca ignoradas em silêncio: ingrediente em uma aba e ausente na outra, unidades diferentes entre as abas, unidade que não se consegue interpretar, quantidade zero ou negativa, célula vazia.

**2.1 Pesquisa de receitas**
- **CA-04** As receitas candidatas vêm de busca na web e cada uma é apresentada com a URL da fonte. O agente não apresenta receita sem fonte.
- **CA-05** As candidatas priorizam o aproveitamento da despensa. O orçamento restante é usado internamente como filtro de busca, mas nesta etapa o agente **não** apresenta lista de compras nem custos de complemento (ver CA-09).
- **CA-06** Para cada candidata, o agente pede o feedback dela (gosta de fazer? vê impedimento?). Uma receita rejeitada não é oferecida de novo, e o motivo da rejeição orienta as próximas buscas.

**2.2 Elicitação de restrições (núcleo)**
- **CA-07 (estado da cozinha)** Tudo o que ela responde sobre a cozinha é gravado em um estado estruturado, não só no histórico da conversa. O estado tem quatro grupos:
  - **utensílios e equipamentos** (fogão e número de bocas, forno, panela de pressão, air fryer, liquidificador…);
  - **técnicas e habilidades** (massa fresca, béchamel, pontos de carne…);
  - **gás e energia**;
  - **geladeira e tempo** (espaço de armazenamento, tempo por cozinhada).

  Cada item guarda três valores possíveis: **tem/domina**, **não tem/não domina** ou **ainda não respondido**. "Não respondido" nunca é tratado como "tem".
- **CA-07b (requisitos do prato)** Cada receita candidata é traduzida em uma lista de requisitos nesses quatro grupos (ex.: feijoada → panela de pressão, fogão com 2 bocas livres, ~2 h de fogo, espaço para porcionar). É essa lista que se compara com o estado.
- **CA-07c (requisitos completos)** A trava só protege se a lista de requisitos estiver completa, então: (a) todo equipamento e toda técnica citados no modo de preparo da receita viram requisito, com atenção explícita a forno e a técnicas nomeadas; (b) a lista é gravada no estado junto com o prato; (c) antes de liberar a lista de compras, o agente lê os requisitos para ela em linguagem simples ("pra esse prato precisa de forno e de saber fazer massa fresca, confere?") e ela confirma. Sem lista de requisitos gravada e confirmada, a tool de compras recusa.
- **CA-07d (adaptação)** Se o prato for adaptado ou trocado por outra versão da receita (ex.: forno → frigideira), os requisitos são refeitos e a trava volta a valer do zero para a versão nova.
- **CA-08** O que ela não disse espontaneamente, o agente pergunta. As perguntas saem da diferença entre os requisitos do prato e o estado: só se pergunta o que está "ainda não respondido".
- **CA-09 (trava da lista de compras)** A lista de compras de um prato só é liberada quando **todos** os requisitos dele, nos quatro grupos, têm resposta no estado e nenhum é impeditivo. Antes disso não aparece lista de compras, custo de complemento nem frase do tipo "falta comprar X". A trava vale para todo o fluxo, inclusive na apresentação das candidatas (2.1) e quando ela mesma pergunta "o que preciso comprar?": o agente explica que antes precisa confirmar se ela consegue fazer o prato e faz as perguntas que faltam.
- **CA-09b** A trava é aplicada pela tool, não pela boa vontade do modelo: a tool que monta a lista de compras consulta o estado e, se faltar resposta, se recusa e devolve a lista do que falta perguntar.
- **CA-09c** Se um requisito é impeditivo (não tem o equipamento, não domina a técnica, não há gás ou espaço), o agente propõe uma adaptação ou descarta o prato. Prato descartado nunca chega à etapa de compras.
- **CA-10** O estado vale para as receitas seguintes: o agente não repete pergunta já respondida e filtra candidatas incompatíveis (ex.: disse que não tem forno → não recebe mais receitas de forno).
- **CA-10b** Ela pode corrigir uma resposta a qualquer momento ("na verdade tenho air fryer"). O estado é atualizado e os pratos afetados são reavaliados, inclusive os já aceitos. Se a correção torna um prato inviável, a lista de compras dele é retirada, o valor volta ao orçamento e o agente avisa.
- **CA-10c** A pedido, o agente mostra o que já sabe da cozinha dela, em linguagem simples.

**2.3 Ingredientes**
- **CA-11** Esta etapa só começa para um prato depois de cumprido o CA-09. Para cada receita viável, o agente mostra, por ingrediente: quantidade exigida, quantidade em estoque e, se faltar, quanto comprar.
- **CA-11b (correspondência de ingredientes)** O modelo propõe a qual item da planilha cada ingrediente da receita corresponde. Correspondência exata passa direto. Casos duvidosos ou substituições ("queijo" → mussarela ou parmesão? "frango" → peito de frango?) são confirmados com ela antes de entrar em qualquer conta. A tool só aceita nomes que existem na planilha; nome desconhecido é tratado como item a comprar.
- **CA-12** Cada item a comprar tem custo estimado pelo agente a partir de um preço de referência buscado na web, rotulado como estimativa e confirmado ou corrigido por Dona Maria. Só o valor confirmado por ela entra no orçamento e no CMV.
- **CA-12b (embalagem fechada)** A compra considera a embalagem que o mercado vende. O orçamento é abatido pelo valor da embalagem inteira; no CMV entra só a quantidade que o prato usa. A sobra entra no estoque e fica disponível para os pratos seguintes.
- **CA-13** O agente informa se a compra cabe no orçamento restante. O orçamento de R$ 80,00 é **único e cumulativo**: cada prato aceito abate o saldo, e o agente nunca recomenda compra que o estoure.
- **CA-14** O estoque também é cumulativo: ingrediente comprometido com um prato aceito não é contado de novo como disponível para o seguinte.

**2.4 CMV e preço**
- **CA-15** O cálculo só acontece para pratos aceitos (gostou + utensílios + habilidades + ingredientes garantidos).
- **CA-16** `CMV = Σ (quantidade usada × custo unitário)`, incluindo os ingredientes comprados como complemento. É apresentado por porção, com o rendimento da receita explícito.
- **CA-16b (volume)** O agente planeja um lote por prato, igual ao rendimento da receita da fonte (ex.: 6 porções). Estoque e orçamento são consumidos por esse lote, e `CMV por porção = custo do lote ÷ rendimento`. O rendimento é confirmado com ela.
- **CA-16c (medidas caseiras)** Medidas que a planilha não tem (xícara, colher, dente de alho, fio de óleo) são convertidas para a unidade base por uma tabela de conversão fixa no repositório, usada pela tool. "A gosto" vira uma quantidade padrão pequena definida na mesma tabela. Toda conversão aparece na conta como aproximação. Medida sem entrada na tabela não é chutada: o agente pergunta a quantidade a ela.
- **CA-16d (perdas)** O CMV usa a quantidade bruta que a receita pede, sem fator de correção nem margem de desperdício. O agente avisa, uma vez, que perdas no preparo existem e não estão na conta.
- **CA-17** O agente informa o preço mínimo `P ≥ CMV / 0,90` e o lucro `0,90·P − CMV`.
- **CA-18** O agente propõe 2 a 3 cenários de preço com margens diferentes e, para cada um, mostra: preço, quanto a plataforma fica, quanto ela recebe e o lucro. Margem é sobre o preço de venda (`lucro ÷ P`), logo `P = CMV ÷ (0,90 − margem)`. Referência: CMV R$ 9,00 e margem de 30% → P = R$ 15,00, lucro R$ 4,50. A definição é dita a ela em palavras simples ("de cada R$ 10 que o cliente paga, R$ 3 ficam com a senhora").
- **CA-19** A conta é mostrada passo a passo (ingrediente a ingrediente) e pode ser refeita à mão a partir do que está na tela.
- **CA-19b (quem faz a conta)** Todo número de custo, saldo e preço vem de uma tool em Python. O modelo só chama a tool e explica o resultado em linguagem simples: não soma, não multiplica, não arredonda e não "corrige" o valor devolvido. Um número que aparece na resposta e não saiu de uma tool é defeito.
- **CA-20** Os números são exatos: todo valor monetário é reproduzível ao centavo a partir da planilha. Caso de referência: CMV R$ 9,00 → preço mínimo R$ 10,00; a R$ 15,00 ela recebe R$ 13,50 e lucra R$ 4,50.
- **CA-21** A decisão de preço é de Dona Maria. O agente pode recomendar, mas registra o cenário que ela escolher e não decide por ela.

**Fluxo e encerramento**
- **CA-22** O fluxo não é linear: ela pode voltar atrás, mudar uma resposta, rejeitar um prato já aceito ou pedir mais opções a qualquer momento, e o agente recalcula saldo, estoque e preços afetados.
- **CA-23** A qualquer momento, e ao final, o agente consegue resumir o cardápio: pratos aceitos, compras necessárias, saldo do orçamento, CMV, preço escolhido e lucro por prato.
- **CA-23b (encerramento)** Quem decide que o cardápio está pronto é ela. O agente sugere fechar com 3 a 5 pratos, mas para quando ela disser que está satisfeita ou quando o orçamento acabar. Ao encerrar, o agente gera um arquivo com o resumo do cardápio (o mesmo conteúdo do CA-23), com os números vindos das tools.
- **CA-23c (retomada)** Se ela fechar e voltar outro dia, o agente retoma de onde parou: resume o que já sabe (cozinha, pratos, saldo) e continua. Começar do zero exige um pedido explícito dela, confirmado antes de apagar.

**Entregáveis**
- **CA-24** O repositório contém o Hermes Agent configurado com todas as customizações, e um avaliador consegue rodar o fluxo completo seguindo apenas o README.
- **CA-25** O README justifica as decisões de arquitetura: modelo, context files, tools/MCP, estrutura de memória e skills.
- **CA-26** Há uma demo em vídeo de 5 a 10 minutos cobrindo o fluxo de ponta a ponta, incluindo ao menos um prato descartado por restrição e um momento em que ela pede a lista de compras cedo demais e o agente segura (CA-09).

## 4. Requisitos não funcionais

- **RNF-00 Trava garantida por construção.** A trava do CA-09 fica no código da tool, que lê o estado. Instrução no prompt é reforço, não a garantia. Há teste automatizado pedindo a lista de compras com estado incompleto e com requisito impeditivo: nos dois casos a tool recusa.
- **RNF-01 Contas em código determinístico.** As contas são tools em Python, expostas ao Hermes, cobrindo: leitura e validação da planilha, normalização de unidades, custo unitário, comparação receita × estoque, lista de compras e saldo do orçamento, CMV por porção, preço mínimo e cenários de preço. São funções puras: a mesma entrada produz sempre a mesma saída, sem chamada a modelo dentro delas.
- **RNF-01b Dinheiro em decimal.** Valores monetários usam aritmética decimal, não ponto flutuante, com regra de arredondamento única e documentada (centavos, aplicada só no valor final exibido). O `79.90000000000001` da planilha tem de virar R$ 79,90.
- **RNF-01c Tools que explicam.** Cada tool devolve, além do resultado, as parcelas que o compõem (ingrediente, quantidade, custo unitário, subtotal), para o modelo explicar a conta sem recalcular nada.
- **RNF-01d Entrada validada.** As tools validam o que recebem (quantidade negativa, unidade desconhecida, ingrediente inexistente, margem ≥ 90%) e falham com mensagem clara que o modelo consegue repassar a ela.
- **RNF-02 Linguagem.** Português do Brasil, tom acolhedor, sem jargão. Termos como CMV e margem são explicados na primeira vez que aparecem. Uma pergunta por vez, ou poucas agrupadas por assunto.
- **RNF-03 Rastreabilidade.** Toda receita tem URL de origem. Todo número exibido é rastreável a uma célula da planilha, a uma resposta dela ou a uma estimativa rotulada como tal.
- **RNF-04 Honestidade sobre incerteza.** Preços de compra estimados, conversões de medida caseira (xícara, colher) e rendimentos são sinalizados como aproximação. O agente não inventa valores.
- **RNF-05a Invariante do estado.** O que não pode acontecer: ela (ou o agente por ela) comprar ingrediente de um prato e descobrir depois que não tem o forno ou não sabe a técnica. No estado, isso vira uma regra verificável: **não existe prato com lista de compras ou com valor abatido do orçamento cujos requisitos de utensílio, habilidade, gás/energia e geladeira/tempo não estejam todos respondidos como atendidos**. A regra vale em toda gravação do estado, não só no momento de montar a lista, e sobrevive ao reinício da sessão: estado perdido ou ilegível significa "não respondido", nunca "atendido".
- **RNF-05 Estado e memória.** O estado da cozinha (CA-07), a despensa, os pratos aceitos/rejeitados, o saldo e os preços ficam em armazenamento estruturado, lido e escrito por tools. Persistem ao longo da conversa, sobrevivem ao reinício da sessão e não dependem de o modelo "lembrar" do histórico.
- **RNF-06 Reprodutibilidade.** Instalação documentada, versões fixadas, dependências externas e variáveis de ambiente listadas. Setup em poucos comandos.
- **RNF-07 Segredos.** Nenhuma chave de API no repositório. Credenciais via variáveis de ambiente, com `.env.example`.
- **RNF-08 Robustez.** Falha de busca na web, planilha malformada ou resposta ambígua da usuária geram mensagem clara e um próximo passo. Nenhuma falha silenciosa.
- **RNF-09 Testes.** Toda tool de conta e de estado tem teste automatizado que roda sem rede e sem modelo. Cobertura mínima: os custos unitários de referência do CA-02b contra a planilha real, as unidades compostas, o item sem gramatura, o ruído de ponto flutuante, o caso de referência do CA-20, estouro de orçamento, estoque comprometido entre pratos e a trava do CA-09. Para a invariante do RNF-05a, testes nomeados: receita de forno com "forno" não respondido → recusa; com "não tem forno" → recusa; técnica não dominada → recusa; prato sem requisitos confirmados → recusa; prato adaptado sem refazer requisitos → recusa; resposta corrigida para "não tem" depois da liberação → lista de compras e abatimento do orçamento são desfeitos. Os testes são escritos antes da implementação.
- **RNF-09b Roteiros de conversa.** Além dos testes das tools, há roteiros fixos com uma Dona Maria simulada, rodados contra o agente, com checagens automáticas sobre o estado final e as chamadas de tool (não sobre o texto). Cenários mínimos: não tem forno; pede a lista de compras cedo demais; muda de ideia sobre um prato aceito; a compra estoura o orçamento; corrige uma resposta sobre a cozinha. O resultado entra como evidência no README.
- **RNF-10 Custo e latência.** Uma sessão completa roda com custo de API e tempo de resposta razoáveis para uma conversa. Metas numéricas ficam em aberto até a escolha do modelo.

## 5. Fora do escopo

- Integração real com iFood ou qualquer plataforma de delivery (publicar cardápio, receber pedidos).
- Compra real de ingredientes ou integração com mercados e fornecedores.
- Custos além dos ingredientes: embalagem, gás, energia, mão de obra, aluguel, impostos, entrega. O CMV é só mercadoria, como define o desafio. O agente pode avisar que esses custos existem; não os calcula.
- Taxas diferentes de 10% fixos sobre a venda (planos de plataforma, promoções, cupons, taxa de pagamento).
- Análise de concorrência, pesquisa de preço de mercado para o prato ou previsão de demanda.
- Informação nutricional, alérgenos, rotulagem e conformidade sanitária.
- Múltiplos usuários, autenticação, múltiplas despensas ou múltiplos restaurantes.
- Interface própria (web/mobile) e canais de mensagem (Telegram, WhatsApp). A conversa acontece no terminal do Hermes.
- Fator de correção, perdas de preparo e margem de desperdício no CMV.
- Escalar a receita para um volume de produção diferente do rendimento da fonte.
- Avaliação automática de tom e didática por um segundo modelo.
- Treino ou fine-tuning de modelo.
- Atualização da planilha original pelo agente. Ela é apenas lida.

## 6. Decisões tomadas e pontos em aberto

**Decisões** (confirmadas em 2026-12-15; o desafio não as define)

| # | Ponto | Decisão | Onde está |
|---|---|---|---|
| 1 | Preço dos ingredientes a comprar | O agente estima com referência da web; ela confirma ou corrige | CA-12 |
| 2 | Definição de margem | Sobre o preço de venda: `lucro ÷ P` | CA-18 |
| 3 | Volume por prato | Um lote, igual ao rendimento da receita da fonte | CA-16b |
| 4 | Embalagem fechada | Orçamento abate a embalagem inteira; CMV conta só o usado | CA-12b |
| 5 | Medidas caseiras e "a gosto" | Tabela de conversão fixa e testada, com quantidade padrão para "a gosto" | CA-16c |
| 6 | Perdas e rendimento | Fora do CMV; o agente só avisa | CA-16d |
| 7 | Fim do cardápio | Ela decide; o agente sugere 3 a 5 pratos e gera um arquivo de resumo | CA-23b |
| 8 | Canal | Terminal do Hermes | Seção 5 |
| 9 | Correspondência receita × despensa | O modelo propõe; ela confirma os casos duvidosos | CA-11b |
| 10 | Retomada entre sessões | Retoma de onde parou; zerar só a pedido | CA-23c |
| 11 | Avaliação da conversa | Roteiros com Dona Maria simulada | RNF-09b |
| 12 | "Tudo respondido" para liberar compras | Todos os requisitos daquele prato, não um inventário completo da cozinha | CA-09 |

**Em aberto**

| # | Ponto | Situação |
|---|---|---|
| A | Como a planilha chega ao agente (caminho configurado, indicado na conversa, ou ambos) | Proposta no [ADR 0007](adr/0007-empacotamento-e-superficie-de-tools.md): caminho padrão configurável, com opção de indicar outro na conversa. A planilha já está em `docs/despensa_dona_maria.xlsx` e o setup grava esse caminho. A tool de leitura (`ler_despensa`) foi implementada na fatia 1, com as duas formas. O CA-01 vale em qualquer das formas. |
| B | Tamanho da cobertura de chocolate (`1 un`, R$ 79,90, sem gramatura) | Só a Dona Maria sabe. O agente pergunta (CA-02c); até lá o item não entra em conta. |
| C | Metas numéricas de custo e latência por sessão | Metas propostas no [ADR 0001](adr/0001-modelo-e-provedor.md). Há uma medição com o modelo atual, de dois turnos com chamada de tool (17/12/2026); as metas de sessão completa e de turno com busca não foram validadas (RNF-10). |
| D | Modelo, provedor de busca na web, formato de armazenamento do estado, organização de skills e context files | Propostas nos [ADRs 0001 a 0012](adr/README.md), revisadas em 2026-12-16 contra o código do Hermes e a execução da fatia 0. Todos seguem Proposto. O provedor do modelo foi decidido pelo dono em 2026-12-17 (API da OpenAI); a escolha do modelo dentro dele aguarda confirmação ([ADR 0001](adr/0001-modelo-e-provedor.md)). |
| E | Como o agente é impedido de agir errado, e como é avaliado | Reunidos no [ADR 0011](adr/0011-barreiras-contra-acao-indevida.md) e no [ADR 0012](adr/0012-estrategia-de-avaliacao.md), que não criam mecanismo novo: organizam o RNF-00, o RNF-05a, o RNF-09 e o RNF-09b e declaram o que fica sem cobertura. |
