# ADR 0005 — Busca de receitas na web

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado. Nada de busca foi rodado ainda.
- **Fecha na spec:** ponto D (provedor de busca na web)
- **Relacionados:** [0006](0006-context-files-e-skills.md), [0007](0007-empacotamento-e-superficie-de-tools.md), [0011](0011-barreiras-contra-acao-indevida.md)

## Contexto

O agente usa a web para duas coisas:

1. **Achar receitas reais e ler o conteúdo delas.** Toda receita tem URL de origem (CA-04, RNF-03). Para montar a lista completa de requisitos, o agente precisa do modo de preparo inteiro, não do trecho que aparece no resultado da busca (CA-07c). Também precisa das quantidades e do rendimento (CA-16b).
2. **Buscar preço de referência** dos itens a comprar, que ela confirma ou corrige (CA-12).

O Hermes traz duas tools nativas, `web_search` e `web_extract`, e vários backends ([web-search](../../apps/docs/content/en/user-guide/features/web-search.md)). Nem todos fazem as duas coisas:

| Backend | Busca | Extração | Chave |
|---|---|---|---|
| Firecrawl (padrão) | sim | sim | `FIRECRAWL_API_KEY` |
| Tavily | sim | sim | `TAVILY_API_KEY` |
| Exa | sim | sim | `EXA_API_KEY` |
| Parallel | sim | sim | `PARALLEL_API_KEY` |
| Brave | sim | não | `BRAVE_SEARCH_API_KEY` |
| DuckDuckGo (`ddgs`) | sim | não | nenhuma |
| SearXNG | sim | não | `SEARXNG_URL` |

O fork traz ainda Perplexity, Keenable, xAI e um provedor nativo da OpenAI, que não mudam a escolha.

Por padrão o Hermes reveza: sem chave, usa a camada gratuita do provedor escolhido; quando uma chamada falha, tenta uma vez outro provedor gratuito. Isso muda o comportamento de uma execução para outra.

## Decisão

Usar `web_search` e `web_extract` **nativos do Hermes**, com o backend **fixado em Tavily** e o revezamento desligado.

```yaml
web:
  backend: "tavily"
  keyless_fallback: false
```

Motivos:

1. **Um backend para as duas tools.** Tavily busca e extrai. Uma chave só no `.env.example`.
2. **Comportamento reproduzível.** Com backend fixo e sem revezamento, o avaliador usa o mesmo provedor que a demo (RNF-06). `keyless_fallback: false` desliga as duas formas de revezamento: o uso sem chave e a segunda tentativa em outro provedor.
3. **Falha clara em vez de troca silenciosa.** Com `keyless_fallback: false` e sem `TAVILY_API_KEY`, a busca falha com a mensagem `TAVILY_API_KEY is not set` e o endereço para criar a chave (RNF-08). Com o valor padrão, o Tavily seria chamado sem chave, em silêncio.
4. **Custo zero para avaliar.** A página de preços do Tavily, consultada em 16/12/2026, lista um plano gratuito com 1.000 créditos por mês, sem cartão de crédito.
5. **Nada a construir.** As tools nativas já devolvem resultado com URL.

As regras de uso ficam na skill de pesquisa de receitas ([ADR 0006](0006-context-files-e-skills.md)): buscar em português, sempre extrair a página antes de apresentar a receita, descartar página sem lista de ingredientes ou sem modo de preparo, e nunca apresentar receita sem URL.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Firecrawl (padrão do Hermes) | Tecnicamente equivalente. Fica como segunda opção: trocar é mudar uma linha e uma chave. Não foi comparado em teste com sites de receita brasileiros. |
| Tavily sem chave (`web.provider_tier.tavily: free`) | Dispensaria o avaliador de criar conta, com limites menores e não documentados. Fica em "Em aberto": só vale se os limites servirem para uma sessão. |
| DuckDuckGo sem chave | Não extrai página. Sem o modo de preparo, o CA-07c não se cumpre. |
| Backends separados (busca gratuita + extração paga) | O Hermes permite (`web.search_backend`, `web.extract_backend`), mas são duas configurações e dois pontos de falha. |
| Tool de busca própria no servidor MCP | Reimplementa o que o Hermes já tem. |
| Base fixa de receitas no repositório | O desafio pede pesquisa real na internet (seção 2.1). |
| API de preços de supermercado | Fora do escopo (seção 5 da spec). O preço buscado é só uma referência que ela confirma (CA-12). |

## Consequências

- O avaliador precisa criar uma chave do Tavily. O README explica em um passo.
- **O conteúdo da web é texto não confiável.** Ele alimenta a conversa, mas nunca entra em conta sem passar por ela: requisitos, correspondência de ingredientes, preço de compra e rendimento são confirmados (CA-07c, CA-11b, CA-12, CA-16b). O risco que sobra está no [ADR 0011](0011-barreiras-contra-acao-indevida.md).
- A extração é limitada a 15.000 caracteres por página (`web.extract_char_limit`). Receitas cabem com folga; páginas com muito texto antes da receita podem ser cortadas. O limite também segura o custo por turno ([ADR 0001](0001-modelo-e-provedor.md)).
- Os testes das tools não usam a web (RNF-09). Só os roteiros de conversa dependem dela ([ADR 0008](0008-roteiros-de-conversa.md)).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- As chaves `web.backend`, `web.search_backend`, `web.extract_backend`, `web.extract_char_limit` (padrão 15.000), `web.keyless_fallback` (padrão `true`) e `web.keyless_rescue` (padrão `true`) existem (`hermes_cli/config_defaults.py:375-394`).
- Com `keyless_fallback: false`, a segunda tentativa em outro provedor fica sem efeito (`tools/web_tools_rescue.py:21-31`).
- A escolha explícita do backend vale mesmo sem credencial, e é ela que decide entre falhar e rodar sem chave (`agent/web_search_registry.py:86-115`, `plugins/web/tavily/provider.py:75-86`).
- O Tavily faz busca e extração (`plugins/web/tavily/provider.py:89-118`).

Rodado na fatia 0: nada. O log mostra só o registro do provedor (`Plugin 'web-tavily' registered web provider: tavily`). Nenhuma busca foi feita, porque a fatia 0 não tem etapa de receitas.

## Em aberto

Tudo a confirmar na fatia 3, quando a pesquisa de receitas entra:

- Quantos créditos do Tavily uma busca e uma extração consomem, para saber quantas sessões e quantas execuções de roteiro cabem no plano gratuito.
- Qualidade da extração nos sites de receita brasileiros mais comuns. Se o modo de preparo vier cortado ou misturado com anúncios, testar Firecrawl.
- Se a busca de preço de referência devolve valores utilizáveis ou se é melhor o agente perguntar o preço direto a ela.
- Se o Tavily sem chave tem limites suficientes para uma sessão. Se tiver, o avaliador deixa de precisar criar conta.

## Como verificar

- Sem `TAVILY_API_KEY`, a busca falha com mensagem que o agente consegue repassar, e ele propõe um próximo passo.
- No registro de uma sessão, toda receita apresentada tem um `web_extract` anterior para a mesma URL.
- Roteiro "não tem forno": depois da resposta, nenhuma candidata nova exige forno (CA-10).
