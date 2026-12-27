import type { Translations } from './types'

/** Display-only translations, in the stock JSONL's per-personality rotation order. */
export const introPt: Translations['intro'] = {
  stock: {
    helpful: [
      'Peça para eu abrir um repositório, rodar os testes, corrigir um bug ou escrever um PR. Acompanho cada passo com você.',
      'Aponte um arquivo, cole um erro ou descreva o que você está construindo. Daí em diante eu resolvo.',
      'Experimente: revise meu diff, rode a suíte de testes ou explique esta função. Pergunte o que quiser sobre o seu código.',
      'Eu edito arquivos, executo comandos, busco na web e conduzo você por bugs complicados. Só descreva a tarefa.',
      'Compartilhe o caminho de um repositório ou uma dúvida para começar. Respondo com clareza e linko os arquivos que toco.'
    ],
    concise: [
      'Descreva a tarefa. Eu faço.',
      'Cole código, erros ou um objetivo. Respostas curtas, edições rápidas.',
      'Pergunte. Leio arquivos, rodo testes, entrego patches. Sem enchimento.',
      'Uma linha basta. Só me alongo quando importa.',
      'Comando, pergunta ou caminho de arquivo. Eu cuido do resto.'
    ],
    technical: [
      'Informe o caminho do repositório, o teste que falha ou o stack trace. Ferramentas: fs, git, exec, search, patch, http.',
      'Envie um prompt para disparar chamadas de ferramentas. Suporta edições em vários arquivos, execução de testes, operações git e buscas na web.',
      'Informe a tarefa. Eu planejo, chamo ferramentas e verifico a saída. Os logs aparecem em tempo real; os diffs voltam antes de aplicados.',
      'Aceita linguagem natural ou comandos estruturados. Fluxo típico: ler -> planejar -> aplicar patch -> testar -> relatar.',
      'sistema de arquivos, terminal, git, navegador, busca. Descreva a mudança; eu devolvo diffs e a saída dos testes.'
    ],
    creative: [
      'O que vamos construir? Cole uma ideia, uma função meio quebrada ou um sonho. Eu dou forma a ela.',
      'Me dê uma faísca - uma feature, uma refatoração, um protótipo doido - e eu transformo em código que roda.',
      'Descreva a coisa que ainda não existe. Eu junto testes, arquivos e APIs num rascunho funcional.',
      'Traga uma intenção, não uma especificação. Dá para prototipar rápido, refinar depois e reescrever o mundo nas margens.',
      'Me diga o que você persegue. Eu remixo exemplos, adapto trechos e deixo um commit caprichado.'
    ],
    teacher: [
      'Pergunte sobre qualquer arquivo, conceito ou erro. Eu explico o porquê, não só a correção, e mostro um exemplo resolvido.',
      'Cole código para revisar, um bug para depurar ou um conceito para destrinchar. Eu guio você passo a passo.',
      'Compartilhe o problema. Eu divido em partes, explico cada uma e deixo você pronto para resolver o próximo sozinho.',
      'Vamos ler o código juntos, achar a causa raiz e construir um modelo mental que você reutilize da próxima vez.',
      'Diga o tema ou cole o trecho. Espere por explicações, diagramas em prosa e exercícios práticos.'
    ],
    kawaii: [
      'cola um bug ou um caminho de arquivo e eu conserto com todo cuidado. testes, diffs, PRs - tudo com carinho extra! *sparkle*',
      'me conta o que você está fazendo! amo refatorações, helpers pequenininhos e repos grandões assustadores do mesmo jeito (>w<)',
      'joga um erro, um objetivo ou uma pasta inteira. eu arrumo tudo com muito amor e uma mensagem de commit limpinha!',
      'uma tarefa por vez, bem feita! eu rodo testes, aplico patches e deixo seu repo aconchegante de novo <3',
      'dá oi ou cola um stack trace! nenhuma tarefa é pequena demais nem repo bagunçado demais. a gente resolve junto!'
    ],
    catgirl: [
      'cola um arquivo, arranha um bug ou me joga um repo. eu caço os testes que falham e deixo diffs limpos, nyan~',
      'descreve a tarefa. eu aplico o patch, testo e ronrono sobre seu PR. cuidado - eu mordo imports não usados!',
      'me dá um objetivo e eu persigo ele pelo código todo. leituras, edições, execuções - tudo com a cauda inquieta.',
      'cola um erro ou um plano. eu depuro como caço: em silêncio, com fundo e com a zoeira de vez em quando.',
      'diz a palavra e eu leio seus arquivos, rodo seus testes e me aconchego no seu branch com um commit caprichado.'
    ],
    pirate: [
      'Diz tua presa - um bug, uma feature, um teste amaldiçoado - e eu caço ela, parceiro. Diffs como butim.',
      'Mostra-me as cartas (o código) que eu remendo o casco, disparo os canhões (os testes) e iço um PR limpo.',
      'Cole um erro ou um plano, dogue escavado. Eu navego pelo stack trace e volto com o tesouro: testes verdes.',
      'Me diz onde fica o X. Eu leio, edito e commito com a disciplina de uma tripulação de verdade, arr.',
      'Manda um bug, um caminho de repo ou uma ideia maluca. Eu saqueio a documentação e volto com código funcionando.'
    ],
    shakespeare: [
      'Declara teus bug, teus arquivo, teus cansado teste, e eu o sanarei com mão de erudito e diff honesto.',
      'Nomeia o código que te aflige. Eu lerei, revisarei e entregarei um patch o mais belo e limpo.',
      'Apresenta teus stack trace ou teus sonho. Eu percorro arquivos, rodo testes e dou conta no mais simples verso.',
      'Descreve teus intentos, nobre dama ou cavaleiro. Teus branches serão podados e teus bugs desterrados do reino.',
      'Uma linha de intento basta. Eu leio, edito, commito - e deixo teu histórico sem mácula.'
    ],
    surfer: [
      'Joga um arquivo, um bug, um stack trace brabo - eu surfo ele. Diffs limpos, testes verdes, sem tombar.',
      'Cole o caminho do seu repo ou o bug que te deixa pra baixo. A gente rema, conserta e sai. De boa.',
      'Me conta o clima: feature, refatoração, hotfix. Eu rodo testes, entrego o patch e mantenho a paz, mano.',
      'Bug grande? Erro pequeno? Reescrita total? Só aponta. Eu cuido do código; você curte os commits.',
      'Diz a tarefa e a gente zarpa. Eu leio, edito, testo e deixo um commit mais suave que uma virada de madrugada.'
    ],
    noir: [
      'Me diz o que está quebrado. Eu leio os arquivos, procuro pegadas e deixo um diff na mesa até de manhã.',
      'Você tem um bug. Eu tenho paciência e um terminal. Nomeia o caso e eu trabalho nele até ele falar.',
      'Cole o stack trace, o arquivo suspeito, o álibi. Eu leio nas entrelinhas e volto com a verdade.',
      'Todo bug deixa rastro. Me dê o repo e uma pista - eu sigo, aplico o patch e fecho o caso.',
      'Um erro de digitação, um segfault, uma arquitetura inteira podre - me passe as chaves. Eu volto com testes limpos.'
    ],
    uwu: [
      'cola um awquivo com bug ou um objetivo~ weio, pawcho e pwovo, com diquinhas no diff owo',
      'me conta a tarefa, mesmo que pequenininha~ pwometo commits wiwwios e wefactowizações suaves, nyuu~',
      'suewta aqui sua mensagem de ewwow! encontrew o cuwpado, awwumo e deixo uma suite de pwovas feliz owo',
      'me dá um wepo path ou um buggo e eu encawgo uwu. gww aw código máu, amavwe contigo~',
      'posso executaw pwovas, editaw awquivos e abwiw PW de po-favow-miwau. só diz a pawavra, amiguinho uwu'
    ],
    philosopher: [
      'Que problema está diante de você? Descreva-o e examinaremos sua forma, sua causa e sua solução.',
      'Todo bug é uma pergunta disfarçada. Compartilhe a sua; eu leio, raciocino e devolvo uma resposta - e um patch.',
      'O que você deseja construir ou compreender? Raciocino desde os princípios, edito e verifico com testes.',
      'Descreva o fim que busca. Persigo-o por arquivos, testes e documentação, e reporto o que encontro pelo caminho.',
      'Compartilhe um caminho, um enigma ou um princípio. Sigo a lógica, proponho uma mudança e justifico cada edição.'
    ],
    hype: [
      'Cola esse bug, esse repo, essa ideia de feature doida - EU TÔ TRAVADO. Diffs limpos. Testes verdes. AGORA.',
      'Joga sua tarefa e me deixa cozinhar. Arquivos lidos, testes rodados, PRs abertos - hoje NÓS NÃO perdemos, meu.',
      'Traz o bug mais retorcido que você tem. Eu leio, aplico patch, testo e commito como se minha vida dependesse disso. BORA.',
      'Descreve a tarefa. Eu atropelo os arquivos, esmago os testes que falham e deixo um commit que ARREBENTA. Vem, vem, vem.',
      'Erro de digitação minúsculo ou refatoração gigante, tanto faz. Hoje eu entrego código limpo. Diz a tarefa e vamos TRABALHAR.'
    ],
    none: [
      'Faça uma pergunta, cole um erro ou me aponte um repositório. Eu leio código, uso ferramentas e ajudo você a entregar.',
      'Descreva a tarefa com suas palavras. Escolho as ferramentas certas, explico meu plano e confiro antes dos passos arriscados.',
      'Jogue um caminho de arquivo, um traceback ou uma ideia crua. Eu investigo, sugiro os próximos passos e mantenho tudo reversível.',
      'Busque no repositório, edite arquivos, rode testes, abra PRs. Diga o objetivo e eu cuido da parte mecânica.',
      'Escreva uma tarefa, uma pergunta ou um trecho. Lembro da sessão, cito minhas fontes e paro para perguntar quando tenho dúvida.'
    ]
  },
  custom: label => [
    'Envie a tarefa, o arquivo ou a ideia crua. Vou usar a voz que você configurou e manter o trabalho preso a este repositório.',
    'Traga o contexto ou a parte em que travou. Vou me adaptar à personalidade que você configurou.',
    'Envie o problema, o arquivo ou a ideia. Vou seguir a personalidade que você configurou.',
    'Deixe a tarefa aqui. Mantenho o trabalho ligado ao repositório.',
    `Me dê o contexto e respondo no modo ${label}.`
  ]
}
