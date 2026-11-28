# Hermes pessoal — implantação do fork (experimental)

O motor, as skills, a memória, a interface e o gateway continuam sendo os do Hermes original. Este diretório adiciona somente infraestrutura; não substitui o agente por um chatbot. O Dockerfile e o gerenciamento de pacotes upstream permanecem intactos.

## Caminho A — Hermes original + Docker + Cloudflare Tunnel

Requer um host Linux com Docker Engine e Compose (PC ligado, servidor existente ou VPS). A Hostinger pode ser apenas a registradora do domínio; hospedagem compartilhada convencional não é presumida compatível com Docker. Uma VPS, se escolhida, pode custar dinheiro. Não há alegação de hospedagem 24/7 gratuita garantida.

1. Clone este fork na branch deploy/personal-hermes.
2. Entre em deploy/personal/host; copie .env.example para .env, proteja com chmod 600 e preencha usuário e senha fortes, gerados localmente. Não reutilize senhas. Mantenha API_SERVER_ENABLED=false se não for usar API externa.
3. Build e setup interativo, preservando o volume Docker:

    ```sh
    docker compose build hermes
    docker compose run --rm --no-deps -e HERMES_DASHBOARD=0 -e API_SERVER_ENABLED=false hermes setup
    docker compose up -d hermes
    docker compose logs --tail=100 hermes
    ```

4. Acesse o dashboard em http://127.0.0.1:9119. Num host remoto, primeiro use ssh -L 9119:127.0.0.1:9119 usuario@host.
5. Configure a IA no setup nativo. Confirme cotas/faturamento do provedor; não presuma que assinatura de chat inclui API.
6. Para acesso pelo domínio, configure Cloudflare DNS/Zero Trust (a Hostinger pode continuar registrando o domínio). Crie o aplicativo Access do dashboard com política Allow somente para sua identidade e MFA quando disponível; teste a negativa para visitantes antes de usar. Configure um Tunnel gerenciado remotamente com o hostname hermes.SEUDOMINIO para http://hermes:9119. Copie o token do conector para TUNNEL_TOKEN no .env, defina HERMES_DASHBOARD_PUBLIC_URL=https://hermes.SEUDOMINIO, e execute:

    ```sh
    docker compose --profile tunnel up -d
    ```

    O dashboard tem autenticação própria adicional. Não desative. Se o HTTPS/proxy exigir configuração de dashboard.trusted_proxies, siga os docs upstream e confie exclusivamente no IP do conector (ou rede dedicada estritamente limitada); nunca use wildcard. Verifique login, WebSocket, cookies seguros e ausência de acesso anônimo. Fixe a imagem cloudflared por digest testado antes de produção.

O volume hermes_state persiste sessões, SQLite, configuração, memória e skills. Faça backup protegido/criptografado com o serviço parado; o volume contém segredos. Não use docker compose down -v. Não monte o socket Docker, diretórios pessoais ou credenciais extras no agente. Revise permissões das ferramentas, aprovações e acesso externo antes de confiar tarefas ao Hermes.

## Caminho B — Vercel + Supabase como camada de acesso (opcional)

O Hermes continua no host do caminho A. Vercel não mantém o daemon, e Supabase não substitui a persistência nativa. A camada opcional é um proxy HTTP privado, sem IA própria, usando Supabase Auth e Cloudflare Access service token. Não há dashboard duplicado.

1. Gere uma API_SERVER_KEY aleatória (openssl rand -hex 32) e habilite API_SERVER_ENABLED=true no host. Recrie o serviço. Verifique localmente a API documentada em website/docs/user-guide/features/api-server.md.
2. Crie um segundo hostname no Tunnel, hermes-api.SEUDOMINIO -> http://hermes:8642. Antes de publicar o hostname, crie uma aplicação Access separada com política Service Auth exclusivamente para um service token dedicado. Não reutilize o token do conector. Verifique que a API sem credenciais retorna acesso negado e que o token sozinho não substitui a chave API do Hermes.
3. Crie um projeto Supabase dedicado, desative cadastro público, crie manualmente o usuário proprietário e anote seu UUID. Não é necessária migration para esta camada inicial; ela usa apenas Auth. Não envie service-role keys.
4. Na Vercel, importe o fork, Root Directory = deploy/personal/vercel, framework Other, Node 22, branch deploy/personal-hermes (configure a branch de produção ou use preview protegido). Cadastre as variáveis de .env.example somente no servidor. Não use prefixo público. Execute npm test localmente antes do deploy.
5. O endpoint POST /api/chat exige Authorization: Bearer <JWT Supabase> e Idempotency-Key: <UUID>. Corpo JSON: {"messages":[{"role":"user","content":"Olá"}]}. Resposta: content e finish_reason do Hermes. O cliente envia histórico; não há frontend adicional. Somente o UUID autorizado pode acessar, sem CORS público e sem acesso a endpoints administrativos. Não exponha o JWT em URLs ou logs.

O proxy tem timeout de 48 segundos para o Hermes, não faz retries automáticos, não permite escolher modelo ou ferramentas via payload e não oferece streaming, filas, rate limit próprio ou controle de gastos. Timeout não implica cancelamento do trabalho; confirme o estado nativo antes de reenviar. Para repetir exatamente uma operação, preserve a chave de idempotência e observe as garantias da versão do Hermes. Não confie em respostas interrompidas como sucesso. Para operações longas, prefira o dashboard nativo; uma futura versão poderá usar /v1/runs e polling.

## Caminho C — somente Vercel + Supabase, sem host

Ainda não demonstrado. Uma POC com Vercel Sandbox precisaria validar instalação do runtime oficial, dependências de sistema, duração/cotas, inicialização, persistência consistente do estado SQLite/arquivos e comportamento em interrupções. Não há Docker Compose executando dentro de uma Vercel Function. Não faça upload indiscriminado do diretório de dados para Storage: contém chaves e estado sensível. Supabase Storage não é um volume POSIX.

## Verificação e limites

Esta branch adiciona arquivos de implantação sem alterar código upstream. Build Docker, configuração real de Tunnel, deploy Vercel, testes Node e conversa com modelo precisam ser validados; ainda não foram executados. Não há workflows de Actions novos. O fork contém workflows upstream: mantenha Actions desabilitado nas configurações do fork se quiser impedir consumo de minutos. Não faça merge automático nem publique credenciais.

Referências:
- https://vercel.com/docs/functions/runtimes/node-js
- https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/
- website/docs/user-guide/docker.md
- website/docs/user-guide/features/api-server.md
