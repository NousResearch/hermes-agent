# Portal Vercel + Supabase (POC)

Reutiliza o Sandbox hermes-poc já instalado. Não depende de Cloudflare ou Hostinger. O antigo proxy /api/chat retorna 410; o dashboard permanece original.

1. Pare o Sandbox antigo (vercel sandbox stop hermes-poc) para salvar e encerrar o dashboard sem login.
2. Use o projeto Vercel que possui hermes-poc (OIDC automático). Se for outro projeto, configure as três variáveis HERMES_VERCEL_* com acesso mínimo.
3. Configure Supabase Auth: desabilite signup, crie o proprietário e copie seu UUID.
4. Preencha as variáveis de .env.example na Vercel. Gere senha e segredo independentes com openssl rand -hex 32, duas vezes. Não compartilhe credenciais.
5. Root Directory deploy/personal/vercel, Other, Node 24, output public, branch deploy/personal-hermes. npm install e npm test antes de deploy. Não há lockfile novo nem teste executado neste commit.
6. Abra o portal, entre com Supabase, clique Iniciar / abrir Hermes, abra o link e autentique novamente com credenciais do dashboard. A URL do Sandbox é pública durante a sessão, protegida pela autenticação própria do Hermes. Valide em janela anônima: /api/config deve retornar 401; login, cookies Secure e WebSocket devem funcionar. Se falhar, pare o Sandbox. Nunca use --insecure.
7. Clique Parar e salvar ao terminar; isso interrompe tarefas ativas. Não há keepalive. Snapshot tem validade, não é backup independente.

Limites: SDK 5.0.0, não cria instância substituta se snapshot expirar. Use uma aba e não execute start/stop concorrentes. A atualização de rotas não é atômica; se o processo falhar ou a função expirar, confira o painel e pare o Sandbox caso necessário. Não há controle rígido de gastos, backup externo, scheduler nem SSO. Supabase só autentica o portal. A POC requer build, testes e validação real de segurança antes de uso com dados importantes. Docker permanece alternativa separada.
