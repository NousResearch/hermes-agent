const json=(status,body)=>Response.json(body,{status,headers:{'Cache-Control':'no-store'}});
const fail=(status,error)=>json(status,{error});
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const port=9119, local='http://127.0.0.1:9119';
const uuid=/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i;

function config(env){
  const url=new URL(env.SUPABASE_URL);
  if(url.protocol!=='https:'||url.pathname!=='/'||url.username||url.password||url.search||url.hash||
     !env.SUPABASE_PUBLISHABLE_KEY||!uuid.test(env.AGENT_OWNER_ID??''))throw Error('Invalid config');
  return {origin:url.origin,key:env.SUPABASE_PUBLISHABLE_KEY,owner:env.AGENT_OWNER_ID};
}
function sandboxOptions(env){
  const [token,teamId,projectId]=[env.HERMES_VERCEL_TOKEN,env.HERMES_VERCEL_TEAM_ID,env.HERMES_VERCEL_PROJECT_ID];
  if([token,teamId,projectId].some(Boolean)&&![token,teamId,projectId].every(Boolean))throw Error('Incomplete credentials');
  return {name:env.HERMES_SANDBOX_NAME||'hermes-poc',resume:false,...(token?{token,teamId,projectId}:{})};
}
async function probe(sbx){
  const cmd=await sbx.runCommand('bash',['-c','curl --max-time 3 -fsS '+local+'/api/status && printf "\\n" && curl --max-time 3 -sS -o /dev/null -w "%{http_code}" '+local+'/api/config']);
  if(cmd.exitCode!==0)return false;
  const raw=(await cmd.stdout()).trim(), cut=raw.lastIndexOf('\n');
  try{const status=JSON.parse(raw.slice(0,cut));return status.auth_required===true&&status.auth_providers?.includes('basic')&&raw.slice(cut+1)==='401';}catch{return false;}
}
async function start(sbx,env,fetchImpl){
  const username=env.HERMES_DASHBOARD_BASIC_AUTH_USERNAME,password=env.HERMES_DASHBOARD_BASIC_AUTH_PASSWORD,secret=env.HERMES_DASHBOARD_BASIC_AUTH_SECRET;
  if(!username||(password?.length??0)<24||(secret?.length??0)<32||password===secret)throw Error('Strong distinct credentials required');
  // Remove saved routes before any command can resume the VM.
  await sbx.update({ports:[]});
  try{
    if(!await probe(sbx)){
      await sbx.runCommand({cmd:'flock',args:['-n','/tmp/personal-hermes-dashboard.lock','/vercel/.local/bin/hermes','dashboard','--host','0.0.0.0','--port','9119','--no-open'],cwd:'/vercel/hermes-agent',detached:true,env:{
        HERMES_HOME:'/vercel/hermes-data',HERMES_RUNTIME_DIR:'/vercel/hermes-data/tools',
        HERMES_DASHBOARD_BASIC_AUTH_USERNAME:username,HERMES_DASHBOARD_BASIC_AUTH_PASSWORD:password,HERMES_DASHBOARD_BASIC_AUTH_SECRET:secret
      }});
      let ready=false;
      for(let i=0;i<12;i++){if(await probe(sbx)){ready=true;break;}await wait(1000);}
      if(!ready)throw Error('Native authentication not verified; stop before retry');
    }
    await sbx.update({ports:[port]});
    const url=new URL(sbx.domain(port));
    if(url.protocol!=='https:'||url.username||url.password)throw Error('Invalid domain');
    const [s,p]=await Promise.all([fetchImpl(new URL('/api/status',url),{redirect:'manual',signal:AbortSignal.timeout(8000)}),fetchImpl(new URL('/api/config',url),{redirect:'manual',signal:AbortSignal.timeout(8000)})]);
    if(!s.ok||p.status!==401)throw Error('Public auth check failed');
    const status=await s.json();
    if(status.auth_required!==true||!status.auth_providers?.includes('basic'))throw Error('Public auth check failed');
    return url.origin;
  }catch(e){await sbx.update({ports:[]}).catch(()=>{});throw e;}
}
export function createLauncher({env=process.env,fetchImpl=globalThis.fetch,getSandbox}){
  return async request=>{
    if(request.method!=='POST')return fail(405,'Método não permitido');
    let cfg,body;
    try{cfg=config(env);}catch{return fail(503,'Configure Supabase na Vercel');}
    try{const raw=await request.text();if(raw.length>8192)return fail(413,'Payload muito grande');body=JSON.parse(raw);}catch{return fail(400,'JSON inválido');}
    if(body?.action==='login'){
      if(typeof body.email!=='string'||typeof body.password!=='string'||body.email.length>320||body.password.length>1024)return fail(400,'Credenciais inválidas');
      try{
        const r=await fetchImpl(cfg.origin+'/auth/v1/token?grant_type=password',{method:'POST',headers:{apikey:cfg.key,'Content-Type':'application/json'},body:JSON.stringify({email:body.email,password:body.password}),redirect:'error',signal:AbortSignal.timeout(10000)});
        if(!r.ok)return fail(r.status===429?429:401,'Login recusado');
        const d=await r.json();
        if(d.user?.id!==cfg.owner||typeof d.access_token!=='string')return fail(403,'Acesso restrito');
        return json(200,{token:d.access_token});
      }catch{return fail(503,'Autenticação indisponível');}
    }
    if(!['status','start','stop'].includes(body?.action))return fail(400,'Ação inválida');
    const jwt=request.headers.get('authorization')?.match(/^Bearer (\S+)$/i)?.[1];
    if(!jwt)return fail(401,'Faça login');
    try{
      const r=await fetchImpl(cfg.origin+'/auth/v1/user',{headers:{apikey:cfg.key,Authorization:'Bearer '+jwt},redirect:'error',signal:AbortSignal.timeout(10000)});
      if(!r.ok)return fail(401,'Sessão inválida');
      if((await r.json()).id!==cfg.owner)return fail(403,'Acesso restrito');
    }catch{return fail(503,'Autenticação indisponível');}
    try{
      const sbx=await getSandbox(sandboxOptions(env));
      if(body.action==='status')return json(200,{status:sbx.status});
      if(body.action==='stop'){await sbx.update({ports:[]});await sbx.stop();return json(200,{status:'stopped'});}
      return json(200,{status:'running',url:await start(sbx,env,fetchImpl)});
    }catch(err){
      const code=typeof err?.code==='string'&&/^[A-Z0-9_]{1,80}$/.test(err.code)?err.code:undefined;
      const status=Number.isInteger(err?.status)?err.status:Number.isInteger(err?.statusCode)?err.statusCode:undefined;
      const name=typeof err?.name==='string'&&/^[A-Za-z0-9_]{1,80}$/.test(err.name)?err.name:'Error';
      console.error('Hermes Sandbox operation failed',{action:body.action,name,code,status,oidcPresent:Boolean(env.VERCEL_OIDC_TOKEN),explicitCredentialsPresent:Boolean(env.HERMES_VERCEL_TOKEN&&env.HERMES_VERCEL_TEAM_ID&&env.HERMES_VERCEL_PROJECT_ID)});
      return fail(503,'Falha no Sandbox ('+[name,code,status].filter(Boolean).join(' / ')+'). Consulte os Runtime Logs da Vercel.');
    }
  };
}
