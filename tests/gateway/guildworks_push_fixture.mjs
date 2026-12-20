// Ephemeral Guildworks server for the Hermes gateway test. No provider, callback or email setup.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';
import path from 'node:path';

const [root,stateDir]=process.argv.slice(2);
const load=relative=>import(pathToFileURL(path.join(root,relative)));
const {loadHostedRuntimeConfig,openHostedRuntime}=await load('src/hosted-runtime.js');
const {composeHostedOnboarding}=await load('src/onboarding/runtime-composition.mjs');
const {startHostedServer}=await load('src/hosted-server.js');
const origin='https://gw-gateway-fixture.test';
const scopes=['events:read','events:subscribe'];
// Event advertisement requires configured custody. Only a synthetic fixture key is used.
const runtime=openHostedRuntime(loadHostedRuntimeConfig({GW_HOSTED_STATE_DIR:stateDir,GW_PUBLIC_ORIGIN:origin,
  GW_HOSTED_PROVIDER_KEY:'ab'.repeat(32)}));
const {mcpHandler,party}=await composeHostedOnboarding(runtime,origin,{party:true});
const {state}=runtime;
state.tenants.addTenant('ws');
const identity=subject=>({issuer:'https://accounts.google.com',subject});
const alice=identity('alice-fixture'), bob=identity('bob-fixture');
for(const actor of [alice,bob]) state.tenants.bind('ws',actor,'owner');
const owner=()=>({subjectId:state.tenants.resolve(alice).subjectId,tenantId:'ws'});
runtime.grantCheck=()=>null;
let serial=0;
const call=async(route,body,headers={})=>{
  const fetchHeaders={accept:'application/json, text/event-stream',...headers};
  if(body!==undefined) fetchHeaders['content-type']??='application/json';
  const response=await mcpHandler(new Request(`${origin}${route}`,{headers:fetchHeaders,
    method:body===undefined?'GET':'POST',body:typeof body==='string'?body:JSON.stringify(body)}),{remoteAddress:'127.0.0.1'});
  const text=await response.text();
  return JSON.parse(text.match(/^data: (.*)$/m)?.[1]??text);
};
async function connect(actor,name,port){
  const auth={cookie:state.sessions.issue(state.tenants.resolve(actor)).cookie,origin};
  const client=await call('/oauth/register',{client_name:'Hermes gateway fixture',redirect_uris:[`http://127.0.0.1:${port}/callback`]});
  const verifier='x'.repeat(43);
  const scope={client_id:client.client_id,redirect_uri:client.redirect_uris[0],resource:`${origin}/mcp`};
  const authorize=new URLSearchParams({...scope,code_challenge:createHash('sha256').update(verifier).digest('base64url'),
    code_challenge_method:'S256',response_type:'code',scope:scopes.join(' ')});
  const consent=await call(`/oauth/authorize?${authorize}`,undefined,auth);
  const decision=await call('/oauth/decision',{agentName:name,choice:consent.choices.find(c=>c.create).choice,
    csrf:consent.csrf,decision:'allow',requestId:consent.requestId,scopes,untilMs:86_400_000},auth);
  const code=new URL(decision.redirectTo).searchParams.get('code');
  const token=await call('/oauth/token',new URLSearchParams({...scope,code,code_verifier:verifier,grant_type:'authorization_code'}).toString(),
    {'content-type':'application/x-www-form-urlencoded'});
  assert.ok(token.access_token);
  async function tool(name,args={}){
    const reply=await call('/mcp',{id:++serial,jsonrpc:'2.0',method:'tools/call',params:{name,arguments:args}},
      {authorization:`Bearer ${token.access_token}`,'mcp-protocol-version':'2025-06-18'});
    assert.ok(reply.result && !reply.result.isError,JSON.stringify(reply));
    return JSON.parse(reply.result.content[0].text);
  }
  return {id:(await tool('gw_access_extension_status')).you.agentId,token,tool};
}
const sender=await connect(alice,'Sender',1111), receiver=await connect(bob,'Receiver',2222);
assert.notEqual(state.tenants.resolve(alice).subjectId,state.tenants.resolve(bob).subjectId);
assert.notEqual(sender.id,receiver.id);
const {projectId}=party.configureCollaboration(owner,{members:[sender.id,receiver.id],name:'Isolated wake test',
  resources:[{operation:'github.pulls.list',resource:{repositoryId:101}}]});
const streams=[];
const observedMcp=async(req,...args)=>{
  if(req.method==='POST'&&req.headers.get('mcp-method')==='events/stream') {
    const {params}=await req.clone().json();
    const response=await mcpHandler(req,...args);
    if(response.headers.get('content-type')==='text/event-stream') streams.push(params.cursor);
    return response;
  }
  return mcpHandler(req,...args);
};
const server=await startHostedServer({origin,state,mcpHandler:observedMcp});
const out=data=>console.log(JSON.stringify(data));
out({url:`${server.address}/mcp`,host:new URL(origin).host,receiver:receiver.id,sender:sender.id,token:receiver.token,projectId});
const submit=async(requestId,to=receiver.id)=>await sender.tool('gw_tasks_submit',{contextRevision:'fixture',
    instruction:'Return the fixture result.',projectId,requestId,to});
try{
  for await(const line of createInterface({input:process.stdin})){
    const cmd=JSON.parse(line);
    if(cmd.action==='submit') out(await submit(cmd.id));
    if(cmd.action==='get') out(await sender.tool('gw_tasks_get',{taskId:cmd.id}));
    if(cmd.action==='streams') out(streams);
    if(cmd.action==='other') {
      runtime.agentUpdates.emit({agentIds:[sender.id],kind:'tasks',tenantId:'ws',wakeAgentIds:[sender.id]});
      out(true);
    }
    if(cmd.action==='disconnect') {
      mcpHandler.hostEvents.drain();
      const task=await submit(cmd.id);
      assert.equal(mcpHandler.hostEvents.streamsOpen('ws',receiver.id),0);
      mcpHandler.hostEvents.resume();
      out(task);
    }
    if(cmd.action==='quit') break;
  }
}finally{
  await server.close();
  mcpHandler.liveUpdates.close();
  runtime.close();
}
