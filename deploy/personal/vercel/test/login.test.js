import test from 'node:test';
import assert from 'node:assert/strict';
import { createLauncher } from '../lib/launcher.js';

const owner='11111111-1111-4111-8111-111111111111';
const env={SUPABASE_URL:'https://example.supabase.co',SUPABASE_PUBLISHABLE_KEY:'key',AGENT_OWNER_ID:owner};
const request=()=>new Request('https://example.com/api/login',{method:'POST',body:JSON.stringify({action:'login',email:'owner@example.com',password:'test-only'})});
const noSandbox=()=>assert.fail('login must not access the sandbox');

test('login authenticates owner without sandbox dependency',async()=>{
  const handler=createLauncher({env,getSandbox:noSandbox,fetchImpl:async(url)=>{assert.equal(url,env.SUPABASE_URL+'/auth/v1/token?grant_type=password');return Response.json({user:{id:owner},access_token:'test-token'});}});
  const r=await handler(request());
  assert.equal(r.status,200);
  assert.deepEqual(await r.json(),{token:'test-token'});
});
test('invalid credentials return JSON 401',async()=>{
  const handler=createLauncher({env,getSandbox:noSandbox,fetchImpl:async()=>new Response('',{status:400})});
  const r=await handler(request());
  assert.equal(r.status,401);
  assert.equal((await r.json()).error,'Login recusado');
});
test('missing configuration returns JSON 503',async()=>{
  const handler=createLauncher({env:{},getSandbox:noSandbox});
  assert.equal((await handler(request())).status,503);
});
