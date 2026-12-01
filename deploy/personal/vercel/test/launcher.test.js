import test from 'node:test';import assert from 'node:assert/strict';import {createLauncher} from '../lib/launcher.js';
const owner='11111111-1111-4111-8111-111111111111',env={SUPABASE_URL:'https://example.supabase.co',SUPABASE_PUBLISHABLE_KEY:'key',AGENT_OWNER_ID:owner};
const req=(action,token='')=>new Request('https://example.com/api/sandbox',{method:'POST',headers:{Authorization:token?'Bearer '+token:''},body:JSON.stringify({action})});
test('no anonymous sandbox access',async()=>{const h=createLauncher({env,getSandbox:()=>assert.fail('sandbox called')});assert.equal((await h(req('start'))).status,401);});
test('non-owner cannot stop sandbox',async()=>{const h=createLauncher({env,fetchImpl:async()=>Response.json({id:'other'}),getSandbox:()=>assert.fail('sandbox called')});assert.equal((await h(req('stop','jwt'))).status,403);});
test('status does not resume',async()=>{const h=createLauncher({env,fetchImpl:async()=>Response.json({id:owner}),getSandbox:async opts=>{assert.equal(opts.resume,false);assert.equal(opts.name,'hermes-poc');return {status:'stopped'};}});assert.deepEqual(await (await h(req('status','jwt'))).json(),{status:'stopped'});});
