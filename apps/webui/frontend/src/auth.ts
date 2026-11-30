import { reactive } from 'vue';
export const authState = reactive({enabled:false, authenticated:false, username:'',local_browser:false});
export async function authRequest(path:string, body?:unknown):Promise<any> {
  const response=await fetch(`/api/auth/${path}`,{
    method:body===undefined?'GET':'POST',credentials:'same-origin',cache:'no-store',
    headers:body===undefined?{}:{'Content-Type':'application/json'},
    body:body===undefined?undefined:JSON.stringify(body),
  });
  const data=await response.json();
  if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'请检查输入内容');
  return data;
}
export async function refreshAuth():Promise<void>{Object.assign(authState,await authRequest('status'));}
export function safeDestination(value:unknown):string{
  return typeof value==='string'&&value.startsWith('/')&&!value.startsWith('//')
    &&!value.includes('\\')&&!value.startsWith('/login')?value:'/downloads';
}
