<template>
  <div class="playground-page">
    <header class="page-header"><div><p class="eyebrow">模型交互</p><h1>对话调试</h1><p class="subtitle">先选择模型来源和模型，再开始对话。</p></div><div class="header-actions"><span class="service-chip" :class="selectedInstance?.status==='ready' && source === 'local' ? 'ready' : ''"><i></i>{{ selectionStatus }}</span><button class="btn" @click="clearChat" :disabled="loading">清空会话</button></div></header>
    <section class="source-panel"><div class="source-controls"><label>模型来源<select v-model="source" :disabled="loading"><option value="" disabled>请选择来源</option><option value="local">本地模型</option><option v-for="item in sourceOptions" :key="item.key" :value="item.key">{{ item.name }}</option></select></label><label>选择模型<select v-model="instanceKey" :disabled="!source || fetching || loading"><option value="" disabled>{{ !source ? '先选择模型来源' : fetching ? '读取模型中…' : '请选择模型' }}</option><option v-for="item in availableInstances" :key="item.key" :value="item.key">{{ item.id }}{{ item.valid===false ? '（文件不完整）' : item.status==='not_loaded' ? '（未加载）' : item.status === 'configured_only' ? '（已配置）' : '' }}</option></select></label><button class="btn" :disabled="fetching || loading" @click="loadState">{{ fetching ? '读取中…' : '刷新模型' }}</button></div><p v-if="catalogError" class="catalog-error" role="alert">{{ catalogError }}</p><p v-else-if="source && !fetching && !availableInstances.length" class="source-note">{{ source === 'local' ? '本地模型库暂无模型，请先下载或扫描。' : '暂无外部生成模型，请先登记接口。' }} <router-link :to="source === 'local' ? '/library' : '/external-models'">{{ source === 'local' ? '前往本地模型库' : '前往外部模型接入' }} →</router-link></p><p v-else-if="selectedInstance" class="source-note">{{ selectedInstance.origin_endpoint || selectedInstance.endpoint }}<span v-if="source !== 'local'"> · 模型已配置，是否可用以实际请求为准</span></p></section>
    <div class="chat-workspace"><form ref="parameterForm" class="parameter-panel" @submit.prevent><h2>模型参数</h2><p class="muted">仅填写当前模型支持的选项。</p><label>温度<input v-model.number="params.temperature" required type="number" min="0" max="2" step="0.1" :disabled="loading" /></label><label>Top P<input v-model.number="params.top_p" required type="number" min="0.001" max="1" step="0.05" :disabled="loading" /></label><label v-if="selectedInstance?.api_mode==='openeval'">Top K<input v-model="params.top_k" type="number" min="0" step="1" placeholder="默认" :disabled="loading" /></label><label>最大生成长度<input v-model.number="params.max_tokens" required type="number" min="1" step="1" :disabled="loading" /></label><label>思考模式<select v-model="params.thinking" :disabled="loading"><option value="">模型默认</option><option value="on">开启</option><option value="off">关闭</option></select></label><label v-if="selectedInstance?.api_mode!=='openeval' && params.thinking!=='off'">思考强度<select v-model="params.reasoning_effort" :disabled="loading"><option value="">模型默认</option><option v-for="effort in ['minimal','low','medium','high','xhigh']" :key="effort" :value="effort">{{effort}}</option></select></label><p class="muted">外部模型的思考开关通过思考强度传递，需来源支持。未配置时使用模型默认行为。</p></form><section class="chat-panel"><div ref="chatRef" class="messages"><div v-if="!messages.length" class="welcome"><div class="welcome-icon">✦</div><h2>开始验证模型</h2><p>输入一个问题，观察模型的实际响应、耗时与 token 使用情况。</p></div><article v-for="(message, index) in messages" :key="index" class="message" :class="message.role"><div class="message-meta"><span>{{ message.role === 'user' ? '你' : '模型' }}</span><small v-if="message.finish_reason">{{ message.finish_reason }}</small></div><details v-if="thoughts(message)" class="reasoning-block"><summary>思考过程</summary><div class="message-content">{{ thoughts(message) }}</div></details><div class="message-content">{{ message.role==='assistant'?splitThinking(message.content || '').answer:message.content }}</div><div v-if="message.elapsed" class="message-footer">{{ message.elapsed }}s<span v-if="message.completion_tokens !== undefined"> · 生成 {{ message.completion_tokens }} tokens</span><span v-if="message.characters !== undefined"> · {{ message.characters }} 字符</span></div></article><div v-if="loading" class="message assistant"><div class="message-meta"><span>模型</span><small class="typing">生成中… {{ elapsed }}s</small></div><div class="message-content loading-dots"><i></i><i></i><i></i></div></div><div v-if="error" class="error-box"><strong>请求失败</strong><span>{{ error }}</span><button class="link-btn" @click="retry" :disabled="loading || !ready">重试</button></div></div><div class="composer"><textarea v-model="prompt" :disabled="loading || !ready" :placeholder="ready ? '输入消息，Enter 发送，Shift + Enter 换行…' : selectedInstance?.valid===false ? '所选模型文件不完整，请先完成下载' : '请先选择来源和模型'" rows="3" @keydown="composerKeydown"></textarea><button class="send-btn" @click="send" :disabled="loading || !ready || !prompt.trim()"><span>{{ loading ? '生成中' : '发送' }}</span><b>↗</b></button></div><router-link v-if="activeJob" :to="`/tasks/${activeJob}`">在任务中心查看此次对话</router-link><div class="status-bar"><span class="model-badge">{{ modelName || '未选择模型' }}</span></div></section></div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from "vue";
import {useRoute} from 'vue-router';
import { jobApi, modelApi, modelSourceApi, errorText, type ChatMessage, type Instance, type ModelSource } from "../api";
import {splitThinking} from '../utils/modelOutput';
import {useSessionDraft} from '../utils/sessionDraft';
const route=useRoute();
const activeJob = ref("");
const parameterForm=ref<HTMLFormElement>();
const source=ref(''), instanceKey=ref(''), instances=ref<Instance[]>([]), fetching=ref(false), catalogError=ref('');
const registeredSources=ref<ModelSource[]>([]);
function sourceKey(item:Instance):string {return item.source==='local' ? 'local' : item.source_id ? `source:${item.source_id}` : `endpoint:${item.origin_endpoint || item.endpoint}`;}
const sourceOptions=computed(()=>{const options=new Map(registeredSources.value.map(item=>[`source:${item.id}`,{key:`source:${item.id}`,name:item.name}]));for(const item of instances.value){if(item.source!=='local' && !options.has(sourceKey(item)))options.set(sourceKey(item),{key:sourceKey(item),name:item.source_name || item.origin_endpoint || item.endpoint});}return [...options.values()];});
const messages = ref<ChatMessage[]>([]); const prompt = ref(""); const loading = ref(false); const error = ref(""); const elapsed = ref(0); const chatRef = ref<HTMLElement>(); let timer: number | null = null;
const params = reactive({ max_tokens: 512, temperature: .7, top_p: .95, enable_thinking: true,thinking:'',reasoning_effort:'',top_k:'' });
function thoughts(message:ChatMessage){return message.reasoning_content || message.reasoning || (message.role==='assistant'?splitThinking(message.content || '').reasoning:'');}
function generationParams(){const result:Record<string,unknown>={max_tokens:params.max_tokens,temperature:params.temperature,top_p:params.top_p};if(selectedInstance.value?.api_mode==='openeval'){result.enable_thinking=params.thinking?params.thinking==='on':params.enable_thinking;if(params.top_k!=='')result.top_k=Number(params.top_k);}else if(params.thinking==='off')result.reasoning_effort='none';else if(params.reasoning_effort || params.thinking==='on')result.reasoning_effort=params.reasoning_effort || 'medium';return result;}
const availableInstances=computed(() => instances.value.filter(item => item.role==='generation' && (source.value==='local' ? item.source==='local' : source.value!=='' && sourceKey(item)===source.value)));
const selectedInstance=computed(() => availableInstances.value.find(item => item.key===instanceKey.value));
const modelName = computed(() => selectedInstance.value?.id || ''); const ready = computed(() => !!selectedInstance.value && selectedInstance.value.valid!==false);
const selectionStatus=computed(() => !source.value ? '未选择来源' : !selectedInstance.value ? '未选择模型' : source.value==='local' ? selectedInstance.value.status==='ready' ? '本地模型已就绪' : '本地模型 · 发送时加载' : '外部接口 · 已配置');
const sessionKey=computed(() => selectedInstance.value ? `openeval-playground-session:${encodeURIComponent(JSON.stringify([source.value,selectedInstance.value.key,selectedInstance.value.id,selectedInstance.value.endpoint,selectedInstance.value.api_mode]))}` : '');
let initialized=false, disposed=false;
async function loadState() {
  if(fetching.value || loading.value) return; fetching.value=true; catalogError.value='';
  try {const [res,sources]=await Promise.all([jobApi.instances(),modelSourceApi.list()]); if(disposed) return; instances.value=res.data.instances; registeredSources.value=sources.data.sources;
    if(!initialized) { initialized=true; const requested=instances.value.find(item=>item.key===route.query.instance); if(requested) {source.value=sourceKey(requested);if(availableInstances.value.some(item=>item.key===requested.key))instanceKey.value=requested.key;}else if(route.query.source==='local' || sourceOptions.value.some(item=>item.key===route.query.source))source.value=String(route.query.source); }
  } catch(e) {if(!disposed) {instances.value=[]; catalogError.value=errorText(e);}} finally {fetching.value=false;}
}
async function loadDefaults() {try {const {data}=await modelApi.getConfig(); if(disposed) return; params.max_tokens=Number(data.max_tokens || 512); params.temperature=Number(data.temperature ?? .7); params.top_p=Number(data.top_p ?? .95); params.enable_thinking=data.enable_thinking!==false;} catch {/* 使用默认生成参数 */} }
async function scrollBottom() { await nextTick(); if (chatRef.value) chatRef.value.scrollTop = chatRef.value.scrollHeight; }
function saveMessages(key=sessionKey.value) { if(!key) return; try { localStorage.setItem(key, JSON.stringify(messages.value)); } catch { /* ignore */ } }
function loadMessages(key:string) { try { const data = JSON.parse(localStorage.getItem(key) || "[]"); if (Array.isArray(data)) messages.value = data.filter(item => item && ['user','assistant','system'].includes(item.role) && typeof item.content==='string'); } catch { /* ignore */ } }
function startTimer() { elapsed.value = 0; timer = window.setInterval(() => elapsed.value++, 1000); }
function stopTimer() { if (timer) { window.clearInterval(timer); timer = null; } }
function plainHistory(): ChatMessage[] { return messages.value.map((m) => ({ role: m.role, content: m.content })); }
async function runInference(history: ChatMessage[]) {
  const instance=selectedInstance.value; if(!instance || loading.value || !parameterForm.value?.reportValidity()) return;
  error.value=''; loading.value=true; startTimer(); const started=performance.now();
  try { const submit=await jobApi.submit('chat',{messages:history,model:instance.id,runtime_config:{model_base_url:instance.endpoint,api_mode:instance.api_mode,...(instance.source==='local'?{local_model_key:instance.key}:{})},...generationParams()},`对话 ${instance.id}`); if(disposed) return; activeJob.value=submit.data.id;
    let result; for(let attempt=0;attempt<600;attempt++) {await new Promise(resolve => window.setTimeout(resolve,500)); if(disposed) return; const response=await jobApi.get(submit.data.id); if(disposed) return; if(response.data.status==='completed') {result=response.data.artifact?.result;break;} if(['failed','cancelled','blocked'].includes(response.data.status)) throw Error(response.data.error || '推理任务失败');}
    if(!result) throw Error('推理超时，请在任务中心查看执行结果。');
    const choice=result.choices?.[0]; if(!choice?.message) throw Error('接口返回的响应不包含对话结果。');
    messages.value.push({...choice.message,role:'assistant',elapsed:Number((result.openeval_generation?.generation_seconds ?? ((performance.now()-started)/1000)).toFixed(2)),total_tokens:result.usage?.total_tokens,completion_tokens:result.usage?.completion_tokens,characters:(choice.message.content || '').length+(choice.message.reasoning_content || choice.message.reasoning || '').length,finish_reason:choice.finish_reason});
  } catch(e) {if(!disposed) error.value=errorText(e);} finally {loading.value=false;stopTimer();if(instance.source==='local' && !disposed)loadState();}
}
function composerKeydown(event:KeyboardEvent) {
  if(event.key!=='Enter' || event.shiftKey || event.isComposing || event.keyCode===229)return;
  event.preventDefault();
  if(!loading.value && ready.value)send();
}
async function send() { const text = prompt.value.trim(); if (!text || loading.value || !ready.value || !parameterForm.value?.reportValidity()) return; messages.value.push({ role: "user", content: text }); prompt.value = ""; await runInference(plainHistory()); }
function retry() { if(loading.value || !ready.value) return; const index = messages.value.map((m) => m.role).lastIndexOf("user"); if (index < 0) return; messages.value.splice(index + 1); runInference(plainHistory()); }
function clearChat() { messages.value = []; error.value = ""; activeJob.value=''; }
watch(source, () => {instanceKey.value='';}, {flush:'sync'});
watch(sessionKey, (key,oldKey) => {saveMessages(oldKey); messages.value=[]; prompt.value=''; activeJob.value=''; error.value=''; if(key) loadMessages(key);}, {flush:'sync'});
watch(messages, () => { saveMessages(); scrollBottom(); }, { deep: true }); const restoredDraft=useSessionDraft('playground',{source,instanceKey,prompt,params:computed({get:()=>params,set:value=>Object.assign(params,value)})});
onMounted(() => {const draftPrompt=prompt.value;loadState().then(()=>{if(restoredDraft)prompt.value=draftPrompt;});if(!restoredDraft)loadDefaults();}); onUnmounted(() => {disposed=true;stopTimer();});
</script>

<style scoped>
.chat-workspace{display:grid;grid-template-columns:205px minmax(0,1fr);gap:18px;flex:1;min-height:480px;}.parameter-panel{display:grid;align-content:start;gap:14px;padding:20px;background:var(--surface);border:1px solid var(--line);border-radius:12px;overflow:auto;}.parameter-panel label{display:grid;gap:7px;font-size:12px;color:var(--muted);}.parameter-panel input,.parameter-panel select{padding:9px;border:1px solid #ccd5e4;border-radius:7px;width:100%;min-width:0;}.parameter-panel p{font-size:11px;line-height:1.7;color:var(--muted);}.reasoning-block{margin-bottom:12px;padding:10px;background:#eef2f7;border-radius:7px;}.reasoning-block summary{cursor:pointer;color:var(--muted);font-size:12px;}@media(max-width:800px){.chat-workspace{grid-template-columns:1fr;}.parameter-panel{grid-template-columns:repeat(2,minmax(0,1fr));overflow:visible;}.parameter-panel h2,.parameter-panel>p{grid-column:1/-1;}.chat-panel{min-height:500px;}}
.playground-page { display: flex; flex-direction: column; gap: 20px; height: calc(100dvh - 142px); min-height: 680px; }
.source-panel {padding:18px 20px;border:1px solid var(--line);border-radius:12px;background:var(--surface);}
.source-controls {display:grid;grid-template-columns:150px minmax(0,1fr) auto;gap:14px;align-items:end;}
.source-controls label {display:grid;gap:8px;font-size:12px;color:var(--muted);min-width:0;}
.source-controls select {width:100%;min-width:0;padding:10px 12px;min-height:40px;border:1px solid #dfe5ef;border-radius:8px;background:#fff;color:#40506a;font-size:13px;}
.source-controls select:focus-visible {outline:2px solid #829dec;outline-offset:2px;}
.source-note,.catalog-error {margin-top:12px;font-size:12px;overflow-wrap:anywhere;color:var(--muted);}.catalog-error {color:var(--danger);}
h1, h2, p { margin: 0; }
h1 { font-size: 25px; font-weight: 700; color: var(--text); letter-spacing: -.7px; }
h2 { font-size: 15px; }
.page-header { display: flex; justify-content: space-between; align-items: start; gap: 20px; }
.eyebrow { color: #8995aa; font-size: 10px; margin-bottom: 8px; }
.subtitle { margin-top: 8px; font-size: 13px; color: var(--muted); }
.header-actions { display: flex; align-items: center; gap: 12px; padding-top: 20px; }
.btn { padding: 9px 14px; border: 1px solid var(--line); border-radius: 8px; background: #fff; color: #657189; font-size: 12px; white-space: nowrap; }
.btn:disabled { opacity: .5; cursor: not-allowed; }
.service-chip { display: inline-flex; align-items: center; gap: 7px; color: #9d7d43; background: #fbf5e9; padding: 5px 9px; border-radius: 6px; font-size: 11px; white-space: nowrap; }
.service-chip i { width: 5px; height: 5px; border-radius: 50%; background: #c7a868; }
.service-chip.ready { background: #edf7f1; color: #438867; }
.service-chip.ready i { background: #62a784; }
.chat-panel { flex: 1; min-height: 0; display: flex; flex-direction: column; padding: 24px; background: var(--surface); border: 1px solid var(--line); border-radius: 12px; }
.messages { flex: 1; min-height: 0; overflow: auto; padding: 16px 12px; }
.welcome { display: grid; place-items: center; align-content: center; min-height: 130px; height: 100%; text-align: center; color: var(--muted); }
.welcome-icon { display: grid; place-items: center; width: 48px; height: 48px; border: 1px solid #e0e7f6; border-radius: 14px; margin-bottom: 18px; color: #7790ce; background: #f4f7ff; font-size: 24px; }
.welcome h2 { color: #566780; font-weight: 600; }
.welcome p { max-width: 340px; margin-top: 10px; font-size: 12px; line-height: 1.8; }
.message { width: fit-content; max-width: 85%; margin-bottom: 18px; padding: 14px 18px; border: 1px solid var(--line); border-radius: 12px; }
.message.user { margin-left: auto; background: #f0f4ff; border-color: #e3eafa; }
.message.assistant { background: #fbfcfe; }
.message-meta { display: flex; justify-content: space-between; gap: 20px; font-size: 11px; color: #798fbf; margin-bottom: 8px; }
.message-meta small { color: #97a3b6; font-size: 10px; }
.message-content { color: #40506a; font-size: 13px; line-height: 1.85; white-space: pre-wrap; word-break: break-word; }
.message-footer { border-top: 1px solid #e7edf8; padding-top: 8px; margin-top: 10px; color: #98a6bd; font-size: 10px; }
.loading-dots { display: flex; gap: 5px; }
.loading-dots i { width: 5px; height: 5px; background: #8ca2ce; border-radius: 50%; animation: blink 1s infinite alternate; }
.loading-dots i:nth-child(2) { animation-delay: .2s; }
.loading-dots i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { to { opacity: .2; } }
.composer { display: flex; align-items: stretch; gap: 12px; padding-top: 16px; border-top: 1px solid #eef1f6; }
.composer textarea { flex: 1; min-width: 0; resize: none; min-height: 84px; padding: 12px 14px; outline: none; border: 1px solid #dfe5ef; border-radius: 9px; background: #fff; color: #40506a; font-size: 13px; line-height: 1.7; }
.composer textarea:focus { border-color: #87a0ee; box-shadow: 0 0 0 3px #365edc0b; }
.composer textarea:disabled { background: #fafbfd; }
.composer textarea::placeholder { color: #a0aabd; }
.send-btn { border: 0; border-radius: 9px; width: 72px; color: #fff; background: var(--accent); font-size: 12px; font-weight: 600; }
.send-btn b { display: block; font-size: 19px; margin-top: 4px; font-weight: 400; }
.send-btn:disabled { opacity: .35; cursor: not-allowed; }
.status-bar { display: flex; justify-content: space-between; align-items: center; padding-top: 12px; gap: 12px; }
.model-badge { color: #8b97ab; font-size: 11px; }
.toggle-row { display: flex; align-items: center; gap: 8px; color: #8b97ab; font-size: 11px; position: relative; }
.toggle-row input { position: absolute; opacity: 0; width: 1px; height: 1px; }
.toggle-row i { width: 30px; height: 17px; border-radius: 10px; background: #dfe5ee; position: relative; }
.toggle-row i:after { content: ''; position: absolute; top: 3px; left: 3px; width: 11px; height: 11px; border-radius: 50%; background: #fff; transition: transform .15s; }
.toggle-row input:checked + i { background: #7390df; }
.toggle-row input:checked + i:after { transform: translateX(13px); }
.toggle-row input:focus-visible + i { outline: 2px solid #829dec; outline-offset: 3px; }
.error-box { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; padding: 12px; border: 1px solid #f0d8d8; background: #fff5f5; color: #b15454; font-size: 12px; border-radius: 8px; }
.error-box span { flex: 1; }
.link-btn { background: transparent; border: 0; color: var(--accent); }
@media (max-width: 1050px) { .page-header { flex-direction: column; gap: 14px; } .header-actions { padding-top: 0; } .source-controls {grid-template-columns:1fr 1fr;}.source-controls > button {grid-column:1/-1;justify-self:end;} }
@media (max-width: 680px) { .playground-page { height: calc(100dvh - 112px); min-height: 720px; } .chat-panel { padding: 16px; } .message { max-width: 95%; } .messages { padding: 12px 0; } }
@media (max-width:480px) {.source-controls {grid-template-columns:1fr;}}
</style>
