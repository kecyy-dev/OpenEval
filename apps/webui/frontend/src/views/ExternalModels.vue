<template>
  <div class="workflow external-sources">
    <header class="page-heading"><div><p class="eyebrow">模型接入</p><h1>外部模型接入</h1><p class="intro">先登记并测试模型来源，再为每个来源选择可用模型。</p></div><div class="row"><button :disabled="loading" @click="load">刷新</button><button class="primary" @click="openRegistration">＋ 模型来源登记</button></div></header>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="notice" class="success-note" role="status">{{ notice }}</p>
    <section class="panel stack" aria-label="模型来源">
      <div class="row between"><h2>模型来源</h2><span class="muted">{{ sources.length }} 个来源</span></div>
      <p v-if="loading" class="muted" role="status">正在读取来源…</p>
      <article v-for="source in sources" :key="source.id" class="source-entry">
        <div class="source-row"><div class="source-identity"><strong>{{ source.name }}</strong><code>{{ source.endpoint }}</code></div><div class="source-meta"><span class="badge neutral">{{ modeLabel(source.api_type) }}</span><span class="muted">{{ source.has_key ? 'Key 已保存' : '无鉴权' }}</span></div><div class="row source-actions"><button @click="configuredSourceId=source.id">已配置模型（{{source.models.length}}）</button><button @click="openTest(source)">测试</button><button @click="openModels(source)">配置模型</button></div></div>

        <div v-if="source.has_key" class="source-key"><code>{{revealedKeys[source.id] || source.api_key_masked}}</code><button type="button" :disabled="revealingKey===source.id" @click="toggleKey(source)">{{revealedKeys[source.id]?'隐藏密钥':revealingKey===source.id?'读取中…':'显示完整密钥'}}</button></div>
      </article>
      <div v-if="!loading && !sources.length" class="source-empty"><h3>还没有登记模型来源</h3><p class="muted">点击“模型来源登记”，填写接口信息并测试连接。</p><button @click="openRegistration">模型来源登记</button></div>
    </section>
    <details v-if="legacy.length" class="panel stack"><summary>原有模型配置 · {{ legacy.length }}</summary><p class="muted">以下模型来自原有登记或服务配置，可继续使用。新的来源请通过上方按钮登记。</p><div v-for="item in legacy" :key="item.key" class="configured-row"><span><strong>{{ item.id }}</strong><small>{{ item.endpoint }}</small></span><router-link v-if="item.role === 'generation'" class="button" :to="{path:'/playground',query:{source:'external',instance:item.key}}">对话调试</router-link></div></details>

    <DatasetDialog v-if="configuredSource" :title="`已配置模型 · ${configuredSource.name}`" @close="configuredSourceId=''">
      <div class="stack"><p class="muted">共 {{configuredSource.models.length}} 个模型</p><div v-for="model in configuredSource.models" :key="`${model.id}:${model.role}`" class="configured-row"><span><strong>{{model.id}}</strong><small>{{model.role==='embedding'?'文本嵌入':'文本生成'}}</small></span><div class="row"><router-link v-if="model.role==='generation'" class="button" :to="{path:'/playground',query:{source:'external',instance:instanceKey(configuredSource,model)}}">对话调试</router-link><router-link class="button" :to="{path:'/evaluator',query:{instance:instanceKey(configuredSource,model)}}">前往评测</router-link></div></div><p v-if="!configuredSource.models.length" class="muted">尚未配置模型，可点击“配置模型”选择。</p></div>
    </DatasetDialog>
    <DatasetDialog v-if="testingSource" :title="`模型测试 · ${testingSource.name}`" :busy="!!modelTesting" @close="testingSource=null">
      <div class="stack"><p class="muted">仅测试已配置模型。生成模型发送简短请求，嵌入模型发送一段测试文本，可能产生少量 API 费用。</p>
      <p v-if="!testingSource.models.length" class="muted">尚未选择模型，请先点击“配置模型”。</p>
      <article v-for="model in testingSource.models" :key="model.id+model.role" class="configured-row"><div><strong>{{ model.id }}</strong><p class="muted">{{ model.role==='embedding'?'文本嵌入':'文本生成' }}</p><p v-if="testResults[model.id+model.role]" :class="testResults[model.id+model.role]?.ok?'success-note':'error'" role="status">{{ testResults[model.id+model.role]?.message }} · {{ testResults[model.id+model.role]?.elapsed_ms }} ms<span v-if="testResults[model.id+model.role]?.preview"> · {{ testResults[model.id+model.role]?.preview }}</span></p></div><button :disabled="!!modelTesting" @click="runModelTest(model)">{{ modelTesting===model.id+model.role?'测试中…':'连接测试' }}</button></article></div>
    </DatasetDialog>
    <DatasetDialog v-if="registrationOpen" title="模型来源登记" compact :busy="registerBusy" @close="closeRegistration">
      <form class="stack registration-form" @submit.prevent="register">
        <label>来源名称<input v-model="draft.name" maxlength="100" placeholder="例如 团队模型服务" required :disabled="registerBusy" /></label>
        <label>API 地址<input v-model="draft.endpoint" type="url" placeholder="https://example.com/v1" required :disabled="registerBusy" /><small class="muted">填写服务根地址或完整 API 基础地址。</small></label>
        <label>API Key<input v-model="draft.api_key" type="password" autocomplete="new-password" placeholder="输入访问密钥" :required="draft.api_type === 'openai'" :disabled="registerBusy" /><small class="muted">Key 仅在服务端保存；OpenEval、Ollama 无鉴权时可留空。</small></label>
        <label>API 类型<select v-model="draft.api_type" :disabled="registerBusy"><option value="openai">OpenAI 兼容 API</option><option value="openeval">其他 API · OpenEval</option><option value="ollama">其他 API · Ollama</option></select></label>
        <p class="muted">测试会请求模型列表，不发送对话或生成请求。</p>
        <p v-if="registerError" class="error" role="alert">{{ registerError }}</p>
        <p v-if="testId" class="success-note" role="status">测试通过，接口返回 {{ testedModelCount }} 个模型。可确认登记。</p>
        <div class="row between registration-actions"><button type="button" :disabled="registerBusy || !canTest" @click="testSource">{{ testing ? '测试中…' : '测试连接' }}</button><button class="primary" :disabled="!testId || registerBusy">{{ saving ? '登记中…' : '确认登记' }}</button></div>
      </form>
    </DatasetDialog>

    <DatasetDialog v-if="activeSource" :title="`配置模型 · ${activeSource.name}`" :busy="savingModels" @close="closeModels">
      <div class="stack model-selection">
        <div class="row between"><p class="muted">通过此来源的接口获取模型列表，勾选需要接入的模型并指定用途。</p><button :disabled="discovering || savingModels" @click="loadModels">{{ discovering ? '获取中…' : '刷新模型列表' }}</button></div>
        <p v-if="modelsError" class="error" role="alert">{{ modelsError }}</p>
        <p v-if="discovering" class="muted" role="status">正在获取模型列表…</p>
        <template v-else-if="modelsLoaded">
          <label>检索模型<input v-model="modelQuery" placeholder="按模型 ID 筛选" :disabled="savingModels" /></label>
          <div class="row between"><span class="muted">接口返回 {{ remoteModels.length }} 个模型 · 已选择 {{ selected.length }} 个</span><button :disabled="savingModels || !filteredModels.length" @click="selectVisible">选择筛选结果</button></div>
          <div class="model-list"><div v-for="model in filteredModels" :key="model.id" class="model-option"><label class="model-check"><input v-model="selected" type="checkbox" :value="model.id" :disabled="savingModels" /><span><strong>{{ model.id }}</strong><small v-if="model.owned_by">{{ model.owned_by }}</small></span></label><select v-model="roles[model.id]" :aria-label="`${model.id} 的模型用途`" :disabled="savingModels || !selected.includes(model.id)"><option value="generation">文本生成</option><option value="embedding">文本嵌入</option></select></div><p v-if="!filteredModels.length" class="muted">{{ remoteModels.length ? '没有匹配的模型。' : '接口尚未返回模型，稍后可重新获取。' }}</p></div>
        </template>
        <div class="row between"><span class="muted">保存后可在对话调试与评测中选择这些模型。</span><button class="primary" :disabled="savingModels || discovering || !modelsLoaded || !selected.length" @click="saveModels">{{ savingModels ? '保存中…' : '确认模型' }}</button></div>
      </div>
    </DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import {computed,onBeforeUnmount,onMounted,reactive,ref,watch} from 'vue';
import {jobApi,modelSourceApi,errorText,type Instance,type ModelSource,type SourceDraft,type SourceModel} from '../api';
import DatasetDialog from '../components/DatasetDialog.vue';
const testingSource=ref<ModelSource|null>(null), modelTesting=ref('');
const testResults=ref<Record<string,{ok:boolean;message:string;preview?:string;elapsed_ms:number}>>({});
function openTest(source:ModelSource) {testingSource.value=source;testResults.value={};}
async function runModelTest(model:SourceModel) {
  if(!testingSource.value || modelTesting.value) return; const key=model.id+model.role;modelTesting.value=key;
  try {const {data}=await modelSourceApi.testModel(testingSource.value.id,model); if(!disposed) testResults.value[key]=data;}
  catch(e) {if(!disposed) testResults.value[key]={ok:false,message:errorText(e),elapsed_ms:0};}
  finally {modelTesting.value='';}
}
const sources=ref<ModelSource[]>([]), legacy=ref<Instance[]>([]), loading=ref(false), error=ref(''), notice=ref('');
const revealedKeys=ref<Record<string,string>>({}),revealingKey=ref('');
const keyTimers=new Map<string,ReturnType<typeof setTimeout>>();
async function toggleKey(source:ModelSource){
  if(revealedKeys.value[source.id]){delete revealedKeys.value[source.id];clearTimeout(keyTimers.get(source.id));keyTimers.delete(source.id);return;}
  revealingKey.value=source.id;
  try{const {data}=await modelSourceApi.revealKey(source.id);if(!disposed){revealedKeys.value[source.id]=data.api_key;keyTimers.set(source.id,setTimeout(()=>{delete revealedKeys.value[source.id];keyTimers.delete(source.id);},60000));}}
  catch(e){if(!disposed)error.value=errorText(e);}finally{revealingKey.value='';}
}
const configuredSourceId=ref('');
const configuredSource=computed(()=>sources.value.find(source=>source.id===configuredSourceId.value));
const registrationOpen=ref(false), testing=ref(false), saving=ref(false), registerError=ref(''), testId=ref(''), testedModelCount=ref(0);
const draft=reactive<SourceDraft>({name:'',endpoint:'',api_key:'',api_type:'openai'});
const registerBusy=computed(() => testing.value || saving.value);
const canTest=computed(() => !!draft.name.trim() && !!draft.endpoint.trim() && (draft.api_type !== 'openai' || !!draft.api_key.trim()));
let disposed=false, catalogVersion=0, modelVersion=0;
function modeLabel(mode:string) {return ({openai:'OpenAI 兼容',openeval:'OpenEval',ollama:'Ollama'} as Record<string,string>)[mode] || mode;}
function instanceKey(source:ModelSource, model:SourceModel) {return `source:${source.id}:${model.role}:${model.id}`;}
async function load() {
  const version=++catalogVersion; loading.value=true; error.value='';
  void jobApi.instances().then(({data}) => {if(!disposed && version===catalogVersion) legacy.value=data.instances.filter(item => item.source!=='local' && !item.source_id);}).catch(() => {});
  try {const {data}=await modelSourceApi.list(); if(disposed || version!==catalogVersion) return; sources.value=data.sources;}
  catch(e) {if(!disposed && version===catalogVersion) error.value=errorText(e);} finally {if(version===catalogVersion) loading.value=false;}
}
function openRegistration() {Object.assign(draft,{name:'',endpoint:'',api_key:'',api_type:'openai'}); testId.value=''; registerError.value=''; registrationOpen.value=true; notice.value='';}
function closeRegistration() {if(registerBusy.value) return; registrationOpen.value=false; draft.api_key=''; testId.value='';}
watch(draft,() => {testId.value=''; registerError.value='';});
async function testSource() {
  if(registerBusy.value || !canTest.value) return; testing.value=true; testId.value=''; registerError.value='';
  try {const {data}=await modelSourceApi.test({...draft}); if(disposed) return; testId.value=data.test_id; testedModelCount.value=data.model_count;}
  catch(e) {if(!disposed) registerError.value=errorText(e);} finally {testing.value=false;}
}
async function register() {
  if(!testId.value || registerBusy.value) return; saving.value=true; registerError.value='';
  try {const {data}=await modelSourceApi.register(testId.value); if(disposed) return; registrationOpen.value=false; draft.api_key=''; testId.value=''; notice.value=`已登记“${data.name}”，可点击“配置模型”选择模型。`; await load();}
  catch(e) {if(!disposed) {registerError.value=errorText(e); testId.value='';}} finally {saving.value=false;}
}
const activeSource=ref<ModelSource|null>(null), discovering=ref(false), savingModels=ref(false), modelsLoaded=ref(false), modelsError=ref(''), modelQuery=ref('');
const remoteModels=ref<{id:string;owned_by:string}[]>([]), selected=ref<string[]>([]), roles=ref<Record<string,SourceModel['role']>>({});
const filteredModels=computed(() => remoteModels.value.filter(model => model.id.toLowerCase().includes(modelQuery.value.toLowerCase())));
function openModels(source:ModelSource) {activeSource.value=source; remoteModels.value=[]; selected.value=[]; roles.value={}; modelQuery.value=''; notice.value=''; loadModels();}
function closeModels() {if(savingModels.value) return; ++modelVersion; activeSource.value=null; discovering.value=false;}
async function loadModels() {
  if(!activeSource.value || savingModels.value) return; const version=++modelVersion; discovering.value=true; modelsLoaded.value=false; modelsError.value='';
  try {const {data}=await modelSourceApi.models(activeSource.value.id); if(disposed || version!==modelVersion) return; remoteModels.value=data.models; const existing=new Map(data.configured.map(model => [model.id,model.role])); roles.value=Object.fromEntries(data.models.map(model => [model.id,existing.get(model.id) || 'generation'])); selected.value=data.models.filter(model => existing.has(model.id)).map(model => model.id); modelsLoaded.value=true;}
  catch(e) {if(!disposed && version===modelVersion) modelsError.value=errorText(e);} finally {if(version===modelVersion) discovering.value=false;}
}
function selectVisible() {selected.value=[...new Set([...selected.value,...filteredModels.value.map(model => model.id)])];}
async function saveModels() {
  if(!activeSource.value || savingModels.value || discovering.value || !modelsLoaded.value || !selected.value.length) return; savingModels.value=true; modelsError.value='';
  try {const {data}=await modelSourceApi.configure(activeSource.value.id,selected.value.map(id => ({id,role:roles.value[id] || 'generation'}))); if(disposed) return; activeSource.value=null; notice.value=`“${data.name}”已配置 ${data.models.length} 个模型。`; await load();}
  catch(e) {if(!disposed) modelsError.value=errorText(e);} finally {savingModels.value=false;}
}
onMounted(load); onBeforeUnmount(() => {disposed=true; ++modelVersion; ++catalogVersion; draft.api_key='';revealedKeys.value={};for(const timer of keyTimers.values())clearTimeout(timer);keyTimers.clear();});
</script>
<style scoped>
.source-entry {border-top:1px solid var(--line);padding-top:20px;}
.source-key{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin-top:12px}.source-key code{font-size:12px;overflow-wrap:anywhere;min-width:0;max-width:100%;user-select:all}.source-key button{font-size:11px}
.source-row {display:grid;grid-template-columns:minmax(0,1fr) minmax(160px,auto) auto;align-items:center;gap:24px;}
.source-identity,.source-meta {display:grid;gap:9px;min-width:0;}
.source-identity code {font-size:12px;color:var(--muted);overflow-wrap:anywhere;}
.source-meta {justify-items:start;font-size:12px;}
.source-empty {text-align:center;padding:32px 16px;}
.success-note {color:#287554;padding:12px 16px;background:#eef8f2;border-radius:8px;line-height:1.7;}
.source-actions{justify-content:flex-end;max-width:370px;}
.configured-row {display:flex;justify-content:space-between;align-items:center;gap:20px;border-top:1px solid var(--line);padding:14px 0;}
.configured-row > span {display:grid;gap:7px;min-width:0;overflow-wrap:anywhere;}.configured-row small {color:var(--muted);font-size:12px;}
.external-sources .registration-form {gap:14px;} .registration-form p {margin:0;font-size:12px;} .registration-form label {gap:6px;} .registration-form small {font-size:12px;line-height:1.5;} .model-selection {gap:18px;}
.registration-actions {position:sticky;bottom:-24px;z-index:2;background:var(--surface,#fff);border-top:1px solid var(--line);margin:0 -24px -24px;padding:16px 24px;}
.model-list {max-height:360px;overflow:auto;border:1px solid var(--line);border-radius:10px;padding:0 16px;}
.model-option {display:flex;align-items:center;justify-content:space-between;gap:20px;padding:14px 0;border-bottom:1px solid var(--line);}
.model-selection .model-check {display:flex;flex-direction:row;align-items:center;gap:12px;min-width:0;cursor:pointer;}
.model-check input {width:16px;height:16px;flex-shrink:0;}.model-check span {display:grid;gap:6px;min-width:0;overflow-wrap:anywhere;}
.model-check strong {font-size:13px;}.model-check small {color:var(--muted);font-size:12px;}
.model-option select {width:125px;flex-shrink:0;}
@media(max-width:750px) {.source-row {grid-template-columns:1fr auto;gap:16px;}.source-meta {grid-column:1;grid-row:2;}.source-row > .row {grid-column:2;grid-row:1/3;}.configured-row {align-items:flex-start;flex-direction:column;}}
@media(max-width:480px) {.model-option {align-items:flex-start;flex-direction:column;gap:12px;}.model-option select {width:100%;}}
</style>

<style scoped>
@media(max-width:600px){.source-row{grid-template-columns:minmax(0,1fr);}.source-meta,.source-row>.row{grid-column:1;grid-row:auto;}.source-actions{justify-content:flex-start;max-width:none;}}
</style>
