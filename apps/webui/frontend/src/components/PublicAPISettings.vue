<template>
  <section class="panel stack">
    <div class="row between"><div class="api-heading"><h2>API 服务</h2><small class="muted">OpenAI 兼容</small></div><button :disabled="busy" @click="refresh">刷新用量</button></div>
    <p class="muted">独立端口提供模型列表和文本对话，必须使用 API Key。管理接口保留在内部服务。</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <template v-if="status">
      <p role="status">{{ status.running ? '正在提供服务' : status.enabled ? '启用但未运行' : '已关闭' }} · {{ status.base_url }}</p>
      <p v-if="status.error" class="error">{{ status.error }}</p>
      <form class="public-api-form" @submit.prevent="saveConfig">
        <div class="api-toggle-row"><span>启用对外 API</span><button type="button" role="switch" aria-label="启用对外 API" :aria-checked="draft.enabled" class="api-switch" :class="{enabled:draft.enabled}" :disabled="busy" @click="draft.enabled=!draft.enabled"><span></span></button><small>{{ draft.enabled ? '已开启' : '已关闭' }}</small></div>
        <div class="api-toggle-row"><span>允许流式响应</span><button type="button" role="switch" aria-label="允许流式响应" :aria-checked="draft.streaming_enabled" class="api-switch" :class="{enabled:draft.streaming_enabled}" :disabled="busy" @click="draft.streaming_enabled=!draft.streaming_enabled"><span></span></button><small>{{draft.streaming_enabled?'已开启':'已关闭'}}</small></div>
        <label>监听范围<select v-model="draft.host" :disabled="busy"><option value="0.0.0.0">所有网络接口</option><option value="127.0.0.1">仅本机</option></select></label>
        <label>端口<input v-model.number="draft.port" type="number" min="1" max="65535" required :disabled="busy" /></label>
        <button :disabled="busy" type="submit">保存并应用</button>
      </form>

      <div class="row between"><h3>API Key 和用量</h3><button :disabled="busy" @click="openKey()">创建 API Key</button></div>
      <p class="muted">额度按输入＋输出 Token 合计，1 Mtokens = 1,000,000 Token。按所设周期重置，时间边界按 UTC 计算；请求先预扣额度，结束后按实际用量结算。</p>
      <div class="key-list">
        <article v-for="key in status.keys" :key="key.id" class="card stack">
          <div class="row between"><strong>{{ key.name }} · {{ key.enabled ? '启用' : '已停用' }}</strong><code>{{ key.prefix }}…</code></div>
          <p class="muted">{{periodLabel(key)}}<span v-if="key.resets_at"> · 下次重置 {{new Date(key.resets_at*1000).toLocaleString()}}</span></p>
          <p>已用 {{mtokens(key.usage.total_tokens)}} / {{key.quota_period_unit==='unlimited' || key.quota_mtokens===null?'不限额':`${key.quota_mtokens} Mtokens`}} · 预扣 {{mtokens(key.usage.reserved_tokens)}}</p>
          <p class="muted">输入 {{mtokens(key.usage.prompt_tokens)}} · 输出 {{mtokens(key.usage.output_tokens)}} · 并发 {{key.usage.active}} / {{key.max_concurrency}}</p>
          <div class="row"><button :disabled="busy" @click="openKey(key)">修改限制</button><button :disabled="busy" @click="toggleKey(key)">{{ key.enabled ? '停用' : '启用' }}</button></div>
        </article>
        <p v-if="!status.keys.length" class="muted">尚无 API Key。先创建密钥，再启用对外 API。</p>
      </div>
    </template>
    <button v-else :disabled="busy" @click="refresh">重试读取配置</button>
    <DatasetDialog v-if="keyDialog" :title="editing ? '修改 API Key 限制' : '创建 API Key'" :busy="busy" @close="keyDialog=false">
      <form class="stack" @submit.prevent="saveKey">
        <p v-if="dialogError" class="error" role="alert">{{ dialogError }}</p>
        <label>名称<input v-model="policy.name" maxlength="100" required :disabled="busy" /></label>
        <div class="fields"><label>用量重置周期<select v-model="policy.quota_period_unit" aria-label="用量重置周期" :disabled="busy"><option v-for="(label,unit) in periodUnits" :key="unit" :value="unit">{{label}}</option></select></label><label v-if="policy.quota_period_unit!=='unlimited'">周期数量<input v-model.number="policy.quota_period_count" type="number" min="1" max="1000" required :disabled="busy" /></label></div>
        <label><span class="limit-heading">额度（Mtokens）<button type="button" aria-label="额度不限额切换" :disabled="busy || policy.quota_period_unit==='unlimited'" @click="policy.quota_mtokens=policy.quota_mtokens===null?defaults.quota_mtokens:null">{{policy.quota_mtokens===null?'设置额度':'不限额'}}</button></span><input v-if="policy.quota_mtokens!==null && policy.quota_period_unit!=='unlimited'" v-model.number="policy.quota_mtokens" aria-label="额度（Mtokens）" type="number" min="0.000001" max="1000000000" step="0.000001" required :disabled="busy" /><small v-else class="muted">不限额</small></label>
        <label>并发上限<input v-model.number="policy.max_concurrency" aria-label="并发上限" type="number" min="1" max="100" required :disabled="busy" /></label>
        <button type="submit" :disabled="busy">{{ busy ? '保存中…' : '保存' }}</button>
      </form>
    </DatasetDialog>
    <DatasetDialog v-if="secret" title="保存 API Key" @close="secret=''">
      <div class="stack"><p>密钥只在此显示一次，请现在复制并妥善保存。关闭后无法再次查看，可停用旧密钥并创建新的。</p><code class="secret">{{ secret }}</code><button @click="copySecret">{{ copied ? '已复制' : '复制密钥' }}</button><p v-if="copyError" class="error">{{ copyError }}</p></div>
    </DatasetDialog>
  </section>
</template>
<script setup lang="ts">
import {onMounted, onBeforeUnmount, reactive, ref} from 'vue';
import {publicAPI, errorText, type PublicAPIStatus, type PublicAPIKey, type PublicKeyPolicy} from '../api';
import DatasetDialog from './DatasetDialog.vue';
const status=ref<PublicAPIStatus|null>(null),error=ref(''),busy=ref(false),keyDialog=ref(false);
const dialogError=ref(''),editing=ref(''),secret=ref(''),copied=ref(false),copyError=ref('');
const draft=reactive({enabled:false,host:'0.0.0.0',port:20004,streaming_enabled:false});
const defaults:PublicKeyPolicy={name:'',enabled:true,quota_period_unit:'day',quota_period_count:1,quota_mtokens:0.1,max_concurrency:1};
const policy=reactive<PublicKeyPolicy>({...defaults});
const periodUnits={second:'秒',minute:'分钟',hour:'小时',day:'天',week:'周',month:'月',year:'年',unlimited:'不限量'};
function mtokens(tokens:number){return `${new Intl.NumberFormat('zh-CN',{maximumFractionDigits:6}).format((tokens || 0)/1000000)} Mtokens`;}
function periodLabel(key:PublicAPIKey){return key.quota_period_unit==='unlimited'?'用量不限额':`每 ${key.quota_period_count} ${periodUnits[key.quota_period_unit]}重置`;}
let disposed=false;
function policyOf(key:PublicAPIKey):PublicKeyPolicy {
  return Object.fromEntries(Object.keys(defaults).map(name=>[name,key[name as keyof PublicKeyPolicy]])) as unknown as PublicKeyPolicy;
}
async function refresh(){
  try{const {data}=await publicAPI.status();if(disposed)return;const first=!status.value;status.value=data;if(first)Object.assign(draft,{enabled:data.enabled,host:data.host,port:data.port,streaming_enabled:data.streaming_enabled});error.value='';}
  catch(e){if(!disposed)error.value=errorText(e);}
}
async function saveConfig(){busy.value=true;error.value='';try{const {data}=await publicAPI.configure({...draft});if(!disposed)status.value=data;}catch(e){error.value=errorText(e);}finally{busy.value=false;}}
function openKey(key?:PublicAPIKey){editing.value=key?.id||'';Object.assign(policy,key?policyOf(key):defaults);dialogError.value='';keyDialog.value=true;}
async function saveKey(){busy.value=true;dialogError.value='';try{if(editing.value)await publicAPI.updateKey(editing.value,{...policy});else{const {data}=await publicAPI.createKey({...policy});if(!disposed){secret.value=data.api_key;copied.value=false;copyError.value='';}}if(!disposed){keyDialog.value=false;await refresh();}}catch(e){dialogError.value=errorText(e);}finally{busy.value=false;}}
async function toggleKey(key:PublicAPIKey){busy.value=true;try{await publicAPI.updateKey(key.id,{...policyOf(key),enabled:!key.enabled});await refresh();}catch(e){error.value=errorText(e);}finally{busy.value=false;}}
async function copySecret(){try{await navigator.clipboard.writeText(secret.value);copied.value=true;copyError.value='';}catch{copyError.value='无法自动复制，请选中上方密钥手动复制。';}}
onMounted(refresh);
onBeforeUnmount(()=>{disposed=true;secret.value='';});
</script>
<style scoped>
.api-heading{display:grid;gap:4px;}.api-heading small{font-size:11px;}
.limit-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;}
.public-api-form{display:grid;gap:16px;max-width:520px;}.public-api-form>label{display:grid;grid-template-columns:90px minmax(0,1fr);align-items:center;gap:16px;}.public-api-form>button{justify-self:start;}.api-toggle-row{display:flex;align-items:center;gap:16px;font-size:12px;color:var(--muted);}.api-toggle-row>span{width:90px;}.api-toggle-row small{font-size:12px;}.main-content .workflow .api-switch{width:42px;min-height:24px;height:24px;padding:2px;border:0;border-radius:20px;background:#b4bdcb;display:flex;justify-content:flex-start;}.main-content .workflow .api-switch.enabled{background:var(--accent);}.api-switch span{width:20px;height:20px;background:white;border-radius:50%;box-shadow:0 1px 3px #0002;transition:transform .15s;}.api-switch.enabled span{transform:translateX(18px);}@media(max-width:480px){.public-api-form>label{grid-template-columns:72px minmax(0,1fr);}.api-toggle-row>span{width:72px;}}.key-list{display:grid;gap:12px;}.secret{overflow-wrap:anywhere;user-select:all;}h2,h3,p{margin:0;}
</style>
