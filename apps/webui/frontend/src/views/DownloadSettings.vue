<template>
  <div class="workflow settings-page">
    <header class="row between"><div><h1>下载设置</h1><p class="intro">管理模型与数据集的保存位置。下载来源在提交下载时选择。</p></div></header>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="loading" class="muted">正在读取设置…</p>
    <button v-if="!loading && !config" @click="load">重新加载</button>
    <form v-if="config" class="settings-form" @submit.prevent="save">
      <section class="panel stack"><div><h2>保存目录</h2><p class="muted">分别设置模型和数据集的下载位置。</p></div>
        <label>模型目录<input v-model="config.model_dir" required @input="saved = false" /></label>
        <label>数据集目录<input v-model="config.dataset_dir" required @input="saved = false" /></label>
      </section>
      <section class="panel stack"><div><h2>下载来源</h2><p class="muted">优先使用 Hugging Face 官方和 ModelScope 魔搭社区。官方不可用时，可选择尝试镜像。</p></div>
        <label class="check mirror-option"><input v-model="config.mirror_fallback_enabled" type="checkbox" :disabled="config.mirror_fallback_locked" @change="saved=false" />启用 Hugging Face 镜像回退（hf-mirror.com）</label>
        <p v-if="config.mirror_fallback_locked" class="muted">镜像回退由环境变量配置。</p>
      </section>
      <section class="panel stack"><div><h2>访问令牌</h2><p class="muted">HF 与 ModelScope 使用独立令牌。留空保留现有配置；令牌不写入浏览器草稿或下载任务。</p></div>
        <label>Hugging Face<input v-model="hfToken" type="password" autocomplete="new-password" :placeholder="config.has_token ? '已配置，输入可替换' : '可选访问令牌'" /></label>
        <label>ModelScope<input v-model="msToken" type="password" autocomplete="new-password" :placeholder="config.has_modelscope_token ? '已配置，输入可替换' : '可选访问令牌'" /></label>
        <div v-if="config.has_token" class="token-preview"><span>Hugging Face</span><code>{{shownTokens.hf || config.token_masked}}</code><button type="button" @click="toggleToken('hf')">{{shownTokens.hf?'隐藏令牌':'显示完整令牌'}}</button></div>
        <div v-if="config.has_modelscope_token" class="token-preview"><span>ModelScope</span><code>{{shownTokens.ms || config.modelscope_token_masked}}</code><button type="button" @click="toggleToken('ms')">{{shownTokens.ms?'隐藏令牌':'显示完整令牌'}}</button></div>
        <div class="token-actions"><button type="button" :disabled="saving" @click="askClear('hf')">清除 Hugging Face 令牌</button></div>
        <div class="token-actions"><button type="button" :disabled="saving" @click="askClear('ms')">清除 ModelScope 令牌</button></div>
        <p v-if="tokenNotice" role="status" class="muted">{{ tokenNotice }}</p>
      </section>
      <div class="settings-footer stack"><div class="row"><button class="primary" :disabled="saving">{{ saving ? '保存中…' : '保存设置' }}</button>
        <span v-if="saved" role="status">设置已保存</span>
      </div>
      <p class="muted">下载数据集保留原始格式；用于评测前需要规范化为 JSONL。此处修改下载目录，不会更改评测服务的数据集目录。</p>
      </div>
    </form>
    <DatasetDialog v-if="clearTarget" :title="`清除${clearTarget==='hf'?' Hugging Face':' ModelScope'}令牌`" compact :busy="saving" @close="clearTarget=null">
      <p>确认清除 {{ clearTarget==='hf'?'Hugging Face':'ModelScope' }} 访问令牌？清除后，需要授权的资源需重新配置令牌才能下载。</p>
      <p v-if="clearError" class="error" role="alert">{{ clearError }}</p>
      <template #footer><button type="button" :disabled="saving" @click="clearTarget=null">取消</button><button type="button" class="primary" :disabled="saving" @click="confirmClear">{{ saving?'清除中…':'确认清除' }}</button></template>
    </DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref, watch } from "vue";
import { downloadApi, errorText, type DownloadConfig } from "../api";
import DatasetDialog from "../components/DatasetDialog.vue";
import {readDraft,writeDraft} from '../utils/sessionDraft';
const settingsDraft=readDraft<{model_dir:string;dataset_dir:string}>('download-settings');
const config = ref<DownloadConfig | null>(null);
const error = ref(""), loading = ref(false), saving = ref(false), saved = ref(false);
watch(config,()=>{if(config.value)writeDraft('download-settings',{model_dir:config.value.model_dir,dataset_dir:config.value.dataset_dir});},{deep:true});
const hfToken=ref(''),msToken=ref('');
const shownTokens=ref<Partial<Record<'hf'|'ms',string>>>({});
const tokenTimers=new Map<string,ReturnType<typeof setTimeout>>();
let disposed=false;
async function toggleToken(provider:'hf'|'ms'){
  if(shownTokens.value[provider]){delete shownTokens.value[provider];clearTimeout(tokenTimers.get(provider));tokenTimers.delete(provider);return;}
  try{const {data}=await downloadApi.revealToken(provider);if(data.error)throw Error(data.error);if(!disposed){shownTokens.value[provider]=data.token;tokenTimers.set(provider,setTimeout(()=>{delete shownTokens.value[provider];tokenTimers.delete(provider);},60000));}}
  catch(e){if(!disposed)error.value=errorText(e);}
}
function hideTokens(){shownTokens.value={};for(const timer of tokenTimers.values())clearTimeout(timer);tokenTimers.clear();}
const clearTarget=ref<'hf'|'ms'|null>(null),clearError=ref(''),tokenNotice=ref('');
function askClear(target:'hf'|'ms') {clearTarget.value=target;clearError.value='';}
async function confirmClear() {
  if(!clearTarget.value || saving.value || !config.value)return;
  const target=clearTarget.value;saving.value=true;clearError.value='';tokenNotice.value='';
  try {
    const res=await downloadApi.updateConfig(target==='hf'?{clear_token:true}:{clear_modelscope_token:true});
    if(res.data.error)throw Error(res.data.error);
    if(target==='hf'){hfToken.value='';config.value.has_token=res.data.config.has_token;}
    else{msToken.value='';config.value.has_modelscope_token=res.data.config.has_modelscope_token;}
    hideTokens();clearTarget.value=null;tokenNotice.value=`${target==='hf'?'Hugging Face':'ModelScope'} 令牌已清除`;
  }catch(e){clearError.value=errorText(e);}finally{saving.value=false;}
}
let initialLoad=true;
async function load() {
  loading.value = true; error.value = "";
  try {
    const res = await downloadApi.getConfig();
    if (res.data.error) throw Error(res.data.error);
    config.value = {...res.data,...(initialLoad && settingsDraft ? settingsDraft : {})};initialLoad=false;
  } catch (e) { error.value = errorText(e); }
  finally { loading.value = false; }
}
async function save() {
  if (!config.value) return;
  saving.value = true; error.value = ""; saved.value = false;
  try {
    const { model_dir, dataset_dir, mirror_fallback_enabled } = config.value;
    const res = await downloadApi.updateConfig({ model_dir, dataset_dir, mirror_fallback_enabled, ...(hfToken.value ? {token:hfToken.value} : {}), ...(msToken.value ? {modelscope_token:msToken.value} : {}) });
    if (res.data.error) throw Error(res.data.error);
    config.value = res.data.config; saved.value = true; hfToken.value='';msToken.value='';tokenNotice.value='';hideTokens();
  } catch (e) { error.value = errorText(e); }
  finally { saving.value = false; }
}
onMounted(load);
onBeforeUnmount(()=>{disposed=true;hfToken.value='';msToken.value='';hideTokens();});
</script>
<style scoped>
.token-preview{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.token-preview code{overflow-wrap:anywhere;min-width:0;max-width:100%;user-select:all}
.settings-page { max-width: 1280px; gap: 28px; }
.settings-page header { align-items: flex-start; gap: 20px; }
.settings-page header .intro { margin-top: 12px; }
.settings-form { display: grid; gap: 24px; }
.settings-page .settings-form .panel { padding: clamp(24px, 3vw, 40px); align-content: start; gap: 24px; }
.settings-page .settings-form .panel > .token-actions { grid-column: auto; }
.mirror-option { display: flex; align-items: center; gap: 10px; grid-column: 1 / -1; }
.mirror-option input { width: auto; }
.settings-footer { gap: 12px; grid-column: 1 / -1; }
@media (min-width: 1100px) { .settings-form > section { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); } .settings-form > section > div { grid-column: 1 / -1; } }
</style>
