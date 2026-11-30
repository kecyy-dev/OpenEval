<template>
  <div class="workflow">
    <header class="page-heading"><div><h1>本地模型服务</h1><p class="intro">
      查看本地模型的运行状态与日志。模型文件和部署入口在本地模型库，执行进度在任务中心。
    </p></div><div class="row"><div class="row"><button @click="logsOpen=true">服务日志</button><button @click="modelsOpen=true">可运行的本地模型（{{ runnableInstances.length }}）</button><button @click="load">刷新</button></div></div></header>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="warnings.length" class="warning">{{ warnings.join("；") }}</p>
    <section class="panel stack">
      <h2>本地生成服务</h2>
      <div class="row between">
        <span class="model-state" :class="serviceState"><i aria-hidden="true"></i>{{ runtime?.model || "未加载模型" }} · {{ serviceLabel }}</span
        ><button
          :disabled="busy || (!runtime?.ready && !runtime?.busy)"
          @click="unload"
        >
          提交卸载任务
        </button>
      </div>
      <div v-if="runtime?.progress && (runtime.busy || runtime.progress.error || runtime.progress.cancelled)" class="load-progress" role="status" aria-live="polite"><div class="row between"><strong>{{ runtime.progress.label }}</strong><span>{{ runtime.progress.percent.toFixed(0) }}%</span></div><progress :value="runtime.progress.percent" max="100" aria-label="模型加载进度"></progress><p>{{ runtime.progress.message }}</p><p v-if="runtime.progress.error" class="error">{{ runtime.progress.error }}</p></div>
      <router-link to="/library">前往本地模型库部署</router-link>
    </section>
    <PublicAPISettings />
    <DatasetDialog v-if="modelsOpen" title="可运行的本地模型" @close="modelsOpen=false"><section class="stack">
      <p class="muted">本地文件完整的模型均可选择，未加载的模型会在使用时自动加载。</p>
      <div v-for="item in runnableInstances" :key="item.key" class="card">
        <div class="row between">
          <strong>{{ item.id }}</strong
          ><span class="badge"
            >{{ item.role === "embedding" ? "嵌入" : "生成" }} ·
            {{
              item.status === "ready" ? "已加载" : "未加载 · 使用时加载"
            }}</span
          >
        </div>
        <code>{{ item.endpoint }}</code
        ><router-link
          v-if="item.role === 'generation'"
          :to="{ path: '/evaluator', query: { instance: item.key } }"
          >使用此模型评测</router-link
        >
        <router-link v-if="item.role === 'generation'" :to="{path:'/playground',query:{source:'local',instance:item.key}}">对话调试</router-link>
      </div>
      <p v-if="!runnableInstances.length" class="muted">
        尚无可运行的本地模型，请先到本地模型库检查模型文件。
      </p>
    </section></DatasetDialog>
    <DatasetDialog v-if="logsOpen" title="本地服务日志" @close="logsOpen=false"><div class="stack"><div class="row between"><span class="muted">最近 100 行 · 每秒自动刷新</span><button type="button" @click="logsBottom">到底部</button></div><p v-if="logsError" class="error" role="alert">{{ logsError }}</p><pre ref="logsViewport" class="logs-viewport" tabindex="0" aria-label="服务日志内容" @scroll="logScroll">{{ logs || '暂无日志，正在等待更新…' }}</pre></div></DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount, nextTick, watch } from "vue";
import { useRoute } from "vue-router";
import {
  jobApi,
  modelApi,
  errorText,
  type Instance,
  type ModelRuntimeState,
} from "../api";
import PublicAPISettings from "../components/PublicAPISettings.vue";
import DatasetDialog from "../components/DatasetDialog.vue";
const modelsOpen=ref(false),logsOpen=ref(false),operation=ref<any>(null);
const serviceState=computed(()=>error.value || runtime.value?.error || runtime.value?.progress?.error ? 'failed' : runtime.value?.busy || (operation.value && !['completed','cancelled','blocked','failed'].includes(operation.value.status)) ? 'busy' : runtime.value?.ready ? 'ready' : operation.value?.status==='failed' ? 'failed' : 'empty');
const serviceLabel=computed(()=>({failed:'加载 / 卸载出错',busy:operation.value?.kind==='unload'?'卸载中':'加载中',ready:'已加载 · 正常',empty:'未加载模型'})[serviceState.value]);
const runnableInstances=computed(()=>instances.value.filter(item=>item.valid!==false));
const route = useRoute(),
  instances = ref<Instance[]>([]),
  runtime = ref<ModelRuntimeState | null>(null),
  warnings = ref<string[]>([]),
  error = ref(""),
  busy = ref(false),
  logs = ref("");
let timer: number;
let loading = false;
async function load() {
  if (loading) return;
  loading = true;
  try {
    const res = await jobApi.instances();
    instances.value = res.data.instances.filter(item => item.source === 'local');
    runtime.value = res.data.runtime;
    if(operation.value?.id || route.query.job){const id=operation.value?.id || String(route.query.job);operation.value=(await jobApi.get(id)).data;}
    warnings.value = res.data.runtime?.error ? [res.data.runtime.error] : [];
    error.value = "";
  } catch (e) {
    error.value = errorText(e);
  } finally {
    loading = false;
  }
}
async function submit(kind: string, payload: object, name: string) {
  busy.value = true;
  try {
    const res = await jobApi.submit(kind, payload, name);
    operation.value=res.data; await load();
  } catch (e) {
    error.value = errorText(e);
  } finally {
    busy.value = false;
  }
}
const unload = () => submit("unload", {}, "卸载本地模型");
const logsViewport=ref<HTMLElement|null>(null),logsError=ref('');
let logsTimer:number|undefined,logsLoading=false,logsSession=0,followLogs=true;
function logScroll(){const view=logsViewport.value;if(view)followLogs=view.scrollHeight-view.scrollTop-view.clientHeight<24;}
async function logsBottom(){followLogs=true;await nextTick();const view=logsViewport.value;if(view)view.scrollTop=view.scrollHeight;}
async function logsLoad() {
  if(!logsOpen.value || logsLoading)return;
  const session=logsSession;logsLoading=true;
  try {
    const {data}=await modelApi.logs(100);
    if(session!==logsSession || !logsOpen.value)return;
    if(typeof data!=='string')throw Error('无法读取服务日志');
    const follow=followLogs;logs.value=data;logsError.value='';
    if(follow)await logsBottom();
  } catch (e) {
    if(session===logsSession && logsOpen.value)logsError.value=errorText(e);
  } finally {if(session===logsSession)logsLoading=false;}
}
watch(logsOpen,async opened=>{
  ++logsSession;window.clearInterval(logsTimer);logsLoading=false;
  if(opened){const session=logsSession;followLogs=true;logsError.value='';await logsBottom();if(session!==logsSession || !logsOpen.value)return;logsLoad();logsTimer=window.setInterval(logsLoad,1000);}
});
onMounted(() => {
  load();
  timer = window.setInterval(load, 4000);
});
onBeforeUnmount(() => {++logsSession;window.clearInterval(timer);window.clearInterval(logsTimer);});
</script>

<style scoped>
.logs-viewport{height:min(60dvh,560px);min-height:160px;overflow:auto;overscroll-behavior:contain;white-space:pre-wrap;overflow-wrap:anywhere;margin:0;}
.model-state{display:inline-flex;gap:10px;align-items:center;}.model-state i{width:10px;height:10px;border-radius:50%;background:transparent;border:1px solid #b8c1ce;}.model-state.busy i{background:#e6b344;border-color:#e6b344;}.model-state.ready i{background:#30a578;border-color:#30a578;}.model-state.failed i{background:#d84d55;border-color:#d84d55;}
.load-progress progress{width:100%;height:10px;accent-color:var(--accent);}.load-progress p{font-size:13px;color:var(--muted);margin:10px 0 0;}
</style>
