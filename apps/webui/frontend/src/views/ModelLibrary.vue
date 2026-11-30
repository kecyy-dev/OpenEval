<template>
  <div class="workflow library-page">
    <header class="page-heading"><div><h1>本地模型库</h1><p class="intro">
      本地已下载或扫描到的模型。选择模型提交部署任务，完成后可开始评测。
    </p></div><div class="row"><button :disabled="loading || savingDirectory" @click="load">{{ loading ? '读取中…' : '刷新' }}</button></div></header>
    <section class="panel stack">
      <div class="row between"><h2>模型目录</h2><button v-if="authState.local_browser" :disabled="openingDirectory || loading || savingDirectory || directory!==appliedDirectory" @click="openDirectory">打开本地模型目录</button></div>
      <form class="row" @submit.prevent="saveDir"><label style="flex:1;min-width:200px">本地模型目录<input v-model="directory" aria-label="本地模型目录" required /></label><button type="button" :disabled="loading || savingDirectory" style="align-self:end" @click="openBrowser">浏览目录</button><button class="primary" :disabled="loading || savingDirectory" style="align-self:end">{{ savingDirectory ? '扫描中…' : '应用目录并扫描' }}</button></form>
    </section>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="warnings.length" class="warning">{{ warnings.join("；") }}</p>
    <section class="panel stack model-list"><div class="row between"><h2>本地模型</h2><span class="muted">{{ models.length }} 个模型</span></div>
      <div v-for="model in models" :key="model.path" class="card">
        <div class="row between">
          <strong>{{ model.name }}</strong
          ><button :disabled="model.valid === false" @click="selected = model; deployError=''">
            配置部署
          </button>
        </div>
        <code>{{ model.path }}</code
        ><span class="muted"
          >{{ model.model_type || model.formats?.join(", ") || "本地模型" }} ·
          {{ model.valid === false ? "文件不完整" : "可提交部署" }}</span
        >
      </div>
      <p v-if="!models.length" class="muted">
        暂无模型。先到资源下载提交下载，或设置本地模型目录。
      </p>
    </section>
    <DatasetDialog v-if="browsing" title="浏览模型目录" compact :busy="browseLoading" @close="browsing=false">
      <div class="stack">
        <p class="muted">选择 OpenEval 所在设备上的模型目录，然后应用目录并扫描。</p>
        <form class="row" @submit.prevent="browseTo(browseInput)"><label class="browse-path">当前目录<input v-model="browseInput" placeholder="输入目录路径" /></label><button :disabled="browseLoading" style="align-self:end">前往</button></form>
        <div class="row"><button type="button" :disabled="browseLoading" @click="browseTo('')">根目录</button></div>
        <p v-if="browseError" class="error" role="alert">{{ browseError }}</p>
        <p v-if="browseLoading" class="muted" role="status">正在读取目录…</p>
        <div v-else class="directory-list" aria-label="可选目录"><button v-for="entry in browseEntries" :key="entry.path" type="button" @click="browseTo(entry.path)">{{ entry.name==='..'?'↑ 上一级':entry.name }}</button><p v-if="!browseEntries.length && !browseError" class="muted">此目录下没有子目录。</p></div>
      </div>
      <template #footer><button type="button" :disabled="browseLoading" @click="browsing=false">取消</button><button type="button" class="primary" :disabled="browseLoading || !!browseError || !browsePath" @click="selectDirectory">选择此目录</button></template>
    </DatasetDialog>
    <DatasetDialog v-if="selected" :title="`部署 ${selected.name}`" compact :busy="busy" @close="selected=null"><div class="stack">
      <label
        >推理后端<select v-model="engine">
          <option value="auto">自动</option>
          <option value="hf">HuggingFace</option>
          <option value="vllm">vLLM</option>
        </select></label
      >
      <details open>
        <summary>高级配置</summary>
        <div class="fields">
          <label>设备映射<input v-model="deviceMap" /></label
          ><label
            >计算精度<select v-model="dtype">
              <option>float16</option>
              <option>bfloat16</option>
              <option>float32</option>
            </select></label
          >
        </div>
      </details>
      <label class="trust-code-option"><input v-model="trustCode" type="checkbox" />允许此模型执行仓库自定义代码</label>
      <p class="muted">默认关闭。仅对可信模型开启；仓库代码会以模型服务账户的权限执行。</p>
      <p class="muted">
        当前本地模型服务同时运行一个生成模型。部署另一个模型会替换当前模型；嵌入接口可在“外部模型接入”中登记。
      </p>
      <p v-if="deployError" class="error" role="alert">{{ deployError }}</p>
      <button class="primary" :disabled="busy" @click="deploy">
        提交部署任务
      </button>
    </div></DatasetDialog>

  </div>
</template>
<script setup lang="ts">
import { ref, onMounted, watch } from "vue";
import { useRouter } from "vue-router";
import {authState} from '../auth';
import { jobApi, modelApi, errorText, type ScannedModel, type DirEntry } from "../api";
import DatasetDialog from "../components/DatasetDialog.vue";
import {readDraft,writeDraft} from '../utils/sessionDraft';
const browsing=ref(false),browseLoading=ref(false),browseError=ref(''),browseInput=ref(''),browsePath=ref('');
const browseEntries=ref<DirEntry[]>([]);
function openBrowser(){browsing.value=true;browseTo(directory.value);}
async function browseTo(path:string){
  if(browseLoading.value)return;
  browseLoading.value=true;browseError.value='';
  try{
    const res=await modelApi.browse(path.trim());
    const failure=res.data.find(entry=>entry.error);
    if(failure)throw Error(failure.error);
    browseEntries.value=res.data.filter(entry=>entry.is_dir);
    browsePath.value=path.trim();browseInput.value=browsePath.value;
  }catch(e){browseError.value=errorText(e);browseEntries.value=[];}
  finally{browseLoading.value=false;}
}
function selectDirectory(){directory.value=browsePath.value;browsing.value=false;}
const libraryDraft=readDraft<{directory:string;engine:string;deviceMap:string;dtype:string;selectedPath:string}>('model-library');
let initialLoad=true;
const deployError=ref(""),openingDirectory=ref(false),appliedDirectory=ref("");
async function openDirectory(){openingDirectory.value=true;try{await modelApi.openDirectory();}catch(e){error.value=errorText(e);}finally{openingDirectory.value=false;}}
const router = useRouter(),
  models = ref<ScannedModel[]>([]),
  selected = ref<ScannedModel | null>(null),
  directory = ref(""),
  warnings = ref<string[]>([]),
  error = ref(""),
  engine = ref("auto"),
  deviceMap = ref("auto"),
  dtype = ref("float16"),
  trustCode = ref(false),
  busy = ref(false), loading = ref(false), savingDirectory = ref(false);
watch([directory,engine,deviceMap,dtype,selected],()=>writeDraft('model-library',{directory:directory.value,engine:engine.value,deviceMap:deviceMap.value,dtype:dtype.value,selectedPath:selected.value?.path || ''}),{deep:true});
if(libraryDraft){engine.value=libraryDraft.engine;deviceMap.value=libraryDraft.deviceMap;dtype.value=libraryDraft.dtype;}
async function load() {
  loading.value = true;
  try {
    const res = await jobApi.library();
    models.value = res.data.models;
    if (selected.value && !models.value.some(model => model.path === selected.value?.path)) selected.value = null;
    directory.value = initialLoad && libraryDraft?.directory ? libraryDraft.directory : res.data.directory; appliedDirectory.value=res.data.directory;
    if(initialLoad && libraryDraft?.selectedPath)selected.value=models.value.find(model=>model.path===libraryDraft.selectedPath) || null;
    initialLoad=false;
    warnings.value = res.data.warnings;
    error.value = "";
  } catch (e) {
    error.value = errorText(e);
  } finally { loading.value = false; }
}
async function saveDir() {
  savingDirectory.value = true;
  try {
    const res = await modelApi.setScanDir(directory.value);
    if (res.data.error) throw Error(res.data.error);
    await load();
  } catch (e) {
    error.value = errorText(e);
  } finally { savingDirectory.value = false; }
}
async function deploy() {
  if(busy.value || !selected.value)return;
  busy.value = true; deployError.value="";
  try {
    const res = await jobApi.submit(
      "deploy",
      {
        model_name: selected.value!.name,
        model_path: selected.value!.path,
        engine: engine.value,
        device_map: deviceMap.value,
        torch_dtype: dtype.value,
        lm_eval_trust_remote_code: trustCode.value,
      },
      `部署 ${selected.value!.name}`,
    );
    selected.value=null;
    await router.push({path:"/models",query:{job:res.data.id}});
  } catch (e) {
    deployError.value = errorText(e);
  } finally {
    busy.value = false;
  }
}
onMounted(load);
watch(selected,()=>{trustCode.value=false;});
</script>

<style scoped>
.trust-code-option{display:flex!important;flex-direction:row!important;align-items:center;gap:10px}.trust-code-option input{width:16px!important;height:16px;flex-shrink:0}
.browse-path{flex:1;min-width:180px;}.directory-list{display:grid;gap:6px;max-height:300px;overflow:auto;}.directory-list button{justify-content:flex-start;white-space:normal;overflow-wrap:anywhere;text-align:left;}
.model-list{gap:0!important;}.model-list .card{padding:18px 0;border:0;border-bottom:1px solid var(--line);border-radius:0;gap:8px;}.model-list .card:last-of-type{border-bottom:0;}.model-list .card code{font-size:11px;}.model-list .card .row strong{font-size:14px;}
</style>
