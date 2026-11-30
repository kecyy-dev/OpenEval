<template>
  <div class="workflow">
    <header><p class="eyebrow">评测工作流</p><h1>创建评测</h1><p class="intro">选择模型、数据集和指标，配置本次评测。</p></header>
    <p v-if="!datasets.length && formError" class="alert">{{formError}}</p>

    <div class="section">
      <h2>创建评测任务</h2>
      <p v-if="!datasets.length" class="muted">
        {{ datasetDir ? `目录 ${datasetDir} 下没有可用数据集。` : "正在读取数据集…"
        }}每个 <code>.jsonl</code> 文件即一个数据集，可在「资源下载」页下载后放入该目录。
      </p>
      <form v-else class="form" @submit.prevent="createTask">
        <div class="grid">
          <label>
            任务名称
            <input v-model="form.name" required placeholder="例如 Qwen3-4B 通用能力" />
          </label>
          <label>生成模型<select v-model="instanceKey" required><option value="" disabled>请选择模型服务实例</option><option v-for="instance in generationInstances" :key="instance.key" :value="instance.key">{{instance.source_name ? instance.source_name + ' / ' : ''}}{{instance.id}} · {{instance.source==='local'?'本地':'外部接口'}}{{instance.status==='configured_only'?'（调用待验证）':''}}</option></select><span class="hint">{{selectedInstance?.origin_endpoint || selectedInstance?.endpoint}}</span></label>
          <label>嵌入模型<select v-model="embeddingKey"><option value="">使用评测服务默认配置</option><option v-for="instance in embeddingInstances" :key="instance.key" :value="instance.key">{{instance.source_name ? instance.source_name + ' / ' : ''}}{{instance.id}}</option></select><span class="hint">摘要等语义指标使用独立嵌入服务。</span></label>
          <label>
            数据集
            <select v-model="form.dataset_id" required>
              <option v-for="d in datasets" :key="d.id" :value="d.id">
                {{ d.id }}（{{ d.sample_count }} 条）
              </option>
            </select>
          </label>
          <label>任务类型<select v-model="taskType"><option value="">按数据集自动识别</option><option v-for="type in taskTypes" :value="type.id">{{type.label}}</option></select><span class="hint">自定义任务和指标通过 Python 插件注册。</span></label>
          <label>
            Prompt 模板
            <select v-model="templateChoice">
              <option v-for="t in templates" :key="t.id" :value="t.id">{{ t.id }}</option>
              <option value="__custom__">自定义…</option>
            </select>
            <textarea
              v-if="templateChoice === '__custom__'"
              v-model="form.prompt_template"
              rows="3"
              placeholder="必须包含 {question}"
            ></textarea>
            <span v-else class="hint">{{ activeTemplatePreview }}</span>
          </label>
        </div>

        <fieldset class="metrics-box">
          <legend>指标</legend>
          <label v-for="m in metrics" :key="m.name" class="check">
            <input type="checkbox" :value="m.name" v-model="form.metrics" />
            <span>
              <strong>{{ m.name }}</strong>
              <small>{{ m.description }}</small>
            </span>
          </label>
        </fieldset>

        <div class="grid">
          <label>
            最终分聚合方式
            <select v-model="aggregationMethod">
              <option value="mean">平均（mean）</option>
              <option value="first">首指标（first）</option>
              <option value="weighted">加权（weighted）</option>
            </select>
          </label>
          <label v-if="aggregationMethod === 'weighted'">
            权重（逗号分隔，如 <code>exact_match=0.7,contains=0.3</code>）
            <input v-model="weightsInput" placeholder="exact_match=0.7" />
          </label>
        </div>

        <details class="advanced">
          <summary>生成参数（冻结进任务，保证结果可复现）</summary>
          <div class="grid">
            <label>
              max_tokens（留空用模型默认值）
              <input type="number" min="1" v-model.number="form.max_tokens" />
            </label>
            <label>
              temperature（留空用默认值）
              <input type="number" min="0" step="0.1" v-model.number="form.temperature" />
            </label>
            <label>
              top_p（留空用默认值）
              <input type="number" min="0" max="1" step="0.05" v-model.number="form.top_p" />
            </label>
            <label class="check inline">
              <input type="checkbox" v-model="form.enable_thinking" />
              <span>启用思考模式（enable_thinking）</span>
            </label>
          </div>
        </details>

        <p v-if="formError" class="alert">{{ formError }}</p>

        <div class="form-actions">
          <button type="submit" class="btn btn-primary" :disabled="submitting">
            {{ submitting ? "提交中…" : "创建并运行" }}
          </button>
          <button type="button" class="btn" :disabled="submitting" @click="resetForm">重置</button>
        </div>
      </form>
    </div>

    <details class="section"><summary>服务状态与日志</summary>
    <div class="section">
      <h2>后端状态</h2>
      <div class="status-row">
        <span class="badge" :class="statusClass">{{ statusText }}</span>
        <button class="btn btn-sm" @click="fetchStatus">刷新</button>
      </div>
    </div>

    <div class="section" v-if="info && Object.keys(info).length">
      <h2>服务信息</h2>
      <table class="info-table">
        <tr v-for="(val, key) in info" :key="key">
          <td class="info-key">{{ key }}</td>
          <td class="info-val">{{ renderInfoValue(val) }}</td>
        </tr>
      </table>
    </div>

    <div class="section">
      <h2>运行日志</h2>
      <div class="log-controls">
        <label>
          行数:
          <select v-model="logTail">
            <option>50</option>
            <option>100</option>
            <option>200</option>
            <option>500</option>
          </select>
        </label>
        <label>
          级别:
          <select v-model="logLevel">
            <option value="">全部</option>
            <option value="ERROR">ERROR</option>
            <option value="WARNING">WARNING</option>
            <option value="INFO">INFO</option>
            <option value="DEBUG">DEBUG</option>
          </select>
        </label>
        <button class="btn btn-sm" @click="refreshLogs">刷新</button>
      </div>
      <pre class="log-viewer">{{ logs || "(empty)" }}</pre>
    </div>
    </details>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { useRouter, useRoute } from "vue-router";
import {
  evaluatorApi,
  jobApi,
  errorText,
  type Instance,
  type DatasetInfo,
  type MetricInfo,
  type PromptTemplate,
  type ScoreAggregation,
} from "../api";

const CUSTOM = "__custom__";

const router = useRouter();
const route = useRoute();
const instances = ref<Instance[]>([]);
const instanceKey = ref('');
const embeddingKey = ref('');
const taskType = ref('');
const taskTypes = ref<{id:string;label:string;metrics:string[];description:string;prompt_template?:string;plugin?:boolean}[]>([]);
const generationInstances = computed(() => instances.value.filter(item => item.role === 'generation'));
const embeddingInstances = computed(() => instances.value.filter(item => item.role === 'embedding'));
const selectedInstance = computed(() => instances.value.find(item => item.key === instanceKey.value));
watch(instanceKey, () => { form.value.model_id = selectedInstance.value?.id ?? ''; });
watch(taskType, () => { const type = taskTypes.value.find(item => item.id === taskType.value); if(type){form.value.metrics = type.metrics.filter(name => metrics.value.some(metric => metric.name === name)); if(type.prompt_template){templateChoice.value=CUSTOM;form.value.prompt_template=type.prompt_template;}} });
async function loadInstances(){try{const res=await jobApi.instances();instances.value=res.data.instances;instanceKey.value=generationInstances.value.find(item => item.key===route.query.instance)?.key || generationInstances.value[0]?.key || '';embeddingKey.value=embeddingInstances.value.find(item => item.key===route.query.instance)?.key || embeddingInstances.value[0]?.key || '';if(!generationInstances.value.length)formError.value='尚无生成模型，请先在本地模型库部署，或在外部模型接入中登记接口。';}catch(e){formError.value=errorText(e);}}

const datasets = ref<DatasetInfo[]>([]);
const datasetDir = ref("");
const metrics = ref<MetricInfo[]>([]);
const templates = ref<PromptTemplate[]>([]);

const status = ref("unknown");
const info = ref<Record<string, unknown>>({});
const logs = ref("");
const logTail = ref(100);
const logLevel = ref("");

const templateChoice = ref("plain");
const aggregationMethod = ref("mean");
const weightsInput = ref("");
const submitting = ref(false);
const formError = ref("");

function emptyForm() {
  return {
    name: "",
    model_id: "",
    dataset_id: datasets.value[0]?.id ?? "",
    prompt_template: "",
    metrics: ["exact_match"] as string[],
    max_tokens: null as number | null,
    temperature: null as number | null,
    top_p: null as number | null,
    enable_thinking: true,
  };
}

const form = ref(emptyForm());

const activeTemplatePreview = computed(
  () => templates.value.find((t) => t.id === templateChoice.value)?.template ?? "",
);

watch(templateChoice, (choice) => {
  if (choice === CUSTOM) {
    form.value.prompt_template = form.value.prompt_template || activeTemplatePreview.value;
  }
});

function parseWeights(): Record<string, number> {
  const weights: Record<string, number> = {};
  for (const pair of weightsInput.value.split(",")) {
    const trimmed = pair.trim();
    if (!trimmed) continue;
    const [name, value] = trimmed.split("=");
    if (!name || value === undefined) {
      throw new Error(`权重格式应为 指标=数值，收到 "${trimmed}"`);
    }
    const numeric = Number(value);
    if (Number.isNaN(numeric)) throw new Error(`权重 "${value}" 不是数字`);
    weights[name.trim()] = numeric;
  }
  if (!Object.keys(weights).length) throw new Error("加权方式必须给出至少一个权重");
  return weights;
}

function buildAggregation(): ScoreAggregation {
  if (aggregationMethod.value === "weighted") {
    return { method: "weighted", weights: parseWeights() };
  }
  return { method: aggregationMethod.value as ScoreAggregation["method"] };
}

function selectedTemplate(): string {
  if (templateChoice.value === CUSTOM) return form.value.prompt_template;
  return activeTemplatePreview.value;
}

async function createTask() {
  submitting.value = true;
  formError.value = "";
  try {
    if (!selectedInstance.value) throw Error('请选择生成模型');
    const embedding = instances.value.find(item => item.key === embeddingKey.value);
    const payload = {
      name: form.value.name,
      model_id: selectedInstance.value.id,
      task_profile: taskType.value,
      ...(taskTypes.value.find(type => type.id === taskType.value)?.plugin ? {scoring_protocol:"openeval-v1"} : {}),
      runtime_config: { model_base_url:selectedInstance.value.endpoint,api_mode:selectedInstance.value.api_mode,
        ...(embedding ? { embedding_base_url:embedding.endpoint,embedding_model:embedding.id } : {}) },
      dataset_id: form.value.dataset_id,
      prompt_template: selectedTemplate(),
      metrics: form.value.metrics,
      score_aggregation: buildAggregation(),
      max_tokens: form.value.max_tokens,
      temperature: form.value.temperature,
      top_p: form.value.top_p,
      enable_thinking: form.value.enable_thinking,
    };
    const created = await jobApi.submit('evaluation', payload, form.value.name);
    resetForm();
    router.push(`/tasks/${created.data.id}`);
  } catch (e) {
    formError.value = errorText(e);
  } finally {
    submitting.value = false;
  }
}

function resetForm() {
  form.value = emptyForm();
  taskType.value = "";
  templateChoice.value = templates.value[0]?.id ?? "plain";
  aggregationMethod.value = "mean";
  weightsInput.value = "";
  formError.value = "";
}

async function loadCatalog() {
  try {
    const [ds, ms, ts, types] = await Promise.all([
      evaluatorApi.datasets(),
      evaluatorApi.metrics(),
      evaluatorApi.promptTemplates(),
      evaluatorApi.taskTypes(),
    ]);
    if(ds.data.error || ms.data.error || ts.data.error || types.data.error) throw Error(ds.data.error || ms.data.error || ts.data.error || types.data.error);
    taskTypes.value = types.data.task_types ?? [];
    datasetDir.value = ds.data.dataset_dir ?? "";
    datasets.value = ds.data.datasets ?? [];
    metrics.value = (ms.data.metrics ?? []).filter(metric => metric.scope !== "corpus");
    templates.value = ts.data.templates ?? [];
    if (!form.value.dataset_id && datasets.value.length) {
      form.value.dataset_id = datasets.value[0].id;
    }
    const defaultMetrics = metrics.value.map((m) => m.name);
    if (defaultMetrics.includes("exact_match")) form.value.metrics = ["exact_match"];
    if (templates.value.length) templateChoice.value = templates.value[0].id;
  } catch(e) { formError.value=errorText(e); }
}

async function fetchStatus() {
  try {
    const res = await evaluatorApi.status();
    status.value = res.data.status ?? "unknown";
  } catch {
    status.value = "unreachable";
  }
}

async function fetchInfo() {
  try {
    const res = await evaluatorApi.info();
    info.value = res.data;
  } catch {
    // ignore
  }
}

async function refreshLogs() {
  try {
    const res = await evaluatorApi.logs(logTail.value, logLevel.value);
    logs.value = res.data;
  } catch {
    logs.value = "Error fetching logs";
  }
}

/** ``/info`` 里 runner 是嵌套对象，直接渲染会变成 [object Object]。 */
function renderInfoValue(value: unknown): string {
  return typeof value === "object" && value !== null ? JSON.stringify(value) : String(value);
}

const statusClass = computed(
  () =>
    ({
      ok: "badge-green",
      unreachable: "badge-red",
      error: "badge-red",
    }[status.value] || "badge-gray"),
);

const statusText = computed(
  () =>
    ({
      ok: "运行中",
      unreachable: "不可达",
      error: "异常",
    }[status.value] || status.value),
);

onMounted(() => {
  loadInstances();
  loadCatalog();
  fetchStatus();
  fetchInfo();
  refreshLogs();
});

watch([logTail, logLevel], () => refreshLogs());
</script>

<style scoped>
h1 { margin-bottom: 1.5rem; }
.section { background: #fff; border-radius: 8px; padding: 1.5rem; margin-bottom: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.section h2 { font-size: 1rem; margin-bottom: 1rem; color: #333; }
.muted { color: #6b7280; font-size: 0.85rem; margin: 0; }
.hint { display: block; margin-top: 0.25rem; color: #6b7280; font-size: 0.75rem; white-space: pre-wrap; }
.form { display: grid; gap: 1rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; }
label { display: block; font-size: 0.85rem; color: #444; }
input[type="text"], input:not([type]), input[type="number"], select, textarea {
  display: block; width: 100%; margin-top: 0.3rem; padding: 0.45rem 0.6rem;
  border: 1px solid #d1d5db; border-radius: 6px; font-size: 0.85rem; font-family: inherit;
}
textarea { font-family: "Cascadia Code", "Fira Code", monospace; resize: vertical; }
.metrics-box { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
.metrics-box .check { margin: 0; padding: 12px; border: 1px solid #edf0f6; border-radius: 8px; }
.metrics-box .check:has(input:checked) { background: #f5f8ff; border-color: #dbe4fc; }
@media (min-width: 1400px) { .metrics-box { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 850px) { .metrics-box { grid-template-columns: 1fr; } }
.metrics-box legend { font-size: 0.8rem; color: #6b7280; padding: 0 0.35rem; }
.check { display: flex; gap: 0.5rem; align-items: flex-start; margin-bottom: 0.4rem; }
.check.inline { align-items: center; }
.check input { margin-top: 0.2rem; }
.check small { display: block; color: #6b7280; font-size: 0.75rem; margin-top: 0.1rem; }
.advanced summary { cursor: pointer; font-size: 0.85rem; color: #444; margin-bottom: 0.75rem; }
.alert { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; margin: 0; }
.form-actions { display: flex; gap: 0.5rem; }
.status-row { display: flex; align-items: center; gap: 1rem; }
.badge { padding: 0.4rem 1rem; border-radius: 20px; font-size: 0.9rem; font-weight: 600; }
.badge-green { background: #dcfce7; color: #166534; }
.badge-red { background: #fce4ec; color: #c62828; }
.badge-gray { background: #e5e7eb; color: #4b5563; }
.info-table { width: 100%; border-collapse: collapse; }
.info-table td { padding: 0.5rem 0.75rem; border-bottom: 1px solid #f0f0f0; font-size: 0.82rem; }
.info-key { font-weight: 600; color: #444; width: 160px; }
.info-val { font-family: "Cascadia Code", "Fira Code", monospace; word-break: break-all; }
.log-controls { display: flex; gap: 1rem; align-items: center; margin-bottom: 0.75rem; flex-wrap: wrap; }
.log-controls label { font-size: 0.85rem; color: #444; }
.log-controls select { margin-left: 0.4rem; padding: 0.25rem 0.5rem; border: 1px solid #d1d5db; border-radius: 4px; }
.log-viewer { background: #f8f9fa; color: #111; padding: 1rem; border-radius: 6px; font-size: 0.8rem; line-height: 1.5; max-height: 500px; overflow-y: auto; white-space: pre-wrap; font-family: "Cascadia Code", "Fira Code", monospace; border: 1px solid #e5e7eb; }
.btn { padding: 0.5rem 1.2rem; border: 1px solid #d1d5db; border-radius: 6px; cursor: pointer; font-size: 0.85rem; font-weight: 500; background: #fff; transition: 0.2s; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: #3b82f6; color: #fff; border-color: #3b82f6; }
.btn-sm { padding: 0.3rem 0.7rem; font-size: 0.8rem; }
code { font-family: "Cascadia Code", "Fira Code", monospace; font-size: 0.8rem; background: #f3f4f6; padding: 0.05rem 0.25rem; border-radius: 3px; }
</style>
