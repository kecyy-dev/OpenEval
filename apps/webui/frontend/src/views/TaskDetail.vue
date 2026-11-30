<template>
  <div v-if="detail" class="workflow">
    <div v-if="!props.managed" class="header">
      <div>
        <router-link to="/tasks" class="back">← 返回任务列表</router-link>
        <h1>{{ detail.task.name }}</h1>
      </div>
      <div v-if="!props.managed" class="header-actions">
        <button v-if="canRun(detail.task.status)" class="btn btn-primary" :disabled="busy" @click="run">
          {{ isPolling(detail.task.status) ? "重新运行" : "运行" }}
        </button>
        <button v-if="canCancel(detail.task.status)" class="btn" :disabled="busy" @click="cancel">取消</button>
        <button class="btn" :disabled="busy || !hasResults" @click="rebuildReport">重算报告</button>
      </div>
    </div>

    <p v-if="error" class="alert">{{ error }}</p>
    <p v-if="actionError" class="alert">{{ actionError }}；可稍后点击运行重试。</p>
    <p v-if="detail.task.error" class="alert">{{ detail.task.error }}</p>

    <div class="detail-grid">
      <div class="detail-card">
        <strong>状态</strong>
        <span class="badge" :class="detail.task.status">{{ statusLabel(detail.task.status) }}</span>
      </div>
      <div class="detail-card">
        <strong>模型</strong>
        <span class="mono">{{ detail.task.model_id }}</span>
      </div>
      <div class="detail-card">
        <strong>数据集</strong>
        <span class="mono">{{ detail.task.dataset_id }}</span>
      </div>
      <div class="detail-card">
        <strong>进度</strong>
        <div class="progress-cell">
          <div class="progress-bar">
            <div class="progress-fill" :style="{ width: detail.task.progress + '%' }"></div>
          </div>
          <span class="progress-text">{{ progressText }}</span>
        </div>
      </div>
    </div>

    <section v-if="detail.report" class="panel">
      <div class="row between"><h2>{{ isCompleteReport(detail.report) ? "评测结果" : "诊断报告（未完成）" }}</h2><a class="button" :href="`/api/reports/${detail.task.id}/download`">下载报告包</a></div><details v-if="detail.report.performance"><summary>生成性能</summary><div class="fields"><p>已测 {{detail.report.performance.measured_samples}} 条</p><p>生成 token：{{detail.report.performance.completion_tokens?.total ?? '—'}}</p><p>生成字符：{{detail.report.performance.output_characters?.total ?? '—'}}</p><p>总生成耗时：{{detail.report.performance.generation_seconds?.total?.toFixed(3) ?? '—'}} 秒</p><p>每条平均：{{detail.report.performance.generation_seconds?.mean?.toFixed(3) ?? '—'}} 秒</p><p>生成速度：{{detail.report.performance.tokens_per_second?.toFixed(2) ?? '—'}} token/s</p></div></details>
      <p v-if="!isCompleteReport(detail.report)" class="alert">存在未计分的样本，不提供最终分。修复故障后点击运行续评。</p>
      <div class="metric-cards">
        <div v-if="isCompleteReport(detail.report)" class="metric-card primary">
          <span class="metric-label">最终分（{{ aggregationLabel }}）</span>
          <span class="metric-value">{{ formatScore(detail.report.final?.score) }}</span>
          <span class="metric-sub">
            标准误 {{ formatScore(detail.report.final?.stderr) }} · n={{ detail.report.final?.n ?? 0 }}
          </span>
        </div>
        <div v-for="(stat, name) in detail.report.per_metric" :key="name" class="metric-card">
          <span class="metric-label">{{ name }}</span>
          <span class="metric-value">{{ formatScore(stat.n > 0 ? stat.mean : null) }}</span>
          <span class="metric-sub">标准误 {{ formatScore(stat.stderr) }} · n={{ stat.n }}</span>
        </div>
        <div v-for="(stat, name) in detail.report.per_corpus_metric" :key="name" class="metric-card">
          <span class="metric-label">{{name}}</span><span class="metric-value">{{formatScore(stat.value)}}</span>
          <span class="metric-sub">语料级指标 · n={{stat.n}}</span>
        </div>
      </div>
      <p class="counts">
        计分 {{ detail.report.n_scored }} / {{ detail.report.n_total }}
        <span v-if="detail.report.n_failed"> · 失败 {{ detail.report.n_failed }}</span>
        <span v-if="detail.report.n_skipped"> · 跳过 {{ detail.report.n_skipped }}</span>
      </p>
    </section>

    <section v-else class="panel">
      <h2>评测结果</h2>
      <p class="muted">
        还没有报告。任务完成后自动生成；被取消的任务不写报告，避免半份结果被误当成完整结论。
      </p>
    </section>

    <section class="panel">
      <h2>样本结果 <span class="muted">({{ results.length }} / {{ resultTotal }})</span></h2>
      <table class="table" v-if="results.length">
        <thead>
          <tr>
            <th>#</th>
            <th>状态</th>
            <th>输出</th>
            <th v-for="name in metricNames" :key="name">{{ name }}</th>
            <th>最终分</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in results" :key="row.idx">
            <td class="mono">{{ row.idx }}</td>
            <td><span class="result-status" :class="row.status">{{ row.status }}</span></td>
            <td class="output">
              <template v-if="row.output!==null && row.output!==undefined"><details v-if="row.generation?.reasoning || splitThinking(row.output).reasoning"><summary>思考过程</summary><pre>{{row.generation?.reasoning || splitThinking(row.output).reasoning}}</pre></details><pre>{{ row.generation?.answer ?? (splitThinking(row.output).answer || "（空答案）") }}</pre><p v-if="row.generation" class="muted">{{row.generation.completion_tokens ?? '—'}} tokens · {{row.generation.output_characters}} 字符 · {{row.generation.generation_seconds?.toFixed(3)}}s</p><details><summary>原始模型输出</summary><pre>{{row.output}}</pre></details></template>
              <span v-else-if="row.error" class="row-error">{{ row.error }}</span>
              <span v-else class="muted">—</span>
              <p v-if="row.output!==null && row.output!==undefined && row.error" class="row-error">{{ row.error }}</p>
              <details v-if="row.input_snapshot"><summary>原始输入与发送消息</summary><p class="muted">续评时逐条校验，输入不匹配时停止。</p><pre>{{ JSON.stringify(row.input_snapshot,null,2) }}</pre><small class="mono">输入校验值：{{ row.input_hash }}</small></details>
            </td>
            <td v-for="name in metricNames" :key="name" class="mono">
              {{ formatScore(row.scores?.[name], 2) }}
            </td>
            <td class="mono">{{ formatScore(row.score, 2) }}</td>
          </tr>
        </tbody>
      </table>
      <p v-else class="muted">暂无样本结果。</p>
      <div v-if="resultTotal > pageSize" class="pager">
        <button class="btn btn-sm" :disabled="resultOffset === 0" @click="goResults(-1)">上一页</button>
        <span>{{ resultOffset + 1 }}–{{ Math.min(resultOffset + pageSize, resultTotal) }} / {{ resultTotal }}</span>
        <button class="btn btn-sm" :disabled="resultOffset + pageSize >= resultTotal" @click="goResults(1)">下一页</button>
      </div>
    </section>

    <section class="panel">
      <h2>事件流水</h2>
      <ol class="timeline">
        <li v-for="event in events" :key="event.id ?? 0">
          <span class="event-kind" :class="event.kind">{{ eventLabel(event.kind) }}</span>
          <span class="event-detail" v-if="event.detail">{{ describeDetail(event.detail) }}</span>
          <span class="event-time">{{ formatTime(event.created_at) }}</span>
        </li>
      </ol>
      <p v-if="!events.length" class="muted">暂无事件。</p>
    </section>
  </div>
  <p v-else-if="error">{{ error }}</p>
  <p v-else>加载中…</p>
</template>

<script setup lang="ts">
import {splitThinking} from '../utils/modelOutput';
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  taskApi,
  jobApi,
  type TaskDetail,
  type TaskEvent,
  type TaskResult,
} from "../api";
import {
  canCancel,
  canRun,
  formatScore,
  formatTime,
  isPolling,
  isCompleteReport,
  statusLabel,
} from "../utils/task";

const POLL_INTERVAL = 2000;
const EVENT_LABELS: Record<string, string> = {
  created: "创建",
  started: "开始运行",
  resumed: "续评",
  sample_done: "样本完成",
  sample_generated: "答案已保存",
  phase_changed: "执行阶段",
  cancelled: "已取消",
  failed: "失败",
  completed: "完成",
};

const route = useRoute();
const router = useRouter();
const props = defineProps<{ id?: string; managed?: boolean }>();
const taskId = props.id ?? route.params.id as string;

const detail = ref<TaskDetail | null>(null);
const results = ref<TaskResult[]>([]);
const resultTotal = ref(0);
const resultOffset = ref(0);
const events = ref<TaskEvent[]>([]);
const error = ref("");
const actionError = ref(typeof window.history.state?.runError === "string" ? window.history.state.runError : "");
const busy = ref(false);
const pageSize = 50;

let timer: number | undefined;

const hasResults = computed(() => (detail.value?.result_counts?.done ?? 0) > 0);
const progressText = computed(() => {
  const task = detail.value?.task;
  if (!task) return "—";
  if (task.total > 0) return `${task.progress.toFixed(0)}% (${task.total})`;
  return task.progress > 0 ? `${task.progress.toFixed(0)}%` : "—";
});
const metricNames = computed(() => Object.keys(detail.value?.report?.per_metric ?? results.value.find(row => row.scores)?.scores ?? {}));
const aggregationLabel = computed(() => {
  const agg = detail.value?.report?.aggregation;
  if (!agg) return "—";
  return agg.method === "weighted" ? "加权" : agg.method === "first" ? "首指标" : "平均";
});

function eventLabel(kind: string): string {
  return EVENT_LABELS[kind] ?? kind;
}

function describeDetail(detailObj: Record<string, unknown>): string {
  const idx = detailObj.idx !== undefined ? `#${detailObj.idx}` : "";
  const score = typeof detailObj.score === "number" ? `得分 ${detailObj.score.toFixed(2)}` : "";
  const phase=detailObj.phase==='generation'?'答案生成':detailObj.phase==='scoring'?'指标计算':'';
  return [phase, idx, score].filter(Boolean).join(" ");
}

async function loadDetail() {
  try {
    const res = await taskApi.get(taskId);
    error.value = res.data.error ?? "";
    detail.value = error.value ? null : res.data;
  } catch (e) {
    error.value = `加载失败：${e}`;
    detail.value = null;
  }
  syncTimer();
}

async function loadResults() {
  try {
    const res = await taskApi.results(taskId, { limit: pageSize, offset: resultOffset.value });
    if (!res.data.error) {
      results.value = res.data.results;
      resultTotal.value = res.data.total;
    }
  } catch {
    // 详情页已展示错误，这里静默
  }
}

async function loadEvents() {
  try {
    const res = await taskApi.events(taskId);
    if (!res.data.error) events.value = res.data.events;
  } catch {
    // ignore
  }
}

function syncTimer() {
  if (timer !== undefined) {
    window.clearInterval(timer);
    timer = undefined;
  }
  if (detail.value && isPolling(detail.value.task.status)) {
    timer = window.setInterval(async () => {
      await loadDetail();
      await loadResults();
    }, POLL_INTERVAL);
  }
}

async function act(fn: () => Promise<{ data: { error?: string } }>) {
  busy.value = true;
  actionError.value = "";
  window.history.replaceState({ ...window.history.state, runError: null }, "");
  try {
    const res = await fn();
    if (res.data.error) actionError.value = res.data.error;
  } catch (e) {
    actionError.value = `操作失败：${e}`;
  } finally {
    busy.value = false;
    await loadDetail();
    await loadResults();
    await loadEvents();
  }
}

const run = () => act(async () => {
  const res = await jobApi.submit('evaluation', { task_id:taskId }, detail.value?.task.name);
  await router.push(`/tasks/${res.data.id}`);
  return {data:{}};
});
const cancel = () => act(async () => {
  const res = await jobApi.list({limit:1000});
  const job = res.data.jobs.find(item => item.kind==='evaluation' && item.native_id===taskId && ['running','pending','disconnected'].includes(item.status));
  if(!job) return {data:{error:'没有可取消的任务，请刷新任务中心'}};
  await jobApi.cancel(job.id);
  await router.push(`/tasks/${job.id}`);
  return {data:{}};
});
const rebuildReport = () => act(async () => {
  const res = await jobApi.submit('report',{task_id:taskId},`重算报告：${detail.value?.task.name}`);
  await router.push(`/tasks/${res.data.id}`);
  return {data:{}};
});

function goResults(direction: 1 | -1) {
  resultOffset.value = Math.max(0, resultOffset.value + direction * pageSize);
  loadResults();
}

onMounted(async () => {
  await loadDetail();
  await loadResults();
  await loadEvents();
});
onBeforeUnmount(() => {
  if (timer !== undefined) window.clearInterval(timer);
});
</script>

<style scoped>
.header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 1.25rem; flex-wrap: wrap; }
.back { display: inline-block; color: #6b7280; text-decoration: none; font-size: 0.85rem; margin-bottom: 0.35rem; }
.back:hover { color: #3b82f6; }
.header-actions { display: flex; gap: 0.5rem; }
.alert { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; margin-bottom: 1rem; }
.detail-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }
.detail-card { background: #fff; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.detail-card strong { display: block; font-size: 0.78rem; color: #6b7280; margin-bottom: 0.35rem; }
.mono { font-family: "Cascadia Code", "Fira Code", monospace; font-size: 0.82rem; }
.progress-cell { display: flex; align-items: center; gap: 0.5rem; }
.progress-bar { width: 100%; max-width: 140px; height: 8px; background: #e5e7eb; border-radius: 4px; overflow: hidden; }
.progress-fill { height: 100%; background: #3b82f6; border-radius: 4px; transition: width 0.3s; }
.progress-text { font-size: 0.78rem; color: #6b7280; white-space: nowrap; }
.panel { background: #fff; padding: 1.25rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1rem; }
.panel h2 { font-size: 0.95rem; margin-bottom: 0.85rem; color: #333; }
.muted { color: #6b7280; font-size: 0.85rem; }
.metric-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; }
.metric-card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.85rem; display: flex; flex-direction: column; gap: 0.2rem; }
.metric-card.primary { border-color: #bfdbfe; background: #eff6ff; }
.metric-label { font-size: 0.75rem; color: #6b7280; }
.metric-value { font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.metric-sub { font-size: 0.72rem; color: #6b7280; }
.counts { margin: 0.85rem 0 0; font-size: 0.82rem; color: #555; }
.table { width: 100%; border-collapse: collapse; }
.table th, .table td { padding: 0.5rem 0.6rem; text-align: left; border-bottom: 1px solid #f0f0f0; font-size: 0.82rem; vertical-align: top; }
.table th { background: #f8f9fa; font-weight: 600; color: #444; }
.output { max-width: 420px; }
.output pre { margin: 0; white-space: pre-wrap; word-break: break-word; font-family: inherit; font-size: 0.8rem; }
.row-error { color: #991b1b; font-size: 0.78rem; }
.result-status { font-size: 0.75rem; padding: 0.1rem 0.4rem; border-radius: 3px; background: #f3f4f6; }
.result-status.done { background: #dcfce7; color: #166534; }
.result-status.failed { background: #fee2e2; color: #991b1b; }
.pager { display: flex; gap: 0.75rem; align-items: center; justify-content: center; margin-top: 0.75rem; font-size: 0.82rem; color: #555; }
.timeline { list-style: none; margin: 0; padding: 0; }
.timeline li { display: flex; gap: 0.6rem; align-items: baseline; padding: 0.3rem 0; border-bottom: 1px dashed #f0f0f0; font-size: 0.82rem; }
.event-kind { font-weight: 600; min-width: 84px; }
.event-kind.created { color: #6b7280; }
.event-kind.started { color: #1e40af; }
.event-kind.resumed { color: #7c3aed; }
.event-kind.completed { color: #166534; }
.event-kind.failed { color: #991b1b; }
.event-kind.cancelled { color: #4b5563; }
.event-detail { color: #555; flex: 1; }
.event-time { color: #9ca3af; margin-left: auto; white-space: nowrap; }
.badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 4px; font-size: 0.78rem; font-weight: 600; }
.badge.pending { background: #fef3c7; color: #92400e; }
.badge.running { background: #dbeafe; color: #1e40af; }
.badge.completed { background: #dcfce7; color: #166534; }
.badge.failed { background: #fee2e2; color: #991b1b; }
.badge.cancelled { background: #f3f4f6; color: #4b5563; }
.btn { padding: 0.4rem 0.8rem; border: 1px solid #d1d5db; border-radius: 6px; background: #fff; cursor: pointer; font-size: 0.85rem; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: #3b82f6; color: #fff; border-color: #3b82f6; }
.btn-sm { padding: 0.2rem 0.5rem; font-size: 0.78rem; }
</style>
