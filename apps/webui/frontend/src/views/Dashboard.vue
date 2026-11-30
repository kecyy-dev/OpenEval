<template>
  <div>
    <h1>概览</h1>
    <div class="stats-grid">
      <div class="stat-card">
        <h3>评测任务</h3>
        <p class="stat-value">{{ stats.tasks }}</p>
        <small class="stat-hint">{{ runningHint }}</small>
      </div>
      <div class="stat-card">
        <h3>可用模型</h3>
        <p class="stat-value">{{ stats.models }}</p>
      </div>
      <div class="stat-card">
        <h3>评测后端</h3>
        <p class="stat-value" :class="evaluatorClass">{{ evaluatorLabel }}</p>
      </div>
      <div class="stat-card">
        <h3>评测报告</h3>
        <p class="stat-value">{{ stats.reports }}</p>
      </div>
    </div>
    <p v-if="error" class="alert">{{ error }}</p>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { evaluatorApi, modelApi, reportApi, taskApi } from "../api";

/** ``/health`` 返回的 ``status``。evaluator 正常时是 ``ok``，不可达时 BFF 兜底成 ``unreachable``。 */
const HEALTH_LABELS: Record<string, { label: string; cls: string }> = {
  ok: { label: "运行中", cls: "running" },
  unreachable: { label: "不可达", cls: "stopped" },
  error: { label: "异常", cls: "stopped" },
};

const stats = ref({
  tasks: 0,
  running: 0,
  models: 0,
  reports: 0,
  evaluatorStatus: "unknown",
});
const error = ref("");

const evaluatorLabel = computed(
  () => HEALTH_LABELS[stats.value.evaluatorStatus]?.label ?? stats.value.evaluatorStatus,
);
const evaluatorClass = computed(
  () => HEALTH_LABELS[stats.value.evaluatorStatus]?.cls ?? "stopped",
);
const runningHint = computed(() => (stats.value.running ? `${stats.value.running} 个执行中` : ""));

onMounted(async () => {
  // 任一服务不可达都不该让整页报错，故各自兜底
  const [tasks, models, evaluator, reports] = await Promise.allSettled([
    taskApi.list(),
    modelApi.list(),
    evaluatorApi.status(),
    reportApi.list(),
  ]);
  if (tasks.status === "fulfilled") {
    stats.value.tasks = tasks.value.data.total ?? tasks.value.data.tasks?.length ?? 0;
    stats.value.running = (tasks.value.data.summary?.running ?? 0) as number;
    if (tasks.value.data.error) error.value = tasks.value.data.error;
  }
  if (models.status === "fulfilled" && Array.isArray(models.value.data)) {
    stats.value.models = models.value.data.length;
  }
  if (evaluator.status === "fulfilled") {
    stats.value.evaluatorStatus = evaluator.value.data?.status ?? "unknown";
  } else {
    stats.value.evaluatorStatus = "unreachable";
  }
  if (reports.status === "fulfilled") {
    stats.value.reports = reports.value.data.reports?.length ?? 0;
  }
});
</script>

<style scoped>
h1 { margin-bottom: 1.5rem; }
.stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; }
.stat-card { background: #fff; border-radius: 8px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.stat-card h3 { font-size: 0.9rem; color: #444; margin-bottom: 0.5rem; }
.stat-value { font-size: 2rem; font-weight: 700; margin: 0; }
.stat-value.running { color: #22c55e; }
.stat-value.stopped { color: #ef4444; }
.stat-hint { display: block; margin-top: 0.35rem; color: #6b7280; font-size: 0.78rem; }
.alert { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; margin-top: 1rem; }
</style>