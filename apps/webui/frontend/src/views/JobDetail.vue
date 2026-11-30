<template>
  <div class="workflow" v-if="job">
    <router-link to="/tasks">← 任务中心</router-link>
    <div class="row between">
      <h1>{{ job.name }}</h1>
      <span class="badge"
        >{{ jobKinds[job.kind] }} ·
        {{ jobStatuses[job.status] || job.status }}</span
      >
    </div>
    <p v-if="error || loadError || job.error" class="error">
      {{ error || loadError || job.error }}
    </p>
    <p v-if="job.warning" class="warning">{{ job.warning }}</p>
    <section class="panel stack">
      <div class="row between">
        <span>{{ jobStageLabel(job.stage) }}</span
        ><strong>{{ job.progress.toFixed(0) }}%</strong>
      </div>
      <progress max="100" :value="job.progress" />
      <div class="row">
        <button
          v-if="!isTerminal(job.status)"
          :disabled="
            busy ||
            job.cancel_requested ||
            (['report', 'data_mapping'].includes(job.kind) && !!job.started_at)
          "
          @click="cancel"
        >
          {{ job.cancel_requested ? "正在取消" : "取消任务" }}
        </button>
        <button
          v-if="['failed', 'cancelled', 'blocked'].includes(job.status)"
          :disabled="busy"
          class="primary"
          @click="retry"
        >
          {{ job.kind === "evaluation" ? "续评" : "重试" }}
        </button>
        <button
          v-if="
            job.kind === 'evaluation' && job.native_id && isTerminal(job.status)
          "
          :disabled="busy"
          @click="report"
        >
          重算报告
        </button>
        <router-link
          v-if="job.artifact?.type === 'model'"
          class="button primary"
          to="/library"
          >查看本地模型库</router-link
        >
        <router-link
          v-if="job.kind === 'deploy' && job.status === 'completed'"
          class="button primary"
          to="/evaluator"
          >开始评测</router-link
        >
        <router-link
          v-if="job.artifact?.type === 'report'"
          class="button"
          to="/reports"
          >查看报告</router-link
        >
      </div>
      <router-link v-if="job.artifact?.type === 'dataset'" class="button primary" to="/datasets">查看新数据集 →</router-link>
      <p v-if="job.parent_id" class="muted">
        重试来源：<router-link :to="`/tasks/${job.parent_id}`"
          >原任务</router-link
        >
      </p>
      <div v-if="job.depends_on.length" class="row">
        前置任务：<router-link
          v-for="id in job.depends_on"
          :to="`/tasks/${id}`"
          >{{ id.slice(0, 8) }}</router-link
        >
      </div>
    </section>
    <section class="panel" v-if="job.artifact">
      <h2>任务产物</h2>
      <p v-if="job.artifact.path">
        保存位置：<code>{{ job.artifact.path }}</code>
      </p>
      <p v-else-if="job.artifact.type === 'report'">
        评分结果已保存，可查看报告和样本明细。
      </p>
      <p v-else-if="job.artifact.type === 'checkpoint'">
        已完成样本已保留，可续评或重算报告。
      </p>
      <p v-else-if="job.artifact.type === 'chat'">
        {{ job.artifact.result?.choices?.[0]?.message?.content }}
      </p>
      <p v-else>模型配置与执行结果已保存。</p>
      <details>
        <summary>查看产物详情</summary>
        <pre>{{ JSON.stringify(job.artifact, null, 2) }}</pre>
      </details>
    </section>
    <TaskDetail
      v-if="job.kind === 'evaluation' && job.native_id"
      :key="job.native_id"
      :id="job.native_id"
      managed
    />
    <section class="panel">
      <h2>执行记录</h2>
      <div v-for="event in job.events" class="row">
        <span class="muted">{{ formatTime(event.time) }}</span
        ><span>{{ jobStatuses[event.status] }} · {{ event.message }}</span>
      </div>
    </section>
    <details class="panel">
      <summary>任务配置与标识</summary>
      <p class="muted">{{ job.id }} · {{ formatTime(job.created_at) }}</p>
      <pre>{{ JSON.stringify(job.payload, null, 2) }}</pre>
    </details>
  </div>
  <p v-else>{{ error || loadError || "加载中…" }}</p>
</template>
<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { jobApi, errorText, type Job } from "../api";
import {
  jobKinds,
  jobStatuses,
  isTerminal,
  jobStageLabel,
} from "../utils/jobs";
import { formatTime } from "../utils/task";
import TaskDetail from "./TaskDetail.vue";
const route = useRoute(),
  router = useRouter(),
  job = ref<Job | null>(null),
  error = ref(""),
  loadError = ref(""),
  busy = ref(false);
let timer: number;
let loading = false;
async function load() {
  if (loading) return;
  loading = true;
  const id = String(route.params.id);
  try {
    const res = await jobApi.get(id);
    if (id === String(route.params.id)) {
      job.value = res.data;
      loadError.value = "";
    }
  } catch (e) {
    loadError.value = errorText(e);
  } finally {
    loading = false;
  }
}
async function action(fn: () => Promise<any>) {
  busy.value = true;
  error.value = "";
  try {
    await fn();
    await load();
  } catch (e) {
    error.value = errorText(e);
  } finally {
    busy.value = false;
  }
}
const cancel = () => action(() => jobApi.cancel(job.value!.id));
const retry = () =>
  action(async () => {
    const res = await jobApi.retry(job.value!.id);
    await router.push(`/tasks/${res.data.id}`);
  });
const report = () =>
  action(async () => {
    const res = await jobApi.submit(
      "report",
      { task_id: job.value!.native_id },
      `重算报告：${job.value!.name}`,
    );
    await router.push(`/tasks/${res.data.id}`);
  });
watch(
  () => route.params.id,
  () => {
    job.value = null;
    error.value = "";
    loadError.value = "";
    load();
  },
);
onMounted(() => {
  load();
  timer = window.setInterval(load, 2000);
});
onBeforeUnmount(() => window.clearInterval(timer));
</script>
