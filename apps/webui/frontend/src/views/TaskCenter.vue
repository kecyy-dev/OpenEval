<template>
  <div class="workflow">
    <header class="page-heading"><div><h1>任务中心</h1><p class="intro">
      下载、部署与评测都在这里执行。打开任务查看进度、日志和产物。
    </p></div><div class="row"><button @click="load">刷新</button></div></header>
    <div class="fields">
      <label
        >任务类型<select v-model="kind">
          <option value="">全部类型</option>
          <option v-for="(label, key) in jobKinds" :value="key">
            {{ label }}
          </option>
        </select></label
      >
      <label
        >状态<select v-model="status">
          <option value="">全部状态</option>
          <option v-for="(label, key) in jobStatuses" :value="key">
            {{ label }}
          </option>
        </select></label
      >
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <section class="panel table-scroll">
      <table v-if="jobs.length">
        <thead>
          <tr>
            <th>任务</th>
            <th>类型</th>
            <th>状态</th>
            <th>进度</th>
            <th>提交时间</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="job in jobs" :key="job.id">
            <td>
              <router-link :to="`/tasks/${job.id}`">{{ job.name }}</router-link>
            </td>
            <td>{{ jobKinds[job.kind] }}</td>
            <td>
              <span class="badge" :class="`status-${job.status}`">{{
                jobStatuses[job.status] || job.status
              }}</span>
            </td>
            <td>
              {{ job.progress.toFixed(0) }}% · {{ jobStageLabel(job.stage) }}
            </td>
            <td>{{ formatTime(job.created_at) }}</td>
          </tr>
        </tbody>
      </table>
      <p v-else class="muted">暂无任务。前往资源下载、本地模型库或评测页面提交。</p>
    </section>
    <div class="row between">
      <span class="muted">共 {{ total }} 项</span>
      <div class="row">
        <button
          :disabled="offset === 0"
          @click="
            offset -= 50;
            load();
          "
        >
          上一页</button
        ><button
          :disabled="offset + 50 >= total"
          @click="
            offset += 50;
            load();
          "
        >
          下一页
        </button>
      </div>
    </div>
  </div>
</template>
<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from "vue";
import { jobApi, errorText, type Job } from "../api";
import { jobKinds, jobStatuses, jobStageLabel } from "../utils/jobs";
import { formatTime } from "../utils/task";
const jobs = ref<Job[]>([]),
  kind = ref(""),
  status = ref(""),
  error = ref(""),
  total = ref(0),
  offset = ref(0);
let timer: number;
let loading = false;
async function load() {
  if (loading) return;
  loading = true;
  try {
    const res = await jobApi.list({
      kind: kind.value,
      status: status.value,
      limit: 50,
      offset: offset.value,
    });
    jobs.value = res.data.jobs;
    total.value = res.data.total;
    error.value = "";
  } catch (e) {
    error.value = errorText(e);
  } finally {
    loading = false;
  }
}
watch([kind, status], () => {
  offset.value = 0;
  load();
});
onMounted(() => {
  load();
  timer = window.setInterval(load, 2000);
});
onBeforeUnmount(() => window.clearInterval(timer));
</script>
