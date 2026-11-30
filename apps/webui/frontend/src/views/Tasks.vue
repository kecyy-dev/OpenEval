<template>
  <div>
    <div class="header">
      <div>
        <h1>任务列表</h1>
        <p class="subtitle">{{ summaryLine }}</p>
      </div>
      <div class="header-actions">
        <select v-model="statusFilter" @change="reload">
          <option value="">全部状态</option>
          <option v-for="s in TASK_STATUSES" :key="s" :value="s">{{ statusLabel(s) }}</option>
        </select>
        <button class="btn" @click="reload" :disabled="loading">刷新</button>
        <router-link class="btn btn-primary" to="/evaluator">+ 新建任务</router-link>
      </div>
    </div>

    <p v-if="error" class="alert">{{ error }}</p>

    <div class="stat-row">
      <div v-for="s in TASK_STATUSES" :key="s" class="stat-chip" :class="s">
        <span class="stat-chip-label">{{ statusLabel(s) }}</span>
        <span class="stat-chip-value">{{ summary[s] ?? 0 }}</span>
      </div>
    </div>

    <table class="table" v-if="tasks.length">
      <thead>
        <tr>
          <th>任务名称</th>
          <th>状态</th>
          <th>模型</th>
          <th>数据集</th>
          <th>进度</th>
          <th>创建时间</th>
          <th>操作</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="task in tasks" :key="task.id">
          <td>
            <router-link :to="`/tasks/${task.id}`">{{ task.name }}</router-link>
            <div v-if="task.error" class="row-error" :title="task.error">{{ task.error }}</div>
          </td>
          <td><span class="badge" :class="task.status">{{ statusLabel(task.status) }}</span></td>
          <td class="mono">{{ task.model_id }}</td>
          <td class="mono">{{ task.dataset_id }}</td>
          <td>
            <div class="progress-cell">
              <div class="progress-bar">
                <div class="progress-fill" :style="{ width: task.progress + '%' }"></div>
              </div>
              <span class="progress-text">{{ progressText(task) }}</span>
            </div>
          </td>
          <td>{{ formatTime(task.created_at) }}</td>
          <td class="actions">
            <button
              v-if="canRun(task.status)"
              class="btn btn-sm"
              :disabled="busy === task.id"
              @click="runTask(task.id)"
            >
              {{ isPolling(task.status) ? "重跑" : "运行" }}
            </button>
            <button
              v-if="canCancel(task.status)"
              class="btn btn-sm"
              :disabled="busy === task.id"
              @click="cancelTask(task.id)"
            >
              取消
            </button>
            <button
              v-if="canDelete(task.status, activeIds.includes(task.id))"
              class="btn btn-sm btn-danger"
              :disabled="busy === task.id"
              @click="deleteTask(task.id)"
            >
              删除
            </button>
          </td>
        </tr>
      </tbody>
    </table>
    <p v-else-if="!loading" class="empty">暂无任务。到「评测」页创建第一个评测任务。</p>
    <p v-else class="empty">加载中…</p>

    <div v-if="total > pageSize" class="pager">
      <button class="btn btn-sm" :disabled="offset === 0" @click="goPage(-1)">上一页</button>
      <span>{{ offset + 1 }}–{{ Math.min(offset + pageSize, total) }} / {{ total }}</span>
      <button class="btn btn-sm" :disabled="offset + pageSize >= total" @click="goPage(1)">下一页</button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { taskApi, type Task } from "../api";
import {
  TASK_STATUSES,
  canCancel,
  canDelete,
  canRun,
  formatTime,
  isPolling,
  statusLabel,
} from "../utils/task";

const POLL_INTERVAL = 2000;

const tasks = ref<Task[]>([]);
const summary = ref<Partial<Record<string, number>>>({});
const activeIds = ref<string[]>([]);
const total = ref(0);
const offset = ref(0);
const pageSize = 50;
const statusFilter = ref("");
const loading = ref(false);
const error = ref("");
const busy = ref("");

let timer: number | undefined;

/** 有任务在跑时才轮询，空闲时不发无谓请求。 */
const shouldPoll = computed(() => tasks.value.some((t) => isPolling(t.status)));

const summaryLine = computed(() =>
  total.value ? `共 ${total.value} 个任务${activeIds.value.length ? `，${activeIds.value.length} 个执行中` : ""}` : "",
);

function progressText(task: Task): string {
  if (task.total > 0) return `${task.progress.toFixed(0)}% (${task.total})`;
  return task.progress > 0 ? `${task.progress.toFixed(0)}%` : "—";
}

function syncTimer() {
  if (timer !== undefined) {
    window.clearInterval(timer);
    timer = undefined;
  }
  if (shouldPoll.value) {
    timer = window.setInterval(reload, POLL_INTERVAL);
  }
}

async function reload() {
  loading.value = true;
  try {
    const res = await taskApi.list({
      status: statusFilter.value || undefined,
      limit: pageSize,
      offset: offset.value,
    });
    error.value = res.data.error ?? "";
    tasks.value = res.data.tasks;
    summary.value = res.data.summary ?? {};
    activeIds.value = res.data.active ?? [];
    total.value = res.data.total;
  } catch (e) {
    error.value = `加载失败：${e}`;
  } finally {
    loading.value = false;
    syncTimer();
  }
}

async function act(id: string, fn: () => Promise<{ data: { error?: string } }>) {
  busy.value = id;
  try {
    const res = await fn();
    if (res.data.error) error.value = res.data.error;
  } catch (e) {
    error.value = `操作失败：${e}`;
  } finally {
    busy.value = "";
    await reload();
  }
}

const runTask = (id: string) => act(id, () => taskApi.run(id));
const cancelTask = (id: string) => act(id, () => taskApi.cancel(id));
const deleteTask = (id: string) => act(id, () => taskApi.remove(id));

function goPage(direction: 1 | -1) {
  offset.value = Math.max(0, offset.value + direction * pageSize);
  reload();
}

onMounted(reload);
onBeforeUnmount(() => {
  if (timer !== undefined) window.clearInterval(timer);
});
</script>

<style scoped>
.header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 1.25rem; flex-wrap: wrap; }
.subtitle { margin: 0.35rem 0 0; color: #6b7280; font-size: 0.85rem; }
.header-actions { display: flex; gap: 0.5rem; align-items: center; }
.header-actions select { padding: 0.4rem 0.6rem; border: 1px solid #d1d5db; border-radius: 6px; background: #fff; }
.alert { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; margin-bottom: 1rem; }
.stat-row { display: flex; gap: 0.5rem; margin-bottom: 1rem; flex-wrap: wrap; }
.stat-chip { display: flex; align-items: center; gap: 0.4rem; padding: 0.3rem 0.7rem; border: 1px solid #e5e7eb; border-radius: 999px; background: #fff; font-size: 0.8rem; }
.stat-chip-value { font-weight: 700; }
.stat-chip.running .stat-chip-value { color: #1e40af; }
.stat-chip.completed .stat-chip-value { color: #166534; }
.stat-chip.failed .stat-chip-value { color: #991b1b; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.table th, .table td { padding: 0.7rem 0.9rem; text-align: left; border-bottom: 1px solid #eee; font-size: 0.88rem; vertical-align: middle; }
.table th { background: #f8f9fa; font-weight: 600; font-size: 0.8rem; color: #444; }
.mono { font-family: "Cascadia Code", "Fira Code", monospace; font-size: 0.8rem; color: #555; }
.row-error { margin-top: 0.25rem; color: #991b1b; font-size: 0.75rem; max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 4px; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }
.badge.pending { background: #fef3c7; color: #92400e; }
.badge.running { background: #dbeafe; color: #1e40af; }
.badge.completed { background: #dcfce7; color: #166534; }
.badge.failed { background: #fee2e2; color: #991b1b; }
.badge.cancelled { background: #f3f4f6; color: #4b5563; }
.progress-cell { display: flex; align-items: center; gap: 0.5rem; }
.progress-bar { width: 84px; height: 6px; background: #e5e7eb; border-radius: 3px; overflow: hidden; }
.progress-fill { height: 100%; background: #3b82f6; border-radius: 3px; transition: width 0.3s; }
.progress-text { font-size: 0.75rem; color: #6b7280; white-space: nowrap; }
.actions { white-space: nowrap; }
.empty { color: #888; text-align: center; padding: 3rem; }
.pager { display: flex; gap: 0.75rem; align-items: center; justify-content: center; margin-top: 1rem; font-size: 0.85rem; color: #555; }
.btn { padding: 0.4rem 0.8rem; border: 1px solid #d1d5db; border-radius: 6px; background: #fff; cursor: pointer; font-size: 0.85rem; text-decoration: none; color: #111; display: inline-block; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: #3b82f6; color: #fff; border-color: #3b82f6; }
.btn-danger { color: #ef4444; border-color: #fca5a5; }
.btn-sm { padding: 0.2rem 0.5rem; font-size: 0.78rem; margin-right: 0.25rem; }
</style>