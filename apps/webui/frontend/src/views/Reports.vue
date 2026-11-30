<template>
  <div class="workflow">
    <div class="header">
      <h1>评测报告</h1>
      <button class="btn" @click="reload" :disabled="loading">刷新</button>
    </div>

    <p v-if="error" class="alert">{{ error }}</p>

    <table class="table" v-if="rows.length">
      <thead>
        <tr>
          <th>任务名称</th>
          <th>最终分</th>
          <th>逐指标</th>
          <th>计分 / 总数</th>
          <th>生成时间</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.report.task_id">
          <td>{{ row.report.task_name }}</td>
          <td class="score">{{ isCompleteReport(row.metrics) ? formatScore(row.metrics?.final?.score) : "诊断报告（未完成）" }}</td>
          <td>
            <span v-for="(stat, name) in row.metrics?.per_metric" :key="name" class="metric-tag">
              {{ name }} {{ formatScore(stat.n > 0 ? stat.mean : null, 3) }}
            </span>
            <span v-for="(stat,name) in row.metrics?.per_corpus_metric" :key="name" class="metric-tag">{{name}} {{formatScore(stat.value,3)}}</span>
            <span v-if="!row.metrics" class="muted">—</span>
          </td>
          <td class="muted">
            {{ row.metrics ? `${row.metrics.n_scored} / ${row.metrics.n_total}` : "—" }}
            <span v-if="row.metrics?.n_failed"> · 失败 {{ row.metrics.n_failed }}</span>
          </td>
          <td>{{ formatTime(row.report.created_at) }}</td>
          <td><router-link class="btn btn-sm" :to="`/evaluations/${row.report.task_id}`">查看</router-link> <a class="btn btn-sm" :href="`/api/reports/${row.report.task_id}/download`">下载报告包</a></td>
        </tr>
      </tbody>
    </table>
    <p v-else-if="!loading" class="empty">暂无评测报告。任务跑完后自动生成报告。</p>
    <p v-else class="empty">加载中…</p>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from "vue";
import { reportApi, type Report, type ReportMetrics } from "../api";
import { formatScore, formatTime, isCompleteReport } from "../utils/task";

interface Row {
  report: Report;
  /** 老报告的 metrics 是自由 JSON，可能没有 final 字段，故容错处理。 */
  metrics: ReportMetrics | null;
}

const rows = ref<Row[]>([]);
const error = ref("");
const loading = ref(false);

function asMetrics(raw: Record<string, unknown>): ReportMetrics | null {
  return raw && typeof raw === "object" && "final" in raw
    ? (raw as unknown as ReportMetrics)
    : null;
}

async function reload() {
  loading.value = true;
  try {
    const res = await reportApi.list();
    error.value = res.data.error ?? "";
    rows.value = (res.data.reports ?? []).map((report) => ({
      report,
      metrics: asMetrics(report.metrics ?? {}),
    }));
  } catch (e) {
    error.value = `加载失败：${e}`;
  } finally {
    loading.value = false;
  }
}

onMounted(reload);
</script>

<style scoped>
.header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.25rem; }
.alert { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; padding: 0.6rem 0.9rem; font-size: 0.85rem; margin-bottom: 1rem; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.table th, .table td { padding: 0.7rem 0.9rem; text-align: left; border-bottom: 1px solid #eee; font-size: 0.86rem; vertical-align: middle; }
.table th { background: #f8f9fa; font-weight: 600; font-size: 0.8rem; color: #444; }
.score { font-weight: 700; font-variant-numeric: tabular-nums; }
.metric-tag { display: inline-block; background: #e8f0fe; color: #5b8def; padding: 0.12rem 0.45rem; border-radius: 4px; font-size: 0.76rem; margin: 0.1rem; white-space: nowrap; }
.muted { color: #6b7280; font-size: 0.8rem; }
.empty { color: #888; text-align: center; padding: 3rem; }
.btn { padding: 0.4rem 0.8rem; border: 1px solid #d1d5db; border-radius: 6px; background: #fff; cursor: pointer; font-size: 0.85rem; text-decoration: none; color: #111; display: inline-block; }
.btn:disabled { opacity: 0.5; }
.btn-sm { padding: 0.2rem 0.5rem; font-size: 0.78rem; }
</style>
