<template>
  <div class="stack dataset-preview">
    <div class="row between"><p class="muted">{{ source.file }}</p><button type="button" :disabled="loading" @click="jsonView = !jsonView">{{ jsonView ? '表格视图' : 'JSON 视图' }}</button></div>
    <label v-if="data?.containers.length">选择记录数组<select v-model="recordPath" :disabled="loading" @change="offset = 0; load()"><option value="">请选择 JSON 中的数组</option><option v-for="path in data.containers" :key="path" :value="path">{{ path }}</option></select></label>
    <p v-if="loading" class="muted" role="status">正在读取数据…</p>
    <div v-if="error" class="error" role="alert">{{ error }} <button @click="load">重试</button></div>
    <template v-if="data?.records.length">
      <div class="row between"><span class="badge">共 {{ data.total }} 条记录</span><span class="muted">显示 {{ offset + 1 }}–{{ Math.min(offset + limit, data.total) }} 条</span></div>
      <pre v-if="jsonView">{{ JSON.stringify(data.records, null, 2) }}</pre>
      <div v-else class="table-scroll preview-table"><table><thead><tr><th>序号</th><th v-for="field in data.fields.slice(0, 24)" :key="field">{{ field }}</th></tr></thead><tbody><tr v-for="(row, index) in data.records" :key="offset + index"><td>{{ offset + index + 1 }}</td><td v-for="field in data.fields.slice(0, 24)" :key="field"><div class="preview-cell" :title="text(row[field])">{{ text(row[field]) }}</div></td></tr></tbody></table></div>
      <p v-if="data.fields.length > 24 && !jsonView" class="muted">表格显示前 24 个字段，JSON 视图可查看全部字段。</p>
      <div class="row between"><span class="muted">只读预览 · 每页 {{ limit }} 条</span><div class="row"><button :disabled="offset === 0 || loading" @click="offset -= limit; load()">上一页</button><button :disabled="offset + limit >= data.total || loading" @click="offset += limit; load()">下一页</button></div></div>
    </template>
  </div>
</template>
<script setup lang="ts">
import { ref, watch } from 'vue';
import { datasetFileApi, errorText, type MappingSource, type RecordsPreview } from '../api';
const props = defineProps<{source: MappingSource}>();
const data = ref<RecordsPreview | null>(null), loading = ref(false), error = ref('');
const offset = ref(0), limit = 10, recordPath = ref(''), jsonView = ref(false);
let requestVersion = 0;
function text(value: unknown) { return value === undefined ? '—' : typeof value === 'object' ? JSON.stringify(value) : String(value); }
async function load() {
  const version = ++requestVersion; loading.value = true; error.value = '';
  try {
    const res = await datasetFileApi.records({...props.source, record_path: recordPath.value, offset:offset.value, limit});
    if (version !== requestVersion) return;
    if (res.data.error) throw Error(res.data.error);
    data.value = res.data;
  } catch(e) { if (version === requestVersion) { data.value = null; error.value = errorText(e); } }
  finally { if (version === requestVersion) loading.value = false; }
}
watch(() => [props.source.root, props.source.file, props.source.record_path], () => { offset.value = 0; recordPath.value = props.source.record_path; data.value = null; load(); }, {immediate:true});
</script>
<style scoped>
.dataset-preview h2 { margin: 0; }
.dataset-preview pre { max-height: 500px; overflow: auto; }
.preview-table { max-height: 480px; }
.preview-cell { min-width: 140px; max-width: 340px; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; white-space: pre-wrap; overflow-wrap: anywhere; }
.preview-table th { position: sticky; top: 0; }
</style>
