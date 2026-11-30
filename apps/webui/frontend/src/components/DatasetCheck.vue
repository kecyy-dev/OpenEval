<template>
  <div class="stack field-check">
    <div class="row between"><p class="muted">{{ source.file }}</p><button :disabled="loading" @click="load">重新检查</button></div>
    <p class="muted">检查全部记录中的字段合集，包含嵌套对象字段，数组按一个字段检查。只在一条记录中出现的字段标记为“孤立”；null 和空值单独统计，不计为字段缺失。</p>
    <p v-if="loading" role="status" class="muted">正在逐条检查字段…</p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <label v-if="result?.containers.length">检查记录数组<select v-model="recordPath" :disabled="loading" @change="load"><option value="">请选择记录所在的数组</option><option v-for="path in result.containers" :key="path" :value="path">{{ path }}</option></select></label>
    <template v-if="result?.total">
      <div class="check-summary"><div><strong>{{ result.total }}</strong><span>记录</span></div><div><strong>{{ result.field_count }}</strong><span>字段</span></div><div><strong>{{ result.partial_fields }}</strong><span>存在缺失的字段</span></div><div><strong>{{ result.isolated_fields }}</strong><span>孤立字段</span></div></div>
      <p v-if="result.consistent" class="check-ok" role="status">字段一致：所有字段都在每条记录中存在。{{ result.field_count ? '' : '当前记录均为空对象。' }}</p>
      <p v-else class="warning" role="status">字段不一致：{{ result.affected_rows }} 条记录存在字段缺失，{{ result.partial_fields }} 个字段未覆盖全部记录。</p>
      <div class="row between"><label class="check-toggle"><input v-model="onlyIssues" type="checkbox" /> 仅显示缺失或孤立字段</label><span class="muted">序号从 1 开始；每类最多列出 {{ result.row_examples_limit }} 个示例序号</span></div>
      <div v-if="visibleFields.length" class="table-scroll"><table><thead><tr><th>字段路径</th><th>存在 / 总数</th><th>缺失数</th><th>状态</th><th>缺失记录序号</th><th>存在记录序号</th><th>null / 空值</th></tr></thead><tbody><tr v-for="field in visibleFields" :key="field.path"><td><code>{{ field.path }}</code></td><td>{{ field.present }} / {{ result.total }}</td><td>{{ field.missing }}</td><td><span class="badge" :class="{neutral: !field.missing}">{{ field.isolated ? '孤立字段' : field.missing ? '部分缺失' : '完整' }}</span></td><td class="row-list">{{ field.missing_rows.join('、') || '—' }}{{ field.missing > field.missing_rows.length ? ' …' : '' }}</td><td class="row-list">{{ field.present_rows.join('、') }}{{ field.present > field.present_rows.length ? ' …' : '' }}</td><td>{{ field.nulls }} / {{ field.empty }}</td></tr></tbody></table></div>
      <p v-else class="muted">没有缺失或孤立字段，可取消筛选查看全部字段。</p>
    </template>
  </div>
</template>
<script setup lang="ts">
import {computed, ref, watch} from 'vue';
import {datasetFileApi, errorText, type DatasetFieldCheck, type MappingSource} from '../api';
const props=defineProps<{source:MappingSource}>();
const result=ref<DatasetFieldCheck|null>(null), error=ref(''), loading=ref(false), recordPath=ref(''), onlyIssues=ref(true);
const visibleFields=computed(() => result.value?.fields.filter(field => !onlyIssues.value || field.missing || field.isolated) || []);
let requestVersion=0;
async function load() {
  const version=++requestVersion; loading.value=true; error.value=''; result.value=null;
  try { const res=await datasetFileApi.check({...props.source,record_path:recordPath.value}); if(version!==requestVersion) return; if(res.data.error) throw Error(typeof res.data.error==='string' ? res.data.error : JSON.stringify(res.data.error)); result.value=res.data; }
  catch(e) { if(version===requestVersion) error.value=errorText(e); }
  finally { if(version===requestVersion) loading.value=false; }
}
watch(() => [props.source.file,props.source.record_path], () => {recordPath.value=props.source.record_path; onlyIssues.value=true; load();}, {immediate:true});
</script>
<style scoped>
.check-summary {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;}
.check-summary > div {display:grid;gap:5px;padding:14px;background:#f7f9fd;border-radius:8px;}
.check-summary strong {font-size:22px;color:#435a8b;}.check-summary span {font-size:12px;color:var(--muted);}
.check-ok {color:#32805d;font-size:13px;margin:0;}.check-toggle {display:flex;align-items:center;gap:8px;font-size:12px;}
.row-list {min-width:120px;max-width:220px;overflow-wrap:anywhere;}.field-check h2 {margin:0;}
.field-check td:first-child {min-width:140px;max-width:260px;}
.field-check td:nth-child(2),.field-check td:nth-child(3),.field-check td:nth-child(4) {white-space:nowrap;}
@media(max-width:600px) {.check-summary {grid-template-columns:repeat(2,minmax(0,1fr));}}
</style>
