<template>
  <div class="workflow downloads-page">
    <header class="page-heading">
      <div><p class="eyebrow">资源中心</p><h1>资源下载</h1><p class="intro">搜索 Hugging Face 官方与 ModelScope 魔搭社区的模型与数据集；可在下载设置中启用镜像回退。</p></div>
    </header>
    <section class="panel download-console">
      <form class="download-form" @submit.prevent="search()">
        <label class="download-input">搜索关键词<input v-model="query" placeholder="搜索模型或数据集，例如 Qwen" required /></label>
        <button class="primary" >{{ searching ? '重新搜索' : '搜索资源' }}</button>
      </form>
      <div class="download-filters" aria-label="结果筛选">
        <label>资源类型<select v-model="kind" aria-label="资源类型"><option value="all">全部资源</option><option value="model">模型</option><option value="dataset">数据集</option></select></label>
        <label>来源筛选<select v-model="originFilter" aria-label="来源筛选"><option value="all">全部来源</option><option value="official">Hugging Face 官方</option><option value="modelscope">ModelScope 魔搭社区</option><option value="mirror">Hugging Face 镜像（hf-mirror.com）</option></select></label>
      </div>


    </section>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="visibleWarnings.length" class="warning">{{ visibleWarnings.join('；') }}。可继续使用已返回的结果，或重新搜索。</p>
    <section v-if="filteredResults.length" class="result-list stack" aria-label="搜索结果">
      <div class="row between results-heading"><h2>搜索结果 <span>{{ filteredResults.length }}</span></h2><span class="muted">按来源报告的下载次数排序</span></div>
      <article v-for="row in pagedResults" :key="`${row.kind}:${row.id}:${row.display_source || row.sources?.[0] || 'official'}`" class="panel result-card">
        <div class="result-heading"><div class="result-identity"><div class="repo-avatar" aria-hidden="true">{{ (row.author || row.id)[0]?.toUpperCase() }}</div><div><p class="repo-author">{{ row.author || row.id.split('/')[0] }}</p><h3 :title="row.id">{{ row.id.includes('/') ? row.id.slice(row.id.indexOf('/') + 1) : row.id }}</h3></div></div><div class="result-actions"><RepoFiles :repo-id="row.id" :kind="row.kind || 'model'" revision="" :busy="!!submitting" :source="row.display_source || 'auto'" @download="(files, sha) => chooseSource(row, files, sha)" /><button class="primary" :disabled="!!submitting" @click="chooseSource(row)">{{ submitting === row.id ? '提交中…' : '下载' }}</button></div></div>
        <div class="resource-sources" aria-label="资源来源"><a v-for="origin in row.sources || []" :key="origin" class="source-badge" :href="sourceUrl(origin, row)" target="_blank" rel="noopener noreferrer">{{ sourceLabel(origin) }} <span aria-hidden="true">↗</span></a></div>
        <div class="resource-meta"><span class="badge">{{ row.kind==='dataset'?'数据集':'模型' }}</span><span class="badge">{{ taskLabel(row.pipeline_tag, row.kind) }}</span><span v-if="row.library_name" class="badge neutral">{{ row.library_name }}</span><span>↓ {{ count(row.downloads) }} 下载</span><span>♡ {{ count(row.likes) }}</span><span v-if="row.last_modified">{{ row.last_modified.slice(0, 10) }} 更新</span></div>

      </article>
      <div v-if="pageCount>1" class="row between result-pager"><span class="muted">第 {{ page }} / {{ pageCount }} 页 · 共 {{ filteredResults.length }} 项</span><div class="row"><button :disabled="page<=1" @click="page--">上一页</button><button :disabled="page>=pageCount" @click="page++">下一页</button></div></div>
    </section>
    <section v-else class="empty-state">
      <span class="empty-icon" aria-hidden="true">⌕</span><h2>{{ searching ? '正在查找资源' : searched ? '没有找到匹配的资源' : '从一个关键词开始' }}</h2><p>{{ searching ? '正在查找资源，请稍候。' : searched ? '换个关键词或尝试完整的仓库名称。' : '搜索模型名称、发布者或数据集名称。' }}</p>
    </section>
    <DatasetDialog v-if="pending" title="选择下载源" compact :busy="!!submitting" @close="closeSource">
      <div class="source-dialog stack">
        <div><p class="source-repo">{{ pending.repo_id }}</p><p class="muted">{{ pending.selected_files ? `下载已选择的 ${pending.selected_files.length} 个文件` : '下载整个仓库' }}</p></div>
        <p v-if="checking" class="muted" role="status">正在获取可用下载来源…</p>
        <p v-if="sourceError" class="error" role="alert">{{ sourceError }}</p>
        <fieldset v-if="sources.length" class="source-options" :disabled="!!submitting"><legend>可用下载源</legend>
          <label v-for="source in sources" :key="source.value" class="source-option" :class="{selected: selectedSource === source.value}">
            <input v-model="selectedSource" type="radio" name="download-source" :value="source.value" />
            <span><strong>{{ sourceLabel(source.value) }}</strong><small>{{ source.url }}</small><small class="verified">{{ source.file_count }} 个文件</small></span>
          </label>
        </fieldset>
        <p v-if="!checking && !sourceError && !sources.length" class="error" role="alert">暂无可用下载来源，请稍后重试。</p>
        <div v-if="checks.some(check => !check.available)" class="source-notices"><p v-for="check in checks.filter(check => !check.available)" :key="check.value">{{ check.label }}：{{ check.message }}</p></div>
        <p class="muted">本次选择只用于当前下载任务。</p>
        <div class="row between"><button type="button" :disabled="checking || !!submitting" @click="checkSources">重新检查</button><button type="button" class="primary" :disabled="checking || !!submitting || !selectedSource" @click="submit">{{ submitting ? '提交中…' : '确认下载' }}</button></div>
      </div>
    </DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import { useRouter } from 'vue-router';
import { downloadApi, jobApi, errorText, type DownloadKind, type RemoteSearchResult, type DownloadRequest, type DownloadSourceCheck } from '../api';
import RepoFiles from '../components/RepoFiles.vue';
import DatasetDialog from '../components/DatasetDialog.vue';
import {useSessionDraft} from '../utils/sessionDraft';
const router = useRouter();
const kind = ref<'all'|DownloadKind>('all');
const originFilter=ref('all');
const searchWarnings=ref<string[]>([]);
const visibleWarnings=computed(()=>[...new Set(searchWarnings.value
  .filter(message=>!message.includes('核验'))
  .map(message=>message.replace(/的(?:模型|数据集)搜索/g,'搜索')
    .replace(/HF 官方/g,'Hugging Face 官方').replace(/HF 镜像/g,'Hugging Face 镜像')))]);
function sourceLabel(source:string) {
  return ({official:'Hugging Face 官方',mirror:'Hugging Face 镜像（hf-mirror.com）',modelscope:'ModelScope 魔搭社区'} as Record<string,string>)[source] || source;
}
function sourceUrl(source:string,row:RemoteSearchResult) {
  const repo=row.id.split('/').map(encodeURIComponent).join('/');
  const dataset=row.kind==='dataset';
  if(source==='modelscope')return `https://modelscope.cn/${dataset?'datasets':'models'}/${repo}`;
  return `https://${source==='mirror'?'hf-mirror.com':'huggingface.co'}/${dataset?'datasets/':''}${repo}`;
}
let controller:AbortController|undefined;
const query = ref('');
const error = ref(''), searched = ref(false), searching = ref(false), submitting = ref('');
const results = ref<RemoteSearchResult[]>([]);
const filteredResults=computed(()=>results.value.filter(row=>(kind.value==='all' || row.kind===kind.value) && (originFilter.value==='all' || (row.sources || [row.display_source || 'official']).includes(originFilter.value))));
const page=ref(1),pageCount=computed(()=>Math.ceil(filteredResults.value.length/6)),pagedResults=computed(()=>filteredResults.value.slice((page.value-1)*6,page.value*6));
watch(page,async()=>{await nextTick();document.querySelector('.results-heading')?.scrollIntoView({block:'start'});});
let searchVersion = 0;
function count(value?: number) { return new Intl.NumberFormat('zh-CN', { notation: 'compact' }).format(value || 0); }
function taskLabel(value?: string, resourceKind?: DownloadKind) { return ({'text-generation':'文本生成','sentence-similarity':'文本相似度','text-classification':'文本分类','image-text-to-text':'多模态生成'} as Record<string,string>)[value || ''] || value || ((resourceKind || kind.value) === 'model' ? '模型' : '数据集'); }
async function search() {
  page.value=1;
  controller?.abort();controller=new AbortController();
  const version = ++searchVersion;searchWarnings.value=[];
  searching.value = true; searched.value = false; error.value = ''; results.value = [];
  try {
    const res = await downloadApi.search(query.value.trim(), 'all',controller.signal);
    if (version !== searchVersion) return;
    if (res.data.error) throw Error(res.data.error);
    results.value = res.data.results;searchWarnings.value=res.data.warnings || []; searched.value = true;
  } catch (e) { if (version === searchVersion) error.value = errorText(e); }
  finally { if (version === searchVersion) searching.value = false; }
}
const pending = ref<DownloadRequest | null>(null);
const checking = ref(false), sourceError = ref('');
const sources = ref<DownloadSourceCheck[]>([]), checks = ref<DownloadSourceCheck[]>([]);
const selectedSource = ref<'official' | 'mirror' | 'modelscope' | ''>('');
let sourceVersion = 0;
function closeSource() {
  if (submitting.value) return;
  ++sourceVersion; pending.value = null; checking.value = false;
}
function chooseSource(row: RemoteSearchResult, files?: string[], sha?: string) {
  if (submitting.value || pending.value) return;
  pending.value = {repo_id: row.id, kind: row.kind || 'model', reference_source: row.display_source || 'official', reference_sha: sha || row.reference_sha || '', ...(files ? {selected_files: [...files]} : {})};
  checkSources();
}
async function checkSources() {
  if (!pending.value || submitting.value) return;
  const version = ++sourceVersion;
  checking.value = true; sourceError.value = ''; sources.value = []; checks.value = []; selectedSource.value = '';
  try {
    const res = await downloadApi.sources(pending.value);
    if (version !== sourceVersion) return;
    if (res.data.error) throw Error(res.data.error);
    sources.value = res.data.sources; checks.value = res.data.checks;
    if (sources.value.length === 1) selectedSource.value = sources.value[0]!.value;
  } catch (e) { if (version === sourceVersion) sourceError.value = errorText(e); }
  finally { if (version === sourceVersion) checking.value = false; }
}
async function submit() {
  if (!pending.value || !selectedSource.value || checking.value || submitting.value) return;
  const chosen = sources.value.find(source => source.value === selectedSource.value);
  const payload = {...pending.value, source: selectedSource.value, expected_sha: chosen?.sha};
  submitting.value = payload.repo_id; sourceError.value = '';
  try {
    const files = payload.selected_files;
    const res = await jobApi.submit('download', payload, `下载 ${payload.repo_id}${files ? `（${files.length} 个文件）` : ''}`);
    await router.push(`/tasks/${res.data.id}`);
  } catch (e) { sourceError.value = errorText(e); }
  finally { submitting.value = ''; }
}
onBeforeUnmount(() => { controller?.abort(); ++sourceVersion; ++searchVersion; });
watch([kind,originFilter],()=>{page.value=1;});
useSessionDraft('downloads',{kind,originFilter,query,results,searched,page});
</script>
<style scoped>
.resource-sources{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px;}
.source-badge{display:inline-flex;align-items:center;gap:4px;padding:3px 7px;border:1px solid #e1e7f0;border-radius:5px;background:#f6f8fb;color:#61728e;font-size:11px;line-height:1.4;text-decoration:none;}
.source-badge:hover{color:var(--primary);border-color:#9db2e8;background:#eff4ff;}
.source-badge:focus-visible{outline:2px solid var(--primary);outline-offset:2px;}

.source-dialog { gap: 18px; }
.source-repo { margin: 0; font-weight: 650; overflow-wrap: anywhere; }
.source-options { border: 0; padding: 0; margin: 0; display: grid; gap: 12px; }
.source-options legend { margin-bottom: 10px; font-size: 13px; color: var(--muted); }
.source-dialog .source-option { display: flex; flex-direction: row; align-items: center; gap: 14px; border: 1px solid var(--line); border-radius: 10px; padding: 16px; cursor: pointer; }
.source-option.selected { background: #f2f6ff; border-color: #7295df; }
.source-option input { width: 16px; height: 16px; flex-shrink: 0; accent-color: var(--primary); }
.source-option span { display: grid; gap: 6px; min-width: 0; }
.source-option strong { font-size: 14px; }
.source-option small { color: var(--muted); overflow-wrap: anywhere; }
.source-option .verified { color: #267357; }
.source-notices { padding: 12px 16px; border-radius: 8px; background: #f5f6f8; color: var(--muted); font-size: 12px; line-height: 1.7; }
.source-notices p { margin: 4px 0; }
.download-console { padding: 24px 28px !important; }
.download-form { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 14px; align-items: end; }
.download-filters { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 20px; padding-top: 18px; border-top: 1px solid var(--line); }
.download-filters label { min-width: 150px; }
.download-form > button { min-height: 42px; }
.results-heading h2 { display: flex; align-items: center; gap: 10px; margin: 0; }
.results-heading h2 span { font-size: 12px; color: var(--muted); background: #e9edf4; padding: 3px 7px; border-radius: 6px; }
.result-card { padding: 20px 24px !important; }.result-card .resource-meta{margin-top:14px;}.result-actions{display:flex;gap:8px;align-items:center;flex-shrink:0;}.result-pager{padding-top:4px;}
.result-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; }
.result-identity { display: flex; gap: 12px; min-width: 0; align-items: center; }
.result-identity > div:last-child { min-width: 0; }
.repo-avatar { width: 40px; height: 40px; flex: 0 0 40px; border: 1px solid #dee6f7; background: #f0f4ff; color: #4663a4; border-radius: 10px; display: grid; place-items: center; font-size: 17px; font-weight: 650; }
.repo-author { margin: 0 0 4px; font-size: 12px; color: var(--muted); }
.result-heading h3 { font-size: 16px; font-weight: 650; line-height: 1.5; margin: 0; overflow-wrap: anywhere; }
.repo-id { margin: 14px 0 12px; color: var(--muted); font-family: var(--mono); font-size: 12px; overflow-wrap: anywhere; }
.resource-meta { display: flex; align-items: center; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: 12px; }
.resource-tags { display: flex; gap: 8px; flex-wrap: wrap; margin: 14px 0 0; color: #7b8699; font-size: 11px; }
.resource-tags span { padding: 3px 7px; background: #f6f7f9; border-radius: 4px; }
.empty-state { padding: 42px 24px; text-align: center; color: var(--muted); }
.empty-icon { display: grid; place-items: center; margin: 0 auto 14px; width: 48px; height: 48px; background: #eaf0fa; color: #798baa; border-radius: 14px; font-size: 30px; }
.empty-state h2 { font-size: 15px; color: #52617a; margin: 0 0 8px; }
.empty-state p { font-size: 13px; margin: 0; line-height: 1.8; }
@media (max-width: 600px) { .result-actions{width:100%;justify-content:flex-end;} .download-console { padding: 20px !important; } .download-form { grid-template-columns: 1fr; } .download-form > button { justify-self: stretch; } .result-heading { flex-direction: column; gap: 14px; } .result-heading > button { width: 100%; } .result-card { padding: 20px !important; } }
</style>
