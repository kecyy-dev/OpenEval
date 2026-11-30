<template>
  <div class="repo-files">
    <button type="button" class="file-trigger" @click="openFiles">查看文件<span v-if="info" class="file-summary"> · {{ info.listed_files }} 个</span></button>
    <DatasetDialog v-if="opened" :title="`${repoId} · 文件清单`" :busy="busy" @close="opened=false">
    <div class="file-content">
      <p v-if="loading" class="muted" role="status">正在读取文件清单…</p>
      <div v-else-if="error" class="file-error"><p role="alert">{{ error }}</p><button type="button" @click="load">重试</button></div>
      <template v-else-if="info">
        <div class="row between file-toolbar"><label class="file-filter">筛选文件<input v-model="filter" placeholder="按文件名筛选，如 .safetensors" /></label><span class="muted">{{ info.gated ? '需授权访问' : '公开资源' }} · {{ revision || '默认版本' }}</span></div>
        <div class="file-list"><table><thead><tr><th class="file-check"><input type="checkbox" aria-label="选择当前筛选的全部文件" :checked="allVisibleSelected" :disabled="!filtered.length || busy" @change="selectVisible" /></th><th>文件路径</th><th class="file-size">大小</th></tr></thead><tbody><tr v-for="file in filtered" :key="file.path"><td class="file-check"><input type="checkbox" v-model="selected" :value="file.path" :aria-label="`选择文件 ${file.path}`" :disabled="busy" /></td><td><code>{{ file.path }}</code></td><td class="file-size">{{ file.size > 0 ? size(file.size) : '未提供' }}</td></tr></tbody></table></div>
        <div class="row between file-selection"><span class="muted">已选择 {{ selected.length }} 个文件<span v-if="selected.length"> · {{ size(selectedBytes) }}</span></span><button type="button" class="primary" :disabled="!selected.length || busy" @click="requestDownload">{{ busy ? '提交中…' : '下载选中文件' }}</button></div>
        <p v-if="selected.length" class="muted">只下载勾选的文件。部署模型可能还需要配置和分词器文件。</p>
        <p v-if="!filtered.length" class="muted">{{ filter ? '没有匹配的文件。' : '仓库中没有可显示的文件。' }}</p>
        <p v-if="info.truncated" class="muted">清单已截取前 {{ info.files.length }} 个文件，仓库共 {{ info.listed_files }} 个文件。</p>
      </template>
    </div>
    </DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import { downloadApi, errorText, type DownloadKind, type RemoteRepoInfo } from '../api';
import DatasetDialog from './DatasetDialog.vue';
const props = defineProps<{ repoId: string; kind: DownloadKind; revision: string; busy?: boolean; source?: string }>();
const emit = defineEmits<{download: [files: string[], sha?: string]}>();
const selected = ref<string[]>([]);
const info = ref<RemoteRepoInfo | null>(null), opened = ref(false), loading = ref(false), error = ref(''), filter = ref('');
let version = 0;
const filtered = computed(() => info.value?.files.filter(file => file.path.toLowerCase().includes(filter.value.toLowerCase())) || []);
const allVisibleSelected = computed(() => filtered.value.length > 0 && filtered.value.every(file => selected.value.includes(file.path)));
const selectedBytes = computed(() => info.value?.files.filter(file => selected.value.includes(file.path)).reduce((total, file) => total + file.size, 0) || 0);
function selectVisible(event: Event) {
  const paths = filtered.value.map(file => file.path);
  selected.value = (event.target as HTMLInputElement).checked ? [...new Set([...selected.value, ...paths])] : selected.value.filter(path => !paths.includes(path));
}
function size(bytes: number) { if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(2) + ' GB'; if (bytes >= 1024 ** 2) return (bytes / 1024 ** 2).toFixed(1) + ' MB'; if (bytes >= 1024) return (bytes / 1024).toFixed(1) + ' KB'; return bytes + ' B'; }
async function load() {
  if (loading.value) return;
  const current = ++version; loading.value = true; error.value = '';
  try {
    const res = await downloadApi.inspect(props.repoId, props.kind, props.revision, props.source);
    if (current !== version) return;
    if (res.data.error) throw Error(res.data.error);
    info.value = res.data;
  } catch (e) { if (current === version) error.value = errorText(e); }
  finally { if (current === version) loading.value = false; }
}
function openFiles(){opened.value=true;if(!info.value && !loading.value)load();}
async function requestDownload(){const files=[...selected.value];opened.value=false;await nextTick();emit('download',files, info.value?.sha || undefined);}
onBeforeUnmount(()=>{version++;});
watch(() => [props.repoId, props.kind, props.revision, props.source], () => { version++; info.value = null; error.value = ''; loading.value = false; opened.value = false; filter.value = ''; selected.value = []; });
</script>
<style scoped>
.repo-files { margin-top: 0; }
.repo-files summary { display: flex; align-items: center; gap: 12px; padding: 16px 0 0; list-style: none; margin: 0; font-size: 13px; font-weight: 550; }
.repo-files summary::-webkit-details-marker { display: none; }
.file-summary { color: var(--muted); font-weight: 400; font-size: 12px; }
.disclosure-icon { margin-left: auto; transition: transform .18s; }
.repo-files[open] .disclosure-icon { transform: rotate(180deg); }
.file-content { padding-top: 16px; }
.file-toolbar { align-items: end; padding-bottom: 12px; }
.file-filter { flex: 1; max-width: 420px; }
.file-list { max-height: 46vh; overflow: auto; border: 1px solid var(--line); border-radius: 9px; }
.file-list th { position: sticky; top: 0; }
.file-list code { font-size: 12px; white-space: normal; overflow-wrap: anywhere; }
.file-list table { box-shadow: none; border: 0; }
.file-size { text-align: right !important; white-space: nowrap; width: 90px; }
.file-check { width: 34px; padding-right: 0 !important; }
.file-selection { margin-top: 14px; }
.file-error { padding: 12px; color: var(--danger); background: #fff3f3; border-radius: 8px; }
@media (max-width: 600px) { .file-summary { display: none; } }
</style>
