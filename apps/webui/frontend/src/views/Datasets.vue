<template>
  <div class="workflow">
    <header class="page-heading"><div><p class="eyebrow">本地数据</p><h1>数据集</h1><p class="intro">上传与下载 JSON / JSONL，预览数据并检查字段是否完整。</p></div><div class="page-actions"><button v-if="authState.local_browser" :disabled="openingDirectory || !directory" @click="openDirectory">打开本地数据目录</button><button class="primary" @click="uploadOpen=true">上传数据</button></div></header>
    <p v-if="uploadSuccess" class="upload-success" role="status">{{ uploadSuccess }}</p>
    <section class="panel stack">
      <div class="row between"><h2>本地数据文件</h2><button :disabled="loading" @click="load">{{ loading ? '读取中…' : '刷新' }}</button></div>
      <p v-if="directory" class="muted">数据目录：<code>{{ directory }}</code></p>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div v-if="files.length" class="table-scroll"><table><thead><tr><th>文件</th><th>样本数</th><th>大小</th><th>操作</th></tr></thead><tbody><tr v-for="file in files" :key="file.file"><td>{{ file.file }}</td><td>{{ standard(file.file)?.sample_count ?? '待预览' }}</td><td>{{ (file.size_bytes / 1024).toFixed(1) }} KB</td><td><div class="row dataset-actions"><button @click="previewSource = {root:0,file:file.file,record_path:''}; checkSource = null">预览数据</button><button @click="checkSource = {root:0,file:file.file,record_path:''}; previewSource = null">检查字段</button><a class="button" :href="datasetFileApi.downloadUrl(file.file)" :download="file.file.split('/').pop()">下载原文件</a></div></td></tr></tbody></table></div>
      <p v-else-if="!loading && !error" class="muted">暂无 JSON 或 JSONL 文件，可先下载数据集。</p>
      
    </section>
    <DatasetDialog v-if="uploadOpen" title="上传数据" compact :busy="uploading" @close="uploadOpen=false"><DatasetUpload @close="uploadOpen=false" @busy="uploading=$event" @uploaded="uploaded" /></DatasetDialog>
    <DatasetDialog v-if="previewSource" title="数据预览" @close="previewSource=null"><DatasetPreview :source="previewSource" /></DatasetDialog>
    <DatasetDialog v-if="checkSource" title="字段完整性检查" @close="checkSource=null"><DatasetCheck :source="checkSource" /></DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import {authState} from '../auth';
import { ref, onMounted } from 'vue';
import { evaluatorApi, datasetFileApi, errorText, type DatasetInfo, type MappingFile, type MappingSource } from '../api';
import DatasetPreview from '../components/DatasetPreview.vue';
import DatasetCheck from '../components/DatasetCheck.vue';
import DatasetDialog from '../components/DatasetDialog.vue';
import DatasetUpload from '../components/DatasetUpload.vue';
const openingDirectory=ref(false);
async function openDirectory(){openingDirectory.value=true;error.value='';try{await datasetFileApi.openDirectory();uploadSuccess.value='已打开本地数据目录';}catch(e){error.value=errorText(e);}finally{openingDirectory.value=false;}}
const datasets = ref<DatasetInfo[]>([]), files = ref<MappingFile[]>([]), directory = ref(''), error = ref(''), loading = ref(false);
const previewSource = ref<MappingSource | null>(null);
const checkSource = ref<MappingSource | null>(null), uploadOpen = ref(false), uploading = ref(false), uploadSuccess = ref('');
async function uploaded(filename:string) { uploading.value=false; uploadOpen.value=false; uploadSuccess.value=`已上传 ${filename}，可预览或检查字段。`; await load(); }
function standard(file:string) { return datasets.value.find(dataset => `${dataset.id}.jsonl` === file); }
async function load() {
  loading.value = true; error.value = '';
  try {
    const res = await evaluatorApi.datasets();
    if (res.data.error) throw Error(res.data.error);
    datasets.value = res.data.datasets; directory.value = res.data.dataset_dir;
    files.value = res.data.local_files || res.data.datasets.map(dataset => ({root:0,file:`${dataset.id}.jsonl`,size_bytes:dataset.size_bytes}));
  } catch(e) { error.value = errorText(e); }
  finally { loading.value = false; }
}
onMounted(load);
</script>
<style scoped>
.upload-success {font-size:13px;color:#32805d;margin:0;}
.dataset-actions {min-width:230px;gap:8px;}.dataset-actions > a:last-child {font-size:12px;}
.table-scroll td:first-child {min-width:170px;max-width:260px;overflow-wrap:anywhere;}
</style>
