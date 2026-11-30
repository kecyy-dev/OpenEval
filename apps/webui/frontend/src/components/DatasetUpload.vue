<template>
  <form class="stack upload-form" @submit.prevent="upload" @dragover.prevent @drop.prevent="dropFile">
    <p class="muted">支持 UTF-8 编码的 JSON / JSONL，单文件不超过 100 MB。保留原始内容，同名文件不会覆盖。</p>
    <input ref="fileInput" hidden type="file" accept=".json,.jsonl" :disabled="uploading" @change="chooseFile" />
    <button type="button" autofocus class="drop-zone" :class="{dragging:dragDepth > 0}" :disabled="uploading" @click="fileInput?.click()" @dragenter.prevent="dragDepth++" @dragleave.prevent="dragDepth=Math.max(0,dragDepth-1)" @dragover.prevent="dragOver" aria-label="拖放文件或点击选择文件">
      <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M12 16V3m-5 5 5-5 5 5M4 15v5a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5" /></svg>
      <strong>{{ dragDepth > 0 ? '松开即可选择文件' : '将文件拖到这里，或点击选择文件' }}</strong>
      <span>JSON / JSONL · 一次上传一个文件</span>
    </button>
    <div v-if="file" class="selected-file"><div><strong>{{ file.name }}</strong><span class="muted">{{ size(file.size) }}</span></div><button type="button" :disabled="uploading" @click="clearFile">移除文件</button></div>
    <label v-if="file">保存文件名<input v-model="filename" :disabled="uploading" required /><span class="muted">可在上传前修改文件名。</span></label>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div v-if="uploading" class="stack"><progress :value="progress" max="100" aria-label="上传进度" /><p class="muted" role="status">{{ progress < 100 ? `上传中 ${progress}%` : '正在校验并保存…' }}</p></div>
    <div class="upload-footer"><button type="button" :disabled="uploading" @click="emit('close')">取消</button><button class="primary" :disabled="!file || uploading">{{ uploading ? '上传中…' : '上传' }}</button></div>
  </form>
</template>
<script setup lang="ts">
import {ref} from 'vue';
import {datasetFileApi,errorText} from '../api';
const emit=defineEmits<{uploaded:[filename:string];busy:[value:boolean];close:[]}>();
const fileInput=ref<HTMLInputElement|null>(null), file=ref<File|null>(null), filename=ref(''), error=ref(''), uploading=ref(false), progress=ref(0), dragDepth=ref(0);
function size(bytes:number) { return bytes >= 1024*1024 ? `${(bytes/1024/1024).toFixed(1)} MB` : `${(bytes/1024).toFixed(1)} KB`; }
function clearFile() { file.value=null; filename.value=''; error.value=''; if(fileInput.value) fileInput.value.value=''; }
function selectFiles(files:ArrayLike<File>|null|undefined) {
  if(uploading.value || !files?.length) return;
  clearFile();
  if(files.length !== 1) { error.value='一次请选择一个文件。'; return; }
  const selected=files[0];
  if(!/\.jsonl?$/i.test(selected.name)) { error.value='请选择 JSON 或 JSONL 文件。'; return; }
  if(selected.size > 100*1024*1024) { error.value='文件超过 100 MB，请先拆分。'; return; }
  file.value=selected; filename.value=selected.name;
}
function chooseFile(event:Event) {
  const input=event.target as HTMLInputElement;
  selectFiles(Array.from(input.files || []));
  input.value='';
}
function dragOver(event:DragEvent) { if(event.dataTransfer) event.dataTransfer.dropEffect=uploading.value ? 'none' : 'copy'; }
function dropFile(event:DragEvent) { dragDepth.value=0; selectFiles(event.dataTransfer?.files); }
async function upload() {
  if(!file.value || uploading.value) return;
  error.value='';
  if(!/\.jsonl?$/i.test(filename.value)) { error.value='文件名必须以 .json 或 .jsonl 结尾。'; return; }
  uploading.value=true; progress.value=0; emit('busy',true);
  try { const res=await datasetFileApi.upload(file.value,filename.value,p => progress.value=p); emit('uploaded',res.data.file); }
  catch(e) { error.value=errorText(e); }
  finally { uploading.value=false; emit('busy',false); }
}
</script>
<style scoped>
.upload-form > p {margin:0;}
.main-content .workflow .drop-zone {display:flex;flex-direction:column;gap:14px;min-height:200px;padding:24px;border:1.5px dashed #c6d3ec;border-radius:12px;background:#f8faff;white-space:normal;text-align:center;color:#6783b7;}
.drop-zone strong {font-size:14px;font-weight:550;}.drop-zone span {font-size:12px;color:#8a98ad;}
.main-content .workflow .drop-zone.dragging {background:#edf3ff;border-color:var(--accent);box-shadow:0 0 0 3px #365edc0b;}
.selected-file {display:flex;align-items:center;justify-content:space-between;gap:14px;padding:14px;border:1px solid var(--line);border-radius:9px;}
.selected-file > div {display:grid;gap:5px;min-width:0;}.selected-file strong {font-size:13px;overflow-wrap:anywhere;}.selected-file button {flex-shrink:0;}
.upload-footer {display:flex;justify-content:flex-end;gap:10px;padding-top:16px;border-top:1px solid var(--line);}
</style>
