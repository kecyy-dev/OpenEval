<template>
  <div class="workflow mapping-page" @dragover="updateDrag">
    <header class="page-heading"><div><p class="eyebrow">数据加工</p><h1>数据映射</h1><p class="intro">仅检索数据集下载目录中的 JSON / JSONL，再逐个创建需要的新字段。</p></div><router-link class="button" to="/datasets">查看数据集 →</router-link></header>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <section class="panel stack">
      <div class="row between"><h2>1. 选择数据集</h2><span v-if="analysis?.count" class="badge">{{ analysis.count }} 条记录 · {{ analysis.fields.length }} 个原字段</span></div>
      <form class="row source-search" @submit.prevent="scan"><label class="grow">检索文件<input v-model="query" placeholder="按文件名搜索 JSON / JSONL" /></label><button :disabled="scanning || analyzing">{{ scanning ? '检索中…' : '检索' }}</button></form>
      <label>源数据集<select v-model="selectedKey" :disabled="scanning || analyzing" @change="selectFile"><option value="">请选择文件（{{ files.length }} 个）</option><option v-for="(file,index) in files" :key="`${file.root}:${file.file}`" :value="String(index)">{{ file.file }}</option></select></label>
      <label v-if="analysis?.containers.length">记录数组<select v-model="recordPath" :disabled="analyzing" @change="analyze"><option value="">请选择记录所在的数组</option><option v-for="path in analysis.containers" :key="path" :value="path">{{ path }}</option></select></label>
      <p v-if="analyzing" class="muted" role="status">正在检查数据…</p>
      <p v-if="truncated" class="warning">只列出前 500 个文件，可输入更具体的文件名。</p>
      <button v-if="analysis?.count" @click="sourceInfoOpen=true">查看原字段与数据示例</button>
    </section>
    <section v-if="analysis?.count" class="panel stack">
      <div class="row between"><div><h2>2. 创建字段</h2><p class="muted">每个字段选择一条规则，输出顺序与下面的字段顺序一致。</p></div><div class="row"><button :disabled="submitting || analyzing" @click="importFields">导入原有字段</button><button class="primary" :disabled="submitting || analyzing || rules.length >= 100" @click="addField">＋ 创建字段</button></div></div>
      <p v-if="importNotice" class="muted" role="status">{{ importNotice }}</p>
      <div v-if="!rules.length" class="field-empty"><h3>你希望新数据集包含哪些字段？</h3><p>点击“导入原有字段”保留原字段，或点击“创建字段”添加自定义字段。</p></div>
      <div v-if="rules.length" class="table-scroll field-summary-table"><table><thead><tr><th>字段</th><th>匹配规则</th><th>操作</th><th>排序</th></tr></thead><tbody><tr v-for="(rule,index) in rules" :key="rule.uid" :class="{'is-dragging':dragIndex===index,'drop-before':dragTarget===index && dragIndex!==null && dragIndex>index,'drop-after':dragTarget===index && dragIndex!==null && dragIndex<index}" @dragover.prevent="dragOver($event,index)" @drop.prevent="dropField(index)"><td><strong>{{ rule.target || '未命名字段' }}</strong><small v-if="!rule.target.trim()" class="muted"> · 待配置</small></td><td class="muted">{{ ruleSummary(rule) }}</td><td><div class="row"><button type="button" @click="editField(rule)">编辑字段 {{ index+1 }}</button><button type="button" :aria-label="`删除字段 ${index+1}`" :disabled="submitting" @click="rules.splice(index,1)">移除</button></div></td><td><button type="button" draggable="true" class="drag-handle" :aria-label="`拖动字段 ${index+1}，上下方向键调整顺序`" @dragstart="startDrag($event,index)" @dragend="endDrag" @keydown.up.prevent="moveField(index,index-1)" @keydown.down.prevent="moveField(index,index+1)">⠿</button></td></tr></tbody></table></div>
      <div v-if="rules.length" class="build-footer stack"><label>新数据集名称<input v-model="datasetId" placeholder="例如 finance-fields-v1" /><span class="muted">保存为新文件，不覆盖原数据或同名数据集。</span></label><label>保存格式<select v-model="outputFormat"><option value="jsonl">JSONL（逐行记录）</option><option value="json">JSON（记录数组）</option></select></label><div class="row"><button :disabled="!ready || previewing || submitting" @click="preview">{{ previewing ? '检查中…' : '预览生成结果' }}</button><button class="primary" :disabled="!previewResult?.can_build || submitting || previewing" @click="build">{{ submitting ? '提交中…' : '构建新数据集' }}</button></div></div>
    </section>
    <DatasetDialog v-if="editingFields.length && analysis" title="配置字段" compact @close="cancelField">      <article v-for="{rule,index} in editingFields" :key="rule.uid" class="field-editor stack">
        <p v-if="fieldError" class="error" role="alert">{{ fieldError }}</p>
        <div class="fields"><label>字段名称 {{ index + 1 }}<input v-model="rule.target" placeholder="例如 id、question、split" /></label><label>匹配规则 {{ index + 1 }}<select v-model="rule.kind"><option value="field">从原数据中取字段</option><option value="sequence">统一前缀 + 递增数字</option><option value="constant">统一固定值</option><option value="affix">原字段 + 前缀 / 后缀</option></select></label></div>
        <template v-if="rule.kind === 'sequence'"><div class="fields sequence-fields"><label>编号前缀 {{ index + 1 }}<input v-model="rule.prefix" placeholder="例如 sample_" /></label><label>起始数字 {{ index + 1 }}<input v-model.number="rule.start" type="number" min="0" /></label><label>递增步长 {{ index + 1 }}<input v-model.number="rule.step" type="number" min="1" /></label><label>编号后缀 {{ index + 1 }}<input v-model="rule.suffix" placeholder="可留空" /></label><label>数字位数 {{ index + 1 }}<input v-model.number="rule.width" type="number" min="0" max="20" placeholder="0 不补零" /></label></div><p class="rule-example">示例：{{ sequenceExample(rule,0) }}、{{ sequenceExample(rule,1) }}、{{ sequenceExample(rule,2) }}</p></template>
        <template v-else-if="rule.kind === 'constant'"><div class="fields"><label>固定值类型 {{ index + 1 }}<select v-model="rule.valueType"><option value="text">文本</option><option value="json">JSON 值（数字、布尔值、对象等）</option></select></label><label>固定值 {{ index + 1 }}<input v-model="rule.valueText" :placeholder="rule.valueType === 'json' ? '例如 1、true、null' : '例如 train'" /></label></div><p class="muted">每条数据的此字段都使用同一个值。</p></template>
        <template v-else><label>原字段 {{ index + 1 }}<select v-model="rule.source"><option value="">请选择原数据中的字段</option><option v-for="field in analysis.fields" :key="field.path" :value="field.path">{{ fieldLabel(field.path) }}{{ field.missing ? `（缺失 ${field.missing} 条）` : '' }}</option></select></label><div v-if="rule.kind === 'affix'" class="fields"><label>文本前缀 {{ index + 1 }}<textarea v-model="rule.prefix" rows="2" placeholder="例如 请回答以下问题：" /></label><label>文本后缀 {{ index + 1 }}<textarea v-model="rule.suffix" rows="2" placeholder="例如 只输出答案。" /></label></div><details><summary>取值格式（可选）</summary><div class="fields"><label>转换方式 {{ index + 1 }}<select v-model="rule.transform"><option value="copy">保持原值</option><option value="text">转为文本</option><option value="json">转为 JSON 文本</option><option value="join">数组拼接</option></select></label><label v-if="rule.transform === 'join'">拼接分隔符 {{ index + 1 }}<input v-model="rule.separator" placeholder="默认换行" /></label></div></details></template>
      </article>
<template #footer><button class="primary" @click="confirmField">完成设置</button></template></DatasetDialog>
    <DatasetDialog v-if="previewDialogOpen && previewResult" title="生成结果预览" @close="previewDialogOpen=false">    <div class="stack"><div class="row between"><span class="badge">{{ previewResult.valid }} / {{ previewResult.total }} 条通过</span></div><p v-if="previewResult.can_build" class="complete">所有记录均可按当前规则生成。</p><p v-else class="warning">存在字段缺失或不兼容的记录，请调整规则后重新预览。</p><p v-if="previewResult.can_build && !previewResult.evaluation_ready" class="muted">当前输出为通用数据集。如果需要直接用于评测，可创建 question（输入）和 reference（参考答案）字段。</p><p v-else-if="previewResult.evaluation_ready" class="muted">当前字段已满足评测输入与参考答案要求。</p><p v-for="issue in previewResult.errors" :key="issue.row" class="warning">第 {{ issue.row }} 条：{{ issue.message }}</p><pre>{{ JSON.stringify(previewResult.samples,null,2) }}</pre></div></DatasetDialog>
    <DatasetDialog v-if="sourceInfoOpen && analysis" title="原字段与数据示例" @close="sourceInfoOpen=false"><div class="source-details stack"><div class="source-tabs" role="tablist" aria-label="原始数据内容"><button id="source-fields-tab" role="tab" :aria-selected="sourceInfoTab==='fields'" aria-controls="source-fields" @click="sourceInfoTab='fields'">原字段</button><button id="source-samples-tab" role="tab" :aria-selected="sourceInfoTab==='samples'" aria-controls="source-samples" @click="sourceInfoTab='samples'">数据示例</button></div><div v-if="sourceInfoTab==='fields'" id="source-fields" role="tabpanel" aria-labelledby="source-fields-tab" class="table-scroll"><table><thead><tr><th>原字段</th><th>类型</th><th>缺失</th><th>空值</th></tr></thead><tbody><tr v-for="field in analysis.fields" :key="field.path"><td>{{ fieldLabel(field.path) }}</td><td>{{ field.types.join(' / ') }}</td><td>{{ field.missing }}</td><td>{{ field.empty }}</td></tr></tbody></table></div><pre v-else id="source-samples" role="tabpanel" aria-labelledby="source-samples-tab">{{ JSON.stringify(analysis.samples, null, 2) }}</pre></div></DatasetDialog>
    <Teleport to="body"><div v-if="dragIndex!==null && rules[dragIndex]" class="field-drag-preview" :style="{left:`${dragPoint.x}px`,top:`${dragPoint.y}px`}" aria-hidden="true"><span class="drag-preview-grip">⠿</span><div><strong>{{rules[dragIndex].target || '未命名字段'}}</strong><small>{{ruleSummary(rules[dragIndex])}}</small></div></div></Teleport>
  </div>
</template>
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { dataMappingApi, jobApi, errorText, type MappingFile, type MappingAnalysis, type MappingPreview, type MappingRule, type MappingPayload } from '../api';
import DatasetDialog from '../components/DatasetDialog.vue';
import {readDraft,writeDraft} from '../utils/sessionDraft';
const editingFieldUid=ref<number|null>(null),previewDialogOpen=ref(false);
const fieldDraft=ref<BuilderRule|null>(null),fieldError=ref(''),dragIndex=ref<number|null>(null),dragTarget=ref<number|null>(null),dragPoint=ref({x:0,y:0});
const editingFields=computed(()=>fieldDraft.value?[{rule:fieldDraft.value,index:rules.value.some(rule=>rule.uid===editingFieldUid.value)?rules.value.findIndex(rule=>rule.uid===editingFieldUid.value):rules.value.length}]:[]);
const sourceInfoOpen=ref(false), sourceInfoTab=ref<'fields'|'samples'>('fields');
interface BuilderRule extends MappingRule { uid:number; kind:'field'|'sequence'|'constant'|'affix'; valueText:string; valueType:'text'|'json'; }
const router=useRouter(), route=useRoute();
const files=ref<MappingFile[]>([]), truncated=ref(false), query=ref(''), selectedKey=ref(''), recordPath=ref(''), datasetId=ref(''),outputFormat=ref<'json'|'jsonl'>('jsonl'), error=ref('');
const scanning=ref(false), analyzing=ref(false), previewing=ref(false), submitting=ref(false);
const analysis=ref<MappingAnalysis|null>(null), previewResult=ref<MappingPreview|null>(null), rules=ref<BuilderRule[]>([]);
const importNotice=ref('');
const selected=computed(() => selectedKey.value === '' ? undefined : files.value[Number(selectedKey.value)]);
const ready=computed(() => !!analysis.value?.count && !!datasetId.value.trim() && rules.value.length > 0 && rules.value.every(rule => rule.target.trim() && (['sequence','constant'].includes(rule.kind) || rule.source)));
let revision=0, uid=0;
watch([rules,datasetId,recordPath,outputFormat], () => { revision++; previewResult.value=null; }, {deep:true,flush:'sync'});
function ruleSummary(rule:BuilderRule){if(rule.kind==='sequence')return `递增编号 · ${sequenceExample(rule,0)}`;if(rule.kind==='constant')return `固定值 · ${rule.valueText || '空值'}`;return `${rule.kind==='affix'?'增加前后缀':'原字段'} · ${rule.source?fieldLabel(rule.source):'待选择'}`;}
function fieldLabel(path:string) { return path.slice(1).split('/').map(key => key.replace(/~1/g,'/').replace(/~0/g,'~')).join(' › '); }
function sequenceExample(rule:BuilderRule,index:number) { return `${rule.prefix || ''}${String(Number(rule.start || 0) + index * Number(rule.step || 1)).padStart(Number(rule.width || 0),'0')}${rule.suffix || ''}`; }
function createField(target='',source=''):BuilderRule {
  return {uid:++uid,target,source,kind:'field',transform:'copy',separator:'\n',prefix:'',suffix:'',start:1,step:1,width:0,valueText:'',valueType:'text'};
}
async function addField() {
  if(rules.value.length >= 100) return;
  const rule=createField();fieldDraft.value=rule;editingFieldUid.value=rule.uid;fieldError.value='';
  await nextTick(); document.querySelector<HTMLInputElement>(`.field-editor input`)?.focus();
}
function editField(rule:BuilderRule){fieldDraft.value=JSON.parse(JSON.stringify(rule));editingFieldUid.value=rule.uid;fieldError.value='';}
function cancelField(){fieldDraft.value=null;editingFieldUid.value=null;fieldError.value='';}
function confirmField(){const rule=fieldDraft.value;if(!rule)return;fieldError.value='';
 if(!rule.target.trim() || (!['sequence','constant'].includes(rule.kind) && !rule.source)){fieldError.value='请填写字段名称并选择原字段。';return;}
 if(rules.value.some(item=>item.uid!==rule.uid && item.target.trim()===rule.target.trim())){fieldError.value='字段名称已存在。';return;}
 if(rule.kind==='constant' && rule.valueType==='json'){try{JSON.parse(rule.valueText);}catch{fieldError.value='请输入有效的 JSON 值。';return;}}
 if(rule.kind==='sequence' && (!Number.isInteger(Number(rule.start)) || Number(rule.start)<0 || !Number.isInteger(Number(rule.step)) || Number(rule.step)<1)){fieldError.value='起始数字须为非负整数，步长须为正整数。';return;}
 const index=rules.value.findIndex(item=>item.uid===rule.uid);if(index<0)rules.value.push(rule);else rules.value[index]=rule;cancelField();}
function moveField(from:number,to:number){if(to<0 || to>=rules.value.length || from===to)return;const [rule]=rules.value.splice(from,1);rules.value.splice(to,0,rule);}
function updateDrag(event:DragEvent){if(dragIndex.value===null)return;if(event.type==='dragover')event.preventDefault();dragPoint.value={x:Math.max(8,Math.min(event.clientX+16,window.innerWidth-296)),y:Math.max(8,Math.min(event.clientY+16,window.innerHeight-90))};}
function startDrag(event:DragEvent,index:number){if(submitting.value || analyzing.value){event.preventDefault();return;}dragIndex.value=index;dragTarget.value=null;updateDrag(event);if(event.dataTransfer){event.dataTransfer.effectAllowed='move';event.dataTransfer.setData('text/plain',rules.value[index].target);const image=document.createElement('canvas');image.width=1;image.height=1;event.dataTransfer.setDragImage(image,0,0);}}
function dragOver(event:DragEvent,index:number){if(dragIndex.value===null)return;updateDrag(event);dragTarget.value=index;if(event.dataTransfer)event.dataTransfer.dropEffect='move';}
function endDrag(){dragIndex.value=null;dragTarget.value=null;}
function dropField(index:number){if(dragIndex.value!==null)moveField(dragIndex.value,index);endDrag();}
onBeforeUnmount(endDrag);
function importFields() {
  if(!analysis.value || analyzing.value || submitting.value) return;
  error.value=''; importNotice.value='';
  // 顶层对象整体复制，避免把嵌套子字段同时展开成重复的平级字段。
  const fields=analysis.value.fields.filter(field => !field.path.slice(1).includes('/'));
  const existing=new Set(rules.value.map(rule => rule.target.trim()));
  const additions:BuilderRule[]=[];
  const invalid:string[]=[];
  let skipped=0;
  for(const field of fields) {
    const name=field.path.slice(1).replace(/~1/g,'/').replace(/~0/g,'~');
    if(!name.trim() || name!==name.trim() || name.length>100 || /[\x00-\x1f]/.test(name)) { invalid.push(name || '空字段名'); continue; }
    if(existing.has(name)) { skipped++; continue; }
    additions.push(createField(name,field.path)); existing.add(name);
  }
  if(rules.value.length + additions.length > 100) { error.value='创建字段最多支持 100 个，当前导入会超出上限，请先减少已有字段。'; return; }
  rules.value.push(...additions);
  importNotice.value=`已导入 ${additions.length} 个原字段，嵌套内容保留在原字段内。${skipped ? `已跳过 ${skipped} 个同名字段，保留现有规则。` : ''}`;
  if(invalid.length) error.value=`以下原字段名称不符合新字段命名要求，未导入：${invalid.map(name => JSON.stringify(name)).join('、')}`;
}
function payload():MappingPayload {
  if(!selected.value || !analysis.value) throw Error('请选择数据集');
  const outputRules:MappingRule[]=rules.value.map(rule => {
    let value:unknown=rule.valueText;
    if(rule.kind === 'constant' && rule.valueType === 'json') { try { value=JSON.parse(rule.valueText); } catch { throw Error(`字段 ${rule.target || '未命名'} 的固定值不是有效 JSON`); } }
    return {target:rule.target.trim(),source:rule.source,kind:rule.kind,transform:rule.transform,separator:rule.separator,prefix:rule.prefix,suffix:rule.suffix,start:rule.start,step:rule.step,width:rule.width,value};
  });
  if(new Set(outputRules.map(rule => rule.target)).size !== outputRules.length) throw Error('字段名称不能重复');
  return {root:selected.value.root,file:selected.value.file,record_path:recordPath.value,fingerprint:analysis.value.fingerprint,rules:outputRules,dataset_id:datasetId.value.trim(),output_format:outputFormat.value};
}
async function scan() {
  scanning.value=true; error.value=''; importNotice.value=''; selectedKey.value=''; analysis.value=null; previewResult.value=null; rules.value=[]; revision++;
  try { const res=await dataMappingApi.files(query.value); if(res.data.error) throw Error(res.data.error); files.value=res.data.files;  truncated.value=res.data.truncated; }
  catch(e) { error.value=errorText(e); } finally { scanning.value=false; }
}
async function selectFile() {
  recordPath.value=''; analysis.value=null; previewResult.value=null; rules.value=[]; importNotice.value=''; revision++;
  datasetId.value=selected.value ? selected.value.file.split('/').pop()!.replace(/\.jsonl?$/i,'').replace(/[^A-Za-z0-9_-]/g,'-')+'-fields' : '';
  if(selected.value) await analyze();
}
async function analyze() {
  if(!selected.value) return; analyzing.value=true; error.value=''; importNotice.value=''; previewResult.value=null; rules.value=[]; const version=++revision;
  try { const res=await dataMappingApi.analyze({root:selected.value.root,file:selected.value.file,record_path:recordPath.value}); if(version !== revision) return; if(res.data.error) throw Error(res.data.error); analysis.value=res.data; }
  catch(e) { error.value=errorText(e); analysis.value=null; } finally { analyzing.value=false; }
}
async function preview() {
  previewing.value=true; error.value=''; previewResult.value=null; const version=revision;
  try { const res=await dataMappingApi.preview(payload()); if(version !== revision) return; if(res.data.error) throw Error(typeof res.data.error === 'string' ? res.data.error : JSON.stringify(res.data.error)); previewResult.value=res.data;previewDialogOpen.value=true; }
  catch(e) { error.value=errorText(e); } finally { previewing.value=false; }
}
async function build() {
  if(!previewResult.value?.can_build || submitting.value) return; submitting.value=true; error.value='';
  try { const res=await jobApi.submit('data_mapping',payload(),`构建数据集 ${datasetId.value.trim()}`); await router.push(`/tasks/${res.data.id}`); }
  catch(e) { error.value=errorText(e); } finally { submitting.value=false; }
}
watch([query,selectedKey,recordPath,datasetId,rules,sourceInfoTab,outputFormat],()=>writeDraft('data-mapping',{query:query.value,file:selected.value?.file,root:selected.value?.root,recordPath:recordPath.value,datasetId:datasetId.value,rules:rules.value,sourceInfoTab:sourceInfoTab.value,outputFormat:outputFormat.value}),{deep:true});
onMounted(async () => {
  const draft=readDraft<{query:string;file:string;root:number;recordPath:string;datasetId:string;rules:BuilderRule[];outputFormat?:'json'|'jsonl';sourceInfoTab:'fields'|'samples'}>('data-mapping');
  if(draft && !route.query.file) {
    query.value=draft.query || ''; await scan();
    const index=files.value.findIndex(file=>file.file===draft.file && file.root===draft.root);
    if(index>=0) {selectedKey.value=String(index);recordPath.value=draft.recordPath || '';await analyze();
      if(analysis.value?.count) {datasetId.value=draft.datasetId || '';outputFormat.value=draft.outputFormat==='json'?'json':'jsonl';rules.value=Array.isArray(draft.rules)?draft.rules:[];uid=Math.max(0,...rules.value.map(rule=>rule.uid));sourceInfoTab.value=draft.sourceInfoTab==='samples'?'samples':'fields';}}
    return;
  }
  await scan(); if(typeof route.query.file === 'string') { const index=files.value.findIndex(file => file.file === route.query.file && file.root === Number(route.query.root || 0)); if(index >= 0) { selectedKey.value=String(index); await selectFile(); } } });
</script>
<style scoped>
.field-drag-preview{position:fixed;z-index:20000;pointer-events:none;display:flex;align-items:center;gap:12px;width:280px;max-width:calc(100vw - 16px);padding:14px 16px;border:1px solid #a8bce9;border-radius:10px;background:rgba(244,248,255,.82);opacity:.8;backdrop-filter:blur(10px);filter:blur(.35px);box-shadow:0 12px 32px #304a8430;transform:rotate(-1deg);color:#3a537f;}.field-drag-preview strong{display:block;font-size:13px;overflow-wrap:anywhere;}.field-drag-preview small{display:block;margin-top:5px;font-size:11px;max-height:32px;overflow:hidden;}.drag-preview-grip{font-size:24px;color:#7f93ba;}.field-summary-table tr.is-dragging{opacity:.32;filter:blur(.7px);}.field-summary-table tr.drop-before>td{border-top:2px solid #5578cf!important;background:#eff4ff;}.field-summary-table tr.drop-after>td{border-bottom:2px solid #5578cf!important;background:#eff4ff;}

.drag-handle{cursor:grab;font-size:20px!important;padding:4px 10px!important;}.drag-handle:active{cursor:grabbing;}
.mapping-page { max-width:1080px; }
.field-summary-table {max-height:420px;overflow:auto;}.field-summary-table th{position:sticky;top:0;z-index:1;}
.source-search { align-items:end; }
.mapping-page section>button{justify-self:start;}
.grow { flex:1; min-width:200px; }
.source-details { margin-top:16px; }
.source-tabs {display:flex;gap:8px;border-bottom:1px solid var(--line);padding-bottom:12px;}
.source-tabs [aria-selected="true"] {color:var(--accent);background:#eef2ff;border-color:var(--accent);}
.source-details .table-scroll { max-height:55vh; }
.source-details pre { max-height:55vh; overflow:auto; }
.field-empty { padding:32px 20px; text-align:center; border:1px dashed #dce4f0; border-radius:10px; background:#fbfcff; }
.field-empty h3 { margin:0 0 8px; font-size:14px; color:#62738b; }
.field-empty p { margin:0; color:var(--muted); font-size:12px; }
.field-editor { padding:20px; border:1px solid var(--line); border-radius:10px; background:#fcfdff; }
.field-index { color:var(--muted); font-size:12px; }
.field-card .sequence-fields { grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); }
.rule-example { margin:0; padding:10px 14px; border-radius:7px; font-size:12px; color:#5d74a7; background:#eef3ff; overflow-wrap:anywhere; }
.build-footer { padding-top:20px; border-top:1px solid var(--line); }
.complete { color:#3a8764; font-size:13px; margin:0; }
.mapping-page pre { max-height:500px; overflow:auto; }
</style>
