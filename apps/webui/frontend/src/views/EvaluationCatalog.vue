<template>
  <div class="workflow evaluation-catalog">
    <header class="page-heading"><div><p class="eyebrow">评测配置</p><h1>{{ title }}</h1><p class="intro">{{ descriptions[category] }}</p></div><div class="row"><button :disabled="loading" @click="load">刷新</button><button class="primary" @click="open()">＋ {{ createLabel }}</button></div></header>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="notice" class="success" role="status">{{ notice }}</p>

    <section class="panel stack"><div class="row between"><h2>{{ title }}列表</h2><span class="muted">{{ rows.length }} 项</span></div><p v-if="loading" class="muted">正在读取…</p>
      <label v-if="category==='metrics'">搜索指标<input v-model="metricQuery" placeholder="搜索指标名称或说明" type="search" /></label><article v-for="item in rows" :key="item.id" class="catalog-row"><div class="catalog-description"><strong>{{ item.name }}</strong><p v-if="item.description" class="muted">{{ item.description }}</p></div><small v-if="category!=='metrics'" class="muted catalog-summary">{{ detail(item) }}</small><span v-if="category==='metrics'" class="badge neutral">v{{item.version}}</span><button @click="open(item)">{{ category==='definitions' && !item.dataset_id ? '关联数据集' : '编辑' }}</button><button v-if="category==='classes'" @click="copyClass(item)">复制</button></article>
      <p v-if="!loading && !rows.length" class="muted">尚未创建{{ title }}，点击上方按钮开始。</p>
    </section>
    <DatasetDialog v-if="opened" :title="`${editing ? '编辑' : '创建'}${title}`" :compact="category==='definitions'" :busy="busy" @close="opened=false">
      <form class="stack catalog-editor" @submit.prevent="save">
        <label>{{ category==='metrics' ? '指标标识（英文字母、数字、下划线）' : '名称' }}<input v-model="form.name" required maxlength="100" :disabled="busy || (category==='metrics' && !!editing)" /></label>
        <label>说明<input v-model="form.description" maxlength="2000" :disabled="busy" /></label>
        <template v-if="category==='metrics'">

          <p class="muted">指标统一使用 Python 脚本。score(prediction, reference, sample) 返回数值；SCOPE 声明 sample 或 corpus，MIN_SCORE / MAX_SCORE 声明分数范围，REQUIRES_EMBEDDINGS 声明是否需要嵌入向量。语料级指标的 prediction 和 reference 为标签数组。</p><details><summary>指标特殊配置声明</summary><p class="muted">在脚本中声明 CONFIG_SCHEMA，创建评测时仅显示已选指标需要的配置，score 通过 sample["metric_config"] 读取。REQUIRES_EMBEDDINGS = True 会显示嵌入模型选择。</p><pre>CONFIG_SCHEMA = {
    "threshold": {"type": "number", "label": "匹配阈值",
                  "default": 0.8, "min": 0, "max": 1, "required": True}
}
# score 中使用 sample["metric_config"]["threshold"]</pre></details>
          <label>Python 脚本<textarea v-model="form.code" class="code-editor" rows="10" required :disabled="busy" spellcheck="false"></textarea></label>
          <label>导入 .py 文件<input type="file" accept=".py,text/x-python" :disabled="busy" @change="importScript" /></label>
          <p class="script-note">修改或新建的脚本在本机子进程执行，评分限时 3 秒；默认脚本使用已校验源码。模型 API Key 不传入脚本。</p>
          <div class="fields"><label>测试预测<input v-model="prediction" :disabled="busy" /></label><label>测试参考答案<input v-model="reference" :disabled="busy" /></label></div>
          <label>测试样本 JSON<textarea v-model="testSample" rows="3" :disabled="busy"></textarea></label><div class="row"><button type="button" :disabled="busy || !form.name || !form.code" @click="testMetric">测试指标</button><span v-if="testScore!==null" role="status">测试得分：{{ testScore }}</span></div>
        </template>
        <template v-if="category==='classes'">
          <label>评分口径<select v-model="form.scoring_protocol" :disabled="busy"><option value="openeval-v1">通用口径（自定义指标组合）</option><option v-if="form.kind.startsWith('profile:mapfin_')" value="mapfinben-v1">MapFinBen 原版口径</option></select></label>
          <fieldset class="metric-selector"><legend>关联评测指标</legend><TagPicker v-model="form.metrics" label="指标" :items="metrics.map(item=>({value:item.name,label:item.name,description:item.description}))" :disabled="busy" /></fieldset>
          <p v-if="form.scoring_protocol==='mapfinben-v1'" class="muted">调整指标或实现后，新评测将使用通用口径并保存所用版本。</p>
          <p class="muted">至少选择一个逐样本指标。自定义指标请先在 <router-link to="/evaluation-metrics">评测指标</router-link> 中创建，任务类不填写指标脚本。</p>
          <label>逐样本得分聚合<select v-model="form.score_aggregation.method" :disabled="busy"><option value="mean">指标平均</option><option value="first">首个指标</option><option value="weighted">按指标权重</option></select></label>
          <fieldset v-if="form.score_aggregation.method==='weighted'" class="metric-selector"><legend>指标权重</legend><label v-for="name in form.metrics.filter((name:string)=>metrics.find(item=>item.name===name)?.scope!=='corpus')" :key="name" class="weight-row"><span>{{ name }}</span><input v-model.number="form.weights[name]" :aria-label="`${name} 权重`" type="number" min="0" step="0.1" required :disabled="busy" /></label><p v-if="form.metrics.some((name:string)=>metrics.find(item=>item.name===name)?.scope==='corpus')" class="muted">语料级指标在任务结束后汇总，不参与逐样本权重。</p></fieldset>
          <label>最大生成长度<input v-model.number="form.max_tokens" type="number" min="1" required :disabled="busy" /></label>
          <label>提示词模板<textarea v-model="form.prompt_template" rows="4" required :disabled="busy"></textarea><small class="muted">须包含 {question}，任务类保存后可被多个数据集复用。</small></label>
        </template>
        <template v-if="category==='definitions'">
          <label>继承任务类<select v-model="form.class_id" required :disabled="busy"><option value="" disabled>请选择任务类</option><option v-for="item in catalog?.classes || []" :key="item.id" :value="item.id">{{ item.name }} · v{{ item.version }}</option></select></label>
          <div v-if="selectedClass" class="inherited"><strong>{{ selectedClass.name }}</strong><p>类型：{{ kindLabel(selectedClass.kind) }}</p><p>继承指标：{{ selectedClass.metrics.join('、') }}</p><p class="muted">提示词、指标、评分方式均继承任务类。修改规则请前往任务类。</p></div>
          <p v-if="form.preset_profile" class="muted">MapFinBen 默认任务：{{ form.preset_profile }}，按对应任务的原版评分口径运行。请选择已导入的对应数据。</p><label>关联数据集<select v-model="form.dataset_id" required :disabled="busy"><option value="" disabled>请选择数据集</option><option v-for="dataset in catalog?.datasets || []" :key="dataset.id" :value="dataset.id">{{ dataset.id }}（{{ dataset.sample_count }} 条）</option></select></label>
          <p v-if="!catalog?.classes.length" class="muted">请先在 <router-link to="/evaluation-classes">任务类</router-link> 中定义任务规则。</p>
        </template>
        <template v-if="category==='suites'">
          <label>综合得分方式<select v-model="form.aggregation" :disabled="busy"><option value="mean">子任务等权平均</option><option value="weighted">子任务加权平均</option></select></label>
          <fieldset class="metric-selector"><legend>包含的评测任务</legend><TagPicker v-model="form.selected" label="评测任务" :items="(catalog?.definitions || []).map(item=>({value:item.id,label:item.name,description:item.dataset_id || '待关联数据集'}))" :disabled="busy" /></fieldset><fieldset v-if="form.aggregation==='weighted'" class="metric-selector"><legend>子任务权重</legend><label v-for="id in form.selected" :key="id" class="weight-row"><span>{{ catalog?.definitions.find(item=>item.id===id)?.name || id }}</span><input v-model.number="form.weights[id]" type="number" min="0.001" step="0.1" required :aria-label="`${id} 权重`" :disabled="busy" /></label></fieldset>
          <p class="muted">综合评测只关联已有评测任务。运行时会展开为独立任务，全部完成后计算综合得分。</p>
        </template>
        <p v-if="dialogError" class="error" role="alert">{{ dialogError }}</p><div class="row between editor-actions"><button type="button" :disabled="busy" @click="discardDraft">取消</button><button class="primary" :disabled="busy">{{ busy ? '处理中…' : '保存' }}</button></div>
      </form>
    </DatasetDialog>
  </div>
</template>
<script setup lang="ts">
import {computed,onBeforeUnmount,onMounted,reactive,ref,watch} from 'vue';
import {evaluationPlanApi,errorText,type EvaluationCatalog,type EvaluationRecord} from '../api';
import DatasetDialog from '../components/DatasetDialog.vue';
import TagPicker from '../components/TagPicker.vue';
import {useSessionDraft} from '../utils/sessionDraft';
type Category='metrics'|'classes'|'definitions'|'suites';
const props=defineProps<{category:Category}>();
const names={metrics:'评测指标',classes:'任务类',definitions:'评测任务',suites:'综合评测'};
const descriptions={metrics:'统一管理可编辑的 Python 评测脚本，供任务类引用。',classes:'定义可复用的任务类型、提示词和指标组合。',definitions:'继承一个任务类并关联数据集，构成可重复运行的评测任务。',suites:'选择已有评测任务构建综合评测，定义子任务权重。'};
const title=computed(()=>names[props.category]), createLabel=computed(()=>`创建${title.value}`);
const catalog=ref<EvaluationCatalog|null>(null), loading=ref(false), error=ref(''), notice=ref(''), opened=ref(false), editing=ref(''), busy=ref(false),dialogError=ref('');
const defaultCode='def score(prediction, reference, sample):\n    return float(prediction.strip() == reference.strip())\n';
const testSample=ref(JSON.stringify({idx:0,question:'测试',metadata:{choices:['A','B'],gold:0},embedding_vectors:[[1,0],[1,0]]}));
const form=reactive<any>({}); const prediction=ref('4'), reference=ref('4'), testScore=ref<number|null>(null);
useSessionDraft(`evaluation-catalog:${props.category}`,{form:computed({get:()=>form,set:value=>Object.assign(form,value)}),opened,editing,prediction,reference,testSample});
let version=0, disposed=false;
const metrics=computed(()=>(catalog.value?.metrics || []).map(row=>({name:row.name,description:row.description || '',scope:row.scope || 'sample'})));
const metricQuery=ref('');
const rows=computed<EvaluationRecord[]>(()=>(catalog.value?.[props.category] || []).filter(row=>props.category!=='metrics' || `${row.name} ${row.description || ''}`.toLowerCase().includes(metricQuery.value.trim().toLowerCase())));
const selectedClass=computed(()=>catalog.value?.classes.find(row=>row.id===form.class_id));
function className(id:string) {return catalog.value?.classes.find(row=>row.id===id)?.name || id;}
function kindLabel(kind:string) {return ({qa:'问答',choice:'选择 / 分类',summarization:'总结 / 摘要'} as Record<string,string>)[kind] || catalog.value?.task_types.find(type=>`profile:${type.id}`===kind)?.label || kind;}
function detail(row:EvaluationRecord) {if(props.category==='classes')return `${row.metrics.length} 个指标`;if(props.category==='definitions')return `${className(row.class_id)} · ${row.dataset_id ? `${row.dataset_id} · ${row.sample_count} 条` : '待关联数据集'}`;if(props.category==='suites')return `${row.members.length} 个子任务 · ${row.aggregation==='weighted'?'加权平均':'等权平均'}`;return row.scope==='corpus'?'语料级指标':'逐样本指标';}
async function load(){const current=++version;loading.value=true;error.value='';try{const {data}=await evaluationPlanApi.catalog();if(disposed || current!==version)return;catalog.value=data;if(data.errors.length)error.value=data.errors.join('；');}catch(e){if(current===version)error.value=errorText(e);}finally{if(current===version)loading.value=false;}}
function copyClass(row:EvaluationRecord){open({...row,id:'',name:`${row.name}（副本）`,default:false});}
function discardDraft(){opened.value=false;editing.value='';for(const key of Object.keys(form))delete form[key];}
function open(row?:EvaluationRecord){if(editing.value===(row?.id || '') && Object.keys(form).length){opened.value=true;return;}editing.value=row?.id || '';dialogError.value='';testScore.value=null;notice.value='';Object.assign(form,{name:'',description:'',code:defaultCode,implementation:'python',function:'',kind:'qa',metrics:['exact_match'],weights:{},score_aggregation:{method:'mean'},prompt_template:'{question}',max_tokens:512,scoring_protocol:'openeval-v1',class_id:'',dataset_id:'',preset_profile:'',selected:[],aggregation:'mean'},row?JSON.parse(JSON.stringify(row)):{});form.weights={...(row?.score_aggregation?.weights || {}),...Object.fromEntries((row?.members || []).map((m:any)=>[m.definition_id,m.weight]))};form.selected=(row?.members || []).map((m:any)=>m.definition_id);if(props.category==='metrics'){prediction.value=row?.scope==='corpus'?'["a","b"]':'A';reference.value=prediction.value;}opened.value=true;}
async function save(){if(busy.value)return;busy.value=true;dialogError.value='';try{let payload:any={name:form.name,description:form.description,...(editing.value?{id:editing.value}:{})};if(props.category==='metrics')payload={...payload,code:form.code};if(props.category==='classes')payload={...payload,kind:form.kind,metrics:form.metrics,prompt_template:form.prompt_template,max_tokens:form.max_tokens,scoring_protocol:form.scoring_protocol,score_aggregation:{method:form.score_aggregation.method,...(form.score_aggregation.method==='weighted'?{weights:Object.fromEntries(form.metrics.filter((name:string)=>metrics.value.find(metric=>metric.name===name)?.scope!=='corpus').map((name:string)=>[name,form.weights[name] ?? 1]))}:{})}};if(props.category==='definitions')payload={...payload,class_id:form.class_id,dataset_id:form.dataset_id};if(props.category==='suites')payload={...payload,aggregation:form.aggregation,members:form.selected.map((id:string)=>({definition_id:id,weight:form.weights[id] ?? 1}))};await evaluationPlanApi.save(props.category,payload);if(disposed)return;discardDraft();notice.value='已保存。后续运行使用保存的配置，已有评测快照保持不变。';await load();}catch(e){if(!disposed)dialogError.value=errorText(e);}finally{busy.value=false;}}
// MapFin 选择测试以参考答案同步 gold，正式评测仍使用原数据标签。
async function testMetric(){if(busy.value)return;busy.value=true;dialogError.value='';testScore.value=null;try{const {data}=await evaluationPlanApi.testMetric({name:form.name,code:form.code,prediction:/SCOPE\s*=\s*['"]corpus['"]/.test(form.code)?JSON.parse(prediction.value):prediction.value,reference:/SCOPE\s*=\s*['"]corpus['"]/.test(form.code)?JSON.parse(reference.value):reference.value,sample:JSON.parse(testSample.value)});if(!disposed)testScore.value=data.score;}catch(e){if(!disposed)dialogError.value=errorText(e);}finally{busy.value=false;}}
async function importScript(event:Event){const file=(event.target as HTMLInputElement).files?.[0];if(!file)return;if(file.size>32000){dialogError.value='脚本不能超过 32000 字节';return;}form.code=await file.text();testScore.value=null;}
watch(()=>[form.score_aggregation?.method,form.metrics],()=>{if(form.score_aggregation?.method==='weighted')for(const name of form.metrics || [])form.weights[name] ??= 1;},{deep:true});
watch(()=>[form.aggregation,form.selected],()=>{if(form.aggregation==='weighted')for(const id of form.selected || [])form.weights[id] ??= 1;},{deep:true});
watch(()=>props.category,()=>{opened.value=false;notice.value='';load();});onMounted(load);onBeforeUnmount(()=>{disposed=true;++version;});
</script>
<style scoped>
.metric-selector{border:1px solid var(--line);border-radius:10px;padding:14px 16px;}.metric-selector .grow{flex:1;min-width:0;}.metric-selector>.row{align-items:end;}.metric-tags{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;}.metric-tag{display:flex;gap:8px;align-items:center;background:#eef2ff;color:#3656ad;border-radius:8px;padding:6px 10px;font-size:12px;}.metric-tag button{border:0;background:transparent;padding:0 3px;min-height:24px;}.metric-tag input{width:80px;}
.evaluation-catalog .catalog-editor .weight-row{display:flex;flex-direction:row;align-items:center;justify-content:space-between;gap:18px;padding:10px 0;}.evaluation-catalog .catalog-editor .weight-row input{width:130px;max-width:130px;flex:0 0 130px;}
.catalog-flow{font-size:12px;gap:10px;flex-wrap:wrap;}.catalog-flow .router-link-active{font-weight:700;color:var(--accent);}
.catalog-row{display:flex;align-items:center;gap:18px;padding:18px 0;border-top:1px solid var(--line);}.catalog-description{flex:1;min-width:0;overflow-wrap:anywhere;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:5px 16px;align-items:baseline;}.catalog-description p{margin:0;line-height:1.6;grid-column:1/-1;grid-row:2;}.catalog-summary{font-size:11px;flex-shrink:0;}
.evaluation-catalog .catalog-editor{gap:18px;}.metric-picker{border:1px solid var(--line);border-radius:10px;max-height:280px;overflow:auto;padding:12px 16px;}.metric-picker legend{font-size:13px;}.catalog-editor .check-option{display:flex;flex-direction:row;align-items:center;gap:12px;padding:10px 0;}.check-option>input[type=checkbox]{width:16px;height:16px;flex-shrink:0;}.check-option>span{flex:1;display:grid;gap:5px;min-width:0;}.check-option small{color:var(--muted);font-size:12px;}.check-option>input[type=number]{width:110px;}.code-editor{font-family:var(--mono);font-size:12px;line-height:1.7;}.inherited,.script-note{padding:14px 16px;background:#f2f5fa;border-radius:8px;font-size:12px;line-height:1.7;}.inherited p{margin:6px 0;}.success{color:#287554;}.editor-actions{padding-top:14px;border-top:1px solid var(--line);}
@media(max-width:600px){.catalog-row{flex-wrap:wrap;}.catalog-description{flex-basis:100%;}.check-option>input[type=number]{width:80px;}}
</style>
