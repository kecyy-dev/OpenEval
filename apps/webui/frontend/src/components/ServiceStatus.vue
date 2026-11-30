<template>
  <div ref="anchor">
    <button ref="trigger" class="service-status-trigger" :aria-expanded="open" aria-controls="service-status-panel" @click="toggle">
      <span class="service-light" :class="{healthy:allRunning && !error,warning:!!error || (!!services.length && !allRunning)}" aria-hidden="true"></span>
      <span><strong>服务状态</strong><small>{{ error || (services.length ? allRunning ? '全部服务运行中' : '有服务未运行' : '正在检查…') }}</small></span>
    </button>
    <Teleport to="body">
      <section v-if="open" id="service-status-panel" ref="panel" class="service-status-panel" :style="position" role="dialog" aria-label="服务状态" tabindex="-1" @keydown.esc.stop="close">
        <header><h2>服务状态</h2><button type="button" :disabled="checking" @click="refresh">{{checking?'检查中…':'刷新'}}</button></header>
        <p v-if="error" class="service-error" role="alert">{{error}}</p>
        <p v-if="startError" class="service-error" role="alert">{{startError}}</p>
        <ul><li v-for="service in services" :key="service.key">
          <span class="service-light" :class="{healthy:service.running,warning:!service.running}" aria-hidden="true"></span>
          <div class="service-detail"><strong>{{service.name}} <span>端口 {{service.port}}</span></strong><small>{{service.message}}</small></div>
          <button v-if="!service.running && service.can_start" type="button" :disabled="starting.includes(service.key)" @click="start(service.key)">{{starting.includes(service.key)?'启动中…':'运行'}}</button>
        </li></ul>
        <p class="service-hint">每 5 秒自动检查</p>
      </section>
    </Teleport>
  </div>
</template>
<script setup lang="ts">
import {computed,nextTick,onBeforeUnmount,onMounted,ref,watch} from 'vue';
import {useRoute} from 'vue-router';
import {serviceApi,errorText,type ServiceState} from '../api';
const anchor=ref<HTMLElement|null>(null),trigger=ref<HTMLButtonElement|null>(null),panel=ref<HTMLElement|null>(null);
const open=ref(false),checking=ref(false),services=ref<ServiceState[]>([]),error=ref(''),startError=ref('');
const starting=ref<string[]>([]),position=ref({left:'0px',top:'0px',width:'380px'});
const allRunning=computed(()=>services.value.length>0 && services.value.every(service=>service.running));
let disposed=false,timer:ReturnType<typeof setInterval>|undefined;
async function refresh(){
  if(checking.value || disposed)return;checking.value=true;
  try{const res=await serviceApi.status();if(!disposed){services.value=res.data.services;error.value='';}}
  catch{if(!disposed)error.value='无法检查服务状态';}
  finally{checking.value=false;}
}
async function start(key:string){
  if(starting.value.includes(key))return;starting.value.push(key);startError.value='';
  try{const res=await serviceApi.start(key);if(!disposed)services.value=services.value.map(service=>service.key===key?res.data:service);}
  catch(e){if(!disposed)startError.value=errorText(e);}
  finally{starting.value=starting.value.filter(value=>value!==key);if(!disposed)await refresh();}
}
function place(){
  const rect=anchor.value?.getBoundingClientRect();if(!rect)return;
  const width=Math.min(400,window.innerWidth-24),height=panel.value?.offsetHeight || 350;
  position.value={left:`${Math.max(12,Math.min(rect.right+12,window.innerWidth-width-12))}px`,top:`${Math.max(12,Math.min(rect.bottom-height,window.innerHeight-height-12))}px`,width:`${width}px`};
}
async function toggle(){open.value=!open.value;if(open.value){place();await nextTick();place();panel.value?.focus();refresh();}}
function close(){open.value=false;trigger.value?.focus();}
function outside(event:PointerEvent){if(open.value && !anchor.value?.contains(event.target as Node) && !panel.value?.contains(event.target as Node))open.value=false;}
function visible(){if(!document.hidden)refresh();}
watch(services,async()=>{if(open.value){await nextTick();place();}});
const route=useRoute();watch(()=>route.path,()=>{open.value=false;});
onMounted(()=>{refresh();timer=setInterval(()=>{if(!document.hidden)refresh();},5000);document.addEventListener('pointerdown',outside);document.addEventListener('visibilitychange',visible);window.addEventListener('resize',place);});
onBeforeUnmount(()=>{disposed=true;clearInterval(timer);document.removeEventListener('pointerdown',outside);document.removeEventListener('visibilitychange',visible);window.removeEventListener('resize',place);});
</script>
<style scoped>
.service-status-trigger{border:0;background:transparent;display:flex;align-items:center;gap:14px;padding:12px 18px;width:100%;text-align:left;border-radius:8px;color:#68768d;}
.service-status-trigger:hover{background:#f0f3f9;}.service-status-trigger strong{display:block;font-size:12px;font-weight:550;}.service-status-trigger small{display:block;font-size:10px;color:#8490a3;margin-top:2px;}
.service-light{display:inline-block;width:9px;height:9px;flex:0 0 9px;border-radius:50%;background:#a4adbb;box-shadow:0 0 0 3px #a4adbb15;}.service-light.healthy{background:#39a574;box-shadow:0 0 0 3px #39a57416;}.service-light.warning{background:#e2ac36;box-shadow:0 0 0 3px #e2ac361a;}
.service-status-panel{position:fixed;z-index:70;background:#fff;color:var(--text);border:1px solid var(--line);border-radius:12px;box-shadow:0 12px 42px #25375426;padding:18px;max-height:calc(100dvh - 24px);overflow:auto;outline:none;}
.service-status-panel header{display:flex;align-items:center;justify-content:space-between;gap:12px;}.service-status-panel h2{font-size:15px;margin:0;}.service-status-panel button{border:1px solid #dfe5ef;border-radius:7px;background:#fff;padding:6px 12px;color:#4667c7;font-size:12px;white-space:nowrap;}.service-status-panel button:disabled{opacity:.55;cursor:default;}
.service-status-panel ul{list-style:none;margin:12px 0 0;padding:0;}.service-status-panel li{display:flex;gap:12px;align-items:center;padding:14px 0;border-bottom:1px solid #edf0f4;}.service-detail{flex:1;min-width:0;}.service-detail strong{display:block;font-size:13px;font-weight:550;}.service-detail strong span{font-size:11px;color:#8692a5;margin-left:8px;font-weight:400;}.service-detail small{display:block;font-size:11px;color:#7b889d;margin-top:3px;overflow-wrap:anywhere;}.service-hint{margin:12px 0 0;color:#8b96a8;font-size:11px;}.service-error{font-size:12px;color:#b64646;overflow-wrap:anywhere;}
</style>
