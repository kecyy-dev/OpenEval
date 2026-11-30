<template>
  <div class="workflow settings-page">
    <div class="page-heading"><div><h1>登录保护</h1><p class="muted">管理 WebUI 的访问方式和登录账号。</p></div></div>
    <p v-if="error" class="error" role="alert">{{error}}</p>
    <p v-if="saved" class="success" role="status">设置已保存。</p>
    <section v-if="initial" class="panel stack">
      <h2>默认账号</h2><p class="muted">已随机生成用户名和密码，密码仅显示这一次。请保存，或在下面设置新密码。</p>
      <p>用户名：<code>{{initial.username}}</code></p><p>密码：<code class="initial-password">{{initial.password}}</code></p>
      <button type="button" @click="initial=null">已保存，隐藏密码</button>
    </section>
    <form v-if="ready" class="settings-form" @submit.prevent="save">
      <section class="panel stack">
        <h2>访问设置</h2>
        <div class="protection-toggle"><span>启用登录保护</span><button type="button" class="protection-switch" :class="{enabled}" role="switch" aria-label="启用登录保护" :aria-checked="enabled" :disabled="busy" @click="enabled=!enabled"><span></span></button><small>{{enabled?'已开启':'已关闭'}}</small></div>
        <p class="muted">关闭时可直接访问 WebUI；开启后，页面和管理接口均需登录。模型 API 服务继续使用独立的 API Key。</p>
        <label>用户名<input v-model="username" aria-label="用户名" autocomplete="username" pattern="[A-Za-z0-9_.@\-]{3,64}" minlength="3" maxlength="64" required :disabled="busy" /><small class="muted">3–64 个字符，可使用英文字母、数字、下划线、点、@ 和短横线。</small></label>
        <label>新密码<input v-model="newPassword" aria-label="新密码" type="password" autocomplete="new-password" minlength="12" maxlength="256" :disabled="busy" placeholder="留空保留当前密码" /></label>
        <label v-if="protectedNow || (enabled && !newPassword)">当前密码<input v-model="currentPassword" aria-label="当前密码" type="password" autocomplete="current-password" maxlength="256" required :disabled="busy" /><small class="muted">启用保护或修改已保护的账号时，需要确认当前密码。</small></label>
        <p class="muted">新密码至少 12 个字符。保存后其他浏览器的登录会话失效，启用保护时当前浏览器保持登录。</p>
      </section>
      <button class="primary" :disabled="busy">{{busy?'正在保存…':'保存设置'}}</button>
    </form>
  </div>
</template>
<script setup lang="ts">
import {onBeforeUnmount,onMounted,ref} from 'vue';
import {authRequest,authState,refreshAuth} from '../auth';
const enabled=ref(false),protectedNow=ref(false),username=ref(''),newPassword=ref(''),currentPassword=ref('');
const initial=ref<{username:string;password:string}|null>(null),ready=ref(false),busy=ref(false),error=ref(''),saved=ref(false);
let disposed=false;
async function load(){
  try{
    await refreshAuth();if(disposed)return;
    enabled.value=protectedNow.value=authState.enabled;username.value=authState.username;
    if(!authState.enabled){const data=await authRequest('initial-credentials',{});if(!disposed)initial.value=data.credentials;}
    if(!disposed)ready.value=true;
  }catch(e){if(!disposed)error.value=e instanceof Error?e.message:'读取设置失败';}
}
async function save(){
  busy.value=true;error.value='';saved.value=false;
  try{
    await authRequest('settings',{enabled:enabled.value,username:username.value,new_password:newPassword.value,current_password:currentPassword.value});
    newPassword.value='';currentPassword.value='';initial.value=null;
    await refreshAuth();protectedNow.value=authState.enabled;saved.value=true;
  }catch(e){error.value=e instanceof Error?e.message:'保存失败';}finally{busy.value=false;}
}
onMounted(load);onBeforeUnmount(()=>{disposed=true;initial.value=null;newPassword.value='';currentPassword.value='';});
</script>
<style scoped>
.protection-toggle{display:flex;align-items:center;gap:16px}.main-content .workflow .protection-switch{display:flex;width:44px;min-height:26px;height:26px;padding:3px;border:0;border-radius:20px;background:#b4bdcb}.protection-switch span{display:block;width:20px;height:20px;border-radius:50%;background:white;transition:transform .15s}.main-content .workflow .protection-switch.enabled{background:var(--accent)}.protection-switch.enabled span{transform:translateX(18px)}.initial-password{overflow-wrap:anywhere;user-select:all}.success{color:#227954}.settings-form{max-width:760px}
</style>
