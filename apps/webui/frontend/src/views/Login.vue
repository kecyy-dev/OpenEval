<template>
  <main class="login-page">
    <form class="panel stack login-card" @submit.prevent="submit">
      <h1>登录 OpenEval</h1><p class="muted">登录后进入模型评测工作台。</p>
      <p v-if="error" class="error" role="alert">{{error}}</p>
      <label>用户名<input v-model="username" autocomplete="username" maxlength="64" required autofocus /></label>
      <label>密码<input v-model="password" type="password" autocomplete="current-password" maxlength="256" required /></label>
      <button class="primary" :disabled="busy">{{busy?'正在登录…':'登录'}}</button>
    </form>
  </main>
</template>
<script setup lang="ts">
import {ref} from 'vue';
import {useRoute,useRouter} from 'vue-router';
import {authRequest,refreshAuth,safeDestination} from '../auth';
const route=useRoute(),router=useRouter();
const username=ref(''),password=ref(''),error=ref(''),busy=ref(false);
async function submit(){
  busy.value=true;error.value='';
  try{await authRequest('login',{username:username.value,password:password.value});password.value='';await refreshAuth();await router.replace(safeDestination(route.query.next));}
  catch(e){error.value=e instanceof Error?e.message:'登录失败';}finally{busy.value=false;}
}
</script>
<style scoped>
.login-page{min-height:100vh;display:grid;place-items:center;padding:24px}.login-card{width:min(100%,420px);display:grid;gap:20px;padding:32px;background:var(--surface);border:1px solid var(--line);border-radius:16px}.login-card h1,.login-card p{margin:0}.login-card label{display:grid;gap:8px}.login-card input{width:100%;padding:12px;border:1px solid #d6deee;border-radius:8px}.login-card button{padding:12px;border:0;border-radius:8px;background:var(--accent);color:white}.error{color:var(--danger)}
</style>
