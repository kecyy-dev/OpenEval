<template>
  <router-view v-if="route.name === 'Login'" />
  <div v-else class="app-shell" @keydown.esc="mobileNav = false">
    <button v-if="mobileNav" class="sidebar-scrim" aria-label="关闭导航" @click="mobileNav = false"></button>
    <aside class="sidebar" :class="{ 'is-open': mobileNav }" id="workspace-navigation">
      <router-link class="brand" to="/downloads"><span class="brand-mark"><svg viewBox="0 0 32 32" aria-hidden="true"><rect x="6" y="6" width="20" height="20" rx="6" fill="none" stroke="currentColor" stroke-width="3"/><path d="M13 12h6v8h-6z" fill="currentColor"/></svg></span><span><strong>OpenEval<span class="brand-dot">.</span></strong><small>模型评测工作台</small></span></router-link>
      <div class="nav-label">工作空间</div>
      <nav class="nav-list" aria-label="主导航">
        <section v-for="group in groups" :key="group.id" class="nav-group">
          <button class="nav-toggle" :class="{ 'is-current': activeGroup === group.id }" :aria-expanded="expandedGroup === group.id" :aria-controls="`nav-${group.id}`" @click="expandedGroup = expandedGroup === group.id ? '' : group.id">
            <svg viewBox="0 0 24 24" class="nav-icon" aria-hidden="true"><path :d="icons[group.id]" /></svg><strong>{{ group.label }}</strong><span class="nav-chevron" :class="{ 'is-open': expandedGroup === group.id }" aria-hidden="true">›</span>
          </button>
          <div :id="`nav-${group.id}`" v-show="expandedGroup === group.id" class="nav-children"><router-link v-for="item in group.items" :key="item.to" :to="item.to">{{ item.label }}</router-link></div>
        </section>
      </nav>
      <div class="sidebar-footer"><ServiceStatus /><router-link class="sidebar-task-link" :class="{'is-current':isTaskRoute}" :aria-current="isTaskRoute ? 'page' : undefined" to="/tasks"><span class="task-center-symbol" aria-hidden="true"><svg viewBox="0 0 24 24" class="nav-icon"><path d="M8 6h12M8 12h12M8 18h12M3 6h1M3 12h1M3 18h1" /></svg></span><span><strong>任务中心</strong><small>查看所有任务</small></span></router-link></div>
    </aside>
    <div class="workspace">
      <header class="workspace-header"><div class="breadcrumb"><button class="menu-toggle" :aria-expanded="mobileNav" aria-controls="workspace-navigation" aria-label="展开导航" @click="mobileNav = !mobileNav">☰</button><span>工作区</span><span class="breadcrumb-separator">/</span><span v-if="currentGroup">{{ currentGroup.label }}</span><span v-if="currentGroup" class="breadcrumb-separator">/</span><strong>{{ currentTitle }}</strong></div><router-link class="header-task-link" to="/tasks"><span aria-hidden="true">≡</span> 任务中心</router-link></header>
      <div v-if="authState.enabled && authState.authenticated" class="account-bar"><span>{{authState.username}}</span><button type="button" @click="logout">退出登录</button></div>
      <main class="main-content" id="main-content"><router-view :key="route.path" /></main>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { authRequest, authState, refreshAuth } from './auth';

import ServiceStatus from './components/ServiceStatus.vue';
import { startDraftSession } from './utils/sessionDraft';
const stopDraftSession=startDraftSession();
onBeforeUnmount(stopDraftSession);
const route = useRoute();
const router = useRouter();
async function logout(){await authRequest('logout',{});await refreshAuth();await router.replace('/login');}
const mobileNav = ref(false);
const icons: Record<string, string> = {
  downloads: 'M12 3v12m-4-4 4 4 4-4M5 16v4h14v-4',
  data: 'M20 6c0 2-16 2-16 0s16-2 16 0Zm0 0v12c0 3-16 3-16 0V6m0 6c0 3 16 3 16 0',
  models: 'M8 3v3m8-3v3M8 18v3m8-3v3M3 8h3m-3 8h3m12-8h3m-3 8h3M6 6h12v12H6zM10 10h4v4h-4z',
  evaluation: 'm8 3 1 1v5l-5 9c-.7 1.3 0 3 1.5 3h13c1.5 0 2.2-1.7 1.5-3l-5-9V4l1-1M8 3h8M7 14h10',
  settings: 'M4 6h16M4 12h16M4 18h16M8 3v6m8 0v6m-6 0v6',
};
const groups = [
  { id: "downloads", label: "下载", icon: "↓", items: [
    { to: "/downloads", label: "资源下载" }, { to: "/download-settings", label: "下载设置" },
  ] },
  { id: "data", label: "数据", icon: "▤", items: [{ to: "/datasets", label: "数据集" }, { to: "/data-mapping", label: "数据映射" }] },
  { id: "models", label: "模型", icon: "◈", items: [
    { to: "/library", label: "本地模型库" }, { to: "/models", label: "本地模型服务" }, { to: "/external-models", label: "外部模型接入" }, { to: "/playground", label: "对话调试" },
  ] },
  { id: "evaluation", label: "评测", icon: "◎", items: [
    { to: "/evaluation-metrics", label: "评测指标" },
    { to: "/evaluation-classes", label: "任务类" },
    { to: "/evaluation-tasks", label: "评测任务" },
    { to: "/evaluation-suites", label: "综合评测" },
    { to: "/evaluator", label: "创建评测" }, { to: "/reports", label: "报告" },
  ] },
  { id: 'settings', label: '设置', icon: '⚙', items: [{to:'/settings/security',label:'登录保护'}] },
];
const expandedGroup = ref('');
const activeGroup = computed(() => groups.find(group => group.items.some(item =>
  route.path === item.to || route.path.startsWith(`${item.to}/`),
))?.id ?? (route.path.startsWith("/evaluations/") ? "evaluation" : ""));
const currentGroup = computed(() => groups.find(group => group.id === activeGroup.value));
const isTaskRoute = computed(() => route.path === '/tasks' || route.path.startsWith('/tasks/'));
const currentTitle = computed(() => route.path === '/tasks' ? '任务中心' : groups.flatMap(group => group.items).find(item => route.path === item.to)?.label || (route.path.startsWith('/tasks/') ? '任务详情' : route.path.startsWith('/evaluations/') ? '评测详情' : '工作台'));
watch(() => route.path, () => {
  expandedGroup.value = activeGroup.value;
  mobileNav.value = false;
}, { immediate: true });
</script>


<style>
@import "./workflow.css";
@import "./shell.css";
.account-bar{display:flex;justify-content:flex-end;align-items:center;gap:12px;padding:8px 28px;font-size:12px;color:var(--muted);border-bottom:1px solid var(--line);background:var(--surface)}.account-bar button{border:1px solid var(--line);border-radius:6px;padding:4px 10px;background:var(--surface);color:var(--text)}
</style>
