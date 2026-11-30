import { createRouter, createWebHistory } from "vue-router";
import Dashboard from "../views/Dashboard.vue";
import TaskCenter from "../views/TaskCenter.vue";
import JobDetail from "../views/JobDetail.vue";
import ModelLibrary from "../views/ModelLibrary.vue";
import TaskDetail from "../views/TaskDetail.vue";
import Models from "../views/Models.vue";
import ExternalModels from "../views/ExternalModels.vue";
import Downloads from "../views/Downloads.vue";
import DownloadSettings from "../views/DownloadSettings.vue";
import Datasets from "../views/Datasets.vue";
import DataMapping from "../views/DataMapping.vue";
import Evaluator from "../views/Evaluator.vue";
import EvaluationCatalog from "../views/EvaluationCatalog.vue";
import EvaluationLaunch from "../views/EvaluationLaunch.vue";
import Playground from "../views/Playground.vue";
import Reports from "../views/Reports.vue";
import Login from '../views/Login.vue';
import SecuritySettings from '../views/SecuritySettings.vue';
import {authState,refreshAuth,safeDestination} from '../auth';

const routes = [
  { path: '/login', name: 'Login', component: Login },
  { path: '/settings/security', name: 'SecuritySettings', component: SecuritySettings },
  { path: "/", redirect: "/downloads" },
  { path: "/library", name: "ModelLibrary", component: ModelLibrary },
  { path: "/models", name: "Models", component: Models },
  { path: "/external-models", name: "ExternalModels", component: ExternalModels },
  { path: "/downloads", name: "Downloads", component: Downloads },
  { path: "/download-settings", name: "DownloadSettings", component: DownloadSettings },
  { path: "/datasets", name: "Datasets", component: Datasets },
  { path: "/data-mapping", name: "DataMapping", component: DataMapping },
  { path: "/playground", name: "Playground", component: Playground },
  { path: "/dashboard", name: "Dashboard", component: Dashboard },
  { path: "/tasks", name: "Tasks", component: TaskCenter },
  { path: "/tasks/:id", name: "JobDetail", component: JobDetail },
  { path: "/evaluations/:id", name: "TaskDetail", component: TaskDetail },
  { path: "/evaluation-metrics", component: EvaluationCatalog, props: {category:'metrics'} },
  { path: "/evaluation-classes", component: EvaluationCatalog, props: {category:'classes'} },
  { path: "/evaluation-tasks", component: EvaluationCatalog, props: {category:'definitions'} },
  { path: "/evaluation-suites", component: EvaluationCatalog, props: {category:'suites'} },
  { path: "/evaluator", name: "Evaluator", component: EvaluationLaunch },
  { path: "/evaluator/advanced", component: Evaluator },
  { path: "/reports", name: "Reports", component: Reports },
];
const router=createRouter({history:createWebHistory(),routes});
router.beforeEach(async to=>{
  try{
    await refreshAuth();
    if(authState.enabled&&!authState.authenticated&&to.name!=='Login')return {name:'Login',query:{next:to.fullPath}};
    if(to.name==='Login'&&(!authState.enabled||authState.authenticated))return safeDestination(to.query.next);
  }catch{if(to.name!=='Login')return {name:'Login',query:{next:to.fullPath}};}
});
window.addEventListener('ope-auth-required',()=>{
  if(router.currentRoute.value.name!=='Login')void router.replace({name:'Login',query:{next:router.currentRoute.value.fullPath}});
});
export default router;
