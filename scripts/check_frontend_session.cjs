// Run from the project root: node scripts/check_frontend_session.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const base = path.resolve(__dirname, '../apps/webui/frontend');
const ts = require(path.join(base, 'node_modules/typescript'));
const vue = require(path.join(base, 'node_modules/vue'));
const source = fs.readFileSync(path.join(base, 'src/utils/sessionDraft.ts'), 'utf8');
class MemoryStorage {
  values = new Map();
  get length() { return this.values.size; }
  key(i) { return [...this.values.keys()][i] ?? null; }
  getItem(k) { return this.values.get(k) ?? null; }
  setItem(k, v) { this.values.set(k, String(v)); }
  removeItem(k) { this.values.delete(k); }
}
const storage = new MemoryStorage(), listeners = new Map();
let reloads = 0;
const moduleExports = {};
const context = { exports: moduleExports, require, sessionStorage: storage, location: {reload() {reloads++;}},
  window: {addEventListener(k,v){listeners.set(k,v);},removeEventListener(k){listeners.delete(k);}},
  document: {hidden:false,addEventListener(k,v){listeners.set(k,v);},removeEventListener(k){listeners.delete(k);}} };
context.require = name => name === 'vue' ? vue : require(name);
vm.runInNewContext(ts.transpileModule(source, {compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText, context);
const api = moduleExports;
const cleanup = api.startDraftSession();
const activityKey = 'openeval-draft:last-activity';
const activity = storage.getItem(activityKey);
const scope = vue.effectScope();
scope.run(() => {
  const models = vue.ref([]), name = vue.ref('default');
  api.useSessionDraft('launch', {models, name});
  models.value = ['local:test']; name.value = 'draft';
  const restoredModels = vue.ref([]), restoredName = vue.ref('default');
  assert.equal(api.useSessionDraft('launch', {models:restoredModels,name:restoredName}), true);
  assert.equal(restoredName.value, 'draft');
  assert.deepEqual([...restoredModels.value], ['local:test']);
  assert.equal(api.readDraft('other'), null);
  assert.equal(storage.getItem(activityKey), activity, 'background writes cannot extend idle timeout');
});
storage.setItem('unrelated', 'keep');
storage.setItem(activityKey, Date.now() - api.IDLE_TIMEOUT);
assert.equal(api.readDraft('launch'), null);
assert.equal(storage.getItem('unrelated'), 'keep');
assert.equal(storage.getItem('openeval-draft:launch'), null);
storage.setItem(activityKey, Date.now());
storage.setItem('openeval-draft:bad', '{broken');
assert.equal(api.readDraft('bad'), null);
storage.setItem(activityKey, Date.now() - api.IDLE_TIMEOUT - 1);
let prevented = false;
listeners.get('pointerdown')({preventDefault(){prevented=true;},stopImmediatePropagation(){}});
assert.equal(prevented, true); assert.equal(reloads, 1);
assert.equal(api.sessionExpired(), false);
cleanup(); scope.stop();
assert.equal(listeners.size, 0);
console.log('PASS: draft restore, route isolation, idle expiry, corrupt storage, mounted-form reset and cleanup');
