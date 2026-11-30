import { watch, type Ref } from 'vue';

const PREFIX = 'openeval-draft:';
const ACTIVITY = PREFIX + 'last-activity';
export const IDLE_TIMEOUT = 8 * 60 * 60 * 1000;

export function clearSessionDrafts(storage: Storage = sessionStorage): void {
  for (let i = storage.length - 1; i >= 0; i--) {
    const key = storage.key(i);
    if (key?.startsWith(PREFIX)) storage.removeItem(key);
  }
}
export function sessionExpired(storage: Storage = sessionStorage, now = Date.now()): boolean {
  const last = Number(storage.getItem(ACTIVITY));
  return !Number.isFinite(last) || last <= 0 || now - last >= IDLE_TIMEOUT;
}
export function readDraft<T>(key: string, storage: Storage = sessionStorage): T | null {
  try {
    if (sessionExpired(storage)) { clearSessionDrafts(storage); return null; }
    return JSON.parse(storage.getItem(PREFIX + key) || 'null') as T | null;
  } catch { return null; }
}
export function writeDraft(key: string, value: unknown, storage: Storage = sessionStorage): void {
  try { if (!sessionExpired(storage)) storage.setItem(PREFIX + key, JSON.stringify(value)); }
  catch { /* Storage may be disabled or full; forms remain usable. */ }
}
/** Store only explicit form fields, never credentials or API responses. */
export function useSessionDraft(key: string, fields: Record<string, Ref>): boolean {
  const restored = readDraft<Record<string, unknown>>(key);
  if (restored && typeof restored === 'object' && !Array.isArray(restored)) {
    for (const [name, field] of Object.entries(fields)) {
      if (name in restored && typeof restored[name] === typeof field.value &&
          Array.isArray(restored[name]) === Array.isArray(field.value)) field.value = restored[name];
    }
  }
  watch(Object.values(fields), () => writeDraft(key,
    Object.fromEntries(Object.entries(fields).map(([name, field]) => [name, field.value]))),
    { deep: true, flush: 'sync' });
  return !!restored;
}
/** Browser-tab lifetime, cleared after eight hours without user activity. */
export function startDraftSession(): () => void {
  let lastWrite = 0;
  try {
    if (sessionExpired()) clearSessionDrafts();
    sessionStorage.setItem(ACTIVITY, String(Date.now()));
  } catch { /* Optional persistence. */ }
  const activity = (event: Event) => {
    try {
      const now = Date.now();
      if (sessionExpired()) {
        clearSessionDrafts();
        sessionStorage.setItem(ACTIVITY, String(now));
        // Reset mounted forms too; background jobs continue on the server.
        event.preventDefault(); event.stopImmediatePropagation();
        location.reload(); return;
      }
      if (now - lastWrite > 1000) { sessionStorage.setItem(ACTIVITY, String(now)); lastWrite = now; }
    } catch { /* Optional persistence. */ }
  };
  const visible = (event: Event) => { if (!document.hidden) activity(event); };
  window.addEventListener('pointerdown', activity, true);
  window.addEventListener('keydown', activity, true);
  window.addEventListener('wheel', activity, { capture: true, passive: false });
  document.addEventListener('visibilitychange', visible);
  return () => {
    window.removeEventListener('pointerdown', activity, true);
    window.removeEventListener('keydown', activity, true);
    window.removeEventListener('wheel', activity, true);
    document.removeEventListener('visibilitychange', visible);
  };
}
