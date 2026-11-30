<template>
  <dialog ref="dialog" class="dataset-dialog" :class="{compact}" :aria-label="title" @cancel.prevent="close" @pointerdown="outside = isOutside($event)" @click="backdropClick" @dragover.prevent @drop.prevent>
    <header class="dialog-heading"><h2>{{ title }}</h2></header>
    <div class="dialog-body"><slot /></div>
    <footer v-if="$slots.footer" class="dialog-footer"><slot name="footer" /></footer>
  </dialog>
</template>
<script setup lang="ts">
import {onBeforeUnmount, onMounted, ref} from 'vue';
const props=defineProps<{title:string; busy?:boolean; compact?:boolean}>();
const emit=defineEmits<{close:[]}>();
const dialog=ref<HTMLDialogElement|null>(null);
let previousOverflow='', previousFocus:HTMLElement|null=null, outside=false;
function close() { if(!props.busy) emit('close'); }
function isOutside(event:MouseEvent) {
  const rect=dialog.value?.getBoundingClientRect();
  return !!rect && event.target===dialog.value && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom);
}
function backdropClick(event:MouseEvent) { if(outside && isOutside(event)) close(); outside=false; }
onMounted(() => {
  previousFocus=document.activeElement instanceof HTMLElement ? document.activeElement : null;
  previousOverflow=document.body.style.overflow; document.body.style.overflow='hidden';
  dialog.value?.showModal();
});
onBeforeUnmount(() => {
  dialog.value?.close(); document.body.style.overflow=previousOverflow;
  if(previousFocus?.isConnected) previousFocus.focus({preventScroll:true});
});
</script>
<style scoped>
.dataset-dialog {width:min(860px,calc(100vw - 48px));max-width:none;max-height:calc(100dvh - 72px);padding:0;border:1px solid #dfe5ef;border-radius:14px;background:var(--surface,#fff);color:var(--text);box-shadow:0 24px 80px #162a4c30;overflow:hidden;}
.dataset-dialog[open] {display:flex;flex-direction:column;}
.dataset-dialog.compact {width:min(560px,calc(100vw - 48px));}
.dataset-dialog::backdrop {background:#1a2c4859;}
.dialog-heading {display:flex;align-items:center;justify-content:space-between;gap:20px;padding:18px 24px;border-bottom:1px solid var(--line);flex-shrink:0;}
.dialog-heading h2 {min-width:0;overflow-wrap:anywhere;margin:0;font-size:16px;font-weight:600;}
.dialog-footer {display:flex;gap:12px;justify-content:flex-end;align-items:center;flex-wrap:wrap;padding:16px 24px;border-top:1px solid var(--line);background:#fbfcfd;flex-shrink:0;}
.dialog-footer>.muted {margin-right:auto;}
.dialog-body {padding:24px;overflow:auto;min-height:0;overscroll-behavior:contain;}
@media(max-width:600px) {.dataset-dialog,.dataset-dialog.compact {width:calc(100vw - 24px);max-height:calc(100dvh - 24px);}.dialog-heading {padding:16px;}.dialog-body {padding:18px;}}
</style>
