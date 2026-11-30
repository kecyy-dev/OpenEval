<template>
  <div class="tag-picker" role="group" :aria-label="`${label}选择`">
    <div class="picker-controls"><label>{{ label }}<select value="" :disabled="disabled" :aria-label="label" @change="add"><option value="" disabled>请选择{{ label }}</option><option v-for="item in available" :key="item.value" :value="item.value">{{ item.label }}{{ item.description ? ' · '+item.description : '' }}</option></select></label></div>
    <div class="picked-tags"><div v-for="value in modelValue" :key="value" class="picked-tag"><span :title="items.find(item=>item.value===value)?.description">{{ items.find(item=>item.value===value)?.label || value }}</span><button type="button" :aria-label="`移除${label} ${items.find(item=>item.value===value)?.label || value}`" :disabled="disabled" @click="remove(value)">×</button></div><p v-if="!modelValue.length" class="muted">尚未选择{{ label }}。</p></div>
  </div>
</template>
<script setup lang="ts">
import {computed} from 'vue';
const props=defineProps<{modelValue:string[];items:{value:string;label:string;description?:string}[];label:string;disabled?:boolean}>();
const emit=defineEmits<{'update:modelValue':[value:string[]]}>();
const available=computed(()=>props.items.filter(item=>!props.modelValue.includes(item.value)));
function add(event:Event){const select=event.target as HTMLSelectElement,value=select.value;if(!props.disabled && available.value.some(item=>item.value===value))emit('update:modelValue',[...props.modelValue,value]);select.value='';}
function remove(value:string){if(!props.disabled)emit('update:modelValue',props.modelValue.filter(item=>item!==value));}
</script>
<style scoped>
.picker-controls{display:flex;gap:12px;align-items:end;}.picker-controls label{flex:1;min-width:0;display:grid;gap:8px;}.picker-controls select{width:100%;min-width:0;}.picked-tags{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px;}.picked-tag{display:flex;align-items:center;gap:8px;max-width:100%;background:#eef2ff;color:#3656ad;border-radius:8px;padding:6px 10px;font-size:12px;}.picked-tag span{overflow-wrap:anywhere;min-width:0;}.picked-tag button{background:transparent;border:0;min-height:24px;padding:0 3px;flex-shrink:0;}.picked-tags .muted{font-size:12px;margin:0;}@media(max-width:480px){.picker-controls{align-items:stretch;flex-direction:column;}.picker-controls>button{align-self:end;}}
</style>
