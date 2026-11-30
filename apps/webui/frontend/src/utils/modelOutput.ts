/** 展示时分离思考，存储始终保留原始 message。 */
export function splitThinking(text:string):{answer:string;reasoning:string} {
  const thoughts:string[]=[];
  let answer=text.replace(/<(think|analysis|reasoning)\b[^>]*>([\s\S]*?)<\/\1\s*>/gi,(_,tag,body)=>{thoughts.push(body.trim());return '';});
  answer=answer.replace(/<(think|analysis|reasoning)\b[^>]*>([\s\S]*)$/i,(_,tag,body)=>{thoughts.push(body.trim());return '';});
  const closing=answer.match(/<\/(?:think|analysis|reasoning)\s*>/i);
  if(closing?.index!==undefined){thoughts.push(answer.slice(0,closing.index).trim());answer=answer.slice(closing.index+closing[0].length);}
  return {answer:answer.trim(),reasoning:thoughts.join('\n\n')};
}
