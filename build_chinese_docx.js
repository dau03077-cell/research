const fs = require('fs');
const path = require('path');
const cp = require('child_process');

const root = process.cwd();
const mdPath = path.join(root, 'paper_watermark_lineage_zh.md');
const work = path.join(root, '.zh_docx_build');
const templateZip = path.join(root, '.zh_template.zip');
const template = path.join(root, 'paper_watermark_lineage_submission.docx');
const output = path.join(root, 'paper_watermark_lineage_zh.docx');

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&apos;');
}
function clean(s) {
  return s.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1');
}
function run(text, opts = {}) {
  const rFonts = opts.mono ? '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="Microsoft YaHei"/>' : '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/>';
  const bold = opts.bold ? '<w:b/>' : '';
  const color = opts.color ? `<w:color w:val="${opts.color}"/>` : '';
  const size = opts.size ? `<w:sz w:val="${opts.size}"/><w:szCs w:val="${opts.size}"/>` : '';
  return `<w:r><w:rPr>${rFonts}${bold}${color}${size}</w:rPr><w:t xml:space="preserve">${esc(text)}</w:t></w:r>`;
}
function para(text, opts = {}) {
  const pPr = opts.style ? `<w:pPr><w:pStyle w:val="${opts.style}"/>${opts.align ? `<w:jc w:val="${opts.align}"/>` : ''}${opts.before ? `<w:spacing w:before="${opts.before}"/>` : ''}${opts.after ? `<w:spacing w:after="${opts.after}"/>` : ''}</w:pPr>` : (opts.align ? `<w:pPr><w:jc w:val="${opts.align}"/></w:pPr>` : '');
  return `<w:p>${pPr}${run(text, opts)}</w:p>`;
}
function imagePara(rId, name) {
  const docPr = 10 + Number(rId.replace('rId', ''));
  return `<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="80"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="5800000" cy="3040000"/><wp:docPr id="${docPr}" name="${name}"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="${name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="${rId}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="5800000" cy="3040000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>`;
}
function table(rows) {
  const n = rows[0].length;
  const widths = Array(n).fill(Math.floor(9000 / n)); widths[n - 1] += 9000 - widths.reduce((a,b) => a+b,0);
  let x = `<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblInd w:w="120" w:type="dxa"/><w:tblBorders><w:top w:val="single" w:sz="4"/><w:left w:val="single" w:sz="4"/><w:bottom w:val="single" w:sz="4"/><w:right w:val="single" w:sz="4"/><w:insideH w:val="single" w:sz="4"/><w:insideV w:val="single" w:sz="4"/></w:tblBorders></w:tblPr><w:tblGrid>${widths.map(w=>`<w:gridCol w:w="${w}"/>`).join('')}</w:tblGrid>`;
  rows.forEach((row, ri) => { x += '<w:tr>'; row.forEach((cell, ci) => { x += `<w:tc><w:tcPr><w:tcW w:w="${widths[ci]}" w:type="dxa"/><w:tcMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:start w:w="120" w:type="dxa"/><w:end w:w="120" w:type="dxa"/></w:tcMar>${ri===0?'<w:shd w:fill="E8EEF5"/>':''}</w:tcPr><w:p>${ri===0?'<w:pPr><w:keepNext/></w:pPr>':''}${run(clean(cell), {bold:ri===0,size:'19'})}</w:p></w:tc>`; }); x += '</w:tr>'; });
  return x + '</w:tbl>';
}

if (fs.existsSync(work)) fs.rmSync(work, {recursive:true, force:true});
fs.mkdirSync(work, {recursive:true});
cp.execFileSync('powershell.exe', ['-NoProfile','-Command', `Copy-Item -LiteralPath '${template}' -Destination '${templateZip}' -Force; Expand-Archive -LiteralPath '${templateZip}' -DestinationPath '${work}' -Force`]);
const lines = fs.readFileSync(mdPath, 'utf8').split(/\r?\n/);
let body = '';
const imageMap = {
  'paper_figures/verification_pipeline.png':['rId9','verification_pipeline.png'],
  'paper_figures/experimental_reasoning.png':['rId10','experimental_reasoning.png'],
  'paper_figures/codeword_wsr.png':['rId11','codeword_wsr.png'],
  'paper_figures/clean_accuracy.png':['rId12','clean_accuracy.png'],
  'paper_figures/lineage_method_comparison.png':['rId13','lineage_method_comparison.png'],
  'paper_figures/decoy_diagnostics.png':['rId14','decoy_diagnostics.png'],
};
for (const [k,[rid,name]] of Object.entries(imageMap)) {
  const target = `image${Number(rid.replace('rId','')) - 8}.png`;
  fs.copyFileSync(path.join(root,k), path.join(work,'word','media',target));
}
for (let i=0; i<lines.length; i++) {
  const line = lines[i];
  if (!line.trim()) { continue; }
  const img = Object.entries(imageMap).find(([k]) => line.includes(k));
  if (img) { body += imagePara(img[1][0], img[1][1]); continue; }
  if (line.startsWith('|')) {
    const rows = [];
    while (i < lines.length && lines[i].startsWith('|')) { const cells = lines[i].split('|').slice(1,-1).map(s=>s.trim()); if (!cells.every(c=>/^[-: ]+$/.test(c))) rows.push(cells); i++; }
    i--; if (rows.length) body += table(rows); continue;
  }
  if (line.startsWith('```')) { const code=[]; i++; while(i<lines.length && !lines[i].startsWith('```')) code.push(lines[i++]); body += code.map(s=>para(s,{mono:true,size:'17',after:'20'})).join(''); continue; }
  if (line.trim() === '\\[' || line.trim() === '\\]') { continue; }
  if (line.includes('WSR_t(id_j)=')) { body += para('WSR_t(id_j) = 正确预测的查询样本数 / 查询样本总数。该值在报告中显示为百分比。',{mono:true,align:'center',after:'60'}); continue; }
  if (line.includes('forall j') || line.includes('\\forall')) { body += para('完整前缀条件：对所有 j = 0,...,t，都必须满足 E_t(j)=1 且 A_t(j)=1。',{mono:true,align:'center',after:'60'}); continue; }
  const h = line.match(/^(#{1,3})\s+(.*)$/);
  if (h) { const level=h[1].length; body += para(clean(h[2]), {style:level===1?'Title':level===2?'Heading1':'Heading2', bold:true, size:level===1?'34':level===2?'28':'24', color:level===1?'1F4E79':'2E74B5', after:level===1?'180':'100'}); continue; }
  if (/^\*\*关键词/.test(line)) { body += para(clean(line),{bold:true,after:'120'}); continue; }
  if (/^[-*]\s+/.test(line)) { body += para('• '+clean(line.replace(/^[-*]\s+/,'')),{after:'60'}); continue; }
  if (/^\d+\.\s+/.test(line)) { body += para(clean(line),{after:'60'}); continue; }
  if (/^\*\*图/.test(line)) { body += para(clean(line),{bold:true,align:'center',after:'100'}); continue; }
  body += para(clean(line),{after:'100'});
}
const old = fs.readFileSync(path.join(work,'word','document.xml'),'utf8');
const sect = old.match(/<w:sectPr[\s\S]*?<\/w:sectPr>/)[0];
const xml = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"><w:body>${body}${sect}</w:body></w:document>`;
fs.writeFileSync(path.join(work,'word','document.xml'), xml, 'utf8');
if (fs.existsSync(output)) fs.unlinkSync(output);
cp.execFileSync('powershell.exe', ['-NoProfile','-Command', `Compress-Archive -Path '${work}\\*' -DestinationPath '${output}.zip' -Force; Move-Item -LiteralPath '${output}.zip' -Destination '${output}' -Force`]);
fs.rmSync(templateZip,{force:true});
console.log(output);
