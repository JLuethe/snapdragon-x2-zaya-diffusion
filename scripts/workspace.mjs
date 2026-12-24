// Render the editable project diagram with the original Pip artwork.
// Run from the project root with Node, librsvg and the Adwaita Sans and Liberation Mono fonts.
import { readFileSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'

const base = 'graphics/zaya-on-snapdragon'
const art = readFileSync('graphics/pip.png').toString('base64')
const navy='#172d4b', cream='#fffaf0', green='#066e63', mint='#80e1c5', gold='#ffda65',
      orange='#ffad70', sky='#bdcfe1', muted='#48617d', rule='#57708b'
const svg = [`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1600 1000" width="1600" height="1000">
<title>ZAYA 1.5 Diffusion on Snapdragon X2</title>
<desc>Pip explains TiDAR. Three guesses pass, the fourth changes and seven new guesses come from positions 5 through 11. A custom Hexagon kernel improved exact agreement in both TiDAR modes from 6 to 12 of 14 requests. JSON and the long prompt still diverged.</desc>`]
function rect(x,y,w,h,r,fill,stroke='none',sw=2) {
  svg.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`)
}
function line(d,color,width=2) {
  svg.push(`<path d="${d}" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" fill="none"/>`)
}
function text(x,y,str,size=23,color=navy,weight=500,anchor='start',font='Adwaita Sans') {
  svg.push(`<text x="${x}" y="${y}" font-family="${font},sans-serif" font-weight="${weight}" font-size="${size}" fill="${color}" text-anchor="${anchor}">${str.replaceAll('&','&amp;').replaceAll('<','&lt;')}</text>`)
}
function label(x,y,s,color=green,size=19,anchor='start') {
  text(x,y,s,size,color,700,anchor,'Liberation Mono')
}
rect(0,0,1600,1000,0,cream)
label(60,49,'FIELD NOTES   /   SNAPDRAGON X2 ELITE EXTREME   /   HEXAGON v81')
text(55,131,'ZAYA 1.5 Diffusion',74,navy,900)
text(60,177,'How can one model check seven guesses',28,navy,580)
text(60,212,'and draft the next seven at the same time?',28,navy,580)
line('M760 39V212',navy)
label(796,51,'INSIDE EACH OF 40 LAYERS')
text(796,91,'A convolution tracks nearby tokens.',23)
text(796,121,'Attention looks further back. A router',23)
text(796,151,'picks one of 16 experts or skips them.',23)
for(let i=0;i<16;i++) rect(797+28*i,176,21,31,5,i===6?orange:i%2?'#c6efe3':cream,navy)
svg.push(`<image x="1280" y="-11" width="262" height="262" xlink:href="data:image/png;base64,${art}"/>`)

rect(38,244,1524,336,29,navy)
text(74,302,'TiDAR',45,gold,900)
text(235,301,'Think in Diffusion, Talk in Autoregression',37,cream,780)
label(1524,297,'SINGLE-FORWARD',mint,19,'end')
line('M74 323H1524 M815 345V550',rule)
label(76,362,'01   CHECK THE DRAFT FROM LEFT TO RIGHT',mint,21)
text(76,414,'Pip opened the',24,cream,670)
let x=267
for(const [i,[word,width]] of [['book',71],['and',57],['found',79],['a',35],['tiny',54],['red',49],['dragon',89]].entries()){
  rect(x,382,width,46,8,i<3?mint:i===3?orange:'#354c67')
  text(x+width/2,412,word,20,i<4?navy:sky,710,'middle')
  x+=width+7
}
text(76,468,'The first three guesses match. At “a”, ZAYA picks “two”',23,cream)
text(76,499,'and drops the rest. Four tokens join the story.',23,cream)
text(76,548,'Pip opened the',26,cream,740)
text(279,548,'book and found',26,mint,800)
text(485,548,'two …',26,orange,800)

label(850,362,'02   DRAFT IN PARALLEL',mint,21)
text(850,402,'Meanwhile, ZAYA fills 16 blanks without peeking at',23,cream)
text(850,432,'the draft. With four tokens added, we skip four slots.',23,cream)
for(let i=0;i<16;i++){
  const active=i>=4 && i<11
  rect(850+42*i,453,37,42,7,active?gold:i<4?muted:'#354c67')
  text(868.5+42*i,481,String(i+1),20,active?navy:i<4?cream:sky,730,'middle')
}
line('M851 501v7h161v-7 M1313 501v7h203v-7',sky)
line('M1019 501v7h287v-7',gold)
text(932,539,'Skip 4',20,sky,650,'middle')
text(1163,539,'Next 7 guesses',21,gold,750,'middle')
text(1414,539,'Unused',20,sky,650,'middle')

line('M814 614V927','#acb9b5')
text(58,641,'Getting the NPU to work',39,navy,850)
const steps=[
  ['Connect the hardware','We linked Arm to Hexagon over FastRPC, shared the','weights and timed each projection on the NPU.'],
  ['Keep the story straight','When a guess fails, the model must rewind its memory','and attention cache to the last accepted token.'],
  ['Match the rounding','We fused activation rounding with the query, key and','value projections in a custom HVX vector kernel.']
]
steps.forEach(([title,a,b],i)=>{
  const y=683+i*98
  rect(60,y-25,36,36,18,[mint,gold,orange][i],navy)
  text(78,y+1,String(i+1),21,navy,800,'middle')
  text(113,y,title,24,navy,780)
  text(113,y+30,a,22)
  text(113,y+57,b,22)
})
text(851,641,'Did the tokens match?',39,navy,850)
text(852,679,'Green means every token and the stop reason matched',22)
text(852,706,'the reference. Both TiDAR modes scored the same.',22)
for(const [i,n] of [6,12].entries()){
  const y=728+47*i
  text(852,y+24,i?'Custom · 40 layers':'Standard NPU',22,navy,710)
  for(let j=0;j<14;j++) {
    const a=1074+j*26
    rect(a,y,21,29,5,j<n?green:'#ffe1c3',j<n?green:'#b55c21',1.5)
    if(j>=n) line(`M${a+5} ${y+20}l11 -11`,'#a14c19',2)
  }
  text(1536,y+25,n+' / 14',27,navy,820,'end')
}
text(852,848,'Tiny rounding changes can flip the next token. JSON',22)
text(852,875,'differed at token 1 and the long prompt at token 5.',22)
text(852,916,'The long prompt ran slower. The host still checks drafts.',21,green,750)
line('M60 951H1540',navy)
label(60,983,'ZENBOOK A16   /   Q4_K_M   /   40 LAYERS PROFILED ON HEXAGON',green,17)
label(1540,983,'github.com/JLuethe/snapdragon-x2-zaya-diffusion',navy,17,'end')
svg.push('</svg>')
writeFileSync(base+'.svg',svg.join('\n')+'\n')
for(const [ext,opts] of [['png',['-w','2880','-h','1800']],['pdf',['-f','pdf']]])
  execFileSync('rsvg-convert',[...opts,'-o',base+'.'+ext,base+'.svg'])
