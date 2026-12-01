// End-to-end check using Node >=22 and a local Chromium binary (UV_CHROME).
// Run: UV_CHROME=/path/to/chromium node tests/browser_whiteboards.mjs
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtemp, cp, readFile, writeFile, mkdir, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve, extname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createServer} from 'node:http';
import assert from 'node:assert/strict';
const project=fileURLToPath(new URL('..',import.meta.url));
const root=await mkdtemp(join(tmpdir(),'uv-browser-boards-'));
const chromePath=process.env.UV_CHROME;
if(!chromePath) throw new Error('Set UV_CHROME to a Chromium executable.');
const slideLevel=Number(process.env.UV_TEST_SLIDE_LEVEL || 2);
assert.ok(slideLevel===2 || slideLevel===3, 'UV_TEST_SLIDE_LEVEL must be 2 or 3.');
const headingMark='#'.repeat(slideLevel);
await cp(join(project,'_extensions','theme-uv'),join(root,'_extensions','theme-uv'),{recursive:true});
await mkdir(join(root,'parts'));
await writeFile(join(root,'_quarto.yml'),'project:\n  type: default\n');
await writeFile(join(root,'parts','_extra.qmd'),`${headingMark} Included\n\nIncluded slide.\n`);
await writeFile(join(root,'demo.qmd'),`---
title: Whiteboard browser test
lang: es-CL
slide-level: ${slideLevel}
format:
  theme-uv-revealjs:
    width: 1600
    height: 900
    center: false
---

${headingMark} Interactive

<input id="state" type="range" min="0" max="100" value="20" oninput="document.getElementById('dot').setAttribute('cx',this.value*3);document.getElementById('value').textContent=this.value">
<span id="value">20</span>

<svg width="500" height="200" viewBox="0 0 500 200"><rect width="500" height="200" fill="#eef2ff"/><circle id="dot" cx="60" cy="100" r="30" fill="blue"/></svg>

<canvas id="plot" width="500" height="150"></canvas>
<script>const ctx=document.getElementById('plot').getContext('2d');ctx.fillStyle='red';ctx.fillRect(20,20,200,100);</script>

::: {#def-capture name="Colour preservation"}
A definition with the theme's translucent background and shadow.
:::

::: {.notes}
PRIVATE speaker cue
:::

{{< include parts/_extra.qmd >}}

${headingMark} After {.center}

After the whiteboard.
`);
const env={...process.env,XDG_CACHE_HOME:join(root,'cache')};
const teacher=spawn('python3',[join(root,'_extensions/theme-uv/teach.py'),join(root,'demo.qmd'),'--no-browser','--port','0'],{env,cwd:root,stdio:['ignore','pipe','pipe']});
let log='';teacher.stderr.on('data',b=>{log+=b;});
const origin=await new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>reject(new Error('Teaching launcher timed out: '+log)),60000);
  teacher.stdout.on('data',b=>{log+=b;const m=log.match(/Teaching: (http:\/\/127\.0\.0\.1:\d+)/);if(m){clearTimeout(timer);resolve(m[1]);}});
  teacher.on('exit',code=>{clearTimeout(timer);reject(new Error('Teaching launcher exited '+code+': '+log));});
});
const staticServer=createServer(async(req,res)=>{
  const path=resolve(root,'.'+decodeURIComponent(new URL(req.url,'http://localhost').pathname));
  if(!path.startsWith(root+'/')){res.writeHead(403).end();return;}
  try {const data=await readFile(path);res.setHeader('Content-Type',({'.html':'text/html','.js':'application/javascript','.css':'text/css','.svg':'image/svg+xml'})[extname(path)]||'application/octet-stream');res.end(data);}catch{res.writeHead(404).end();}
});
await new Promise(resolve=>staticServer.listen(0,'127.0.0.1',resolve));
const studentOrigin=`http://127.0.0.1:${staticServer.address().port}`;
const chrome = spawn(chromePath, [
  '--headless', '--no-sandbox', '--disable-dev-shm-usage', '--disable-background-networking',
  '--remote-debugging-port=0', `--user-data-dir=${root}/browser-profile`
], {stdio: ['ignore', 'ignore', 'pipe']});

try {
  const endpoint = await new Promise((resolve, reject) => {
    let stderr = '';
    const timeout = setTimeout(() => reject(new Error('Chrome startup timeout')), 10000);
    chrome.stderr.on('data', bytes => {
      stderr += bytes.toString();
      const match = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
      if (match) { clearTimeout(timeout); resolve(match[1]); }
    });
    chrome.once('exit', code => reject(new Error(`Chrome exited ${code}: ${stderr}`)));
  });
  const socket = new WebSocket(endpoint);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  let id = 0;
  const pending = new Map();
  const exceptions = [];
  socket.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.method === 'Runtime.exceptionThrown') exceptions.push(message.params.exceptionDetails);
    if (message.method === 'Page.javascriptDialogOpening' && message.params.type==='beforeunload') send('Page.handleJavaScriptDialog',{accept:true},message.sessionId);
    if (!message.id) return;
    const {resolve, reject} = pending.get(message.id);
    pending.delete(message.id);
    message.error ? reject(new Error(JSON.stringify(message.error))) : resolve(message.result);
  };
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const requestId = ++id;
    pending.set(requestId, {resolve, reject});
    socket.send(JSON.stringify({id: requestId, method, params, sessionId}));
  });
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
  const command = (method, params) => send(method,params,sessionId);
  await command('Page.enable');
  await command('Runtime.enable');
  await command('Page.addScriptToEvaluateOnNewDocument',{source:`
    window.uvCaptureCalls=0;
    navigator.mediaDevices.getDisplayMedia=async()=>{
      window.uvCaptureCalls++;
      throw new Error('Annotations must not start screen sharing');
    };
  `});
  const evaluate = async (expression, session = sessionId, userGesture = false) => {
    const response = await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true, userGesture}, session);
    if (response.exceptionDetails) throw new Error(JSON.stringify(response.exceptionDetails));
    return response.result.value;
  };
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  async function screenshot(name) {
    if(!process.env.UV_TEST_OUTPUT) return;
    await mkdir(process.env.UV_TEST_OUTPUT,{recursive:true});
    const result=await command('Page.captureScreenshot');
    await writeFile(join(process.env.UV_TEST_OUTPUT,name+'.png'),Buffer.from(result.data,'base64'));
  }
  async function until(check) {
    for (let i = 0; i < 100; i++) { const value = await check(); if (value) return value; await pause(100); }
    throw new Error('Browser check timed out: '+JSON.stringify(await evaluate("({message:document.querySelector('#uv-board-message')?.textContent,captures:window.uvCaptureCalls})")));
  }

  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  const click=selector=>evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`,sessionId,true);
  const clickAt=async(x,y)=>{
    await command('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',clickCount:1});
    await command('Input.dispatchMouseEvent',{type:'mouseReleased',x,y,button:'left',clickCount:1});
  };
  const press=async(key,code,keyCode,modifiers=0)=>{
    const text=key==='Enter'?'\r':key.length===1&&!modifiers?key:undefined;
    await command('Input.dispatchKeyEvent',{type:'keyDown',key,code,windowsVirtualKeyCode:keyCode,modifiers,text});
    await command('Input.dispatchKeyEvent',{type:'keyUp',key,code,windowsVirtualKeyCode:keyCode,modifiers});
  };
  const navigate=async url=>{await evaluate('window.uvNavigationPending=true');await command('Page.navigate',{url});await until(()=>evaluate('!window.uvNavigationPending && Boolean(window.Reveal?.isReady())'));};
  const slideTo=async id=>evaluate(`(()=>{const i=Reveal.getIndices(document.getElementById(${JSON.stringify(id)}));Reveal.slide(i.h,i.v);})()`);
  const draw=async(offset=0)=>{
    const point=await evaluate(`(()=>{
      const stage=document.querySelector('.uv-board-stage'),r=stage.querySelector('svg').getBoundingClientRect(),v=document.querySelector('.uv-board-viewport').getBoundingClientRect(),p=document.querySelector('.uv-board-palette').getBoundingClientRect();
      const left=Math.max(r.left,v.left),top=Math.max(r.top,v.top),right=Math.min(r.right,v.right),bottom=Math.min(r.bottom,v.bottom);
      const clamp=(value,low,high)=>Math.max(low,Math.min(high,value));
      const x=clamp(left+100+${offset},left+10,right-110),y=clamp(top+100,top+10,bottom-110);
      const candidates=[{x,y},{x:clamp(p.right+40,left+10,right-110),y},{x,y:clamp(p.bottom+40,top+10,bottom-110)},{x:right-150,y:top+30}];
      const point=candidates.find(point=>[0,100].every(delta=>stage.contains(document.elementFromPoint(point.x+delta,point.y+delta))));
      return point || {error:'No unobstructed drawing area',stage:r.toJSON(),viewport:v.toJSON(),palette:p.toJSON()};
    })()`);
    assert.ok(!point.error,JSON.stringify(point));
    await command('Input.dispatchMouseEvent',{type:'mousePressed',x:point.x,y:point.y,button:'left',clickCount:1});
    await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:point.x+100,y:point.y+100,button:'left',buttons:1});
    await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:point.x+100,y:point.y+100,button:'left',clickCount:1});
  };
  const save=async()=>{await click('.uv-board-editor [data-action="save"]');await until(()=>evaluate('document.querySelector(".uv-board-status").textContent.startsWith("Guardado a las")'));};
  const closePrompt=async()=>{
    const closeButton=await evaluate("document.querySelector('.uv-board-editor [data-action=close]').getBoundingClientRect().toJSON()");
    await clickAt(closeButton.x+closeButton.width/2,closeButton.y+closeButton.height/2);
    await until(()=>evaluate('Boolean(document.querySelector(".uv-board-close-confirm[open]"))'));
    assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.uv-board-close-confirm[open] [data-action]'),b=>b.dataset.action)"),['save-close','delete-close','cancel-close']);
    assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  };
  const closeWith=async(action)=>{
    await closePrompt();
    await click(`.uv-board-close-confirm [data-action="${action}-close"]`);
    await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]") && !document.querySelector(".uv-board-close-confirm[open]")'));
  };
  const inlineBlank=async()=>{
    const layout=await evaluate("(()=>{const section=Reveal.getCurrentSlide(),editor=document.querySelector('.uv-board-editor[open]'),heading=section.querySelector('h1,h2,h3,h4,h5,h6'),stage=section.querySelector('.uv-board-stage'),viewport=section.querySelector('.uv-board-viewport'),title=heading?.getBoundingClientRect(),area=viewport?.getBoundingClientRect(),slide=document.querySelector('.reveal .slides').getBoundingClientRect();return {id:section.id,board:section.dataset.uvBoard,embedded:stage?.closest('section')===section,modal:editor?.matches(':modal'),title:heading?.textContent,titleVisible:!!title&&title.width>0&&title.height>0,titleAboveCanvas:!!area&&title.bottom<=area.top+2,insideSlide:!!area&&area.left>=slide.left-2&&area.right<=slide.right+2&&area.top>=slide.top-2&&area.bottom<=slide.bottom+2};})()");
    assert.ok(layout.board && layout.embedded && !layout.modal,JSON.stringify(layout));
    assert.ok(layout.titleVisible && layout.titleAboveCanvas && layout.insideSlide,JSON.stringify(layout));
    return layout;
  };
  const openLatest=async()=>{
    await click('[data-action="library"]');
    assert.equal(await evaluate("document.querySelectorAll('[data-action=resume]').length"),0);
    await click('.uv-board-card:last-child>button');
    await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  };
  await navigate(origin+'/demo.html');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-whiteboards-toolbar"))'));
  assert.equal(await evaluate("document.querySelector('meta[name=uv-slide-level]').content"),String(slideLevel));
  const headings=await evaluate("(()=>{const first=document.querySelector('#interactive').querySelector('h1,h2,h3,h4,h5,h6'),frame=document.querySelector('#after .uv-slide-frame'),centred=frame?.querySelector('h1,h2,h3,h4,h5,h6');return {first:first.tagName,centred:centred?.tagName,border:getComputedStyle(first).borderBottomWidth,centredBorder:centred&&getComputedStyle(centred).borderBottomWidth,font:getComputedStyle(first).fontSize,centredFont:centred&&getComputedStyle(centred).fontSize};})()");
  assert.equal(headings.first,`H${slideLevel}`);assert.equal(headings.centred,`H${slideLevel}`);
  assert.equal(headings.border,'2px');assert.equal(headings.centredBorder,'2px');
  assert.equal(headings.font,headings.centredFont);
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar>[data-action=library]').length"),0,'The generated title slide cannot accept annotations');
  assert.equal(await evaluate("document.querySelectorAll('[data-action=slide-laser]').length"),1,'The presenter laser is available even on slides without an annotation heading');
  await slideTo('interactive');
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar>[data-action=library]').length"),1,'An authored slide without an explicit ID still supports annotation');
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar .uv-board-count').length"),0);
  // Point directly at live slides without entering drawing mode or changing source/storage.
  const cleanSource=await readFile(join(root,'demo.qmd'),'utf8');
  assert.equal(await evaluate("document.querySelector('[data-action=slide-laser]').getAttribute('aria-pressed')"),'false');
  assert.ok(await evaluate("(()=>{const laser=document.querySelector('[data-action=slide-laser]').getBoundingClientRect(),boards=document.querySelector('[data-action=library]').getBoundingClientRect();return boards.bottom<=laser.top&&laser.left===boards.left;})()"),'Whiteboards button sits above the laser');
  await click('[data-action="slide-laser"]');
  await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:640,y:400});
  assert.ok(await evaluate("(()=>{const p=document.querySelector('.uv-slide-laser');return !p.hidden&&p.style.left==='640px'&&p.style.top==='400px'&&getComputedStyle(p).pointerEvents==='none';})()"));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-editor,.uv-board-view,.uv-board-library[open]').length"),0);
  const range=await evaluate("document.getElementById('state').getBoundingClientRect().toJSON()");
  await clickAt(range.x+range.width*.75,range.y+range.height/2);
  assert.ok(Number(await evaluate("document.getElementById('state').value"))>60,'Slide controls still work while pointing');
  await screenshot('laser-on-live-slide');
  await slideTo('after');
  assert.equal(await evaluate("document.querySelector('[data-action=slide-laser]').getAttribute('aria-pressed')"),'true');
  assert.ok(await evaluate("document.querySelector('.uv-slide-laser').hidden"));
  await slideTo('interactive');
  await click('[data-action="library"]');
  await press('Escape','Escape',27);
  await until(()=>evaluate('!document.querySelector(".uv-board-library[open]")'));
  assert.equal(await evaluate("document.querySelector('[data-action=slide-laser]').getAttribute('aria-pressed')"),'true','Escape in the menu dismisses the menu');
  await press('Escape','Escape',27);
  assert.equal(await evaluate("document.querySelector('[data-action=slide-laser]').getAttribute('aria-pressed')"),'false');
  assert.equal(await evaluate('Reveal.isOverview()'),false,'Escape switches off the laser before Reveal shortcuts');
  await click('[data-action="slide-laser"]');await click('[data-action="slide-laser"]');
  assert.equal(await evaluate("document.querySelector('[data-action=slide-laser]').getAttribute('aria-pressed')"),'false');
  assert.equal(await readFile(join(root,'demo.qmd'),'utf8'),cleanSource);
  assert.equal(await readFile(join(root,'demo_annotations/index.json'),'utf8').catch(error=>error.code==='ENOENT'?null:Promise.reject(error)),null);
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelector('.uv-board-library[open] strong').textContent"),'Pizarras');
  assert.equal(await evaluate("document.querySelector('.uv-board-current-heading').textContent"),'Esta diapositiva');
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar').getBoundingClientRect().left"),16);
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.uv-board-menu-actions>button'),b=>b.dataset.action)"),['annotate','blank','all']);
  assert.ok(await evaluate("(()=>{const menu=document.querySelector('.uv-board-menu').getBoundingClientRect(),icon=document.querySelector('.uv-whiteboards-toolbar>[data-action=library]').getBoundingClientRect(),main=document.querySelector('.uv-board-menu-main').getBoundingClientRect(),list=document.querySelector('.uv-board-menu-drawings').getBoundingClientRect();return menu.left===16&&menu.bottom<icon.top&&list.left>main.right&&menu.width<800;})()"));
  await screenshot('menu-beside-drawings');
  await evaluate("document.querySelector('.uv-board-library[open]').focus()");
  const catalogueSlide=await evaluate('Reveal.getCurrentSlide().id');
  for(const [key,code,keyCode] of [['ArrowRight','ArrowRight',39],[' ','Space',32],['o','KeyO',79],['b','KeyB',66]]) await press(key,code,keyCode);
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),catalogueSlide);
  assert.equal(await evaluate('Reveal.isOverview() || Reveal.isPaused()'),false);
  await press('Tab','Tab',9);
  assert.ok(await evaluate("Boolean(document.activeElement.closest('.uv-board-library[open]'))"));
  await evaluate("document.querySelector('.uv-board-library [data-action=all]').focus()");
  await press('Enter','Enter',13);
  await until(()=>evaluate("document.querySelector('.uv-board-library[open] strong')?.textContent==='Todas las pizarras'"));
  assert.ok(await evaluate("document.querySelector('.uv-board-catalogue[open]').getBoundingClientRect().width>600"));
  await press('Escape','Escape',27);
  await until(()=>evaluate('!document.querySelector(".uv-board-library[open]")'));
  assert.equal(await evaluate('Reveal.isOverview()'),false,'Escape must close the catalogue without opening slide overview');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),catalogueSlide);
  await click('[data-action="library"]');
  await clickAt(1300,300);
  await until(()=>evaluate('!document.querySelector(".uv-board-library[open]")'));
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),catalogueSlide);
  await until(()=>evaluate('document.querySelector(".uv-whiteboards-toolbar>[data-action=library]").getAttribute("aria-expanded")==="false"'));
  await press('ArrowRight','ArrowRight',39);
  assert.notEqual(await evaluate('Reveal.getCurrentSlide().id'),catalogueSlide,'Normal navigation must resume after closing the catalogue');
  await slideTo('interactive');
  await evaluate(`document.getElementById('state').value=80;document.getElementById('state').dispatchEvent(new Event('input'))`);
  await screenshot('slide');
  const definitionPoint=()=>evaluate("(()=>{const r=document.querySelector('#def-capture').getBoundingClientRect();return {x:Math.floor(r.right-25),y:Math.floor(r.top+25)}})()");
  const screenPixel=async point=>{
    const {data}=await command('Page.captureScreenshot');
    return evaluate(`(async()=>{const img=new Image();img.src='data:image/png;base64,${data}';await img.decode();const c=document.createElement('canvas');c.width=img.naturalWidth;c.height=img.naturalHeight;const ctx=c.getContext('2d');ctx.drawImage(img,0,0);return Array.from(ctx.getImageData(${point.x},${point.y},1,1).data);})()`);
  };
  const definitionBefore=await screenPixel(await definitionPoint());
  await click('[data-action="library"]');
  // A failed export must neither create a board nor assign an ID; retry remains available.
  const sourceBeforeCapture=await readFile(join(root,'demo.qmd'),'utf8');
  await evaluate("window.uvOriginalToCanvas=window.snapdom.toCanvas;window.snapdom.toCanvas=async()=>{throw new Error('Test export failed')}");
  await click('[data-action="annotate"]');
  await until(()=>evaluate("document.querySelector('#uv-board-message')?.textContent.includes('Test export failed') && !document.body.classList.contains('uv-capturing')"));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-editor[open]').length"),0);
  assert.equal(await readFile(join(root,'demo.qmd'),'utf8'),sourceBeforeCapture);
  assert.equal(await evaluate('window.uvCaptureCalls'),0);
  await evaluate('window.snapdom.toCanvas=window.uvOriginalToCanvas');
  if(!await evaluate('Boolean(document.querySelector(".uv-board-library[open]"))')) await click('[data-action="library"]');
  await click('[data-action="annotate"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate('window.uvCaptureCalls'),0,'Annotation export must not request screen sharing');
  // Frozen slide and ink occupy the original presentation canvas, without an inset frame.
  const slideBounds=await evaluate("document.querySelector('.reveal .slides').getBoundingClientRect().toJSON()");
  const annotationBounds=await evaluate("document.querySelector('.uv-board-stage').getBoundingClientRect().toJSON()");
  for(const key of ['x','y','width','height']) assert.ok(Math.abs(slideBounds[key]-annotationBounds[key])<2,JSON.stringify({slideBounds,annotationBounds}));
  await screenshot('annotation');
  const definitionAfter=await screenPixel(await definitionPoint());
  assert.ok(definitionAfter.every((value,i)=>Math.abs(value-definitionBefore[i])<=2),'The exported image must preserve the definition tint: '+JSON.stringify({definitionBefore,definitionAfter}));
  // Moving the palette cannot create ink or move the slide beneath it.
  const handle=await evaluate("document.querySelector('.uv-board-handle').getBoundingClientRect().toJSON()");
  await command('Input.dispatchMouseEvent',{type:'mousePressed',x:handle.x+18,y:handle.y+18,button:'left',clickCount:1});
  await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:50,y:50,button:'left',buttons:1});
  await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:50,y:50,button:'left',clickCount:1});
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline,.uv-board-stage svg circle').length"),0);
  assert.ok(await evaluate("document.querySelector('.uv-board-palette').getBoundingClientRect().top<100"));
  await command('Emulation.setDeviceMetricsOverride',{width:900,height:650,deviceScaleFactor:1,mobile:false});
  await pause(200);
  assert.ok(await evaluate("(()=>{const r=document.querySelector('.uv-board-viewport').getBoundingClientRect(),p=document.querySelector('.uv-board-palette').getBoundingClientRect();return r.x>=0&&r.y>=0&&r.right<=innerWidth&&r.bottom<=innerHeight&&p.x>=0&&p.y>=0&&p.right<=innerWidth&&p.bottom<=innerHeight;})()"));
  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  await pause(200);
  await click('.uv-board-options>summary');
  await pause(50);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-editor input[type=text],[data-action=paper],[data-action=top],[data-action=bottom]').length"),0,'Annotations do not offer a title or paper controls');
  assert.ok(await evaluate("(()=>{const r=document.querySelector('.uv-board-options>.uv-board-options-panel').getBoundingClientRect();return r.y>=0&&r.bottom<=innerHeight&&r.x>=0&&r.right<=innerWidth;})()"));
  await screenshot('floating-tools');
  await click('.uv-board-options>summary');
  await draw();
  await click('[data-action="undo"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),0);
  await click('[data-action="redo"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),1);
  // An open annotation exposes Save and Delete in its menu as well as drawing controls.
  assert.equal(await evaluate("document.querySelector('.uv-board-editor .uv-board-count')?.textContent"),'1');
  await click('.uv-board-editor .uv-board-launcher');
  assert.ok(await evaluate("Boolean(document.querySelector('[data-action=save-current]')&&document.querySelector('[data-action=delete-current]'))"));
  await click('[data-action="save-current"]');
  await until(()=>evaluate('!document.querySelector(".uv-board-library[open]") && document.querySelector(".uv-board-status").textContent.startsWith("Guardado a las")'));
  let catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  const annotation=catalogue.boards[0];
  assert.equal(annotation.kind,'annotation');
  const drawing=JSON.parse(await readFile(join(root,'demo_annotations',annotation.id,'1/drawing.json'),'utf8'));
  assert.equal(drawing.strokes.length,1);
  assert.ok(Math.abs(drawing.strokes[0].points[0][0]-100*drawing.width/annotationBounds.width)<1);
  assert.ok(Math.abs(drawing.strokes[0].points[0][1]-100*drawing.height/annotationBounds.height)<1);
  assert.match(await readFile(join(root,'demo.qmd'),'utf8'),new RegExp(headingMark+' Interactive \\{#'+annotation.parent+'\\}'));
  // Snapshot has the shifted blue point and the canvas's red rectangle.
  const pixelCheck=await evaluate(`(async()=>{const image=document.querySelector('.uv-board-stage img');await image.decode();const c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;const x=c.getContext('2d');x.drawImage(image,0,0);const p=x.getImageData(0,0,c.width,c.height).data;let red=0,blue=0;for(let i=0;i<p.length;i+=4){if(p[i]>220&&p[i+1]<50&&p[i+2]<50)red++;if(p[i]<50&&p[i+1]<50&&p[i+2]>220)blue++;}return {red,blue,width:c.width,height:c.height};})()`);
  assert.ok(pixelCheck.red>1000&&pixelCheck.blue>500,JSON.stringify(pixelCheck));
  const firstBackground=await evaluate("document.querySelector('.uv-board-stage img').src");
  // Even an unchanged saved annotation asks before closing; Cancel and Escape keep it open.
  await closePrompt();
  await screenshot('close-save-delete-prompt');
  await click('[data-action="cancel-close"]');
  await until(()=>evaluate('!document.querySelector(".uv-board-close-confirm[open]")'));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-editor[open] svg polyline').length"),1);
  assert.ok(await evaluate("document.activeElement.matches('.uv-board-editor [data-action=close]')"));
  await closePrompt();
  await press('Escape','Escape',27);
  await until(()=>evaluate('!document.querySelector(".uv-board-close-confirm[open]")'));
  assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate('Reveal.isOverview()'),false);
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards[0].revision,1);
  await closeWith('save');
  assert.equal(await evaluate("document.getElementById('state').value"),'80');
  // Each annotation exports the current controller state into a fresh image.
  const blueCentre=()=>evaluate(`(async()=>{const image=document.querySelector('.uv-board-stage img');await image.decode();const c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;const ctx=c.getContext('2d');ctx.drawImage(image,0,0);const p=ctx.getImageData(0,0,c.width,c.height).data;let sum=0,count=0;for(let i=0;i<p.length;i+=4)if(p[i]<50&&p[i+1]<50&&p[i+2]>220){sum+=(i/4)%c.width;count++;}return sum/count/c.width;})()`);
  await evaluate("document.getElementById('state').value=20;document.getElementById('state').dispatchEvent(new Event('input'))");
  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:2,mobile:false});
  await pause(200);
  await click('[data-action="library"]');await click('[data-action="annotate"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate('window.uvCaptureCalls'),0);
  // Retina export should use two pixels per visible CSS pixel, without multiplying DPR twice.
  const highDpi=await evaluate("(async()=>{const image=document.querySelector('.uv-board-stage img');await image.decode();const bounds=document.querySelector('.reveal .slides').getBoundingClientRect();return {width:image.naturalWidth,height:image.naturalHeight,scaleX:image.naturalWidth/bounds.width,scaleY:image.naturalHeight/bounds.height};})()");
  assert.ok(Math.abs(highDpi.scaleX-2)<0.01 && Math.abs(highDpi.scaleY-2)<0.01,JSON.stringify(highDpi));
  assert.ok(Math.max(highDpi.width,highDpi.height)<=4096,JSON.stringify(highDpi));
  const secondCentre=await blueCentre();
  const secondBackground=await evaluate("document.querySelector('.uv-board-stage img').src");
  assert.notEqual(firstBackground,secondBackground,'Changing a control must produce a fresh snapshot');
  await evaluate(`document.querySelector('.uv-board-stage img').src=${JSON.stringify(firstBackground)}`);
  const firstCentre=await blueCentre();
  assert.ok(firstCentre-secondCentre>0.08,JSON.stringify({firstCentre,secondCentre}));
  await evaluate(`document.querySelector('.uv-board-stage img').src=${JSON.stringify(secondBackground)}`);
  await draw();
  // Delete from the close prompt removes a new annotation without another confirmation.
  await closeWith('delete');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),'interactive');
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.length,1);
  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  await pause(200);
  // Reopening preserves the saved background and editable strokes.
  await click('[data-action="library"]');await click('.uv-board-card>button');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open] svg polyline"))'));
  assert.equal(await evaluate('window.uvCaptureCalls'),0);
  assert.equal(await evaluate("document.querySelector('.uv-board-stage img').src"),firstBackground);
  await draw(150);await save();
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[0].revision,2);
  // Failed Save from the close prompt keeps the editor and ink open; editor Escape retries safely.
  await draw(300);
  await evaluate("window.originalFetch=window.fetch;window.fetch=(url,options)=>String(url).endsWith('/_uv/api/save')?Promise.reject(new Error('Test offline')):window.originalFetch(url,options)");
  await closePrompt();
  await click('[data-action="save-close"]');
  await until(()=>evaluate("document.querySelector('.uv-board-status').textContent==='Cambios sin guardar' && !document.querySelector('#uv-board-message').hidden"));
  assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-close-confirm[open]').length"),0);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),3);
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[0].revision,2);
  await evaluate('window.fetch=window.originalFetch');
  await press('Escape','Escape',27);
  await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]")'));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[0].revision,3);
  assert.equal(await evaluate('Reveal.isOverview()'),false);
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar>[data-action=library]').length"),1);
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),1);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card .uv-board-warning').length"),0);
  assert.equal(await evaluate("document.querySelectorAll('[data-action=resume]').length"),0);
  // The thumbnail includes the newest ink, without a duplicate saved-version card.
  assert.equal(await evaluate("(async()=>{const text=await (await fetch(document.querySelector('.uv-board-card img').src)).text();return new DOMParser().parseFromString(text,'image/svg+xml').querySelectorAll('polyline').length;})()"),3);
  await screenshot('single-whiteboard-menu');
  // Reopening and closing unchanged ink does not save another revision.
  await click('.uv-board-card:last-child>button');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),3);
  await closeWith('save');
  await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]")'));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[0].revision,3);
  // A new blank board immediately opens inside its own slide, beneath its visible title.
  await click('[data-action="library"]');await click('[data-action="blank"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  const newBlank=await inlineBlank();
  assert.notEqual(newBlank.id,'interactive');
  assert.ok(newBlank.title.includes('Pizarra'));
  await evaluate("document.querySelector('.uv-board-editor [data-tool=pen]').focus()");
  await press('ArrowRight','ArrowRight',39);
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),newBlank.id,'Drawing on a nonmodal blank board still blocks slide-navigation keys');
  assert.equal(await evaluate('Reveal.getCurrentSlide().previousElementSibling.id'),'interactive');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),1);
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.length,1,'The new board is local until saved');
  assert.equal(await evaluate('window.uvCaptureCalls'),0,'Blank boards do not request screen sharing');
  await click('.uv-board-options>summary');
  newBlank.title='Desarrollo de la demostración';
  await evaluate(`(()=>{const input=document.querySelector('.uv-board-options-panel input[type=text]');input.value=${JSON.stringify(newBlank.title)};input.dispatchEvent(new Event('input'));})()`);
  await click('.uv-board-options>summary');
  assert.equal(await evaluate('Reveal.getCurrentSlide().querySelector("h1,h2,h3,h4,h5,h6").textContent'),newBlank.title,'Editing the title updates the visible slide heading');
  await command('Emulation.setDeviceMetricsOverride',{width:900,height:650,deviceScaleFactor:1,mobile:false});
  await pause(200);await inlineBlank();
  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  await pause(200);await inlineBlank();
  // Exercise keyboard positioning of the floating toolbar.
  await evaluate("document.querySelector('.uv-board-handle').focus()");
  for(let i=0;i<6;i++) await command('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowDown',code:'ArrowDown',windowsVirtualKeyCode:40,modifiers:8});
  await click('[data-action="extend"]');await draw();
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),1);
  await screenshot('blank-board');
  // Save in the close prompt persists a new blank board, including its extended height.
  await closeWith('save');
  await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]")'));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[1].revision,1);
  assert.equal(catalogue.boards[1].height,1800);
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),catalogue.boards[1].id,'Saving and closing stays on the whiteboard slide');
  assert.equal(await evaluate('Reveal.getCurrentSlide().querySelector("h1,h2,h3,h4,h5,h6").textContent'),newBlank.title);
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),1);
  await slideTo('interactive');
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),1);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card .uv-board-warning').length"),0);
  assert.equal(await evaluate("document.querySelector('.uv-board-card').dataset.boardId"),annotation.id);
  await screenshot('annotations-only-preview');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-menu [data-action=blank]').length"),0);
  assert.equal(await evaluate("document.querySelector('[data-action=go-board]').textContent"),'Ir a la pizarra');
  await click('[data-action="go-board"]');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),catalogue.boards[1].id);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-library[open],.uv-board-editor[open]').length"),0);
  await slideTo('interactive');
  // Saved drawings belong to their parent slide.
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar .uv-board-count')?.textContent"),'1','The blank board is excluded from the annotation badge');
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar>[data-action=library]').getAttribute('aria-label')"),'Pizarras (1)');
  await slideTo('after');
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar .uv-board-count').length"),0);
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar>[data-action=library]').getAttribute('aria-label')"),'Pizarras (0)');
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),0);
  await click('[data-action="all"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),2);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card .uv-board-warning').length"),0);
  await click('[data-action="close-library"]');
  await slideTo('interactive');
  await pause(400);
  await evaluate('window.uvBeforeReload=true');
  await command('Page.reload',{ignoreCache:true});
  await until(()=>evaluate('!window.uvBeforeReload && Boolean(window.Reveal?.isReady()) && Boolean(document.querySelector(".uv-whiteboards-toolbar"))'));
  await slideTo('interactive');
  await until(()=>evaluate('document.querySelector(".uv-whiteboards-toolbar>[data-action=library]")?.getAttribute("aria-label")==="Pizarras (1)"'));
  await slideTo(catalogue.boards[1].id);
  await click('[data-action="library"]');
  await click('[data-action="edit-current"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),1);
  const reopenedBlank=await inlineBlank();
  assert.equal(reopenedBlank.id,catalogue.boards[1].id);
  await evaluate("document.querySelector('.uv-board-viewport').scrollTop=100000");
  const blankScroll=await evaluate("document.querySelector('.uv-board-viewport').scrollTop");
  assert.ok(blankScroll>0,'An extended inline whiteboard scrolls beneath its title');
  await draw(200);await save();
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),reopenedBlank.id,'Saving keeps the inline whiteboard active');
  assert.ok(Math.abs(await evaluate("document.querySelector('.uv-board-viewport').scrollTop")-blankScroll)<2,'Saving preserves the current scroll position');
  await inlineBlank();
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),2);
  const savedBlank=JSON.parse(await readFile(join(root,'demo_annotations',catalogue.boards[1].id,'2/drawing.json'),'utf8'));
  assert.equal(savedBlank.strokes.length,2);
  assert.ok(savedBlank.strokes[1].points.some(point=>point[1]>900),'Ink in the extended lower area must be saved');
  await screenshot('inline-blank-scrolled');
  await closeWith('save');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),reopenedBlank.id);
  assert.ok(Math.abs(await evaluate("Reveal.getCurrentSlide().querySelector('.uv-board-slide-scroll').scrollTop")-blankScroll)<2,'Closing retains the visible part of the whiteboard');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),1);
  assert.equal(await evaluate("document.querySelector('[data-uv-slide-id]').nextElementSibling.dataset.uvBoard!==undefined"),true);
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[1].height,1800);
  // The same single entry point is available on inserted board slides and other slides.
  await slideTo(catalogue.boards[1].id);
  assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar>[data-action=library]').length"),1);
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar>[data-action=library]').getAttribute('aria-label')"),'Pizarras (1)');
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),0);
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.uv-board-menu-actions>button'),b=>b.dataset.action)"),['edit-current','delete-current']);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-menu [data-action=all],.uv-board-menu [data-action=annotate],.uv-board-menu [data-action=blank],.uv-board-menu [data-action=save-current]').length"),0);
  await click('[data-action="edit-current"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await inlineBlank();
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),2,'Reopening preserves both upper and lower ink');
  assert.ok(Math.abs(await evaluate("document.querySelector('.uv-board-viewport').scrollTop")-blankScroll)<2,'Reopening preserves the current scroll position');
  await click('.uv-board-editor .uv-board-launcher');
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.uv-board-menu-actions>button'),b=>b.dataset.action)"),['delete-current']);
  await press('Escape','Escape',27);
  // Navigating away saves inline work; failure returns to the board with all ink intact.
  await draw(350);
  await evaluate("if(document.querySelector('#uv-board-message')) document.querySelector('#uv-board-message').hidden=true;window.originalFetch=window.fetch;window.fetch=(url,options)=>String(url).endsWith('/_uv/api/save')?Promise.reject(new Error('Test navigation offline')):window.originalFetch(url,options)");
  await slideTo('after');
  await until(()=>evaluate("Boolean(document.querySelector('.uv-board-editor[open]')) && !document.querySelector('#uv-board-message').hidden && document.querySelector('#uv-board-message').textContent.startsWith('El servidor de enseñanza no está disponible.')"));
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),reopenedBlank.id);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),3);
  await evaluate('window.fetch=window.originalFetch');
  await slideTo('after');
  await until(()=>evaluate("!document.querySelector('.uv-board-editor[open]') && Reveal.getCurrentSlide().id==='after'"));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards[1].revision,3);
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations',catalogue.boards[1].id,'3/drawing.json'),'utf8')).strokes.length,3);
  assert.equal(await evaluate("document.querySelector('.uv-whiteboards-toolbar>[data-action=library]').getAttribute('aria-label')"),'Pizarras (0)');
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),0);
  await click('[data-action="all"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),2);
  await click('[data-action="close-library"]');
  // Every opening starts with this slide, even after browsing the whole lecture.
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelector('.uv-board-library[open] strong').textContent"),'Pizarras');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),0);
  await click('[data-action="close-library"]');
  await slideTo('interactive');
  // The browser's keyboard cannot advance the underlying presentation while drawing.
  await openLatest();
  const beforeSlide=await evaluate('Reveal.getCurrentSlide().id');
  await evaluate("document.querySelector('.uv-board-editor [data-tool=pen]').focus()");
  await command('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowRight',code:'ArrowRight',windowsVirtualKeyCode:39});
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),beforeSlide);
  await closeWith('save');
  // Delete affects only the chosen annotation, confirms first, and survives a reload.
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-menu [data-action=blank]').length"),0);
  await click('[data-action="annotate"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await draw();await save();
  const extraCatalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  const extra=extraCatalogue.boards.at(-1);
  await click('.uv-board-editor .uv-board-launcher');
  await click('[data-action="delete-current"]');
  await until(()=>evaluate('Boolean(document.querySelector("[data-action=confirm-delete]"))'));
  await press('Escape','Escape',27);
  assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]") && document.querySelector(".uv-board-menu[open]"))'));
  assert.equal(await evaluate('Reveal.isOverview()'),false);
  await click('[data-action="delete-current"]');
  await click('[data-action="confirm-delete"]');
  await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]") && !document.querySelector(".uv-board-library[open]")'));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards.length,2);
  assert.ok(catalogue.boards.every(b=>b.id!==extra.id));
  assert.ok((await readFile(join(root,'demo_annotations',extra.id,'1/drawing.json'),'utf8')).length>0);
  // The close prompt can also delete a saved annotation and its current unsaved changes.
  await click('[data-action="library"]');await click('[data-action="annotate"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await draw();await save();
  const closeDeleted=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.at(-1);
  await draw(150);
  // A pending save must finish before deletion, so its response cannot resurrect the annotation.
  await evaluate("window.originalFetch=window.fetch;window.fetch=(url,options)=>String(url).endsWith('/_uv/api/save')?new Promise((resolve,reject)=>{window.releaseSave=()=>window.originalFetch(url,options).then(resolve,reject)}):window.originalFetch(url,options)");
  await click('.uv-board-editor [data-action="save"]');
  await until(()=>evaluate("typeof window.releaseSave==='function'"));
  await closePrompt();await click('[data-action="delete-close"]');
  assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await click('.uv-board-editor [data-action="close"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-close-confirm[open]').length"),0,'Pending deletion blocks a second close action');
  await evaluate('window.fetch=window.originalFetch;window.releaseSave()');
  await until(()=>evaluate('!document.querySelector(".uv-board-editor[open]") && !document.querySelector(".uv-board-close-confirm[open]")'));
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards.length,2);
  assert.ok(catalogue.boards.every(board=>board.id!==closeDeleted.id));
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),'interactive');
  // The anchored menu fits narrow screens, where its two panels stack.
  await command('Emulation.setDeviceMetricsOverride',{width:320,height:480,deviceScaleFactor:1,mobile:false});
  await click('[data-action="library"]');
  assert.ok(await evaluate("(()=>{const r=document.querySelector('.uv-board-menu[open]').getBoundingClientRect();return r.x>=0&&r.y>=0&&r.right<=innerWidth&&r.bottom<=innerHeight;})()"));
  await screenshot('menu-mobile');
  await press('Escape','Escape',27);
  await command('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  // Source IDs assigned during this session and new saves survive reload/export.
  await navigate(origin+'/demo.html?print-pdf&uv-annotations=1');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),3);
  // Missing token, hostile Origin and arbitrary paths cannot write source files.
  assert.equal((await fetch(origin+'/_uv/api/save',{method:'POST',body:'{}'})).status,403);
  assert.equal((await fetch(origin+'/_uv/api/delete',{method:'POST',body:'{}'})).status,403);
  const sess=await evaluate("JSON.parse(document.getElementById('uv-whiteboards-session').textContent)");
  assert.equal((await fetch(origin+'/_uv/api/save',{method:'POST',headers:{'X-UV-Token':sess.token,Origin:'https://example.com'},body:'{}'})).status,403);
  // Draft and student decks obey their separate drawing and presenter rules.
  {
  const manifestPath=join(root,'demo_annotations/index.json');
  const manifestBeforeStudents=await readFile(manifestPath,'utf8');
  const sourceBeforeStudents=await readFile(join(root,'demo.qmd'),'utf8');
  const reordered=JSON.parse(manifestBeforeStudents);
  reordered.boards.sort((a,b)=>Number(b.kind==='blank')-Number(a.kind==='blank'));
  await writeFile(manifestPath,JSON.stringify(reordered)); // Board insertion order must not dictate student slide order.
  for(const mode of ['draft','clean','annotated']) {
    await new Promise((resolve,reject)=>{
      const render=spawn('quarto',['render','demo.qmd','-M','mode:'+mode,'--output',mode+'.html'],{cwd:root,env,stdio:['ignore','pipe','pipe']});let logs='';render.stdout.on('data',b=>logs+=b);render.stderr.on('data',b=>logs+=b);render.on('exit',code=>code?reject(new Error(logs)):resolve());
    });
    const html=await readFile(join(root,mode+'.html'),'utf8');
    assert.ok(!html.includes('uv-whiteboards-session'));
    if(mode!=='draft') assert.ok(!html.includes('PRIVATE speaker cue')&&!html.includes(root));
    assert.ok(html.includes(`<meta name="uv-presentation-mode" content="${mode}">`));
  }
  await writeFile(manifestPath,manifestBeforeStudents);
  assert.equal(await readFile(join(root,'demo.qmd'),'utf8'),sourceBeforeStudents,'Student rendering never edits source IDs');
  const noStudentControls=async()=>{
    assert.equal(await evaluate("document.querySelectorAll('.uv-whiteboards-toolbar,.uv-board-editor,.uv-board-inline-open,.uv-slide-laser,[data-action=library],[data-action=slide-laser],[data-tool]').length"),0);
    assert.equal(await evaluate("Reveal.hasPlugin('notes') || Reveal.getConfig().showNotes"),false,'Student modes disable Speaker View');
    assert.equal(await evaluate('window.uvCaptureCalls'),0,'Student modes never request screen capture');
  };
  await navigate(studentOrigin+'/draft.html');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board],.uv-whiteboards-toolbar,.uv-board-editor,.uv-slide-laser').length"),0,'Draft shows neither saved drawings nor drawing controls');
  assert.equal(await evaluate("JSON.parse(document.getElementById('uv-whiteboards-data').textContent).boards.length"),0,'Draft output contains no saved previews');
  await slideTo(annotation.parent);
  assert.ok(await evaluate("Boolean(document.querySelector('.uv-source-link') && document.querySelector('.notes'))"),'Draft keeps source links and speaker notes');
  await screenshot('draft-without-drawings');
  await navigate(studentOrigin+'/draft.html?print-pdf&uv-annotations=1');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board],.uv-whiteboards-toolbar,.uv-board-editor,.uv-slide-laser').length"),0,'Print and annotation query strings cannot add drawings to draft');
  await navigate(studentOrigin+'/clean.html');
  await noStudentControls();
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),0);
  assert.equal(await evaluate("JSON.parse(document.getElementById('uv-whiteboards-data').textContent).boards.length"),0,'Clean output contains no saved preview payload');
  await slideTo(annotation.parent);
  await evaluate("document.getElementById('state').value=44;document.getElementById('state').dispatchEvent(new Event('input'))");
  assert.equal(await evaluate("document.getElementById('value').textContent"),'44','Clean slides keep live controls');
  await screenshot('clean-student-slide');
  await navigate(studentOrigin+'/clean.html?print-pdf&uv-annotations=1');
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),0,'Query strings cannot add notes to a clean deck');
  await navigate(studentOrigin+'/annotated.html');
  await noStudentControls();
  const blank=catalogue.boards.find(board=>board.kind==='blank');
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('section[data-uv-board]'),s=>s.dataset.uvBoard)"),[annotation.id,blank.id],'Annotations precede the whiteboard even when it was stored first');
  await slideTo(annotation.parent);
  assert.equal(await evaluate('Reveal.getCurrentSlide().nextElementSibling.dataset.uvBoard'),annotation.id);
  await press('ArrowRight','ArrowRight',39);
  assert.equal(await evaluate('Reveal.getCurrentSlide().dataset.uvBoard'),annotation.id,'Normal slide navigation reaches each annotation');
  assert.ok(await evaluate('Boolean(!Reveal.getCurrentSlide().querySelector("h1,h2,h3,h4,h5,h6") && Reveal.getCurrentSlide().querySelector("img"))'),'Saved annotations display their captured slide without an extra heading');
  await screenshot('annotated-student-annotation');
  await press('ArrowRight','ArrowRight',39);
  assert.equal(await evaluate('Reveal.getCurrentSlide().dataset.uvBoard'),blank.id);
  assert.equal(await evaluate('Reveal.getCurrentSlide().querySelector("h1,h2,h3,h4,h5,h6").textContent'),blank.title,'Blank whiteboards retain their own title');
  assert.ok(await evaluate("(()=>{const area=Reveal.getCurrentSlide().querySelector('.uv-board-slide-scroll');area.scrollTop=100000;return area.scrollTop>0})()"),'Students can scroll an extended whiteboard');
  await screenshot('annotated-student-whiteboard');
  await noStudentControls();
  await navigate(studentOrigin+'/annotated.html?print-pdf');
  await pause(1500);
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('section[data-uv-board]'),s=>s.id)"),[annotation.id,blank.id,blank.id+'-1'],'Annotated print output includes notes followed by all whiteboard pages');
  const pdf=await command('Page.printToPDF',{printBackground:true,preferCSSPageSize:true});
  assert.ok(Buffer.from(pdf.data,'base64').length>10000);
  if(process.env.UV_TEST_OUTPUT) {
    await mkdir(process.env.UV_TEST_OUTPUT,{recursive:true});
    await writeFile(join(process.env.UV_TEST_OUTPUT,'annotated.pdf'),Buffer.from(pdf.data,'base64'));
  }
  }
  // Deleting a blank board restores its parent slide without creating a replacement.
  await navigate(origin+'/demo.html');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-whiteboards-toolbar"))'));
  await slideTo(catalogue.boards[1].id);
  await click('.present .uv-board-inline-open');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await inlineBlank();
  await click('.uv-board-editor .uv-board-launcher');
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.uv-board-menu-actions>button'),b=>b.dataset.action)"),['delete-current']);
  assert.equal(await evaluate("document.querySelector('[data-action=delete-current]').textContent"),'Eliminar');
  await screenshot('blank-delete-menu');
  await press('Escape','Escape',27);
  // Failed Delete from the close prompt preserves the saved board and editable ink.
  await evaluate("if(document.querySelector('#uv-board-message')) document.querySelector('#uv-board-message').hidden=true;window.originalFetch=window.fetch;window.fetch=(url,options)=>String(url).endsWith('/_uv/api/delete')?Promise.reject(new Error('Test delete offline')):window.originalFetch(url,options)");
  const blankStrokes=await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length");
  await closePrompt();
  await click('[data-action="delete-close"]');
  await until(()=>evaluate("!document.querySelector('#uv-board-message').hidden && document.querySelector('#uv-board-message').textContent.startsWith('El servidor de enseñanza no está disponible.')"));
  assert.ok(await evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-stage svg polyline').length"),blankStrokes);
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.length,2);
  await evaluate('window.fetch=window.originalFetch');
  await closeWith('delete');
  assert.equal(await evaluate('document.querySelectorAll("section[data-uv-board]").length'),0);
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),'interactive');
  catalogue=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8'));
  assert.equal(catalogue.boards.length,1);
  assert.equal(catalogue.boards[0].kind,'annotation');
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),1);
  assert.ok(await evaluate("Boolean(document.querySelector('[data-action=blank]'))"));
  // A never-saved blank board is deleted from both its temporary slide and recovery storage.
  await click('[data-action="blank"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-editor[open]"))'));
  await inlineBlank();
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),1);
  await draw();await pause(400);
  await closeWith('delete');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),'interactive');
  await evaluate('window.uvBeforeReload=true');
  await command('Page.reload',{ignoreCache:true});
  await until(()=>evaluate('!window.uvBeforeReload && Boolean(window.Reveal?.isReady()) && Boolean(document.querySelector(".uv-whiteboards-toolbar"))'));
  await slideTo('interactive');
  await pause(400);
  await click('[data-action="library"]');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card').length"),1);
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-card[data-draft]').length"),0);
  assert.equal(await evaluate("document.querySelectorAll('section[data-uv-board]').length"),0);
  // Drawing tools: persist geometry/paper, transform selections, and keep the laser temporary.
  {
  await click('[data-action="blank"]');
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-inline-editor[open]"))'));
  await inlineBlank();
  const toolsHandle=await evaluate("document.querySelector('.uv-board-handle').getBoundingClientRect().toJSON()");
  await command('Input.dispatchMouseEvent',{type:'mousePressed',x:toolsHandle.x+18,y:toolsHandle.y+18,button:'left',clickCount:1});
  await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:40,y:40,button:'left',buttons:1});
  await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:40,y:40,button:'left',clickCount:1});
  const inkDrag=async(a,b)=>{
    const r=await evaluate("document.querySelector('.uv-board-stage>svg').getBoundingClientRect().toJSON()");
    const size=await evaluate("document.querySelector('.uv-board-stage>svg').viewBox.baseVal.height");
    const p=([x,y])=>({x:r.x+x*r.width/1600,y:r.y+y*r.height/size});
    const start=p(a),end=p(b);
    assert.ok(await evaluate(`Boolean(document.elementFromPoint(${start.x},${start.y})?.closest('.uv-board-stage'))`),'Tool gesture must reach the visible canvas');
    await command('Input.dispatchMouseEvent',{type:'mousePressed',...start,button:'left',clickCount:1});
    await command('Input.dispatchMouseEvent',{type:'mouseMoved',...end,button:'left',buttons:1});
    await command('Input.dispatchMouseEvent',{type:'mouseReleased',...end,button:'left',clickCount:1});
  };
  const inkState=()=>evaluate("Array.from(document.querySelectorAll('.uv-board-stage [data-ink]'),n=>n.outerHTML)");
  const setPaper=async value=>{
    await evaluate(`(()=>{const p=document.querySelector('[data-action=paper]');p.value=${JSON.stringify(value)};p.dispatchEvent(new Event('change'));})()`);
  };
  assert.ok(await evaluate("Boolean(document.querySelector('.uv-board-editor input[type=text]'))"));
  await setPaper('ruled');
  assert.equal(await evaluate("document.querySelector('.uv-board-stage pattern path').getAttribute('d')"),'M0 0H40');
  await setPaper('grid');
  assert.equal(await evaluate("document.querySelector('.uv-board-stage pattern path').getAttribute('d')"),'M40 0H0V40');
  await click('[data-action="undo"]');
  assert.equal(await evaluate("document.querySelector('[data-action=paper]').value"),'ruled');
  await click('[data-action="redo"]');
  assert.equal(await evaluate("document.querySelector('[data-action=paper]').value"),'grid');
  // Preset colours are quick to choose; the rainbow retains the native custom picker.
  await click('.uv-board-colours>summary');
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-colours [data-colour]').length"),10);
  assert.equal(await evaluate("document.querySelector('.uv-board-colours [aria-pressed=true]').dataset.colour"),'#c62828');
  assert.ok(await evaluate("(()=>{const p=document.querySelector('.uv-board-colour-panel').getBoundingClientRect();return p.width>0&&p.x>=0&&p.right<=innerWidth&&p.y>=0&&p.bottom<=innerHeight;})()"));
  assert.ok(await evaluate("(()=>{const input=document.querySelector('.uv-board-custom-colour input[type=color]'),r=input.getBoundingClientRect();return r.width>0&&r.height>0&&input.getAttribute('aria-label')==='Más colores…';})()"));
  await screenshot('ten-colours-and-rainbow');
  await press('Escape','Escape',27);
  assert.ok(await evaluate("!document.querySelector('.uv-board-colours').open && Boolean(document.querySelector('.uv-board-editor[open]'))"),'Escape dismisses colours while keeping the drawing open');
  await click('.uv-board-colours>summary');await click('[data-colour="#1565c0"]');
  assert.ok(await evaluate("!document.querySelector('.uv-board-colours').open && document.querySelector('.uv-board-colours>summary').getAttribute('aria-label').includes('Azul')"));
  await click('[data-tool="highlighter"]');
  assert.equal(await evaluate("document.querySelector('.uv-board-colours input[type=color]').value"),'#fbc02d');
  await click('[data-tool="pen"]');
  assert.equal(await evaluate("document.querySelector('.uv-board-colours input[type=color]').value"),'#1565c0','Pen and highlighter keep separate colours');
  await click('.uv-board-colours>summary');
  await evaluate("(()=>{const input=document.querySelector('.uv-board-custom-colour input');input.value='#7346b8';input.dispatchEvent(new Event('input'));input.dispatchEvent(new Event('change'));})()");
  assert.equal(await evaluate("document.querySelectorAll('.uv-board-colours [data-colour][aria-pressed=true]').length"),0);
  assert.ok(await evaluate("document.querySelector('.uv-board-custom-colour').classList.contains('uv-board-custom-selected') && document.querySelector('.uv-board-colours>summary').getAttribute('aria-label').includes('#7346b8')"));
  await click('[data-tool="highlighter"]');await inkDrag([100,150],[450,150]);
  assert.equal(await evaluate("document.querySelector('[data-ink=highlighter]').getAttribute('opacity')"),'0.3');
  assert.equal(await evaluate("document.querySelector('[data-ink=highlighter]').getAttribute('stroke')"),'#fbc02d');
  assert.ok(Number(await evaluate("document.querySelector('[data-ink=highlighter]').getAttribute('stroke-width')"))>3);
  for(const [kind,a,b] of [['line',[100,260],[450,260]],['arrow',[600,150],[900,250]],['rectangle',[600,350],[900,550]],['ellipse',[1050,350],[1400,550]]]) {
    await click('.uv-board-shapes>summary');await click(`[data-tool="${kind}"]`);await inkDrag(a,b);
    assert.ok(await evaluate(`Boolean(document.querySelector('.uv-board-stage [data-ink=${kind}]'))`));
  }
  const originalGeometry=await inkState();
  assert.equal(originalGeometry.length,5);
  await click('[data-tool="select"]');await inkDrag([560,310],[1460,600]);
  assert.equal(await evaluate("document.querySelectorAll('[data-resize]').length"),4);
  await inkDrag([1000,450],[980,480]);
  const movedGeometry=await inkState();
  assert.deepEqual(movedGeometry.slice(0,3),originalGeometry.slice(0,3),'Only selected shapes move');
  assert.notDeepEqual(movedGeometry.slice(3),originalGeometry.slice(3));
  const corner=await evaluate("document.querySelector('[data-resize=se]').getBoundingClientRect().toJSON()");
  await command('Input.dispatchMouseEvent',{type:'mousePressed',x:corner.x+corner.width/2,y:corner.y+corner.height/2,button:'left',clickCount:1});
  await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:corner.x-90,y:corner.y-40,button:'left',buttons:1});
  await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:corner.x-90,y:corner.y-40,button:'left',clickCount:1});
  const resizedGeometry=await inkState();assert.notDeepEqual(resizedGeometry,movedGeometry);
  await press('z','KeyZ',90,2);assert.deepEqual(await inkState(),movedGeometry,'Undo restores geometry without mutating older snapshots');
  await press('Z','KeyZ',90,10);assert.deepEqual(await inkState(),resizedGeometry);
  await press('a','KeyA',65,2);await press('Delete','Delete',46);assert.equal((await inkState()).length,0);
  await click('[data-action="undo"]');assert.deepEqual(await inkState(),resizedGeometry);
  await click('[data-tool="erase"]');
  const rect=await evaluate("document.querySelector('[data-ink=rectangle]').getBoundingClientRect().toJSON()");
  await clickAt(rect.x+rect.width/2,rect.y);
  assert.equal(await evaluate("document.querySelectorAll('[data-ink=rectangle]').length"),0,'Eraser removes geometric shape outlines');
  await click('[data-action="undo"]');assert.deepEqual(await inkState(),resizedGeometry);
  await click('[data-action="extend"]');
  await click('[data-action="bottom"]');
  assert.ok(await evaluate("document.querySelector('.uv-board-viewport').scrollTop>0"));
  await click('[data-action="top"]');
  assert.equal(await evaluate("document.querySelector('.uv-board-viewport').scrollTop"),0);
  await screenshot('all-drawing-tools');
  await save();
  const toolsBoard=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.at(-1);
  const drawing=JSON.parse(await readFile(join(root,'demo_annotations',toolsBoard.id,'1/drawing.json'),'utf8'));
  assert.equal(drawing.paper,'grid');
  assert.deepEqual(drawing.strokes.map(s=>s.type),['highlighter','line','arrow','rectangle','ellipse']);
  assert.equal(drawing.strokes[1].colour,'#7346b8','Custom colour is applied to saved shapes');
  const savedPreview=await readFile(join(root,'demo_annotations',toolsBoard.id,'1/preview.svg'),'utf8');
  assert.ok(savedPreview.includes('opacity="0.3"') && savedPreview.includes('M40 0H0V40') && savedPreview.includes('<ellipse'));
  assert.ok(!savedPreview.includes('selection') && !savedPreview.includes('laser'));
  await evaluate(`window.uvToolDownloads=[];window.uvToolClick=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){if(!this.download)return window.uvToolClick.call(this);const item={name:this.download};window.uvToolDownloads.push(item);fetch(this.href).then(r=>r.blob()).then(async blob=>{item.type=blob.type;item.bytes=blob.size;if(blob.type==='image/png'){const bitmap=await createImageBitmap(blob),canvas=document.createElement('canvas');canvas.width=bitmap.width;canvas.height=bitmap.height;const ctx=canvas.getContext('2d');ctx.drawImage(bitmap,0,0);item.width=bitmap.width;item.height=bitmap.height;item.highlight=Array.from(ctx.getImageData(215,150,1,1).data);}else item.text=await blob.text();item.done=true;});};`);
  await click('[data-action="select-all"]');
  for(const action of ['vector','backup','picture']) await click(`[data-action="${action}"]`);
  await until(()=>evaluate('window.uvToolDownloads.length===3 && window.uvToolDownloads.every(item=>item.done)'));
  const downloads=await evaluate('window.uvToolDownloads');
  const svgExport=downloads.find(item=>item.type==='image/svg+xml');
  assert.ok(svgExport.text.includes('opacity="0.3"') && svgExport.text.includes('uv-board-paper'));
  assert.ok(!svgExport.text.includes('data-selection') && !svgExport.text.includes('data-resize'));
  const editableExport=downloads.find(item=>item.type==='application/json');
  const exportedDrawing=JSON.parse(editableExport.text);
  assert.equal(exportedDrawing.paper,'grid');assert.equal(exportedDrawing.strokes.length,5);
  const pngExport=downloads.find(item=>item.type==='image/png');
  assert.equal(pngExport.width,1600);assert.equal(pngExport.height,1800);
  assert.ok(pngExport.bytes>5000 && pngExport.highlight[0]-pngExport.highlight[2]>30,'PNG retains the translucent yellow highlight');
  await evaluate('HTMLAnchorElement.prototype.click=window.uvToolClick');
  await click('[data-tool="laser"]');await inkDrag([300,600],[600,650]);
  assert.ok(await evaluate("!document.querySelector('.uv-board-laser').hidden"));
  assert.deepEqual(await inkState(),resizedGeometry);
  assert.ok(await evaluate("document.querySelector('.uv-board-status').textContent.startsWith('Guardado a las')"),'Laser pointer does not make the drawing dirty');
  await closeWith('save');
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.at(-1).revision,1);
  await click('[data-action="library"]');await click('[data-action="edit-current"]');
  assert.equal(await evaluate("document.querySelector('[data-action=paper]').value"),'grid');
  assert.deepEqual(await inkState(),resizedGeometry);
  await closeWith('delete');
  assert.equal(await evaluate('Reveal.getCurrentSlide().id'),'interactive');
  await click('[data-action="library"]');await click('[data-action="all"]');
  await evaluate(`(()=>{const file=new File([${JSON.stringify(editableExport.text)}],'whiteboard.json',{type:'application/json'}),transfer=new DataTransfer();transfer.items.add(file);const input=document.querySelector('.uv-board-library input[type=file]');input.files=transfer.files;input.dispatchEvent(new Event('change'));})()`);
  await until(()=>evaluate('Boolean(document.querySelector(".uv-board-inline-editor[open]"))'));
  assert.equal(await evaluate("document.querySelector('[data-action=paper]').value"),'grid');
  assert.deepEqual(await inkState(),resizedGeometry,'Editable export/import preserves all new tools');
  await closeWith('save');
  const importedBoard=JSON.parse(await readFile(join(root,'demo_annotations/index.json'),'utf8')).boards.at(-1);
  assert.notEqual(importedBoard.id,toolsBoard.id);
  assert.equal(JSON.parse(await readFile(join(root,'demo_annotations',importedBoard.id,'1/drawing.json'),'utf8')).paper,'grid');
  await click('[data-action="library"]');await click('[data-action="edit-current"]');await closeWith('delete');
  }
  assert.equal(exceptions.length,0,JSON.stringify(exceptions));
  assert.equal(await evaluate('window.uvCaptureCalls'),0,'Authoring must never start screen sharing');
  console.log('PASS: permission-free slide PNG export, fresh controller state per annotation, high-DPI image dimensions, export failure and retry, SVG and canvas contents, definition colour preservation at presentation scale, Save/Delete prompt on Close, prompt Cancel/Escape, automatic saving on editor Escape, save/delete failure and retry, deletion during pending save, unchanged revision preservation, bottom-left menu and adjacent drawings, outside click and Escape, full catalogue, current annotation Save/Delete, one blank board per slide, inline blank creation/editing/title/resize/scroll persistence, navigation save failure and retry, saved/unsaved deletion and return to parent, highlighter and all shapes, selection/move/resize/delete with undo, ten preset colours and custom picker, temporary laser, direct slide laser toggle/Escape/live controls, paper and top/bottom controls, PNG/SVG/editable export/import, recovery, overlays, capture, PDF, clean/annotated student modes without controls, annotation-before-whiteboard ordering, API restrictions.');
  socket.close();
} finally {
  await Promise.all([chrome,teacher].map(async process=>{
    if(process.exitCode!==null || process.signalCode!==null) return;
    const exited=once(process,'exit');
    process.kill(process===teacher?'SIGINT':'SIGTERM');
    const timeout=setTimeout(()=>process.kill('SIGKILL'),5000);
    try {await exited;} finally {clearTimeout(timeout);}
  }));
  await new Promise(resolve=>staticServer.close(resolve));
  await rm(root,{recursive:true,force:true,maxRetries:3,retryDelay:100});
}
