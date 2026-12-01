/* UV whiteboards: SVG ink stays editable; published decks use static previews. */
(() => {
  'use strict';
  const strings = {
    en: {boards:'Whiteboards', annotations:'Annotations', annotate:'Annotate slide', blank:'New blank whiteboard', all:'All whiteboards', current:'This slide', close:'Close', save:'Save whiteboard', picture:'Save picture (PNG)', vector:'Download SVG', backup:'Download editable copy', import:'Import editable copy', invalid:'Choose a whiteboard JSON file exported from this tool.', pen:'Pen', erase:'Eraser', pan:'Scroll', undo:'Undo', redo:'Redo', more:'More space', title:'Whiteboard title', colour:'Ink colour', size:'Pen width', saved:'Saved', unsaved:'Unsaved changes', saving:'Saving…', working:'Capturing slide…', empty:'No saved whiteboards.', old:'Earlier slide version', orphan:'Original slide missing', attach:'Move to current slide', edit:'Edit', view:'View', download:'Download', recover:'Resume drawing', discard:'Discard', cancel:'Cancel', prompt:'Save this drawing before opening another board?', error:'Could not complete the operation.', launcher:'Start a local teaching session to create or edit whiteboards.', unsupported:'Choose a slide with a source heading to create a whiteboard.', export:'PDF with annotations', clean:'Clean PDF', done:'Drawing saved.', frozen:'Frozen slide · controls are inactive', freestyle:'Blank whiteboard', failedCapture:'Could not capture this slide. Try again after its images and plots load.', noServer:'The teaching server is unavailable. Keep this page open or download an editable copy.', savedTime:'Saved at', printPage:'Page', attachConfirm:'Move this whiteboard after / onto the current slide?', restore:'A drawing from your previous session is available.', library:'Saved whiteboards', help:'Pen: draw. Eraser: remove a stroke. Scroll: move down the board. Close: choose Save or Delete. Escape: save and close.', exportFail:'This board is too tall for a PNG. Download SVG for the complete board.', stroke:'Drawing', original:'Open original slide', openBoard:'Go to whiteboard', print:'Print / Save PDF'},
    es: {boards:'Pizarras', annotations:'Anotaciones', annotate:'Anotar diapositiva', blank:'Nueva pizarra en blanco', all:'Todas las pizarras', current:'Esta diapositiva', close:'Cerrar', save:'Guardar pizarra', picture:'Guardar imagen (PNG)', vector:'Descargar SVG', backup:'Descargar copia editable', import:'Importar copia editable', invalid:'Seleccione un archivo JSON exportado desde esta herramienta.', pen:'Lápiz', erase:'Borrador', pan:'Desplazar', undo:'Deshacer', redo:'Rehacer', more:'Más espacio', title:'Título de la pizarra', colour:'Color del trazo', size:'Grosor del lápiz', saved:'Guardado', unsaved:'Cambios sin guardar', saving:'Guardando…', working:'Capturando diapositiva…', empty:'No hay pizarras guardadas.', old:'Versión anterior de la diapositiva', orphan:'No se encuentra la diapositiva original', attach:'Mover a la diapositiva actual', edit:'Editar', view:'Ver', download:'Descargar', recover:'Continuar dibujo', discard:'Descartar', cancel:'Cancelar', prompt:'¿Desea guardar este dibujo antes de abrir otra pizarra?', error:'No se pudo completar la operación.', launcher:'Inicie una sesión local de enseñanza para crear o editar pizarras.', unsupported:'Seleccione una diapositiva con un encabezado en el archivo fuente para crear una pizarra.', export:'PDF con anotaciones', clean:'PDF limpio', done:'Dibujo guardado.', frozen:'Diapositiva congelada · controles inactivos', freestyle:'Pizarra en blanco', failedCapture:'No se pudo capturar esta diapositiva. Inténtelo de nuevo cuando carguen las imágenes y los gráficos.', noServer:'El servidor de enseñanza no está disponible. Mantenga esta página abierta o descargue una copia editable.', savedTime:'Guardado a las', printPage:'Página', attachConfirm:'¿Desea mover esta pizarra a la diapositiva actual?', restore:'Hay un dibujo disponible de la sesión anterior.', library:'Pizarras guardadas', help:'Lápiz: dibujar. Borrador: eliminar un trazo. Desplazar: recorrer la pizarra. Cerrar: elija Guardar o Eliminar. Escape: guardar y cerrar.', exportFail:'Esta pizarra es demasiado larga para PNG. Descargue SVG para obtenerla completa.', stroke:'Dibujo', original:'Abrir diapositiva original', openBoard:'Ir a la pizarra', print:'Imprimir / Guardar PDF'}
  };
  const paletteStrings = {
    en: {move:'Move toolbar: drag or use arrow keys', options:'Whiteboard options', emptyAnnotations:'No annotations on this slide.'},
    es: {move:'Mover herramientas: arrastre o use las flechas', options:'Opciones de la pizarra', emptyAnnotations:'No hay anotaciones en esta diapositiva.'}
  };
  const menuStrings = {
    en: {newAnnotation:'New annotation', delete:'Delete', deletePrompt:'Delete this drawing and remove it from the lecture?', closeAnnotation:'Save or delete this annotation?', closeBlank:'Save or delete this whiteboard?', closeDeleteHint:'Delete removes the entire drawing from the lecture, including its saved version.', saveClose:'Save', blankExists:'This slide already has a blank whiteboard. Reopen it to add more space.', restart:'Save your work, then restart the local teaching session to enable deletion.'},
    es: {newAnnotation:'Nueva anotación', delete:'Eliminar', deletePrompt:'¿Desea eliminar este dibujo de la clase?', closeAnnotation:'¿Desea guardar o eliminar esta anotación?', closeBlank:'¿Desea guardar o eliminar esta pizarra?', closeDeleteHint:'Eliminar quita el dibujo completo de la clase, incluida su versión guardada.', saveClose:'Guardar', blankExists:'Esta diapositiva ya tiene una pizarra en blanco. Ábrala para añadir más espacio.', restart:'Guarde su trabajo y reinicie la sesión local de enseñanza para habilitar la eliminación.'}
  };
  const drawingStrings = {
    en: {toolsRestart:'Download an editable copy, then restart the local teaching session to save the new drawing tools.', highlighter:'Highlighter', select:'Select / move', shapes:'Shapes', line:'Line', arrow:'Arrow', rectangle:'Rectangle', ellipse:'Circle / ellipse', laser:'Laser pointer', paper:'Paper background', plain:'Plain', ruled:'Ruled', grid:'Squared', top:'Go to top', bottom:'Go to bottom', selectAll:'Select all', deleteSelection:'Delete selection', selectionHelp:'Drag an area to select handwriting. Drag the selection to move it; drag a corner to resize. Delete removes the selection.'},
    es: {toolsRestart:'Descargue una copia editable y reinicie la sesión local de enseñanza para guardar las nuevas herramientas de dibujo.', highlighter:'Resaltador', select:'Seleccionar / mover', shapes:'Figuras', line:'Línea', arrow:'Flecha', rectangle:'Rectángulo', ellipse:'Círculo / elipse', laser:'Puntero láser', paper:'Fondo de la pizarra', plain:'Liso', ruled:'Rayado', grid:'Cuadriculado', top:'Ir al inicio', bottom:'Ir al final', selectAll:'Seleccionar todo', deleteSelection:'Eliminar selección', selectionHelp:'Arrastre un área para seleccionar trazos. Arrastre la selección para moverla o una esquina para cambiar su tamaño. Suprimir elimina la selección.'}
  };
  const shapes = ['line','arrow','rectangle','ellipse'];
  const colourPresets = [
    ['#212121','Black','Negro'],['#616161','Grey','Gris'],['#c62828','Red','Rojo'],
    ['#ef6c00','Orange','Naranja'],['#fbc02d','Yellow','Amarillo'],['#2e7d32','Green','Verde'],
    ['#00838f','Teal','Verde azulado'],['#1565c0','Blue','Azul'],['#6a1b9a','Purple','Morado'],['#c2185b','Pink','Rosa']
  ];
  const customColour = {en:'More colours…',es:'Más colores…'};
  const icons = {
    board:'M5 9.5C7 3.5 10 3.5 12 9.5S17 15.5 19 9.5M6 17v4m12-4v4M4 21h4m8 0h4',
    move:'M8 5h.01M16 5h.01M8 12h.01M16 12h.01M8 19h.01M16 19h.01',
    pen:'m16 3 5 5-12 12-6 1 1-6Z M13 6l5 5',
    highlighter:'m14 3 7 7-8 8-7-7Z M6 11l7 7-3 3H3v-7Z M3 21h18',
    select:'M3 3h7M3 3v7m18-7h-7m7 0v7M3 21h7m-7 0v-7m18 7h-7m7 0v-7',
    shapes:'M3 3h11v11H3ZM14 14a5 5 0 1 0 7 0',
    line:'m4 20 16-16',
    arrow:'M4 20 20 4M9 4h11v11',
    rectangle:'M3 5h18v14H3Z',
    ellipse:'M21 12a9 7 0 1 1-18 0 9 7 0 1 1 18 0',
    laser:'m3 21 9-9M14 3v3m4 2 3-3m-1 9h3M8 4l2 3m7 10 3 2',
    trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
    erase:'m14 3 7 7-11 11H6l-4-4Z M8 11l7 7 M10 21h12',
    pan:'M12 3v18M3 12h18m-13-5 4-4 4 4m-8 10 4 4 4-4M7 8l-4 4 4 4m10-8 4 4-4 4',
    undo:'M9 4 3 10l6 6M3 10h11a6 6 0 0 1 0 12',
    redo:'m15 4 6 6-6 6m6-6H10a6 6 0 0 0 0 12',
    save:'M4 3h13l4 4v14H3V3Z M7 3v6h10V3M7 21v-8h10v8',
    more:'M4 4h16M12 8v13m-5-5 5 5 5-5',
    options:'M5 12h.01M12 12h.01M19 12h.01',
    close:'m6 6 12 12M6 18 18 6'
  };
  const ns = 'http://www.w3.org/2000/svg';
  const clone = value => JSON.parse(JSON.stringify(value));
  const el = (tag, cls, text) => {const node = document.createElement(tag); if (cls) node.className = cls; if (text) node.textContent = text; return node;};
  const svgEl = (tag, attrs = {}) => {const node = document.createElementNS(ns, tag); for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value); return node;};
  const delayFrame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  const download = (url, name) => {const a = el('a'); a.href = url; a.download = name; a.click();};
  const blobURL = (text, type) => URL.createObjectURL(new Blob([text], {type}));
  const json = id => {try {return JSON.parse(document.getElementById(id)?.textContent || 'null');} catch {return null;}};

  window.UVWhiteboards = {id:'uv-whiteboards', init(deck) {
    const mode = document.querySelector('meta[name="uv-presentation-mode"]')?.content || 'clean';
    if(mode!=='teaching' && mode!=='annotated') return;
    const slideLevel = Number(document.querySelector('meta[name="uv-slide-level"]')?.content) || 2;
    const slideHeading = `h${slideLevel}`;
    const data = json('uv-whiteboards-data') || {boards:[],lang:'en'};
    const session = json('uv-whiteboards-session');
    const author = mode === 'teaching';
    const editable = author && Boolean(session);
    const language=data.lang.startsWith('es') ? 'es' : 'en';
    const t = {...strings[language],...paletteStrings[language],...menuStrings[language],...drawingStrings[language]};
    let boards = Array.isArray(session?.boards) ? session.boards : Array.isArray(data.boards) ? data.boards : [];
    let draft = null, dirty = false, editor = null, svg = null, stage = null, status = null;
    let activeStroke = null, history = [], future = [], tool = 'pen', colour = '#c62828', penWidth = 3;
    let penColour=colour, highlightColour='#fbc02d', selection=new Set(), gesture=null, laser=null;
    let slideLaserActive=false, slideLaser=null;
    let library = null, toolbar = null, busy = false, draftTimer, lastFocus, changeSerial=0, saving=null, closing=false;
    let palettePosition = null, inlineBoard = null;
    let creating=false;
    const params = new URLSearchParams(location.search);
    const printing = params.has('print-pdf');
    const includeAnnotations = params.has('uv-annotations');
    const root = deck.getRevealElement();
    const container = root.querySelector('.slides');
    for(const marker of container.querySelectorAll('[data-uv-slide-key]')) {
      const id=session?.identities?.[marker.dataset.uvSlideKey];
      if(id) marker.dataset.uvSlideId=id;
    }
    const nativeSlides = () => Array.from(container.querySelectorAll('section')).filter(s => !s.querySelector('section') && !s.dataset.uvBoard);
    const sourceElement = slide => slide?.hasAttribute('data-uv-slide-key') || slide?.hasAttribute('data-uv-slide-id') ? slide : slide?.querySelector('.uv-board-marker');
    const parentId = slide => sourceElement(slide)?.dataset.uvSlideId;
    const parentSlide = id => nativeSlides().find(s => parentId(s) === id);
    const currentParent = () => {const s = deck.getCurrentSlide(); return s?.dataset.uvBoard ? parentSlide(s.dataset.uvParent || boards.find(b => b.id === s.dataset.uvBoard)?.parent) : s;};
    const currentSource = () => sourceElement(currentParent());
    const currentBoard = () => {
      if(editor?.open) return draft;
      const id=deck.getCurrentSlide()?.dataset.uvBoard;
      return draft?.kind==='blank' && id===(draft.id || 'uv-board-draft') ? draft : boards.find(b=>b.id===id);
    };
    const hasBlank = parent => boards.some(b=>b.kind==='blank' && b.parent===parent) || Boolean(draft?.kind==='blank' && draft.parent===parent);
    const button = (label, action, name) => {const b = el('button','',label); b.type='button'; if(name) b.dataset.action=name; b.addEventListener('click', () => run(action)); return b;};
    const icon = name => {
      const node=svgEl('svg',{viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':name==='board'?1.65:name==='move'||name==='options'?3:1.8,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'});
      if(name==='board') node.append(svgEl('rect',{x:2,y:2,width:20,height:15,rx:1.5}));
      node.append(svgEl('path',{d:icons[name]}));
      return node;
    };
    const iconButton = (label, name, action, key) => {const b=button('',action,key);b.className='uv-board-icon';b.title=label;b.setAttribute('aria-label',label);b.append(icon(name));return b;};
    async function run(action) {
      if (busy) return;
      try {return await action();} catch(error) {console.error('UV whiteboards:', error); message(error.message || t.error);}
    }
    function message(text) {
      let toast = document.getElementById('uv-board-message');
      if (!toast) {toast = el('div','uv-board-message'); toast.id='uv-board-message'; toast.setAttribute('role','alert'); document.body.append(toast);}
      toast.textContent=text;
      const openDialog=Array.from(document.querySelectorAll('.uv-board-dialog[open]')).at(-1);
      (openDialog || document.body).append(toast);
      toast.hidden=false;
      clearTimeout(toast._timer); toast._timer=setTimeout(() => {toast.hidden=true;},9000);
    }
    async function api(path, payload) {
      let response;
      try {response=await fetch('/_uv/api/'+path,{method: payload ? 'POST':'GET', headers:{'X-UV-Token':session.token,...(payload ? {'Content-Type':'application/json'}:{})},body:payload ? JSON.stringify(payload):undefined});}
      catch {throw new Error(t.noServer);}
      const result=await response.json();
      if (!response.ok) throw new Error(result.error || t.error);
      return result;
    }
    // IndexedDB accommodates snapshots larger than localStorage's small quota.
    const db = editable && window.indexedDB ? new Promise(resolve => {
      const request=indexedDB.open('uv-whiteboards',1);
      request.onupgradeneeded=() => request.result.createObjectStore('drafts');
      request.onsuccess=() => resolve(request.result);
      request.onerror=() => resolve(null);
    }):Promise.resolve(null);
    async function stash(value) {
      const database=await db; if(!database) return;
      return new Promise(resolve => {
        const tx=database.transaction('drafts','readwrite');
        const store=tx.objectStore('drafts');
        if(value) store.put(value,session.deck); else store.delete(session.deck);
        tx.oncomplete=resolve; tx.onerror=resolve;
      });
    }
    function changed() {
      dirty=true;
      changeSerial++;
      if(status) status.textContent=t.unsaved;
      clearTimeout(draftTimer); draftTimer=setTimeout(() => stash(draft && clone(draft)),300);
    }
    async function recover() {
      const database=await db; if(!database) return;
      const request=database.transaction('drafts').objectStore('drafts').get(session.deck);
      request.onsuccess=() => {if(request.result) {draft=request.result; dirty=true; insertBoards(); updateToolbar();}};
    }
    function filename(ext) {return (draft?.title || draft?.id || 'whiteboard').replace(/[^\p{L}\p{N}_-]+/gu,'-').slice(0,80)+'.'+ext;}
    function strokeNode(stroke) {
      const attrs={fill:'none',stroke:stroke.colour,'stroke-width':stroke.width,'stroke-linecap':'round','stroke-linejoin':'round','data-ink':stroke.type || 'pen'};
      const [[x,y],end=[x,y]]=stroke.points, [ex,ey]=end;
      if(stroke.type==='rectangle') return svgEl('rect',{...attrs,x:Math.min(x,ex),y:Math.min(y,ey),width:Math.abs(ex-x),height:Math.abs(ey-y)});
      if(stroke.type==='ellipse') return svgEl('ellipse',{...attrs,cx:(x+ex)/2,cy:(y+ey)/2,rx:Math.abs(ex-x)/2,ry:Math.abs(ey-y)/2});
      if(stroke.type==='arrow') {
        const node=svgEl('g',attrs), angle=Math.atan2(ey-y,ex-x), length=Math.min(Math.hypot(ex-x,ey-y)*.45,Math.max(14,stroke.width*4));
        const head=[angle-.45,angle+.45].map(a=>[ex-length*Math.cos(a),ey-length*Math.sin(a)]);
        node.append(svgEl('line',{x1:x,y1:y,x2:ex,y2:ey}),svgEl('polyline',{points:[head[0],end,head[1]].map(p=>p.join(',')).join(' ')}));
        return node;
      }
      if(stroke.type==='line') return svgEl('line',{...attrs,x1:x,y1:y,x2:ex,y2:ey});
      if(stroke.type==='highlighter') attrs.opacity=.3;
      if(stroke.points.length===1) return svgEl('circle',{...attrs,cx:x,cy:y,r:stroke.width/2,fill:stroke.colour,stroke:'none'});
      return svgEl('polyline',{...attrs,points:stroke.points.map(p=>p.join(',')).join(' ')});
    }
    function paperNodes(board) {
      if(board.kind!=='blank' || !['ruled','grid'].includes(board.paper)) return [];
      const defs=svgEl('defs'), pattern=svgEl('pattern',{id:'uv-board-paper',width:40,height:40,patternUnits:'userSpaceOnUse'});
      pattern.append(svgEl('path',{d:board.paper==='grid'?'M40 0H0V40':'M0 0H40',fill:'none',stroke:'#cdd9e9','stroke-width':1}));defs.append(pattern);
      return [defs,svgEl('rect',{width:'100%',height:'100%',fill:'url(#uv-board-paper)','pointer-events':'none'})];
    }
    function makeSVG(board) {
      const node=svgEl('svg',{xmlns:ns,width:board.width,height:board.height,viewBox:`0 0 ${board.width} ${board.height}`});
      node.append(svgEl('rect',{width:'100%',height:'100%',fill:'white'}));
      node.append(...paperNodes(board));
      if(board.background) node.append(svgEl('image',{width:board.width,height:board.height,href:board.background}));
      for(const stroke of board.strokes) node.append(strokeNode(stroke));
      return node;
    }
    async function exportPicture() {
      if(draft.height>16000 || draft.width*draft.height>50000000) throw new Error(t.exportFail);
      const url=blobURL(new XMLSerializer().serializeToString(makeSVG(draft)),'image/svg+xml');
      try {
        const img=new Image(); img.src=url; await img.decode();
        const canvas=document.createElement('canvas'); canvas.width=draft.width; canvas.height=draft.height;
        canvas.getContext('2d').drawImage(img,0,0);
        const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
        if(!blob) throw new Error(t.exportFail);
        const png=URL.createObjectURL(blob); download(png,filename('png')); setTimeout(()=>URL.revokeObjectURL(png),30000);
      } finally {URL.revokeObjectURL(url);}
    }
    function exportSVG() {const url=blobURL(new XMLSerializer().serializeToString(makeSVG(draft)),'image/svg+xml'); download(url,filename('svg')); setTimeout(()=>URL.revokeObjectURL(url),30000);}
    function exportEditable() {const url=blobURL(JSON.stringify(draft),'application/json'); download(url,filename('json')); setTimeout(()=>URL.revokeObjectURL(url),30000);}
    function modal(className) {
      const dialog=el('dialog','uv-board-dialog '+className); document.body.append(dialog);
      // Let controls and native dialog cancellation handle keys before they reach Reveal.
      for(const type of ['keydown','keypress','keyup']) dialog.addEventListener(type,event=>event.stopPropagation());
      dialog.addEventListener('close',()=>{if(lastFocus?.isConnected) lastFocus.focus();});
      return dialog;
    }
    function slideBounds() {
      const rect=root.getBoundingClientRect(), size=deck.getComputedSlideSize();
      const width=Math.min(rect.width,size.width*deck.getScale());
      const height=Math.min(rect.height,size.height*deck.getScale());
      return {x:rect.left+(rect.width-width)/2,y:rect.top+(rect.height-height)/2,width,height};
    }
    function floatingPalette() {
      const palette=el('div','uv-board-palette');
      const bar=el('div','uv-board-editor-toolbar');
      const handle=iconButton(t.move,'move',()=>{});handle.classList.add('uv-board-handle');
      bar.append(handle);palette.append(bar);
      const positionOptions=()=>{
        const rect=palette.getBoundingClientRect();
        const above=rect.top-12, below=window.innerHeight-rect.bottom-12;
        for(const panel of palette.querySelectorAll('details[open] .uv-board-options-panel')) {
        panel.style.top=above>=below?'auto':'calc(100% + 8px)';
        panel.style.bottom=above>=below?'calc(100% + 8px)':'auto';
        panel.style.maxHeight=Math.max(0,Math.max(above,below)-8)+'px';
        }
      };
      const place=()=>{
        const rect=palette.getBoundingClientRect();
        const left=palettePosition?.left ?? (window.innerWidth-rect.width)/2;
        const top=palettePosition?.top ?? window.innerHeight-rect.height-64;
        const position={left:Math.max(12,Math.min(left,window.innerWidth-rect.width-12)),top:Math.max(12,Math.min(top,window.innerHeight-rect.height-12))};
        palette.style.left=position.left+'px';palette.style.top=position.top+'px';
        if(palettePosition) palettePosition=position;
        positionOptions();
      };
      let drag=null;
      handle.addEventListener('pointerdown',event=>{
        if(event.button!==0) return;
        event.preventDefault();handle.setPointerCapture(event.pointerId);
        const rect=palette.getBoundingClientRect();
        drag={id:event.pointerId,x:event.clientX,y:event.clientY,left:rect.left,top:rect.top};
      });
      handle.addEventListener('pointermove',event=>{
        if(drag?.id!==event.pointerId) return;
        palettePosition={left:drag.left+event.clientX-drag.x,top:drag.top+event.clientY-drag.y};place();
      });
      const finish=()=>{drag=null;};
      handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);
      handle.addEventListener('keydown',event=>{
        const offset={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
        if(!offset) return;
        event.preventDefault();
        const rect=palette.getBoundingClientRect(), step=event.shiftKey?40:10;
        palettePosition={left:rect.left+offset[0]*step,top:rect.top+offset[1]*step};place();
      });
      palette.addEventListener('toggle',event=>{
        if(event.target.open) for(const detail of palette.querySelectorAll('details[open]')) if(detail!==event.target) detail.open=false;
        positionOptions();
      },true);
      return {palette,bar,place};
    }
    function showSurface(dialog,board,viewport,canvas,controls) {
      dialog.classList.add('uv-board-surface');dialog.dataset.kind=board.kind;
      dialog.setAttribute('aria-label',board.title || t.boards);
      const layout=()=>{
        const bounds=slideBounds();
        if(board.kind==='annotation') {
          // Match the capture rectangle so entering drawing mode does not resize the slide.
          const scale=Math.min(bounds.width/board.width,bounds.height/board.height);
          const width=board.width*scale,height=board.height*scale;
          Object.assign(viewport.style,{left:(bounds.x+(bounds.width-width)/2)+'px',top:(bounds.y+(bounds.height-height)/2)+'px',width:width+'px',height:height+'px'});
          canvas.style.width='100%';
        } else canvas.style.width=bounds.width+'px';
        controls.place();
      };
      dialog.append(viewport,controls.palette);
      if(editable) {
        const launcher=iconButton(t.boards,'board',()=>showLibrary(false),'library');
        launcher.classList.add('uv-board-launcher');launcher.setAttribute('aria-haspopup','dialog');
        dialog.append(launcher);
      }
      dialog.showModal();layout();
      updateAnnotationBadge(dialog.querySelector('.uv-board-launcher'));
      window.addEventListener('resize',layout);deck.on('resize',layout);
      dialog.addEventListener('close',()=>{window.removeEventListener('resize',layout);deck.off('resize',layout);},{once:true});
    }
    function showInlineBoard(dialog,board,canvas,controls) {
      insertBoards();
      const section=document.getElementById(board.id || 'uv-board-draft');
      if(!section) throw new Error(t.orphan);
      const frame=section.querySelector('.uv-board-slide-scroll'), scroll=frame.scrollTop;
      const previous={keyboard:deck.getConfig().keyboard,touch:deck.getConfig().touch};
      const layout=()=>controls.place();
      const keys=event=>{
        if(document.querySelector('.uv-board-dialog:modal')) return;
        editorKeydown(event);event.stopPropagation();
      };
      const leave=async event=>{
        if(event.currentSlide===section) return;
        if(busy || closing) {const {h,v}=deck.getIndices(section);deck.slide(h,v);return;}
        try {await closeEditor();}
        catch(error) {
          if(section.isConnected) {const {h,v}=deck.getIndices(section);deck.slide(h,v);}
          message(error.message || t.error);
        }
      };
      inlineBoard={board,section,frame,cleanup:()=>{
        document.removeEventListener('keydown',keys);
        window.removeEventListener('resize',layout);deck.off('resize',layout);deck.off('slidechanged',leave);
        deck.configure(previous);
      }};
      dialog.classList.add('uv-board-inline-editor');dialog.dataset.kind='blank';
      dialog.setAttribute('aria-label',board.title || t.boards);
      frame.classList.add('uv-board-viewport','uv-board-inline-canvas');frame.replaceChildren(canvas);
      frame.addEventListener('wheel',event=>event.stopPropagation(),{passive:true});
      const launcher=iconButton(t.boards,'board',()=>showLibrary(false),'library');
      launcher.classList.add('uv-board-launcher');launcher.setAttribute('aria-haspopup','dialog');dialog.append(launcher);
      deck.configure({keyboard:false,touch:false});
      const {h,v}=deck.getIndices(section);deck.slide(h,v);
      dialog.show();frame.scrollTop=scroll;layout();
      document.addEventListener('keydown',keys);
      window.addEventListener('resize',layout);deck.on('resize',layout);deck.on('slidechanged',leave);
      updateToolbar();
    }
    function dismissEditor() {
      if(inlineBoard) {
        const state=inlineBoard;inlineBoard=null;state.cleanup();
        editor?.close();insertBoards();
      } else editor?.close();
    }
    function editorKeydown(event) {
      const colours=editor?.querySelector('.uv-board-colours[open]');
      if(event.key==='Escape' && colours) {event.preventDefault();colours.open=false;colours.querySelector('summary').focus({preventScroll:true});return;}
      if(inlineBoard && event.key==='Escape') {event.preventDefault();run(closeEditor);return;}
      if(event.target.matches('input,textarea,select')) return;
      if(tool==='select' && ['Delete','Backspace'].includes(event.key)) {event.preventDefault();deleteSelection();return;}
      if(tool==='select' && (event.ctrlKey||event.metaKey) && event.key.toLowerCase()==='a') {event.preventDefault();selection=new Set(draft.strokes.map((_,i)=>i));renderSelection();return;}
      if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='s') {event.preventDefault();run(save);}
      if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='z') {event.preventDefault();editor.querySelector(`[data-action="${event.shiftKey?'redo':'undo'}"]`).click();}
    }
    async function confirmChange() {
      if(!draft || !dirty) return true;
      return new Promise(resolve => {
        const dialog=modal('uv-board-confirm'); dialog.append(el('p','',t.prompt));
        const finish=async action=> {if(action==='save') {await save();} if(action==='discard') await stash(null); dialog.close(); dialog.remove(); resolve(action!=='cancel');};
        for(const action of ['save','discard','cancel']) dialog.append(button(t[action],()=>finish(action)));
        dialog.addEventListener('cancel',event=>{event.preventDefault(); finish('cancel');}); dialog.showModal();
      });
    }
    async function capture(slide) {
      if(!window.snapdom?.toCanvas) throw new Error(t.failedCapture);
      document.body.classList.add('uv-capturing');
      try {
        await document.fonts.ready;
        if(window.MathJax?.Hub?.Queue) await new Promise(resolve=>MathJax.Hub.Queue(resolve));
        await delayFrame();
        const rect=root.getBoundingClientRect(), bounds=slideBounds();
        if(!rect.width || !rect.height) throw new Error(t.failedCapture);
        // Render the visible deck at its current scale, then crop to the slide.
        // Refresh computed styles and control/canvas state on every annotation.
        const scale=Math.min(window.devicePixelRatio||1,2,4096/Math.max(rect.width,rect.height));
        const snapshot=await window.snapdom.toCanvas(root,{
          engine:'svg',scale,dpr:1,embedFonts:true,backgroundColor:'#fff',invalidate:true,
          plugins:[{name:'uv-math-spacing',afterClone({nodeMap}) {
            // A fixed clone height prevents MathJax's bottom margin collapsing
            // through its paragraph, moving the following text upwards.
            for(const [copy,source] of nodeMap) {
              if(source.matches?.('p') && source.querySelector(':scope > .math.display > .MathJax_Display') &&
                 (!source.style.height || source.style.height==='auto')) copy.style.setProperty('height','auto','important');
            }
          }}]
        });
        const after=root.getBoundingClientRect();
        if(deck.getCurrentSlide()!==slide || ['x','y','width','height'].some(key=>Math.abs(after[key]-rect[key])>0.5)) throw new Error(t.failedCapture);
        const sx=snapshot.width/rect.width, sy=snapshot.height/rect.height;
        const canvas=document.createElement('canvas');
        canvas.width=Math.round(bounds.width*sx);canvas.height=Math.round(bounds.height*sy);
        if(!canvas.width || !canvas.height) throw new Error(t.failedCapture);
        canvas.getContext('2d').drawImage(snapshot,(bounds.x-rect.x)*sx,(bounds.y-rect.y)*sy,
          bounds.width*sx,bounds.height*sy,0,0,canvas.width,canvas.height);
        return {background:canvas.toDataURL('image/png'),width:canvas.width,height:canvas.height};
      } finally {document.body.classList.remove('uv-capturing');}
    }
    async function create(kind) {
      if(!editable) return message(t.launcher);
      const slide=currentParent(), source=sourceElement(slide);
      if(!source?.dataset.uvSlideKey) return message(t.unsupported);
      if(kind==='blank' && hasBlank(parentId(slide))) return message(t.blankExists);
      if(creating) return;
      creating=true;
      try {
        if(!await confirmChange()) return;
        library?.close();
        busy=true;
        message(kind==='annotation' ? t.working : t.blank);
        const snapshot=kind==='annotation' ? await capture(slide) : {width:1600,height:900,background:null};
        const identity=await api('ensure-id',{key:source.dataset.uvSlideKey});
        source.dataset.uvSlideId=identity.id;
        document.getElementById('uv-board-message').hidden=true;
        draft={schema:1,kind,key:source.dataset.uvSlideKey,parent:identity.id,source_version:identity.version,
          title:(kind==='annotation' ? t.annotations : t.freestyle)+' · '+(slide.querySelector('h1,h2,h3,h4,h5,h6')?.textContent || ''),strokes:[],...snapshot};
        history=[]; future=[]; dirty=true;
        openEditor(); changed(); updateToolbar();
      } finally {busy=false;creating=false;}
    }
    function renderInk() {
      if(!svg || !draft) return;
      svg.replaceChildren(...paperNodes(draft),...draft.strokes.map(strokeNode));
      svg.setAttribute('viewBox',`0 0 ${draft.width} ${draft.height}`);
      svg.setAttribute('width',draft.width); svg.setAttribute('height',draft.height);
      stage.style.aspectRatio=`${draft.width} / ${draft.height}`;
      renderSelection();
    }
    function snapshot() {return clone({strokes:draft.strokes,paper:draft.paper || 'plain',height:draft.height});}
    function checkpoint() {history.push(snapshot()); if(history.length>50) history.shift(); future=[];}
    function undo(redo=false) {
      const from=redo?future:history, to=redo?history:future;
      if(!from.length) return;
      to.push(snapshot());Object.assign(draft,from.pop());selection.clear();gesture=null;
      renderInk();changed();
      const paper=editor.querySelector('[data-action=paper]');if(paper) paper.value=draft.paper;
    }
    function strokeBounds(stroke) {
      return (stroke.type==='arrow'?outlinePoints(stroke):stroke.points).reduce((b,[x,y])=>({x:Math.min(b.x,x),y:Math.min(b.y,y),right:Math.max(b.right,x),bottom:Math.max(b.bottom,y)}),{x:Infinity,y:Infinity,right:-Infinity,bottom:-Infinity});
    }
    function selectionBounds() {
      const boxes=Array.from(selection).filter(i=>draft.strokes[i]).map(i=>strokeBounds(draft.strokes[i]));
      if(!boxes.length) return null;
      return {x:Math.min(...boxes.map(b=>b.x)),y:Math.min(...boxes.map(b=>b.y)),right:Math.max(...boxes.map(b=>b.right)),bottom:Math.max(...boxes.map(b=>b.bottom))};
    }
    function renderSelection() {
      svg.querySelector('[data-selection]')?.remove();
      const deleteButton=editor?.querySelector('[data-action=delete-selection]');
      if(deleteButton) {deleteButton.hidden=tool!=='select';deleteButton.disabled=!selection.size;}
      if(tool!=='select') return;
      const box=gesture?.kind==='marquee'?gesture.box:selectionBounds();
      if(!box) return;
      const unit=draft.width/(svg.getBoundingClientRect().width || draft.width), size=10*unit;
      const node=svgEl('g',{'data-selection':'true',class:'uv-board-selection'});
      node.append(svgEl('rect',{x:box.x,y:box.y,width:Math.max(box.right-box.x,unit),height:Math.max(box.bottom-box.y,unit),class:'uv-board-selection-box','data-selection-box':'true'}));
      if(gesture?.kind!=='marquee') for(const [corner,x,y] of [['nw',box.x,box.y],['ne',box.right,box.y],['se',box.right,box.bottom],['sw',box.x,box.bottom]]) {
        node.append(svgEl('rect',{x:x-size/2,y:y-size/2,width:size,height:size,'data-resize':corner,class:'uv-board-selection-handle'}));
      }
      svg.append(node);
    }
    function deleteSelection() {
      if(!selection.size) return;
      checkpoint();draft.strokes=draft.strokes.filter((_,i)=>!selection.has(i));selection.clear();renderInk();changed();
    }
    function point(event) {
      const rect=svg.getBoundingClientRect();
      return [Math.max(0,Math.min(draft.width,(event.clientX-rect.left)*draft.width/rect.width)),Math.max(0,Math.min(draft.height,(event.clientY-rect.top)*draft.height/rect.height))];
    }
    function outlinePoints(stroke) {
      let points=stroke.points;
      if(['rectangle','ellipse'].includes(stroke.type)) {
        const b=strokeBounds(stroke);
        points=stroke.type==='rectangle'?[[b.x,b.y],[b.right,b.y],[b.right,b.bottom],[b.x,b.bottom],[b.x,b.y]]:
          Array.from({length:49},(_,i)=>[(b.x+b.right)/2+(b.right-b.x)/2*Math.cos(i*Math.PI/24),(b.y+b.bottom)/2+(b.bottom-b.y)/2*Math.sin(i*Math.PI/24)]);
      }
      if(stroke.type==='arrow') {
        const [[x,y],[ex,ey]]=points,angle=Math.atan2(ey-y,ex-x),length=Math.min(Math.hypot(ex-x,ey-y)*.45,Math.max(14,stroke.width*4));
        const head=[angle-.45,angle+.45].map(a=>[ex-length*Math.cos(a),ey-length*Math.sin(a)]);
        points=[points[0],points[1],head[0],points[1],head[1]];
      }
      return points;
    }
    function hitStroke(stroke,p) {
      const points=outlinePoints(stroke);
      const tolerance=8*draft.width/(svg.getBoundingClientRect().width || draft.width)+stroke.width/2;
      return points.some((q,i)=>{
        if(!i) return Math.hypot(p[0]-q[0],p[1]-q[1])<tolerance;
        const a=points[i-1], dx=q[0]-a[0],dy=q[1]-a[1];
        const t0=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1)));
        return Math.hypot(p[0]-a[0]-t0*dx,p[1]-a[1]-t0*dy)<tolerance;
      });
    }
    function eraseAt(p) {
      const filtered=draft.strokes.filter(s=>!hitStroke(s,p));
      if(filtered.length!==draft.strokes.length) {draft.strokes=filtered; renderInk(); changed();}
    }
    function showLaser(event) {
      if(!laser || tool!=='laser') return;
      const [x,y]=point(event);laser.style.left=(x/draft.width*100)+'%';laser.style.top=(y/draft.height*100)+'%';laser.hidden=false;
    }
    function bindDrawing() {
      let drawing=null;
      svg.addEventListener('pointerdown',event=>{
        const colourMenu=editor.querySelector('.uv-board-colours');if(colourMenu) colourMenu.open=false;
        if(busy || closing || tool==='pan' || ![0,5].includes(event.button)) return;
        if(tool==='laser') {event.preventDefault();showLaser(event);return;}
        // Ignore palms while a pen stroke is active.
        if(drawing!==null) return;
        event.preventDefault();svg.focus({preventScroll:true});svg.setPointerCapture(event.pointerId);drawing=event.pointerId;
        const p=point(event);
        if(tool==='select' && event.button!==5) {
          const corner=event.target.dataset.resize, box=selectionBounds(), modifier=event.shiftKey || event.ctrlKey || event.metaKey;
          const hit=draft.strokes.findLastIndex(s=>hitStroke(s,p));
          if(corner && box) gesture={kind:'resize',corner,box,start:p,original:clone(draft.strokes)};
          else if(box && !modifier && p[0]>=box.x && p[0]<=box.right && p[1]>=box.y && p[1]<=box.bottom) gesture={kind:'move',box,start:p,original:clone(draft.strokes)};
          else if(hit>=0) {
            if(modifier && selection.has(hit)) selection.delete(hit);else {if(!modifier) selection.clear();selection.add(hit);}
            gesture=selection.has(hit)?{kind:'move',box:selectionBounds(),start:p,original:clone(draft.strokes)}:null;
          } else {
            if(!modifier) selection.clear();
            gesture={kind:'marquee',start:p,previous:new Set(selection),box:{x:p[0],y:p[1],right:p[0],bottom:p[1]}};
          }
          renderSelection();return;
        }
        checkpoint();gesture={kind:tool==='erase' || event.button===5?'erase':'draw'};
        if(gesture.kind==='erase') eraseAt(p);
        else {
          activeStroke={colour,width:tool==='highlighter'?Math.min(80,penWidth*6):penWidth,points:[p]};
          if(tool!=='pen') activeStroke.type=tool;
          if(shapes.includes(tool)) activeStroke.points.push(p.slice());
          draft.strokes.push(activeStroke);renderInk();changed();
        }
      });
      svg.addEventListener('pointermove',event=>{
        if(tool==='laser') return showLaser(event);
        if(drawing!==event.pointerId) return;
        const p=point(event);
        if(gesture?.kind==='erase') return eraseAt(p);
        if(gesture?.kind==='marquee') {
          const [x,y]=gesture.start;gesture.box={x:Math.min(x,p[0]),y:Math.min(y,p[1]),right:Math.max(x,p[0]),bottom:Math.max(y,p[1])};
          const b=gesture.box;selection=new Set(gesture.previous);
          draft.strokes.forEach((s,i)=>{const a=strokeBounds(s);if(a.x<=b.right && a.right>=b.x && a.y<=b.bottom && a.bottom>=b.y) selection.add(i);});
          return renderSelection();
        }
        if(gesture?.kind==='move' || gesture?.kind==='resize') {
          const b=gesture.box;
          let transform;
          if(gesture.kind==='move') {
            const dx=Math.max(-b.x,Math.min(draft.width-b.right,p[0]-gesture.start[0])),dy=Math.max(-b.y,Math.min(draft.height-b.bottom,p[1]-gesture.start[1]));
            transform=q=>[q[0]+dx,q[1]+dy];
          } else {
            const anchor=[gesture.corner.includes('w')?b.right:b.x,gesture.corner.includes('n')?b.bottom:b.y];
            const moving=[gesture.corner.includes('w')?b.x:b.right,gesture.corner.includes('n')?b.y:b.bottom];
            const target=p.map((v,i)=>Math.max(0,Math.min(i?draft.height:draft.width,v)));
            transform=q=>q.map((v,i)=>anchor[i]+(v-anchor[i])*(target[i]-anchor[i])/(moving[i]-anchor[i] || 1));
          }
          if(!gesture.changed) {if(Math.hypot(p[0]-gesture.start[0],p[1]-gesture.start[1])<1) return;checkpoint();gesture.changed=true;}
          draft.strokes=gesture.original.map((s,i)=>selection.has(i)?{...s,points:s.points.map(transform)}:s);renderInk();changed();return;
        }
        if(!activeStroke) return;
        if(shapes.includes(activeStroke.type)) activeStroke.points[1]=p;
        else for(const sample of event.getCoalescedEvents?.() || [event]) activeStroke.points.push(point(sample));
        renderInk();changed();
      });
      const end=event=>{
        if(drawing!==event.pointerId) return;
        const extend=draft.kind==='blank' && gesture?.kind==='draw' && point(event)[1]>draft.height-100;
        drawing=null;activeStroke=null;gesture=null;
        if(extend) {draft.height+=900;changed();}
        renderInk();
      };
      svg.addEventListener('pointerup',end); svg.addEventListener('pointercancel',end);
      svg.addEventListener('pointerleave',()=>{if(laser) laser.hidden=true;});
    }
    function setTool(value) {
      if(gesture) return;
      tool=value;selection.clear();
      colour=tool==='highlighter'?highlightColour:penColour;
      const colourMenu=editor.querySelector('.uv-board-colours');if(colourMenu) colourMenu.open=false;
      updateColourControl();
      if(laser) laser.hidden=true;
      svg.style.touchAction=tool==='pan'?'pan-y':'none'; svg.style.cursor=tool==='pan'?'grab':tool==='erase'?'cell':tool==='select'?'default':tool==='laser'?'none':'crosshair';
      editor.querySelectorAll('[data-tool]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.tool===tool)));
      const shapeMenu=editor.querySelector('.uv-board-shapes');if(shapeMenu) {
        shapeMenu.open=false;const summary=shapeMenu.querySelector('summary');summary.setAttribute('aria-pressed',String(shapes.includes(tool)));
        summary.replaceChildren(icon(shapes.includes(tool)?tool:'shapes'));summary.title=shapes.includes(tool)?t.shapes+' · '+t[tool]:t.shapes;summary.setAttribute('aria-label',summary.title);
      }
      renderSelection();
      editor._place?.();
    }
    function updateColourControl() {
      const menu=editor?.querySelector('.uv-board-colours');if(!menu) return;
      const preset=colourPresets.find(([value])=>value===colour);
      const summary=menu.querySelector('summary');summary.style.setProperty('--uv-ink-colour',colour);
      summary.title=t.colour+': '+(preset?preset[language==='es'?2:1]:colour);summary.setAttribute('aria-label',summary.title);
      for(const swatch of menu.querySelectorAll('[data-colour]')) {
        const selected=swatch.dataset.colour===colour;swatch.setAttribute('aria-pressed',String(selected));swatch.textContent=selected?'✓':'';
      }
      menu.querySelector('input[type=color]').value=colour;
      menu.querySelector('.uv-board-custom-colour').classList.toggle('uv-board-custom-selected',!preset);
    }
    function chooseColour(value,close=false) {
      colour=value.toLowerCase();if(tool==='highlighter') highlightColour=colour;else penColour=colour;
      updateColourControl();
      if(close) {const menu=editor.querySelector('.uv-board-colours');menu.open=false;menu.querySelector('summary').focus({preventScroll:true});}
    }
    function colourControl() {
      const menu=el('details','uv-board-colours'), summary=el('summary','uv-board-icon uv-board-colour-current');
      const panel=el('div','uv-board-options-panel uv-board-colour-panel'), grid=el('div','uv-board-colour-grid');
      grid.setAttribute('role','group');grid.setAttribute('aria-label',t.colour);
      for(const [value,en,es] of colourPresets) {
        const name=language==='es'?es:en, swatch=button('',()=>chooseColour(value,true));
        swatch.className='uv-board-colour-swatch';swatch.dataset.colour=value;swatch.style.backgroundColor=value;
        swatch.title=name;swatch.setAttribute('aria-label',name);grid.append(swatch);
      }
      const custom=el('label','uv-board-custom-colour');
      const rainbow=el('span','uv-board-rainbow');rainbow.setAttribute('aria-hidden','true');
      const input=el('input');input.type='color';input.value=colour;input.title=customColour[language];input.setAttribute('aria-label',customColour[language]);
      input.addEventListener('input',()=>chooseColour(input.value));input.addEventListener('change',()=>chooseColour(input.value,true));
      custom.append(rainbow,el('span','',customColour[language]),input);panel.append(grid,custom);menu.append(summary,panel);
      return menu;
    }
    function openEditor() {
      if(draft.kind==='blank' && !parentSlide(draft.parent)) throw new Error(t.orphan);
      setSlideLaser(false);
      dismissEditor();editor?.remove(); lastFocus=document.activeElement;
      library?.close(); editor=modal('uv-board-editor');
      const controls=floatingPalette(), {bar,palette}=controls;
      editor._place=controls.place;
      selection.clear();gesture=null;
      for(const value of ['pen','highlighter','erase','select']) {const b=iconButton(t[value],value,()=>setTool(value)); b.dataset.tool=value; bar.append(b);}
      const shapeMenu=el('details','uv-board-shapes'), shapeSummary=el('summary','uv-board-icon');shapeSummary.setAttribute('aria-label',t.shapes);shapeSummary.title=t.shapes;shapeSummary.append(icon('shapes'));
      const shapePanel=el('div','uv-board-options-panel uv-board-shape-panel');
      for(const value of shapes) {const b=button(t[value],()=>setTool(value));b.dataset.tool=value;b.prepend(icon(value));shapePanel.append(b);}
      shapeMenu.append(shapeSummary,shapePanel);bar.append(shapeMenu);
      for(const value of draft.kind==='blank'?['laser','pan']:['laser']) {const b=iconButton(t[value],value,()=>setTool(value));b.dataset.tool=value;bar.append(b);}
      const colourMenu=colourControl();bar.append(colourMenu);
      editor.addEventListener('pointerdown',event=>{if(colourMenu.open && !colourMenu.contains(event.target)) colourMenu.open=false;});
      const size=el('select'); size.title=t.size;size.setAttribute('aria-label',t.size); for(const n of [2,3,5,8,12]) {const o=el('option','',String(n)); o.value=n; o.selected=n===penWidth; size.append(o);} size.addEventListener('change',()=>{penWidth=Number(size.value);}); bar.append(size);
      bar.append(iconButton(t.undo,'undo',()=>undo(),'undo'));
      bar.append(iconButton(t.redo,'redo',()=>undo(true),'redo'));
      bar.append(iconButton(t.deleteSelection,'trash',deleteSelection,'delete-selection'));
      if(draft.kind==='blank') bar.append(iconButton(t.more,'more',()=>{checkpoint();draft.height+=900;renderInk();changed();},'extend'));
      bar.append(iconButton(t.save,'save',save,'save'));
      const options=el('details','uv-board-options'), summary=el('summary','uv-board-icon');summary.title=t.options;summary.setAttribute('aria-label',t.options);summary.append(icon('options'));
      const panel=el('div','uv-board-options-panel');
      if(draft.kind==='blank') {
        const title=el('input');title.type='text';title.value=draft.title;title.maxLength=200;title.setAttribute('aria-label',t.title);
        title.addEventListener('input',()=>{draft.title=title.value;editor.setAttribute('aria-label',title.value || t.boards);if(inlineBoard) inlineBoard.section.querySelector(slideHeading).textContent=title.value;changed();});
        const titleLabel=el('label','',t.title);titleLabel.append(title);panel.append(titleLabel);
        const paper=el('select');paper.dataset.action='paper';paper.setAttribute('aria-label',t.paper);
        for(const value of ['plain','ruled','grid']) {const option=el('option','',t[value]);option.value=value;paper.append(option);}paper.value=draft.paper || 'plain';
        paper.addEventListener('change',()=>{checkpoint();draft.paper=paper.value;renderInk();changed();});
        const paperLabel=el('label','',t.paper);paperLabel.append(paper);panel.append(paperLabel);
        for(const [action,label] of [['top',t.top],['bottom',t.bottom]]) panel.append(button(label,()=>{const frame=inlineBoard?.frame;if(frame) frame.scrollTop=action==='top'?0:frame.scrollHeight;options.open=false;},action));
      }
      panel.append(button(t.selectAll,()=>{setTool('select');selection=new Set(draft.strokes.map((_,i)=>i));renderSelection();options.open=false;},'select-all'));
      panel.append(button(t.picture,exportPicture,'picture'),button(t.vector,exportSVG,'vector'),button(t.backup,exportEditable,'backup'));
      options.append(summary,panel);bar.append(options,iconButton(t.close,'close',requestCloseEditor,'close'));
      status=el('span','uv-board-status',dirty?t.unsaved:t.saved); status.setAttribute('role','status'); palette.append(status);
      const hint=el('div','uv-board-hint',(draft.kind==='annotation'?t.frozen:t.freestyle)+' · '+t.help+' '+t.selectionHelp);
      panel.append(hint);
      const viewport=el('div','uv-board-viewport');
      stage=el('div','uv-board-stage');
      if(draft.background) {const img=el('img'); img.src=draft.background; img.alt=t.frozen; img.draggable=false; stage.append(img);}
      svg=svgEl('svg'); svg.setAttribute('aria-label',t.stroke);svg.setAttribute('tabindex','0'); stage.append(svg); viewport.append(stage);
      laser=el('div','uv-board-laser');laser.hidden=true;laser.setAttribute('aria-hidden','true');stage.append(laser);
      editor.append(palette);renderInk(); bindDrawing(); setTool('pen');
      editor.addEventListener('cancel',event=>{event.preventDefault();run(closeEditor);});
      editor.addEventListener('keydown',editorKeydown);
      if(draft.kind==='blank') showInlineBoard(editor,draft,stage,controls);
      else showSurface(editor,draft,viewport,stage,controls);
      bar.querySelector('[data-tool=pen]').focus({preventScroll:true});
    }
    async function requestCloseEditor() {
      if(!editor?.open || document.querySelector('.uv-board-close-confirm[open]')) return;
      const board=draft, opener=editor.querySelector('[data-action="close"]');
      const action=await new Promise(resolve=>{
        const dialog=modal('uv-board-confirm uv-board-close-confirm');
        const prompt=board.kind==='annotation'?t.closeAnnotation:t.closeBlank;
        dialog.setAttribute('aria-label',prompt);dialog.append(el('p','',prompt));
        if(board.id) dialog.append(el('p','',t.closeDeleteHint));
        const finish=value=>{
          dialog.close();dialog.remove();
          resolve(value);
        };
        dialog.addEventListener('close',()=>{if(editor?.open && opener.isConnected) opener.focus({preventScroll:true});},{once:true});
        const saveButton=button(t.saveClose,()=>finish('save'),'save-close');
        dialog.append(saveButton,button(t.delete,()=>finish('delete'),'delete-close'),button(t.cancel,()=>finish('cancel'),'cancel-close'));
        dialog.addEventListener('cancel',event=>{event.preventDefault();finish('cancel');});
        dialog.showModal();saveButton.focus();
      });
      if(action==='save') await closeEditor();
      if(action==='delete') await deleteDrawing(board,{confirmed:true});
    }
    async function closeEditor() {
      if(closing) return;
      closing=true; busy=true;
      try {
        if(dirty) {clearTimeout(draftTimer); await stash(clone(draft));}
        if(saving) await saving;
        // Include ink added while a previous save was still in flight.
        while(dirty) await save();
        dismissEditor(); updateToolbar();
      } catch(error) {
        if(status) status.textContent=dirty?t.unsaved:t.saved;
        throw error;
      } finally {closing=false; busy=false;}
    }
    async function save() {
      if(saving) return saving;
      saving=performSave();
      try {return await saving;} finally {saving=null;}
    }
    async function performSave() {
      if(!draft) return;
      if((draft.strokes.some(s=>s.type && s.type!=='pen') || ['ruled','grid'].includes(draft.paper)) && !session.capabilities?.includes('drawing-tools')) throw new Error(t.toolsRestart);
      const serial=changeSerial;
      if(status) status.textContent=t.saving;
      // A recovered draft may now have a different render-time key after reordering.
      const source=sourceElement(parentSlide(draft.parent));
      if(!draft.id && !source?.dataset.uvSlideKey) throw new Error(t.orphan+' · '+t.backup+' / '+t.import);
      if(source?.dataset.uvSlideKey) draft.key=source.dataset.uvSlideKey;
      const result=await api('save',draft);
      // Ink entered during a slow save remains dirty; only the submitted revision is saved.
      const {title,width,height,paper,...identity}=result.board;
      Object.assign(draft,identity); boards=result.boards; dirty=changeSerial!==serial;
      clearTimeout(draftTimer); await stash(dirty?clone(draft):null);
      if(status) status.textContent=dirty?t.unsaved:t.savedTime+' '+new Date().toLocaleTimeString(data.lang);
      insertBoards(); updateToolbar(); message(t.done);
    }
    async function openSaved(board) {
      if(!editable) return view(board);
      if(!await confirmChange()) return;
      const loaded=await api('board/'+board.id);
      if(loaded.kind==='blank' && !parentSlide(loaded.parent)) throw new Error(t.orphan);
      draft=loaded; dirty=false; history=[]; future=[];
      openEditor();
    }
    async function deleteDrawing(board,{confirmed=false}={}) {
      if(!editable || !board) return;
      if(!confirmed) confirmed=await new Promise(resolve=>{
        const dialog=modal('uv-board-confirm');dialog.setAttribute('aria-label',t.delete);
        dialog.append(el('p','',t.deletePrompt));
        const finish=value=>{dialog.close();dialog.remove();resolve(value);};
        const cancel=button(t.cancel,()=>finish(false),'cancel-delete');
        dialog.append(cancel,button(t.delete,()=>finish(true),'confirm-delete'));
        dialog.addEventListener('cancel',event=>{event.preventDefault();finish(false);});
        dialog.showModal();cancel.focus();
      });
      if(!confirmed || busy) return;
      busy=true;
      try {
        if(saving) await saving;
        if(board.id && !session.capabilities?.includes('delete')) return message(t.restart);
        const parent=parentSlide(board.parent);
        if(board.id) boards=(await api('delete',{id:board.id,revision:board.revision})).boards;
        if(board===draft || (board.id && draft?.id===board.id)) {
          clearTimeout(draftTimer);await stash(null);dirty=false;draft=null;history=[];future=[];
          dismissEditor();editor?.remove();editor=null;svg=null;stage=null;status=null;
        }
        library?.close();insertBoards();
        if(parent) {const {h,v}=deck.getIndices(parent);deck.slide(h,v);}
        updateToolbar();
      } finally {busy=false;}
    }
    async function importDrawing(file) {
      if(!file) return;
      if(file.size>48*1024*1024) throw new Error(t.invalid);
      const imported=JSON.parse(await file.text());
      if(imported.schema!==1 || !['annotation','blank'].includes(imported.kind) || !Array.isArray(imported.strokes) ||
          (imported.paper!==undefined && !['plain','ruled','grid'].includes(imported.paper)) ||
          !Number.isFinite(imported.width) || !Number.isFinite(imported.height) || imported.width<100 || imported.height<100 ||
          imported.width>8192 || imported.height>1000000 || (imported.kind==='annotation' && !imported.background?.startsWith('data:image/png;base64,')) ||
          imported.strokes.some(s=>!s || !['pen','highlighter',...shapes].includes(s.type || 'pen') || !/^#[0-9a-fA-F]{6}$/.test(s.colour) || !Number.isFinite(s.width) || s.width<.2 || s.width>80 || !Array.isArray(s.points) || !s.points.length || (shapes.includes(s.type) && s.points.length!==2) ||
            s.points.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[0]>imported.width||p[1]<0||p[1]>imported.height))) throw new Error(t.invalid);
      if(imported.kind==='blank' && hasBlank(parentId(currentParent()))) throw new Error(t.blankExists);
      if(!await confirmChange()) return;
      const source=currentSource();
      if(!source?.dataset.uvSlideKey) return message(t.unsupported);
      const identity=await api('ensure-id',{key:source.dataset.uvSlideKey});source.dataset.uvSlideId=identity.id;
      // Import creates a separate saved board; it never overwrites an existing revision.
      draft={schema:1,kind:imported.kind,title:String(imported.title||t.freestyle).slice(0,200),width:imported.width,height:imported.height,
        strokes:imported.strokes,paper:imported.kind==='blank'?imported.paper || 'plain':undefined,background:imported.background,key:source.dataset.uvSlideKey,parent:identity.id,source_version:imported.source_version||identity.version};
      history=[];future=[];openEditor();changed();
    }
    function view(board) {
      library?.close();
      const dialog=modal('uv-board-view');
      const controls=floatingPalette();
      const title=el('strong','uv-board-palette-title',board.title);title.title=board.title;
      controls.bar.append(title,iconButton(t.close,'close',()=>{dialog.close();dialog.remove();},'close'));
      const img=el('img'); img.src=board.preview; img.alt=board.title;
      const viewport=el('div','uv-board-viewport'), canvas=el('div','uv-board-stage');
      canvas.style.aspectRatio=`${board.width} / ${board.height}`;canvas.append(img);viewport.append(canvas);
      showSurface(dialog,board,viewport,canvas,controls);
    }
    function updateAnnotationBadge(opener) {
      if(!opener) return;
      opener.querySelector('.uv-board-count')?.remove();
      opener.removeAttribute('aria-description');
      const entries=editable && draft?boards.filter(b=>b.id!==draft.id).concat(draft):boards;
      const count=currentBoard()?.kind==='blank'?0:entries.filter(b=>b.kind==='annotation' && b.parent===parentId(currentParent())).length;
      if(count) {
        const badge=el('span','uv-board-count',String(count));badge.setAttribute('aria-hidden','true');
        opener.append(badge);
        opener.setAttribute('aria-description',t.annotations+': '+count);
      }
    }
    function hideSlideLaser() {if(slideLaser) slideLaser.hidden=true;}
    function setSlideLaser(active) {
      slideLaserActive=Boolean(active && mode==='teaching' && !printing);
      document.body.classList.toggle('uv-slide-laser-active',slideLaserActive);
      if(slideLaserActive && !slideLaser) {
        slideLaser=el('div','uv-board-laser uv-slide-laser');slideLaser.setAttribute('aria-hidden','true');
        (document.fullscreenElement || document.body).append(slideLaser);
      }
      hideSlideLaser();
      toolbar?.querySelector('[data-action=slide-laser]')?.setAttribute('aria-pressed',String(slideLaserActive));
    }
    function moveSlideLaser(event) {
      if(!slideLaserActive) return;
      if(!root.contains(event.target) || event.target.closest('.controls,.slide-menu-button,.slide-menu,.uv-source-link') ||
          document.querySelector('.uv-board-dialog[open]') || deck.isOverview() || deck.isPaused()) return hideSlideLaser();
      slideLaser.style.left=event.clientX+'px';slideLaser.style.top=event.clientY+'px';slideLaser.hidden=false;
    }
    function updateToolbar() {
      if(!toolbar) return;
      toolbar.replaceChildren();
      if(mode==='teaching') {
        const pointer=iconButton(t.laser,'laser',()=>setSlideLaser(!slideLaserActive),'slide-laser');
        pointer.setAttribute('aria-pressed',String(slideLaserActive));toolbar.append(pointer);
      }
      const entries=editable && draft?boards.filter(b=>b.id!==draft.id).concat(draft):boards;
      const count=entries.filter(b=>b.kind==='annotation' && b.parent===parentId(currentParent())).length;
      const source=currentSource();
      const supported=Boolean(source?.dataset.uvSlideKey || source?.dataset.uvSlideId);
      if(supported && (author || boards.length) && (editable || currentBoard()?.kind!=='blank')) {
        const opener=iconButton(t.boards+' ('+count+')','board',()=>library?.open?library.close():showLibrary(false),'library');
        opener.setAttribute('aria-haspopup','dialog');
        opener.setAttribute('aria-controls','uv-whiteboard-menu');
        opener.setAttribute('aria-expanded',String(Boolean(library?.open)));
        updateAnnotationBadge(opener);
        toolbar.prepend(opener);
      }
      updateAnnotationBadge(editor?.querySelector('.uv-board-launcher'));
      toolbar.hidden=!toolbar.childElementCount;
    }
    function showLibrary(all) {
      hideSlideLaser();
      library?.close();library?.remove(); lastFocus=editor?.open?editor.querySelector('.uv-board-launcher'):toolbar.querySelector('[data-action=library]');
      const context=currentBoard(), blankContext=!all && context?.kind==='blank';
      library=modal('uv-board-library '+(all?'uv-board-catalogue':'uv-board-menu'));
      const menu=library;
      menu.id='uv-whiteboard-menu';menu.setAttribute('aria-label',t.boards);
      if(!all && lastFocus) menu.style.setProperty('--uv-board-menu-bottom',Math.max(12,innerHeight-lastFocus.getBoundingClientRect().top+8)+'px');
      // A transparent backdrop dismisses the menu without activating the slide underneath.
      const outside=event=>{
        if(!all) return !event.target.closest('.uv-board-menu-main,.uv-board-menu-drawings');
        const r=menu.getBoundingClientRect();return event.clientX<r.left || event.clientX>r.right || event.clientY<r.top || event.clientY>r.bottom;
      };
      let outsideDown=false;
      menu.addEventListener('pointerdown',event=>{outsideDown=outside(event);});
      menu.addEventListener('click',event=>{
        if(outsideDown && outside(event)) {event.preventDefault();event.stopPropagation();menu.close();}
        outsideDown=false;
      });
      menu.addEventListener('close',()=>{
        if(!library?.open) {
          const opener=toolbar.querySelector('[data-action=library]');
          opener?.setAttribute('aria-expanded','false');
          if(!document.querySelector('.uv-board-dialog[open]')) opener?.focus();
        }
      });
      const bar=el('div','uv-board-menu-heading');
      bar.append(el('strong','',all?t.all:t.boards),iconButton(t.close,'close',()=>menu.close(),'close-library'));
      const main=el('div','uv-board-menu-main');
      if(all) menu.append(bar);
      else {main.append(bar);menu.append(main);}
      const actions=el('div','uv-board-menu-actions');
      const options=el('details','uv-board-menu-options');
      options.append(el('summary','',t.options));
      if(!all && !blankContext) {
        const parent=parentId(currentParent());
        const blank=editable && draft?.kind==='blank' && draft.parent===parent ? draft : boards.find(b=>b.kind==='blank' && b.parent===parent);
        if(author) {
          actions.append(button(t.newAnnotation,()=>create('annotation'),'annotate'));
          if(!blank) actions.append(button(t.blank,()=>create('blank'),'blank'));
          if(!editable) actions.append(el('p','uv-board-hint',t.launcher));
        }
        if(blank) actions.append(button(t.openBoard,async()=>{
          if(editor?.open) await closeEditor();
          const target=document.getElementById(blank.id || 'uv-board-draft');
          if(!target) throw new Error(t.orphan);
          menu.close();const {h,v}=deck.getIndices(target);deck.slide(h,v);
        },'go-board'));
        actions.append(button(t.all,()=>showLibrary(true),'all'));
        if(editable && context) actions.append(button(t.save,async()=>{await save();menu.close();},'save-current'),button(t.delete,()=>deleteDrawing(context),'delete-current'));
      }
      if(blankContext && editable) {
        if(!editor?.open) actions.append(button(t.edit,()=>context===draft?openEditor():openSaved(context),'edit-current'));
        actions.append(button(t.delete,()=>deleteDrawing(context),'delete-current'));
      }
      main.append(actions);
      if(all) {
        if(editable) {
          const input=el('input');input.type='file';input.accept='.json,application/json';input.hidden=true;
          input.addEventListener('change',()=>run(()=>importDrawing(input.files[0])));
          options.append(button(t.import,()=>input.click(),'import'),input);
        }
      }
      for(const annotated of [false,true]) options.append(button(annotated?t.export:t.clean,()=>{
        const url=new URL(location.href); url.searchParams.set('print-pdf',''); url.hash='';
        if(annotated) url.searchParams.set('uv-annotations','1'); else url.searchParams.delete('uv-annotations');
        window.open(url.href,'_blank','noopener');
        menu.close();
      }));
      const grid=el('div','uv-board-grid');
      let entries=boards, working=null;
      if(editable && draft) {
        const preview=blobURL(new XMLSerializer().serializeToString(makeSVG(draft)),'image/svg+xml');
        library.addEventListener('close',()=>URL.revokeObjectURL(preview),{once:true});
        working={...draft,preview};
        // The current drawing occupies one card, at the end, including unsaved ink.
        entries=boards.filter(b=>b.id!==draft.id).concat(working);
      }
      const visible=blankContext?[]:entries.filter(b=>all || (b.kind==='annotation' && b.parent===parentId(currentParent())));
      if(!visible.length) grid.append(el('p','',all?t.empty:t.emptyAnnotations));
      for(const board of visible) {
        const card=el('article','uv-board-card');
        const active=board===working;
        if(board.id) card.dataset.boardId=board.id;
        if(active) card.dataset.draft='true';
        const open=()=>active?openEditor():openSaved(board);
        const preview=button('',open);preview.title=editable?t.edit:t.view;
        const img=el('img'); img.src=board.preview; img.alt='';
        const label=el('span','uv-board-row-label');label.append(el('strong','',board.title));
        preview.append(img,label);card.append(preview);
        if(active && dirty) label.append(el('span','uv-board-warning',t.unsaved));
        const parent=parentSlide(board.parent), version=sourceElement(parent)?.dataset.uvSlideVersion;
        if(!parent) label.append(el('span','uv-board-warning',t.orphan));
        else if(version && version!==board.source_version) label.append(el('span','uv-board-warning',t.old));
        const rowOptions=el('details','uv-board-row-options'), summary=el('summary');
        summary.setAttribute('aria-label',t.options+' · '+board.title);summary.title=t.options;summary.append(icon('options'));rowOptions.append(summary);
        const boardSlide=board.kind==='blank' && board.id?document.getElementById(board.id):null;
        if(parent) rowOptions.append(button(boardSlide?t.openBoard:t.original,()=>{
          library.close();
          const target=boardSlide || parent;
          const {h,v}=deck.getIndices(target);deck.slide(h,v);
        }));
        if(editable && board.id && !(active && dirty) && all && board.parent!==parentId(currentParent())) rowOptions.append(button(t.attach,async()=>{
          const key=currentSource()?.dataset.uvSlideKey; if(!key) return message(t.unsupported);
          if(!window.confirm(t.attachConfirm)) return;
          const identity=await api('ensure-id',{key}); currentSource().dataset.uvSlideId=identity.id;
          const result=await api('reassign',{id:board.id,key,revision:board.revision}); boards=result.boards;
          if(active) {
            const {preview,...identity}=boards.find(b=>b.id===board.id);
            Object.assign(draft,identity);
          }
          insertBoards();showLibrary(true);updateToolbar();
        }));
        if(rowOptions.childElementCount>1) card.append(rowOptions);
        grid.append(card);
      }
      const footer=el('div','uv-board-menu-footer');
      if(all) {
        footer.append(button(t.current,()=>showLibrary(false),'all'),options);
        menu.append(grid,footer);
      } else if(!blankContext) {
        const drawings=el('div','uv-board-menu-drawings');
        drawings.append(el('strong','uv-board-current-heading',t.current),grid);menu.append(drawings);
      }
      menu.showModal();
      toolbar.querySelector('[data-action=library]')?.setAttribute('aria-expanded','true');
    }
    function slicedPreview(board,y,height) {
      const image=svgEl('svg',{xmlns:ns,width:board.width,height,viewBox:`0 ${y} ${board.width} ${height}`});
      image.append(svgEl('image',{width:board.width,height:board.height,href:board.preview}));
      return 'data:image/svg+xml;base64,'+btoa(new XMLSerializer().serializeToString(image));
    }
    function insertBoards() {
      const current=deck.getCurrentSlide(), currentBoard=current?.dataset.uvBoard;
      const sections=Array.from(container.querySelectorAll('section[data-uv-board]'));
      const scrolls=new Map(sections.map(s=>[s.dataset.uvBoard,s.querySelector('.uv-board-slide-scroll')?.scrollTop || 0]));
      const working=inlineBoard?.board || (editable && draft?.kind==='blank' && !draft.id ? draft : null);
      const entries=working?boards.filter(b=>b.id!==working.id).concat(working):boards;
      sections.forEach(s=>{if(s!==inlineBoard?.section) s.remove();});
      for(const parent of nativeSlides()) {
        let anchor=parent;
        const showAnnotations=mode==='annotated' || (author && printing && includeAnnotations);
        const showBlank=mode==='annotated' || (author && (!printing || includeAnnotations));
        const linked=entries.filter(b=>b.parent===parentId(parent) && (b.kind==='annotation'?showAnnotations:showBlank))
          .sort((a,b)=>Number(a.kind==='blank')-Number(b.kind==='blank'));
        for(const board of linked) {
          const pageHeight=Math.round(board.width*0.5625);
          const pages=printing?Math.ceil(board.height/pageHeight):1;
          for(let page=0;page<pages;page++) {
            const active=board===inlineBoard?.board;
            const section=active?inlineBoard.section:el('section',`slide level${slideLevel} uv-slide-heading uv-board-slide`);
            const id=board.id || 'uv-board-draft';
            section.id=id+(page?'-'+page:'');section.dataset.uvBoard=id;section.dataset.uvParent=board.parent;section.dataset.uvKind=board.kind;
            const title=board.title+(pages>1?` · ${t.printPage} ${page+1}/${pages}`:'');
            if(active) section.querySelector(slideHeading).textContent=title;
            else {
              const frame=el('div','uv-board-slide-scroll'), img=el('img');img.alt=board.title;
              img.width=board.width;img.height=printing?Math.min(pageHeight,board.height-page*pageHeight):board.height;
              img.src=printing?slicedPreview(board,page*pageHeight,Math.min(pageHeight,board.height-page*pageHeight)):
                board.preview || 'data:image/svg+xml,'+encodeURIComponent(new XMLSerializer().serializeToString(makeSVG(board)));
              if(editable && !printing) {
                const open=button('',()=>board===draft?openEditor():openSaved(board));open.className='uv-board-inline-open';open.setAttribute('aria-label',t.edit);
                open.append(img);frame.append(open);
              } else frame.append(img);
              if(board.kind==='blank') section.append(el(slideHeading,'',title));
              section.append(frame);
            }
            if(anchor.nextElementSibling!==section) anchor.after(section);
            anchor=section;
          }
        }
      }
      if(deck.isReady()) {
        deck.sync();
        const target=current?.isConnected?current:currentBoard?container.querySelector(`section[data-uv-board="${currentBoard}"]`):null;
        if(target?.isConnected) {const {h,v}=deck.getIndices(target);deck.slide(h,v);}
      }
      container.querySelectorAll('section[data-uv-board]').forEach(s=>{
        if(s!==inlineBoard?.section) s.querySelector('.uv-board-slide-scroll').scrollTop=scrolls.get(s.dataset.uvBoard) || 0;
      });
    }
    insertBoards();
    deck.on('ready',async()=>{
      if(printing || !author) return;
      toolbar=el('div','uv-whiteboards-toolbar'); toolbar.setAttribute('aria-label',t.boards);document.body.append(toolbar);
      updateToolbar();
      deck.on('slidechanged',()=>{hideSlideLaser();updateToolbar();});
      if(mode==='teaching') {
        document.addEventListener('pointermove',moveSlideLaser);
        document.addEventListener('pointerleave',hideSlideLaser);
        window.addEventListener('blur',hideSlideLaser);
        document.addEventListener('fullscreenchange',()=>{if(slideLaser) (document.fullscreenElement || document.body).append(slideLaser);hideSlideLaser();});
        document.addEventListener('keydown',event=>{
          if(slideLaserActive && event.key==='Escape' && !document.querySelector('.uv-board-dialog[open]')) {
            event.preventDefault();event.stopPropagation();setSlideLaser(false);
          }
        },true);
      }
      if(editable) {await recover(); try {boards=(await api('boards')).boards;insertBoards();updateToolbar();} catch(error) {message(error.message);}}
    });
    window.addEventListener('beforeunload',event=>{if(dirty){event.preventDefault();event.returnValue='';}});
  }};
})();
