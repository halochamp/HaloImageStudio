// Words over a picture: the person chooses template, words, place and colour and sees the result at once; only "บันทึก" stores a picture.
// Own markup and styles, so index.html only calls TextPanel.open(ref). ref = a gallery name, `upload:<name>` or a data URL.
// setup: TextPanel.saved = name => ... is called with the new picture's name.
const TextPanel = (() => {
  const POSITIONS = {top: 'บน', bottom: 'ล่าง', left: 'ซ้าย', right: 'ขวา', center: 'กลาง'};
  const ROWS = {title: 2, subtitle: 2, label: 1, detail: 2, points: 5};
  let setup = null, picture = null, choice = null, timer = null, turn = 0, box = null;
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const part = name => box.querySelector(`[data-part="${name}"]`);
  const address = ref => ref.startsWith('data:') ? ref : ref.startsWith('upload:') ? '/uploads/' + ref.slice(7) : '/outputs/' + ref;
  const template = () => setup.templates.find(t => t.id === choice.template) || setup.templates[0];
  const letters = text => text.replace(/[\p{Mn}*]/gu, '').length;   // Thai marks above and below take no room on the line

  const STYLE = `
.tp{position:fixed;inset:0;z-index:60;background:rgba(20,22,25,.55);display:grid;place-items:center;padding:16px}
.tp-in{background:var(--panel,#fff);border-radius:14px;width:min(1240px,100%);height:min(92vh,900px);display:grid;grid-template-columns:minmax(0,1fr) 400px;overflow:hidden}
.tp-stage{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:14px;background:var(--soft,#f0eee8);min-width:0;min-height:0}
.tp-stage img{max-width:100%;max-height:calc(100% - 34px);object-fit:contain;border-radius:8px;transition:opacity .15s;min-height:0}
.tp-stage.busy img{opacity:.55}
.tp-note{min-height:1.4em;font-size:13px;color:var(--mute,#6a6f76);text-align:center}.tp-note.warn{color:var(--warn,#b4531a)}
.tp-form{display:flex;flex-direction:column;min-height:0}
.tp-scroll{overflow:auto;padding:16px 18px;display:flex;flex-direction:column;gap:14px;flex:1}
.tp-scroll h3{margin:0;font-size:16px}
.tp-label{display:flex;justify-content:space-between;gap:8px;font-size:12.5px;color:var(--mute,#6a6f76);margin-bottom:5px}.tp-label .over{color:var(--warn,#b4531a)}
.tp-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.tp-row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.tp textarea{min-height:0}
.tp-pick{font:inherit;font-size:13px;border:1.5px solid var(--line,#e3e0d8);background:#fff;color:var(--ink,#1f2328);border-radius:9px;padding:7px 8px;cursor:pointer}
.tp-pick[aria-pressed="true"]{border-color:var(--accent,#1f6f5c);background:var(--accent-soft,#e3f1ec);color:var(--accent,#1f6f5c);font-weight:650}
.tp-dot{width:26px;height:26px;border-radius:50%;border:1px solid #bbb;cursor:pointer;padding:0}.tp-dot[aria-pressed="true"]{outline:2.5px solid var(--accent,#1f6f5c);outline-offset:2px}
.tp input[type=color]{width:34px;height:28px;padding:0;border:0;background:none;cursor:pointer}
.tp-foot{display:flex;flex-wrap:wrap;gap:8px;padding:12px 18px;border-top:1px solid var(--line,#e3e0d8)}
.tp-foot .tp-save{flex:1 1 100%;font:inherit;font-weight:650;border:0;border-radius:10px;padding:11px;background:var(--accent,#1f6f5c);color:#fff;cursor:pointer}.tp-foot .tp-save:disabled{opacity:.45;cursor:default}
@media (max-width:860px){.tp{padding:0}.tp-in{grid-template-columns:1fr;grid-template-rows:42vh 1fr;height:100vh;border-radius:0}}`;

  function build() {
    document.head.append(el('style', {textContent: STYLE}));
    box = el('div', {className: 'tp', hidden: true});
    box.setAttribute('role', 'dialog'); box.setAttribute('aria-label', 'ใส่ข้อความบนภาพ');
    box.innerHTML = `<div class="tp-in"><div class="tp-stage" data-part="stage"><img data-part="image" alt="ตัวอย่างภาพพร้อมข้อความ"><div class="tp-note" data-part="note" role="status"></div></div>
<div class="tp-form"><div class="tp-scroll"><h3>ใส่ข้อความบนภาพ</h3>
<div><div class="tp-label"><span>แบบ</span></div><div class="tp-grid" data-part="templates"></div><div class="hint" data-part="use"></div></div>
<div data-part="fields" style="display:flex;flex-direction:column;gap:12px"></div>
<div data-part="places"><div class="tp-label"><span>ตำแหน่ง</span></div><div class="tp-row" data-part="positions"></div></div>
<div><div class="tp-label"><span>สีเน้น — ใส่ *ดอกจัน* คร่อมคำที่อยากให้เป็นสีนี้</span></div><div class="tp-row" data-part="colors"></div></div></div>
<div class="tp-foot"><button type="button" class="tp-save" data-part="save">บันทึกเป็นภาพใหม่</button><button type="button" class="tp-pick" data-part="other">ใช้ภาพอื่นจากเครื่อง</button><button type="button" class="tp-pick" data-part="close">ปิด</button>
<input type="file" data-part="file" accept="image/png,image/jpeg,image/webp" hidden></div></div></div>`;
    document.body.append(box);
    part('save').onclick = save; part('close').onclick = close; part('other').onclick = () => part('file').click();
    part('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) fromFile(f); };
    box.onmousedown = e => { if (e.target === box) close(); };
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !box.hidden) { e.stopPropagation(); close(); } }, true);
  }

  /** text = {template, title, ..., points, position, color} of an earlier picture, to change its words. */
  async function open(ref, text = null) {
    if (!box) build();
    if (!setup) setup = await (await fetch('/api/text/templates')).json();
    picture = ref;
    if (text || !choice || box.hidden) {
      const {template: id, position, color, points, ...words} = text || {};
      choice = {template: id || 'cover', position: position || '', color: color || '', words: {...words, points: (points || []).join('\n')}};
    }
    part('image').src = address(ref); box.hidden = false; render(); draw(0);
    const first = part('fields').querySelector('textarea'); if (first) first.focus();
  }
  /** The words of a gallery item again, on its first picture when that is still there. */
  async function change(item) {
    const there = item.text_on && (await fetch(address(item.text_on)).catch(() => ({}))).ok;
    await open(there ? item.text_on : item.name, there ? item.text : null);
  }
  function close() { clearTimeout(timer); turn++; box.hidden = true; }
  function fromFile(file) {
    const reader = new FileReader();
    reader.onload = () => open(reader.result, box && !box.hidden ? null : {});
    reader.onerror = () => note('เปิดไฟล์นี้ไม่ได้', true);
    reader.readAsDataURL(file);
  }
  function note(text, warn = false) { part('note').textContent = text; part('note').classList.toggle('warn', warn); }
  function pick(label, on, choose) {
    const b = el('button', {type: 'button', className: 'tp-pick', textContent: label, onclick: () => { choose(); render(); draw(0); }});
    b.setAttribute('aria-pressed', on); return b;
  }
  function render() {
    const now = template();
    if (!now.positions.includes(choice.position)) choice.position = '';
    part('templates').replaceChildren(...setup.templates.map(t => pick(t.name, t === now, () => { choice.template = t.id; })));
    part('use').textContent = now.use;
    part('places').hidden = now.positions.length < 2;
    part('positions').replaceChildren(pick('อัตโนมัติ (เลี่ยงใบหน้า)', !choice.position, () => { choice.position = ''; }),
      ...now.positions.map(p => pick(POSITIONS[p] || p, choice.position === p, () => { choice.position = p; })));
    colors(now);
    part('fields').replaceChildren(...Object.entries(now.fields).map(([name, meaning]) => field(now, name, meaning)));
  }
  function colors(now) {
    const chosen = choice.color || now.color;
    const own = el('input', {type: 'color', title: 'เลือกสีเอง', value: setup.colors[chosen] || chosen, oninput: () => { choice.color = own.value; draw(); }});
    own.setAttribute('aria-label', 'เลือกสีเอง');
    part('colors').replaceChildren(...Object.entries(setup.colors).map(([name, hex]) => {
      const b = el('button', {type: 'button', className: 'tp-dot', title: name, onclick: () => { choice.color = name; colors(now); draw(0); }});
      b.style.background = hex; b.setAttribute('aria-label', 'สี ' + name); b.setAttribute('aria-pressed', chosen === name); return b;
    }), own);
  }
  function field(now, name, meaning) {
    const count = el('span'), area = el('textarea', {rows: ROWS[name] || 1, value: choice.words[name] || ''});
    const measure = () => {
      const lines = name === 'points' ? area.value.split('\n') : [area.value], longest = Math.max(0, ...lines.map(letters));
      const good = name === 'points' && /[\u0e00-\u0e7f]/.test(area.value) ? Math.min(30, now.good_length[name]) : now.good_length[name];
      count.textContent = longest + '/' + good; count.title = `อ่านง่ายที่สุดเมื่อไม่เกินราว ${good} ตัว`; count.classList.toggle('over', longest > good);
    };
    area.oninput = () => { choice.words[name] = area.value; measure(); draw(); };
    measure();
    return el('label', {}, el('div', {className: 'tp-label'}, meaning, count), area);
  }
  async function send(preview) {
    const now = template(), words = {};
    for (const name of Object.keys(now.fields)) if (name !== 'points' && (choice.words[name] || '').trim()) words[name] = choice.words[name].trim();
    const points = now.fields.points ? (choice.words.points || '').split('\n').map(x => x.trim()).filter(Boolean) : [];
    const answer = await fetch('/api/text', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ref: picture, template: now.id, words, points, position: choice.position, color: choice.color, preview})});
    const data = await answer.json().catch(() => ({}));
    if (!answer.ok || data.error) throw new Error(data.error || 'เซิร์ฟเวอร์ตอบผิดพลาด ' + answer.status);
    return data;
  }
  function draw(wait = 450) {
    clearTimeout(timer);
    const mine = ++turn, stage = part('stage'), ready = !!(choice.words.title || '').trim();
    part('save').disabled = !ready;
    if (!ready) { stage.classList.remove('busy'); part('image').src = address(picture); return note('พิมพ์ข้อความช่องแรก แล้วตัวอย่างจะขึ้นที่นี่'); }
    timer = setTimeout(async () => {
      stage.classList.add('busy');
      try {
        const shown = await send(true);
        if (mine !== turn) return;
        part('image').src = shown.image;
        const hints = [];
        if (shown.small) hints.push('ตัวหนังสือเล็กลงเพื่อให้ใส่ได้ครบ ถ้าย่อข้อความจะอ่านง่ายขึ้น');
        if (shown.covers_person) hints.push('ข้อความบังคนในภาพอยู่ ลองเปลี่ยนตำแหน่งหรือแบบ');
        note(hints.join(' · ') || 'ตัวอย่าง — ภาพต้นฉบับไม่ถูกแก้', hints.length > 0);
      } catch (err) { if (mine === turn) note(err.message, true); }
      if (mine === turn) stage.classList.remove('busy');
    }, wait);
  }
  async function save() {
    part('save').disabled = true;
    try { const done = await send(false); close(); api.saved(done.name); } catch (err) { note(err.message, true); }
    part('save').disabled = false;
  }
  const api = {open, change, fromFile, saved: () => {}};
  return api;
})();
