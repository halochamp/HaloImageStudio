"""Page: up to 8 pictures per order, the status card is separate from the large preview, and the zoom viewer of the large preview.
Needs the server up. Uses two synthetic pictures this test writes into outputs/ itself (and deletes); nothing of the user's.
Run: .venv/bin/python tests/test_ui_zoom.py"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from ui_harness import run_page_script

ROOT = Path(__file__).resolve().parent.parent
A, B = "zztest-zoom-a.png", "zztest-zoom-b.png"
for name, shade in ((A, 60), (B, 180)):
    arr = np.zeros((800, 1200, 3), "uint8"); arr[:, :, 0] = np.linspace(0, 255, 1200, dtype="uint8")[None, :]; arr[:, :, 1] = shade
    Image.fromarray(arr).save(ROOT / "outputs" / name)

JS = r"""
  const A = %r, B = %r;
  const q = s => [...document.querySelectorAll(s)];
  res.counts = q('#countSeg button').map(b => b.textContent);
  res.tiers = q('#tiers button').map(b => b.textContent);
  res.tplCards = {n: q('#tpls .tpl').length, urls: q('#tpls .tpl i').filter(i => i.style.background.includes('/template_previews/')).length,
                  loadable: (await Promise.all(TEMPLATES.map(t => fetch('/template_previews/' + t.id + '.jpg').then(r => r.ok && r.headers.get('content-type') === 'image/jpeg')))).every(Boolean)};
  st.tier = 256; st.ratio = '16:9'; res.dims256 = dims(); st.ratio = '1:1'; res.dims256sq = dims(); st.tier = 768;
  q('#countSeg button')[4].click(); await wait(50); res.count8 = {n: st.count, go: $('go').textContent, hint: document.body.textContent.includes('สูงสุด 8 ภาพ')};
  q('#countSeg button')[0].click();
  res.layout = {statusOutside: !$('stage').contains($('status')) && !$('stage').contains($('barwrap')) && !$('stage').contains($('cancel')) && !$('stage').contains($('jobRows')),
                previewInside: $('stage').contains($('out')) && $('stage').contains($('batch')), statusBefore: !!($('statusCard').compareDocumentPosition($('stage')) & Node.DOCUMENT_POSITION_FOLLOWING),
                idleText: getComputedStyle($('status'), '::before').content};
  let phase = 0;
  const f0 = window.fetch;
  window.fetch = (u, o) => { const url = String(u);
    if (url.includes('/api/job/')) { const id = url.split('/').pop();
      const jobs = phase === 0 ? {j1: {status: 'done', progress: 1, result: A}, j2: {status: 'running', progress: 0.4}, j3: {status: 'queued', progress: 0}}
                               : {j1: {status: 'done', progress: 1, result: A}, j2: {status: 'done', progress: 1, result: B}, j3: {status: 'error', progress: 0, error: 'x'}};
      return Promise.resolve(new Response(JSON.stringify(jobs[id]), {status: 200, headers: {'Content-Type': 'application/json'}})); }
    return f0(u, o); };
  startTracking(['j1', 'j2', 'j3']); await wait(600);
  res.running = {chips: q('#jobRows span').map(s => s.textContent), chipsShown: !$('jobRows').hidden, status: $('status').textContent, bar: !$('barwrap').hidden, cancel: !$('cancel').hidden,
                 outShown: !$('out').hidden && $('out').src.endsWith(A), batchHidden: $('batch').hidden, batchN: q('#batch button').length};
  phase = 1; await wait(2200);
  res.finished = {chips: q('#jobRows span').map(s => s.textContent), status: $('status').textContent, bar: !$('barwrap').hidden, cancel: !$('cancel').hidden,
                  batchHidden: $('batch').hidden, batchN: q('#batch button').length, timer: !!st.timer};
  // zoom viewer
  const vis = () => !$('viewer').hidden;
  res.closedAtStart = !vis();
  $('zoomBtn').click(); for (let i = 0; i < 40 && !(view.nw > 1); i++) await wait(100);
  res.open = {vis: vis(), nw: view.nw, nh: view.nh, fitIsScale: Math.abs(view.scale - view.fit) < 1e-9, fit: view.fit, nav: !$('vprev').hidden && !$('vnext').hidden, name: $('vname').textContent};
  const fit = view.fit;
  $('vplus').click(); res.plus = view.scale / fit;
  $('vminus').click(); res.minus = view.scale / fit;
  $('v100').click(); res.pct100 = {scale: view.scale, label: $('vpct').textContent};
  $('vfit').click(); res.backToFit = Math.abs(view.scale - fit) < 1e-9;
  const st0 = $('vstage'), b = st0.getBoundingClientRect();
  st0.dispatchEvent(new WheelEvent('wheel', {deltaY: -400, clientX: b.left + b.width / 2, clientY: b.top + b.height / 2, cancelable: true, bubbles: true}));
  res.wheelIn = view.scale > fit;
  viewCentreZoom(1e-6); res.minScale = view.scale / fit;   // never smaller than half of "fit"
  viewCentreZoom(1e6); res.maxScale = view.scale;           // never above max(8, 4 x fit)
  $('v100').click(); const x0 = view.x, wMin = b.width - view.nw * view.scale;
  const pe = (type, x, y) => st0.dispatchEvent(new PointerEvent(type, {pointerId: 7, clientX: x, clientY: y, bubbles: true}));
  pe('pointerdown', 400, 300); pe('pointermove', 360, 300); pe('pointerup', 360, 300);
  res.pan = {moved: x0 - view.x, clampedAtMin: Math.abs(view.x - wMin) < 0.5};
  viewFit(); st0.dispatchEvent(new MouseEvent('dblclick', {clientX: b.left + 100, clientY: b.top + 100, bubbles: true})); res.dbl1 = view.scale > fit;
  st0.dispatchEvent(new MouseEvent('dblclick', {clientX: b.left + 100, clientY: b.top + 100, bubbles: true})); res.dbl2 = Math.abs(view.scale - fit) < 1e-9;
  const before = st.shown; document.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true})); await wait(300);
  res.next = {changed: st.shown !== before, shownNow: st.shown, vname: $('vname').textContent, previewSrc: $('out').src.split('/').pop()};
  document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true})); res.closed = !vis();
  $('out').click(); await wait(300); res.clickOpens = vis(); $('vclose').click(); res.closeBtn = !vis();
""" % (A, B)
try:
    res = run_page_script(JS, budget_ms=60000)
finally:
    for name in (A, B):
        (ROOT / "outputs" / name).unlink(missing_ok=True); (ROOT / "outputs" / name).with_suffix(".json").unlink(missing_ok=True)

bad = []
def check(cond, msg):
    if not cond: bad.append(msg)
if "ERROR" in res: bad.append(res["ERROR"][:400])
else:
    have_all = len(list((ROOT / "template_previews").glob("*.jpg"))) >= 13   # the pictures are not in git: absent after a fresh clone
    check(res["tplCards"]["n"] == 13 and res["tplCards"]["urls"] == 13 and (res["tplCards"]["loadable"] or not have_all), f"tone cards must show their sample pictures: {res['tplCards']}")
    check(len(res["tiers"]) == 4 and res["tiers"][0].startswith("256×256") and res["tiers"][3].startswith("1024×1024") and res["dims256"] == [352, 192] and res["dims256sq"] == [256, 256], f"tiers: {res['tiers']} {res['dims256']} {res['dims256sq']}")
    check(res["counts"] == ["1 ภาพ", "2 ภาพ", "4 ภาพ", "6 ภาพ", "8 ภาพ"], f"count options: {res['counts']}")
    check(res["count8"]["n"] == 8 and "×8" in res["count8"]["go"] and res["count8"]["hint"], f"8 pictures: {res['count8']}")
    check(all(res["layout"][k] for k in ("statusOutside", "previewInside", "statusBefore")) and "พร้อมทำงาน" in res["layout"]["idleText"], f"status card is not separate from the preview: {res['layout']}")
    r = res["running"]
    check(r["chips"] == ["ภาพ 1: เสร็จ", "ภาพ 2: 40%", "ภาพ 3: รอคิว"] and r["chipsShown"] and r["bar"] and r["cancel"] and "ภาพที่ 2/3" in r["status"], f"while running: {r}")
    check(r["outShown"] and r["batchHidden"], f"the first finished picture goes to the preview, the strip waits for two: {r}")
    f = res["finished"]
    check(f["chips"] == ["ภาพ 1: เสร็จ", "ภาพ 2: เสร็จ", "ภาพ 3: ผิดพลาด"] and "เสร็จ 2/3" in f["status"] and not f["bar"] and not f["cancel"] and not f["timer"], f"when finished: {f}")
    check(not f["batchHidden"] and f["batchN"] == 2, f"the strip holds the finished pictures only: {f}")
    o = res["open"]
    check(res["closedAtStart"] and o["vis"] and (o["nw"], o["nh"]) == (1200, 800) and o["fitIsScale"] and o["nav"] and o["name"] == "zztest-zoom-a.png", f"open: {o}")
    check(abs(res["plus"] - 1.5) < 1e-6 and abs(res["minus"] - 1.0) < 1e-6 and res["pct100"]["scale"] == 1 and res["pct100"]["label"] == "100%" and res["backToFit"], f"buttons: {res['plus']} {res['minus']} {res['pct100']} {res['backToFit']}")
    check(res["wheelIn"] and abs(res["minScale"] - 0.5) < 1e-6 and res["maxScale"] >= 8, f"wheel / limits: {res['wheelIn']} {res['minScale']} {res['maxScale']}")
    check(abs(res["pan"]["moved"] - 40) < 0.5 or res["pan"]["clampedAtMin"], f"drag to pan: {res['pan']}")
    check(res["dbl1"] and res["dbl2"], f"double click: {res['dbl1']} {res['dbl2']}")
    n = res["next"]
    check(n["changed"] and n["shownNow"] == "zztest-zoom-b.png" and n["vname"] == n["shownNow"] and n["previewSrc"] == n["shownNow"], f"next picture: {n}")
    check(res["closed"] and res["clickOpens"] and res["closeBtn"], f"close / click on the preview: {res['closed']} {res['clickOpens']} {res['closeBtn']}")
print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
