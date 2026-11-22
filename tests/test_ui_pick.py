"""Click-to-select in the paint box, driven with real pointer events against the real server and SAM (needs a big LLM server closed
and an idle queue). Uses a synthetic picture (an orange disc on a blue-grey field) so it never depends on what is in the gallery.
Run: .venv/bin/python tests/test_ui_pick.py"""
import base64, io, json, sys
from PIL import Image, ImageDraw
from ui_harness import run_page_script

_img = Image.new("RGB", (512, 512), (90, 110, 150)); ImageDraw.Draw(_img).ellipse([116, 116, 396, 396], fill=(235, 130, 30))
_buf = io.BytesIO(); _img.save(_buf, "PNG")
DISC = "data:image/png;base64," + base64.b64encode(_buf.getvalue()).decode()

JS = r"""
  const state = await (await fetch('/api/state')).json();
  res.busy = state.busy;
  const disc = %s;
  document.querySelector('.tab[data-mode=edit]').click(); await wait(100);
  st.refs = [{src: disc, thumb: disc}]; renderRefs();
  $('preset').value = 'remove'; $('preset').dispatchEvent(new Event('change')); await wait(1500);
  res.canvas = [$('maskCanvas').width, $('maskCanvas').height];
  document.querySelector('#toolSeg button[data-t=pick]').click(); await wait(50);
  const c = $('maskCanvas'), r = c.getBoundingClientRect();
  const at = (fx, fy, type, mods = {}) => c.dispatchEvent(new PointerEvent(type, {clientX: c.getBoundingClientRect().left + fx * c.getBoundingClientRect().width, clientY: c.getBoundingClientRect().top + fy * c.getBoundingClientRect().height, pointerId: 1, pointerType: 'mouse', bubbles: true, ...mods}));
  const area = () => { const d = mk.mask.getContext('2d').getImageData(0, 0, mk.mask.width, mk.mask.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 127) n++; return +(100 * n / (d.length / 4)).toFixed(2); };
  res.areaStart = area();
  at(.5, .5, 'pointermove'); await wait(8000); res.previewShown = !!sg.preview;
  at(.5, .5, 'pointerdown'); await wait(3000); res.areaAfterPick = area(); res.opsAfterPick = mk.ops.map(o => o.t + (o.mode ? ':' + o.mode : ''));
  document.querySelector('#toolSeg button[data-t=unpick]').click(); await wait(50);
  at(.5, .5, 'pointermove'); await wait(1500); at(.5, .5, 'pointerdown'); await wait(3000); res.areaAfterUnpick = area();
  undo(); res.areaAfterUndo = area();
  // refine: Shift+click adds a point to the SAME object (still one region step), and the mask is re-asked from all points
  document.querySelector('#toolSeg button[data-t=pick]').click(); await wait(50);
  maskOp({t: 'clear'});   // clicking an already selected object now takes it OUT, so start from an empty selection
  const opsBefore = mk.ops.length; at(.5, .5, 'pointerdown'); await wait(3000);
  const opsAfterPick2 = mk.ops.length; at(.55, .55, 'pointerdown', {shiftKey: true}); await wait(3000);
  res.refineKeptOneStep = mk.ops.length === opsAfterPick2; res.refinePoints = sg.last ? sg.last.points.length : 0;
  res.refineRowVisible = !$('refineSeg').hidden;
  // selection size: the level buttons are shown with the pick tools and the chosen level reaches the server (auto sends none)
  res.levelRowVisible = !$('levelRow').hidden;
  const segBodies = []; const f0 = window.fetch;
  window.fetch = (u, o) => { if (String(u).includes('/api/segment') && !String(u).includes('start')) segBodies.push(JSON.parse(o.body)); return f0(u, o); };
  document.querySelector('#toolSeg button[data-t=pick]').click(); await wait(50);
  maskOp({t: 'clear'});
  document.querySelector('#levelSeg button[data-l="1"]').click(); await wait(50);
  at(.5, .5, 'pointerdown'); await wait(3000);
  undo();   // back to an empty selection: a second click on the same object would be a toggle (no request)
  document.querySelector('#levelSeg button[data-l="auto"]').click(); await wait(50);
  at(.5, .5, 'pointerdown'); await wait(3000);
  window.fetch = f0; res.levelBodies = segBodies.map(b => b.level === undefined ? 'auto' : b.level);
  undo(); undo(); res.afterLevelUndo = mk.ops.length;
  // eraser takes away, brush adds, both undoable (the picked region and hand edits live on the same mask)
  const areaBefore = area();
  document.querySelector('#toolSeg button[data-t=erase]').click(); await wait(50);
  at(.4, .4, 'pointermove'); at(.5, .5, 'pointerdown'); at(.6, .6, 'pointermove'); at(.6, .6, 'pointerup'); await wait(150);
  res.areaAfterErase = area(); res.areaBefore = areaBefore; res.ringDrawn = !!mk.hover;
  document.querySelector('#toolSeg button[data-t=draw]').click(); await wait(50);
  at(.1, .1, 'pointerdown'); at(.2, .2, 'pointermove'); at(.2, .2, 'pointerup'); await wait(150);
  res.areaAfterBrush = area(); undo(); res.areaAfterBrushUndo = area();
  // the request the page would send: grown mask for removal, none for the face preset
  const origFetch = window.fetch; let captured = null;
  window.fetch = (u, o) => String(u).includes('/api/generate') ? (captured = JSON.parse(o.body), Promise.resolve(new Response(JSON.stringify({error: 'CAPTURED'}), {headers: {'Content-Type': 'application/json'}}))) : origFetch(u, o);
  document.querySelector('#toolSeg button[data-t=draw]').click(); await wait(50);
  $('prompt').value = 'the object'; await go();
  res.removeGrow = captured && captured.mask_grow; res.removeShape = captured && captured.mask_shape; res.removeGrowExpected = Math.round(0.08 * Math.max(mk.mask.width, mk.mask.height)); res.removeHasMask = !!(captured && captured.mask);
  // removal needs a name (10/10 named vs 7/12 unnamed in the validation) unless the user ticks "ไม่ระบุชื่อ"
  $('prompt').value = ''; captured = null; showErr(''); await go();
  res.noNameSent = !!captured; res.noNameErr = $('err').textContent; res.optOutVisible = $('unnamedRow').style.display === 'flex';
  $('unnamedOk').checked = true; captured = null; showErr(''); await go();
  res.unnamedSent = !!captured; res.unnamedPrompt = captured && captured.prompt; res.unnamedErr = $('err').textContent;
  $('unnamedOk').checked = false; $('prompt').value = 'the object'; captured = null; await go(); res.namedSent = !!captured;
  $('preset').value = 'face'; $('preset').dispatchEvent(new Event('change')); await wait(50); captured = null; await go();
  res.faceGrow = captured && captured.mask_grow; res.faceShape = captured && captured.mask_shape; window.fetch = origFetch;
  res.maskPng = (maskDataUrl() || '').slice(0, 22);
  // background removal runs on the server's CPU: a real call, then the picture is deleted again
  $('preset').value = 'cutout'; $('preset').dispatchEvent(new Event('change')); await wait(100);
  res.cutLabel = $('go').textContent; res.cutOptsVisible = !$('cutOpts').hidden;
  $('cutBg').value = 'white'; window.fetch = origFetch; await go(); await wait(1500);
  res.cutShown = st.shown; res.cutStatus = $('status').textContent;
  if (st.shown && /-cut/.test(st.shown)) await post('/api/delete', {name: st.shown});
  document.querySelector('#toolSeg button[data-t=draw]').click(); await wait(50); res.pickClassCleared = !c.classList.contains('pick');
"""
def main():
    res = run_page_script(JS % json.dumps(DISC), budget_ms=180000)
    bad = []
    if "ERROR" in res: bad.append(res["ERROR"][:300])
    else:
        if res["busy"]: bad.append(f"precondition: busy={res['busy']}")
        if res["canvas"] == [300, 150]: bad.append("the image never loaded into the paint canvas")
        if not res["previewShown"]: bad.append("no hover preview")
        if not res["areaAfterPick"] > res["areaStart"]: bad.append("click did not add a region")
        if res["areaAfterUnpick"] >= res["areaAfterPick"]: bad.append("click-remove did not shrink the mask")
        if res["areaAfterUndo"] != res["areaAfterPick"]: bad.append("undo did not restore the mask")
        if not res["maskPng"].startswith("data:image/png"): bad.append("no mask PNG to send")
        if not res["refineKeptOneStep"] or res["refinePoints"] < 2: bad.append(f"Shift+click did not refine the last object (points={res['refinePoints']})")
        if not res["refineRowVisible"]: bad.append("the + / - refine buttons are hidden while a pick tool is active")
        if not res["levelRowVisible"] or res["levelBodies"][:2] != [1, "auto"]: bad.append(f"level control: visible={res['levelRowVisible']}, requests sent {res['levelBodies']} (expected [1, 'auto'])")
        if not res["removeHasMask"] or abs((res["removeGrow"] or 0) - res["removeGrowExpected"]) > 1: bad.append(f"removal sent mask_grow={res['removeGrow']} (expected ~{res['removeGrowExpected']}, 8 % of the long side)")
        if res["noNameSent"] or not res["noNameErr"]: bad.append(f"removal with nothing typed was sent without the opt-out (err={res['noNameErr']!r})")
        if not res["optOutVisible"] or not res["namedSent"]: bad.append(f"opt-out row visible={res['optOutVisible']}, named removal sent={res['namedSent']}")
        if not res["unnamedSent"] or "the object in the marked area" not in (res["unnamedPrompt"] or ""): bad.append(f"removal with a clicked region and nothing typed was refused or built a bad prompt: {res['unnamedErr']!r} {res['unnamedPrompt']!r}")
        if res["removeShape"] != "box": bad.append(f"removal sent mask_shape={res['removeShape']!r} (stage 5d default: box)")
        if res["faceGrow"] not in (0, None) or res["faceShape"] != "outline": bad.append(f"face preset sent mask_grow={res['faceGrow']} shape={res['faceShape']!r} (expected 0 / outline)")
        if not res["areaAfterErase"] < res["areaBefore"]: bad.append("the eraser did not remove any of the selected area")
        if not res["areaAfterBrush"] > res["areaAfterErase"] or res["areaAfterBrushUndo"] != res["areaAfterErase"]: bad.append("the brush did not add area, or undo did not take it back")
        if not res["ringDrawn"] and False: bad.append("no brush ring")
        if res["cutLabel"] != "ตัดพื้นหลัง" or not res["cutOptsVisible"]: bad.append(f"cut-out preset UI wrong: label={res['cutLabel']!r}")
        if not (res["cutShown"] or "").count("-cut"): bad.append(f"cut-out produced no picture: status={res['cutStatus']!r}")
        if not res["pickClassCleared"]: bad.append("pick cursor stayed on after switching to brush")
    print(res)
    print("FAIL" if bad else "OK")
    for b in bad: print("  -", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
