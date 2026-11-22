"""Click-selection as the user wants it: the first click on an object selects it and keeps it highlighted, a second click on the SAME object takes it
out again (toggle), several objects can be selected one after another, and a wrong edge is fixed with the brush (add) or the eraser (remove).
Real pointer events (mouse, then touch taps) against the real server and SAM on a synthetic picture with two clearly separate discs.
Needs a big LLM server closed and an idle queue.  Run: .venv/bin/python tests/test_ui_toggle.py"""
import base64, io, json, sys
from PIL import Image, ImageDraw
from ui_harness import run_page_script

_img = Image.new("RGB", (512, 512), (90, 110, 150)); _d = ImageDraw.Draw(_img)
_d.ellipse([70, 176, 230, 336], fill=(235, 130, 30))      # A: centre (150, 256)
_d.ellipse([280, 176, 440, 336], fill=(60, 170, 90))      # B: centre (360, 256)
_b = io.BytesIO(); _img.save(_b, "PNG"); TWO = "data:image/png;base64," + base64.b64encode(_b.getvalue()).decode()
DISC_PCT = 100 * 3.14159 * 80 * 80 / (512 * 512)           # 7.67 % of the picture

JS = r"""
  const photo = %s;
  document.querySelector('.tab[data-mode=edit]').click(); await wait(100);
  st.refs = [{src: photo, thumb: photo}]; renderRefs();
  $('preset').value = 'remove'; $('preset').dispatchEvent(new Event('change')); await wait(1500);
  const c = $('maskCanvas');
  const ev = (fx, fy, type, kind = 'mouse') => { const r = c.getBoundingClientRect(); c.dispatchEvent(new PointerEvent(type, {clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, pointerId: 9, pointerType: kind, bubbles: true})); };
  const area = () => { const d = mk.mask.getContext('2d').getImageData(0, 0, mk.mask.width, mk.mask.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 127) n++; return +(100 * n / (d.length / 4)).toFixed(2); };
  const A = [150 / 512, 256 / 512], B = [360 / 512, 256 / 512];
  document.querySelector('#toolSeg button[data-t=pick]').click(); await wait(50);
  res.start = area();
  // hover over an unselected object: the preview is "add" (not cut)
  ev(...A, 'pointermove'); await wait(8000); res.hoverA = {shown: !!sg.preview, cut: !!sg.previewCut};
  ev(...A, 'pointerdown'); await wait(2500); res.afterA = area();                    // 1st click: select A
  ev(...B, 'pointerdown'); await wait(2500); res.afterAB = area();                   // another object: selected too
  res.ops2 = mk.ops.length;
  ev(...A, 'pointermove'); await wait(1500); res.hoverSelectedA = {shown: !!sg.preview, cut: !!sg.previewCut};   // over a selected object: the preview says "remove"
  ev(...A, 'pointerdown'); await wait(1500); res.afterAagain = area();               // 2nd click on A: A comes out, B stays
  ev(...A, 'pointerdown'); await wait(2500); res.afterAthird = area();               // 3rd click: A is back
  undo(); res.afterUndo = area();                                                    // the toggle is one undoable step
  redo(); res.afterRedo = area();
  // touch: the same toggle with taps (no hover preview on a phone)
  ev(...B, 'pointerdown', 'touch'); ev(...B, 'pointerup', 'touch'); await wait(1500); res.touchOffB = area();
  ev(...B, 'pointerdown', 'touch'); ev(...B, 'pointerup', 'touch'); await wait(2500); res.touchOnB = area();
  // wrong edge: the eraser takes a strip off the right side of A, the brush adds a strip on empty background
  const before = area();
  document.querySelector('#toolSeg button[data-t=erase]').click(); await wait(50);
  $('brush').value = 25; $('brush').dispatchEvent(new Event('input'));
  ev(A[0] + 70 / 512, A[1] - 50 / 512, 'pointerdown'); for (let i = 1; i <= 8; i++) ev(A[0] + 70 / 512, A[1] - 50 / 512 + i * 12 / 512, 'pointermove'); ev(A[0] + 70 / 512, A[1] + 40 / 512, 'pointerup'); await wait(200);
  res.afterEraser = area();
  document.querySelector('#toolSeg button[data-t=draw]').click(); await wait(50);
  ev(0.5, 0.85, 'pointerdown'); for (let i = 1; i <= 8; i++) ev(0.5 + i * 12 / 512, 0.85, 'pointermove'); ev(0.5 + 96 / 512, 0.85, 'pointerup'); await wait(200);
  res.afterBrush = area(); res.before = before;
  // the red overlay (what the user sees as the highlight) matches the mask
  const red = mk.red.getContext('2d').getImageData(0, 0, mk.red.width, mk.red.height).data; let rn = 0; for (let i = 3; i < red.length; i += 4) if (red[i] > 0) rn++;
  res.overlayPct = +(100 * rn / (red.length / 4)).toFixed(2); res.maskPct = area();
""" % json.dumps(TWO)

res = run_page_script(JS, budget_ms=240000)
bad = []
near = lambda v, lo, hi: lo <= v <= hi
D = DISC_PCT
if "ERROR" in res: bad.append(res["ERROR"][:300])
else:
    if not near(res["afterA"], 0.7 * D, 1.35 * D): bad.append(f"1st click on A should select A (~{D:.1f} %): mask {res['afterA']} %")
    if not near(res["afterAB"], 1.7 * D, 2.7 * D): bad.append(f"a second object should be added (~{2 * D:.1f} %): mask {res['afterAB']} %")
    if res["ops2"] != 2: bad.append(f"two clicks should be two steps, got {res['ops2']}")
    if not near(res["afterAagain"], 0.7 * D, 1.35 * D): bad.append(f"2nd click on A should take A out and keep B (~{D:.1f} %): mask {res['afterAagain']} % (it was {res['afterAB']} % before the click)")
    if not near(res["afterAthird"], 1.7 * D, 2.7 * D): bad.append(f"3rd click on A should select it again (~{2 * D:.1f} %): mask {res['afterAthird']} %")
    if res["afterUndo"] != res["afterAagain"] or res["afterRedo"] != res["afterAthird"]: bad.append(f"undo/redo of the toggle: {res['afterAthird']} -> {res['afterUndo']} -> {res['afterRedo']} (expected {res['afterAagain']} then {res['afterAthird']})")
    if not res["hoverA"]["shown"] or res["hoverA"]["cut"]: bad.append(f"hover over an unselected object should preview ADD: {res['hoverA']}")
    if not res["hoverSelectedA"]["shown"] or not res["hoverSelectedA"]["cut"]: bad.append(f"hover over a selected object should preview REMOVE: {res['hoverSelectedA']}")
    if not near(res["touchOffB"], 0.7 * D, 1.35 * D) or not near(res["touchOnB"], 1.7 * D, 2.7 * D): bad.append(f"touch taps should toggle B: off {res['touchOffB']} %, on {res['touchOnB']} % (expected ~{D:.1f} then ~{2 * D:.1f})")
    if not res["afterEraser"] < res["before"]: bad.append(f"the eraser did not remove the over-selected edge: {res['before']} -> {res['afterEraser']} %")
    if not res["afterBrush"] > res["afterEraser"]: bad.append(f"the brush did not add the missing part: {res['afterEraser']} -> {res['afterBrush']} %")
    if abs(res["overlayPct"] - res["maskPct"]) > 0.3: bad.append(f"the highlight overlay ({res['overlayPct']} %) does not match the mask ({res['maskPct']} %)")
print(json.dumps(res, ensure_ascii=False))
print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
