"""Touch use of the paint box, emulated with pointerType 'touch' events (no hover on a phone, no Shift/Alt keys): a tap on the
object must select it at once, the refine buttons must replace the keyboard shortcuts, and a finger stroke must paint.
Real phones are not available here: this checks the page logic for touch input, not a device. Uses the same synthetic disc as
test_ui_pick.py. Run: .venv/bin/python tests/test_ui_touch.py"""
import json, sys
from ui_harness import run_page_script
from test_ui_pick import DISC

JS = r"""
  const disc = %s;
  document.querySelector('.tab[data-mode=edit]').click(); await wait(100);
  st.refs = [{src: disc, thumb: disc}]; renderRefs();
  $('preset').value = 'remove'; $('preset').dispatchEvent(new Event('change')); await wait(1500);
  const c = $('maskCanvas'), r = c.getBoundingClientRect();
  const at = (fx, fy, type) => c.dispatchEvent(new PointerEvent(type, {clientX: c.getBoundingClientRect().left + fx * c.getBoundingClientRect().width, clientY: c.getBoundingClientRect().top + fy * c.getBoundingClientRect().height, pointerId: 7, pointerType: 'touch', bubbles: true}));
  const area = () => { const d = mk.mask.getContext('2d').getImageData(0, 0, mk.mask.width, mk.mask.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 127) n++; return +(100 * n / (d.length / 4)).toFixed(2); };
  res.touchActionNone = getComputedStyle(c).touchAction === 'none';
  document.querySelector('#toolSeg button[data-t=pick]').click(); await wait(50);
  at(.5, .5, 'pointermove'); await wait(1500); res.hoverPreviewFromTouch = !!sg.preview;   // must stay off for touch
  at(.5, .5, 'pointerdown'); at(.5, .5, 'pointerup'); await wait(7000);                   // a tap: first call also loads the model
  res.areaAfterTap = area(); res.ops = mk.ops.length;
  document.querySelector('#refineSeg button[data-t=plus]').click(); await wait(50);
  at(.52, .52, 'pointerdown'); at(.52, .52, 'pointerup'); await wait(3000);
  res.refineByButton = sg.last ? sg.last.points.length : 0; res.opsAfterRefine = mk.ops.length;
  document.querySelector('#refineSeg button[data-t=minus]').click(); await wait(50);
  at(.5, .5, 'pointerdown'); at(.5, .5, 'pointerup'); await wait(3000);
  res.minusPoints = sg.last ? sg.last.points.length : 0;
  document.querySelector('#toolSeg button[data-t=draw]').click(); await wait(50);
  const before = area(); at(.05, .05, 'pointerdown'); at(.12, .12, 'pointermove'); at(.2, .2, 'pointermove'); at(.2, .2, 'pointerup'); await wait(200);
  res.fingerPaintAdded = area() > before;
"""
res = run_page_script(JS % json.dumps(DISC), budget_ms=150000)
bad = []
if "ERROR" in res: bad.append(res["ERROR"][:300])
else:
    if not res["touchActionNone"]: bad.append("the canvas does not set touch-action:none (the page would scroll instead of painting)")
    if res["hoverPreviewFromTouch"]: bad.append("a touch move produced a hover preview (it must not)")
    if not res["areaAfterTap"] > 5 or res["ops"] != 1: bad.append(f"a tap did not select the object (area {res['areaAfterTap']}%, steps {res['ops']})")
    if res["refineByButton"] < 2 or res["opsAfterRefine"] != 1: bad.append(f"the ＋ button did not refine the last object (points {res['refineByButton']})")
    if res["minusPoints"] < 3: bad.append(f"the － button did not add a negative point (points {res['minusPoints']})")
    if not res["fingerPaintAdded"]: bad.append("a finger stroke did not paint")
print(res)
print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
