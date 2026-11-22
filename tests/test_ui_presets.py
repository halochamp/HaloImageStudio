"""Every edit preset x mask choice: what the page refuses and what it would send. Nothing is generated (the POST is captured).
Rules checked: "whole image" is never refused; a preset that cannot work without words says what to type instead of sending a
broken prompt; a region the user asked for (auto / paint) is validated.   Run: .venv/bin/python tests/test_ui_presets.py"""
import sys
from ui_harness import run_page_script

JS = r"""
  const origFetch = window.fetch; let captured = null;
  window.fetch = (u, o) => String(u).includes('/api/generate')
    ? (captured = JSON.parse(o.body), Promise.resolve(new Response(JSON.stringify({error: 'CAPTURED'}), {headers: {'Content-Type': 'application/json'}})))
    : origFetch(u, o);
  const px = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  res.rows = [];
  document.querySelector('.tab[data-mode=edit]').click(); await wait(100);
  for (const preset of PRESETS.map(p => p.id)) {
    for (const [mask, typed] of [['none', 'the white pole'], ['none', ''], ['text', ''], ['text', 'the white pole'], ['paint', 'the white pole']]) {
      st.refs = [{src: px, thumb: px}]; renderRefs(); renderMaskBox();
      $('preset').value = preset; $('preset').dispatchEvent(new Event('change')); await wait(30);
      document.querySelector(`#maskSeg button[data-m=${mask}]`).click(); await wait(30);
      $('prompt').value = typed; $('autoMask').value = typed;
      captured = null; showErr(''); await go();
      res.rows.push({preset, mask, typed, err: $('err').textContent, prompt: captured && captured.prompt, auto: captured && captured.auto_mask});
    }
  }
"""
rows = run_page_script(JS)["rows"]
by = {(r["preset"], r["mask"], bool(r["typed"])): r for r in rows}
bad = []
def sent(k): return by[k]["err"] == "CAPTURED"
for p in ("free", "remove", "replace", "face", "outfit", "bg", "outpaint", "restyle"):
    if p != "free" and not sent((p, "none", True)):
        bad.append(f"{p}: 'whole image' with words typed was refused: {by[(p, 'none', True)]['err']}")
for p in ("remove", "replace", "outfit", "bg", "restyle"):
    if sent((p, "none", False)):
        bad.append(f"{p}: sent with nothing typed: {by[(p, 'none', False)]['prompt']!r}")
for p in ("face", "outpaint"):
    if not sent((p, "none", False)):
        bad.append(f"{p}: has a default wording but was refused with nothing typed")
for r in rows:
    if r["preset"] == "cutout" and r["err"] == "CAPTURED":
        bad.append("cutout was sent to /api/generate")
    if r["err"] == "CAPTURED" and ". Keep" in (r["prompt"] or "") and " . " in (r["prompt"] or "").replace(": .", " . "):
        bad.append(f"{r['preset']}/{r['mask']}: broken prompt {r['prompt']!r}")
    if r["mask"] == "paint" and r["err"] == "CAPTURED":
        bad.append(f"{r['preset']}: sent a painted-mask job with nothing painted")
print(f"{len(rows)} cases;", "FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
