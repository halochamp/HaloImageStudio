"""Generate mode: what the page would POST for prompt + tone template + 16:9 + 2 variations + a seed
(nothing is generated: the request is captured). Run: .venv/bin/python tests/test_ui_generate.py"""
import sys
from ui_harness import run_page_script

JS = r"""
  const origFetch = window.fetch; let captured = null;
  window.fetch = (u, o) => String(u).includes('/api/generate')
    ? (captured = JSON.parse(o.body), Promise.resolve(new Response(JSON.stringify({error: 'CAPTURED'}), {headers: {'Content-Type': 'application/json'}})))
    : origFetch(u, o);
  document.querySelector('.tab[data-mode=generate]').click(); await wait(100);
  $('prompt').value = 'a red apple on a table';
  document.querySelector('#tpls button').click(); await wait(50); res.tone = TEMPLATES[0].tone;
  st.ratio = '16:9'; renderRatios(); renderSize();
  document.querySelectorAll('#countSeg button')[1].click(); await wait(50);
  $('seed').value = '5';
  await go();
  res.body = captured; res.err = $('err').textContent; res.dims = dims();
  // nothing typed and no template: must refuse instead of sending an empty job
  $('prompt').value = ''; st.tpl = null; renderTpls(); captured = null; showErr(''); await go();
  res.emptySent = !!captured; res.emptyErr = $('err').textContent;
  window.fetch = origFetch;
"""
res = run_page_script(JS)
b, bad = res.get("body") or {}, []
if "ERROR" in res: bad.append(res["ERROR"][:300])
else:
    if res["err"] != "CAPTURED" or not b: bad.append(f"generate was not sent: {res['err']!r}")
    else:
        if b.get("mode") != "generate": bad.append(f"mode={b.get('mode')!r}")
        if "a red apple on a table" not in b["prompt"] or res["tone"] not in b["prompt"]: bad.append(f"prompt lacks the typed text or the template tone: {b['prompt'][:120]!r}")
        if b.get("count") != 2: bad.append(f"count={b.get('count')}")
        if str(b.get("seed")) != "5": bad.append(f"seed={b.get('seed')!r}")
        if [b.get("width"), b.get("height")] != res["dims"] or not (1.7 < b["width"] / b["height"] < 1.85) or b["width"] % 32 or b["height"] % 32: bad.append(f"size {b.get('width')}x{b.get('height')} is not a 16:9 multiple of 32 (page says {res['dims']})")
    if res["emptySent"] or not res["emptyErr"]: bad.append(f"an empty prompt with no template was sent or silently accepted ({res['emptyErr']!r})")
print({k: v for k, v in res.items() if k != "body"}, {k: b.get(k) for k in ("mode", "count", "lora", "lora_scale", "seed", "width", "height", "steps", "guidance")})
print("FAIL" if bad else "OK")
for x in bad: print("  -", x)
sys.exit(1 if bad else 0)
