"""The three quality buttons and "continue in detail": what is on show and what an order carries (orders are caught, nothing is drawn).
Run: .venv/bin/python tests/test_ui_quality.py"""
import sys
from ui_harness import run_page_script

JS = r"""
  const origFetch = window.fetch, sent = [];
  window.fetch = (u, o) => /api\/(generate|continue)/.test(String(u))
    ? (sent.push([String(u), JSON.parse(o.body)]), Promise.resolve(new Response(JSON.stringify({error: 'CAPTURED'}), {headers: {'Content-Type': 'application/json'}}))) : origFetch(u, o);
  const press = async q => { document.querySelector(`#qualSeg [data-q=${q}]`).click(); await wait(30); };
  const seen = () => ({on: document.querySelector('#qualSeg [aria-pressed=true]').dataset.q, full: !$('fullOnly').hidden, tiers: !$('tiers').hidden, cache: $('cacheRow').style.display !== 'none', size: $('sizeMeta').textContent});
  const order = async () => { await go(); return sent.pop()[1]; };
  resetAll(); document.querySelector('.tab[data-mode=generate]').click(); await wait(50); $('prompt').value = 'a red apple'; st.state.quick_ready = true; renderSize();
  res.start = seen(); res.quick = await order();
  $('stepsRange').value = 30; $('stepsRange').dispatchEvent(new Event('input')); await wait(30); res.ownSteps = seen().on;   // a setting only the full model has
  await press('quick'); res.quickAgain = await order();   // the buttons win over it, and the order carries no steps
  await press('high'); res.high = seen(); res.highOrder = await order();
  await press('standard'); res.std = seen(); res.stdOrder = await order();
  resetAll(); res.reset = seen().on;
  st.state.quick_ready = false; renderSize(); res.missing = [seen().on, document.querySelector('#qualSeg [data-q=quick]').disabled, $('qualHint').textContent.includes('67 MB')];
  st.state.quick_ready = true; renderSize();
  // continue
  const gallery = [{name: 'a.png', mode: 'generate', prompt: 'x', continues: true}, {name: 'b.png', mode: 'generate', prompt: 'y', continues: true},
                   {name: 'c.png', mode: 'continue', quality: 'high', continues: false}, {name: 'd.png', mode: 'edit', prompt: 'make it blue', continues: false}, {name: 'e.png', mode: 'text', continues: false}];
  st.state = {...st.state, gallery, busy: false}; st.batch = [{status: 'done', result: 'a.png'}, {status: 'done', result: 'b.png'}];
  const buttons = {}; for (const g of gallery) { show(g.name); buttons[g.name] = !$('useHigh').hidden; } res.buttons = buttons; res.all = [!$('useHighAll').hidden, $('useHighAll').textContent];
  show('a.png'); $('useHigh').click(); await wait(50); res.one = sent.pop();
  $('useHighAll').click(); await wait(50); res.both = sent.pop()[1];
  window.prompt = () => 'a blue boat'; show('d.png'); $('useHigh').click(); await wait(50); res.changed = sent.pop()[1];
  window.prompt = () => null; $('useHigh').click(); await wait(50); res.noWords = sent.length;
  // a quick edit may move the picture: said where it is chosen, and only there
  document.querySelector('.tab[data-mode=edit]').click(); await wait(50); const moves = () => $('qualHint').textContent.includes('เลื่อน');
  await press('quick'); res.moves = [moves()]; await press('standard'); res.moves.push(moves()); document.querySelector('.tab[data-mode=generate]').click(); await wait(50); await press('quick'); res.moves.push(moves());
  window.fetch = origFetch; resetAll();
"""
r = run_page_script(JS)
bad = []
def check(cond, message):
    if not cond: bad.append(message)
if "ERROR" in r:
    bad.append(r["ERROR"][:400])
else:
    check(r["start"]["on"] == "quick" and not r["start"]["full"] and r["start"]["tiers"], f"start: {r['start']}")
    for name in ("quick", "quickAgain"):
        check(r[name]["quality"] == "quick" and not {"steps", "guidance", "negative"} & set(r[name]) and not r[name]["lora"], f"{name}: {r[name]}")
    check(r["moves"] == [False, False, False], f"no quality warns of a sliding picture since the add-on is weaker for edits: {r['moves']}")
    check(r["ownSteps"] == "standard", f"own steps: {r['ownSteps']}")
    check(r["high"]["on"] == "high" and r["high"]["full"] and not r["high"]["tiers"] and not r["high"]["cache"] and "1344 × 1344" in r["high"]["size"], f"high: {r['high']}")
    check((r["highOrder"]["quality"], r["highOrder"]["width"], r["highOrder"]["step_cache"]) == ("high", 1344, 0), f"high order: {r['highOrder']}")
    check(r["std"]["full"] and r["std"]["tiers"] and r["std"]["cache"] and r["stdOrder"]["quality"] == "standard" and str(r["stdOrder"]["steps"]) == "30", f"standard: {r['std']} {r['stdOrder']}")
    check(r["reset"] == "quick", f"reset: {r['reset']}")
    check(r["missing"] == ["standard", True, True], f"add-on missing: {r['missing']}")
    check(r["buttons"] == {"a.png": True, "b.png": True, "c.png": False, "d.png": True, "e.png": False}, f"continue buttons: {r['buttons']}")
    check(r["all"][0] and "2" in r["all"][1], f"all: {r['all']}")
    check(r["one"][0].endswith("/api/continue") and r["one"][1] == {"refs": ["a.png"]} and r["both"] == {"refs": ["a.png", "b.png"]}, f"orders: {r['one']} {r['both']}")
    check(r["changed"] == {"refs": ["d.png"], "prompt": "a blue boat"} and r["noWords"] == 0, f"a changed picture: {r['changed']} {r['noWords']}")
print("FAIL" if bad else "OK quality buttons")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
