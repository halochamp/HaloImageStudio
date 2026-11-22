"""The header button that closes the program (replaced a big LLM server button): it exists, is disabled while work runs, asks before closing, sends /api/quit and
shows a closed notice; a big LLM server only shows as a warning chip while it is up.  Network stubbed.  Run: .venv/bin/python tests/test_ui_quit.py"""
import json, sys
from ui_harness import run_page_script

JS = r"""
  const base = {model_ready: true, loras: [], gallery: [], busy: false};
  let state = {...base}; const posted = []; const f0 = window.fetch; let reply = {ok: true}, asked = 0, answer = true;
  window.confirm = () => { asked++; return answer; };
  const json = (o, s = 200) => new Response(JSON.stringify(o), {status: s, headers: {'Content-Type': 'application/json'}});
  window.fetch = (u, o) => { const url = String(u); if (url.endsWith('/api/state')) return Promise.resolve(json(state)); if (url.endsWith('/api/quit')) { posted.push(url); return Promise.resolve(json(reply, reply.ok ? 200 : 409)); } return f0(u, o); };
  const view = () => ({disabled: $('qbtn').disabled, go: $('go').disabled});
  res.old = {vbtn: !!document.getElementById('vbtn'), mbtn: !!document.getElementById('obtn'), vchip: !!document.getElementById('vchip')};
  res.label = $('qbtn').textContent;
  state = {...base}; await refresh(); res.idle = view();
  state = {...base, busy: true}; await refresh(); res.busy = view();
  state = {...base}; await refresh();
  answer = false; $('qbtn').click(); await wait(300); res.declined = {asked, posted: posted.length, bodyKept: !!document.getElementById('qbtn')};
  reply = {ok: false, error: 'กำลังสร้างภาพอยู่หรือมีงานรอคิว รอให้เสร็จก่อนจึงปิดโปรแกรมได้'}; answer = true; $('qbtn').click(); await wait(500);
  res.refused = {posted: posted.length, err: $('err').textContent, bodyKept: !!document.getElementById('qbtn')};
  reply = {ok: true}; $('qbtn').disabled = false; $('qbtn').click(); await wait(500);
  res.closed = {posted: posted.length, notice: document.body.textContent.includes('ปิดโปรแกรมแล้ว')};
"""
res = run_page_script(JS, budget_ms=60000)
bad = []
if "ERROR" in res: bad.append(res["ERROR"][:300])
else:
    if res["old"]["vbtn"] or res["old"]["mbtn"] or res["old"]["vchip"]: bad.append(f"old buttons still present: {res['old']}")
    if res["label"] != "ปิดโปรแกรม": bad.append(f"label: {res['label']!r}")
    if res["idle"]["disabled"]: bad.append(f"idle: {res['idle']}")
    if not res["busy"]["disabled"]: bad.append(f"busy: the quit button must be disabled: {res['busy']}")
    if res["declined"] != {"asked": 1, "posted": 0, "bodyKept": True}: bad.append(f"declining the confirmation must do nothing: {res['declined']}")
    r = res["refused"]
    if r["posted"] != 1 or "รอให้เสร็จก่อน" not in r["err"] or not r["bodyKept"]: bad.append(f"a refused quit must show the reason and keep the page: {r}")
    c = res["closed"]
    if c["posted"] != 2 or not c["notice"]: bad.append(f"a successful quit must post once more and show the closed notice: {c}")
print(json.dumps(res, ensure_ascii=False)[:900])
print("FAIL" if bad else "OK")
for x in bad: print("  -", x)
sys.exit(1 if bad else 0)
