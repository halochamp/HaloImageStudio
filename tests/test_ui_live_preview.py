"""The picture as it looks after each step: shown until the first picture is finished, then as a small tile for the next one; opening another
picture ends it (no job is started: the job answers are faked). Run: .venv/bin/python tests/test_ui_live_preview.py"""
import sys
from ui_harness import run_page_script

JS = r"""
  const origFetch = window.fetch, J = {}, px = n => `data:image/gif;base64,R0lGODlhAQABAAAAACw=#${n}`;
  window.fetch = (u, o) => String(u).includes('/api/job/') ? Promise.resolve(new Response(JSON.stringify(J[String(u).split('/').pop()]))) : origFetch(u, o);
  const set = (id, status, preview, result) => J[id] = {id, status, progress: .5, preview, result, log: []};
  const seen = () => ({live: !$('live').hidden && $('live').src.split('#')[1], out: !$('out').hidden, empty: !$('empty').hidden,
                       tiles: $('batch').hidden ? 0 : $('batch').children.length, drawing: document.querySelectorAll('#batch .drawing').length});
  const start = () => { set('a', 'running'); set('b', 'queued'); startTracking(['a', 'b']); clearInterval(st.timer); };
  start(); await poll(); res.start = seen();
  set('a', 'running', px(1)); await poll(); res.step1 = seen();
  set('a', 'running', px(2)); await poll(); res.step2 = seen();
  set('a', 'done', undefined, 'a.png'); set('b', 'running', px(3)); await poll(); res.next = seen();
  set('b', 'done', undefined, 'b.png'); await poll(); res.end = seen();
  start(); set('a', 'running', px(4)); await poll(); res.again = seen(); show('b.png'); await poll(); res.other = seen();
  start(); set('a', 'running', px(5)); await poll(); set('a', 'cancelled'); set('b', 'cancelled'); await poll(); res.cancelled = seen();
  window.fetch = origFetch;
"""
res = run_page_script(JS)
want = {"start": (False, False, True, 0, 0), "step1": ("1", False, False, 0, 0), "step2": ("2", False, False, 0, 0), "next": (False, True, False, 2, 1),
        "end": (False, True, False, 2, 0), "again": ("4", False, False, 0, 0), "other": (False, True, False, 0, 0), "cancelled": (False, True, False, 0, 0)}
bad = [res["ERROR"][:300]] if "ERROR" in res else [f"{k}: {tuple(res[k].values())} instead of {v}" for k, v in want.items() if tuple(res[k].values()) != v]
print("FAIL " + "; ".join(bad) if bad else "OK live preview")
sys.exit(bool(bad))
