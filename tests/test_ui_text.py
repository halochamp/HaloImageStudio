"""The "ใส่ข้อความ" window of the page: the form follows the template, the preview comes from the server, nothing is saved.
Run with the server up: .venv/bin/python tests/test_ui_text.py"""
import sys
from ui_harness import run_page_script

JS = r"""
  const c = Object.assign(document.createElement('canvas'), {width: 320, height: 240}), x = c.getContext('2d'); x.fillStyle = '#246'; x.fillRect(0, 0, 320, 240);
  const q = s => document.querySelector('.tp ' + s), all = s => [...document.querySelectorAll('.tp ' + s)];
  await TextPanel.open(c.toDataURL('image/png'), {});
  res.templates = all('[data-part=templates] button').length; res.empty = q('.tp-save').disabled;
  const area = q('textarea'); area.value = 'ทดสอบ'; area.dispatchEvent(new Event('input'));
  for (let i = 0; i < 60 && !q('img').src.startsWith('data:image/jpeg'); i++) await wait(250);
  res.preview = q('img').src.startsWith('data:image/jpeg'); res.ready = !q('.tp-save').disabled;
  all('[data-part=templates] button').find(b => b.textContent.includes('สรุปเป็นข้อ')).click();
  res.kept = q('textarea').value; res.points = all('textarea').some(a => a.rows === 5);
  document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'})); res.closed = document.querySelector('.tp').hidden;
"""
res = run_page_script(JS)
want = {"templates": 9, "empty": True, "preview": True, "ready": True, "kept": "ทดสอบ", "points": True, "closed": True}
bad = [res["ERROR"][:300]] if "ERROR" in res else [f"{k}: {res.get(k)!r} instead of {v!r}" for k, v in want.items() if res.get(k) != v]
print("FAIL " + "; ".join(bad) if bad else "OK text panel")
sys.exit(bool(bad))
