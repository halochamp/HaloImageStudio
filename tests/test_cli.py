"""imagestudio.py failure handling (no server, no GPU): every failure must come back as a JSON status with a reason, never a traceback and never a
silent wait for the full timeout. Found by the debug-mantra pass of 2026-11-03 (C2 unknown job after a server restart, C3 connection refused,
C7 result file gone / --out folder missing).  Run: .venv/bin/python tests/test_cli.py"""
import os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import imagestudio as cli

bad = []
def check(cond, message):
    if not cond: bad.append(message)

cli.time.sleep = lambda s: None                      # polls are instant; the loops are bounded by the miss counters / the clock below
real_call = cli.call

# C3: connection refused -> {"error": ...}, no exception
cli.BASE = "http://127.0.0.1:9"
r = real_call("/api/state")
check(isinstance(r, dict) and "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้" in r.get("error", ""), f"C3 connection refused returned {r!r}")
cli.BASE = "http://127.0.0.1:8095"

# C2: the server answers {} (unknown job): an error after a few polls, not "timeout" after the whole wait
polls = []
cli.call = lambda path, body=None, timeout=60: (polls.append(path), {})[1]
t = time.time(); r = cli.wait("deadbeef", 540, None)
check(r.get("status") == "error" and "ไม่พบงาน" in r.get("error", ""), f"C2 unknown job returned {r!r}")
check(len(polls) <= 4 and time.time() - t < 5, f"C2 polled {len(polls)} times before giving up")
# control: a job that is running and then done must still be waited for (one empty poll in between must not abort it)
tmp = Path(tempfile.mkdtemp()); (ROOT / "outputs").mkdir(exist_ok=True); result = ROOT / "outputs" / "zz-cli-test.png"; result.write_bytes(b"png")
seq = iter([{"status": "running", "progress": 0.5}, {}, {"status": "running", "progress": 0.9}, {"status": "done", "result": result.name, "seconds": 1.0}])
cli.call = lambda path, body=None, timeout=60: next(seq)
r = cli.wait("j1", 540, None)
check(r.get("status") == "done" and r.get("path", "").endswith(result.name), f"C2 control: a normal job with one empty poll returned {r!r}")
# C3 inside wait: the server stops answering -> error that says so
cli.call = lambda path, body=None, timeout=60: {"error": "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ (URLError: refused)"}
r = cli.wait("j2", 540, None)
check(r.get("status") == "error" and "เชื่อมต่อ" in r.get("error", ""), f"C3 unreachable server inside wait returned {r!r}")

# C7: result file gone -> error JSON; --out folder missing -> created; --out impossible -> done with a warning
cli.call = lambda path, body=None, timeout=60: {"status": "done", "result": "zz-missing.png", "seconds": 1}
r = cli.wait("j3", 540, None)
check(r.get("status") == "error" and "ไม่พบไฟล์ผลลัพธ์" in r.get("error", ""), f"C7 missing result returned {r!r}")
cli.call = lambda path, body=None, timeout=60: {"status": "done", "result": result.name, "seconds": 1}
target = tmp / "new" / "dir" / "out.png"
r = cli.wait("j4", 540, str(target))
check(r.get("status") == "done" and target.is_file(), f"C7 --out in a missing folder returned {r!r}")
r = cli.wait("j5", 540, "/proc/definitely/not/writable/x.png")
check(r.get("status") == "done" and "warning" in r, f"C7 an impossible --out returned {r!r}")
# the hints exist for the new errors
for text in ("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้", "ไม่พบงาน: x", "ไม่พบไฟล์ผลลัพธ์ x.png"):
    check(not cli.hint_for(text).startswith("วิธีใช้"), f"no specific hint for {text!r}")
# stop: never starts a server just to close it; reports a busy refusal; waits for the port to close
cli.server_up = lambda: False
r = cli.stop_program(); check(r.get("status") == "stopped", f"stop with no server returned {r!r}")
state = {"up": True}
cli.server_up = lambda: state["up"]
cli.call = lambda path, body=None, timeout=60: (state.update(up=False), {"ok": True})[1]
r = cli.stop_program(); check(r.get("status") == "stopped" and "RAM" in r.get("note", ""), f"stop on a running server returned {r!r}")
state["up"] = True; cli.call = lambda path, body=None, timeout=60: {"ok": False, "error": "กำลังสร้างภาพอยู่หรือมีงานรอคิว"}
r = cli.stop_program(); check(r.get("status") == "error" and "มีงานรอคิว" in r.get("error", ""), f"stop while busy returned {r!r}")
result.unlink(missing_ok=True)
print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
