#!/bin/bash
# Regression checks for the web page and API. Run after ANY change to index.html or server.py, with the server up (./start.sh)
# and no job running. About 2 minutes.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
code=0
for t in tests/test_ui_presets.py tests/test_ui_generate.py tests/test_ui_live_preview.py tests/test_ui_text.py tests/test_ui_pick.py tests/test_ui_toggle.py tests/test_ui_touch.py tests/test_ui_quality.py tests/test_ui_quit.py tests/test_ui_zoom.py tests/test_picture_text.py tests/test_cutout_edges.py tests/test_server_internals.py tests/test_cli.py tests/test_cli_tools.py tests/test_model_manager.py; do echo "== $t"; (cd tests && ../$PY "$(basename $t)") || code=1; done
exit $code
