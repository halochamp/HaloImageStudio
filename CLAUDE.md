# HaloImageStudio — notes for coding agents

A local image studio on Apple MLX (Qwen Image 2.1, 4-bit, driven through mflux): a web page at <http://127.0.0.1:8095> and a command-line
channel (`imagestudio.py`) so an agent can order pictures by query. Install: `./install.sh [MODEL ID ...]`; models come and go with the page's Models window or `imagestudio.py models [list|download ID|cancel ID|delete ID]` (ask the user before a download: size and licence).
Measurements behind the defaults: [`docs/NOTES.md`](docs/NOTES.md). Licences and responsible use: `THIRD_PARTY_LICENSES.md`.

## Start / stop

`./start.sh` (or double-click `Start HaloImageStudio.command`). The CLI starts the server by itself. `imagestudio.py stop` closes it and returns all RAM.

## Order pictures

```bash
.venv/bin/python imagestudio.py gen  "an orange cat on a windowsill" --ratio 16:9 --tier 768
.venv/bin/python imagestudio.py gen  "..." --quality standard      # quick (default, 6 steps) | standard (full model) | high (~1344 px)
.venv/bin/python imagestudio.py continue --image outputs/a.png     # a picture you like, finished in detail: same people, pose and scene
.venv/bin/python imagestudio.py gen  --template cine
.venv/bin/python imagestudio.py edit "change the shirt to red" --image photo.png
.venv/bin/python imagestudio.py ref  "person from image 1 wearing the jacket from image 2" --image a.png --image b.png
.venv/bin/python imagestudio.py gen  "..." --count 4 --no-wait     # --no-wait prints every id; then `wait <id>` for each
.venv/bin/python imagestudio.py jobs | gallery [--limit N] | templates | loras | status | stop
```

| Task | Commands (in this order) |
|---|---|
| Make a picture | `gen "prompt"` |
| Change a whole picture | `edit "instruction" --image f` |
| Remove an object / person | `grid --image f` -> read the grid PNG, read the object's x,y -> `segment --image f --object "x,y"` -> check the green overlay -> `remove --image f --object "x,y" --name "the man" --dry-run` -> check the yellow overlay -> same without `--dry-run` |
| Cut out the background | `grid` -> `segment` -> `cutout --image f --object "x,y" [--bg white]` (seconds, no AI repaint) |
| Edit only a region you have as a mask | `edit "..." --image f --mask m.png --mask-grow 3` |

- Every command prints one JSON object; errors carry a `hint`. Coordinates are `"x,y"` as fractions 0-1 (0,0 = top-left); `grid` draws a line every 0.1.
- `remove` needs `--name` (a short plain noun: "the man", never colours or clothes) and always `--dry-run` first: the yellow region is what gets repainted.
- **Quality** (`choose_quality` in `server.py`, numbers in `docs/NOTES.md` section 21): nothing asked = `quick` when its add-on (`models download qwen-image-quick`) is here;
  a LoRA, steps, CFG, negative, step cache or a mask = `standard` by itself; an explicit `quick` with a LoRA or such a setting is refused with the way out. The page has the same rule (`usualQuality`): change both.
- Quick edits take ~60 s, standard ones ~3-4 minutes, high ones ~13 minutes: run with `--no-wait` and then `wait <id>` (blocks <= 100 s per call), or use your tool's background mode.
- Ratios 1:1 4:3 3:4 3:2 2:3 16:9 9:16 21:9. `--tier` 256 / 512 / 768 / 1024. Defaults are in `defaults.json`.
- LoRAs: any `*.safetensors` placed in `$HALO_MODELS_DIR/ImageStudio/loras` is listed by `imagestudio.py loras`. None is bundled.

## Memory

Every mflux job runs through `lowram.py` (same pictures, far less memory; numbers in `docs/NOTES.md` section 18). Footprint at 1024 px:
generate about 6.4 GiB, edit of one picture about 14.9 GiB; stock mflux needs about 36 GiB. A bigger input picture is shrunk to ~1024x1024 first.
The server never refuses a job on memory grounds; a job that runs out of memory says so in its error: lower `--tier` or the number of reference pictures.

## Layout

- `server.py` HTTP API + job queue (one mflux subprocess per job) · `index.html`, `templates.json` web UI and tone templates
- `imagestudio.py` the CLI · `start.sh` launcher · `lowram.py` the launcher every job goes through
- `step_preview.py` + `latent_preview.npy` the picture as it looks after each step (`uploads/preview-<job>.jpg`, `preview` in `/api/job`, removed at the end); the same two files are in MCP-ImageGen: change both
- `add_mflux_metadata.py` converts the mlx-community 4-bit download into the layout mflux loads (`--keep-vision` = the editing layout)
- `static/` the look: `studio.css` (colours, cards, buttons) and `haloendeavor-logo.svg` are the same in the three Halo*Studio projects: change them together; `en_*.webp` is the mascot (empty page, working page). `server.py` serves only plain file names from it. Tell what the page says in Thai in `models.js` too: `THAI` translates the messages of `model_manager.py`
- `model_manager.py` downloads and deletes models (page, CLI and install.sh all use it; the same file, `models.js`, `idle_exit.py` and `tests/test_model_manager.py` are in the three Halo*Studio projects: change them together) ·
  `model_list.py` what this studio offers · `weights/manifest_*.txt` `repo@revision|path|size|sha256|place` · state and logs in `model_state/` (git-ignored)
- Weights live outside the repository: `$HALO_MODELS_DIR/ImageStudio` (default `~/Models/ImageStudio`). Overrides: `IMAGESTUDIO_MODEL`, `IMAGESTUDIO_EDIT_MODEL`, `IMAGESTUDIO_SAM`, `IMAGESTUDIO_LORAS`, `IMAGESTUDIO_QUICK_LORA`, `IMAGESTUDIO_PORT`.

## Tests

After any change to `index.html`, `server.py` or `imagestudio.py` run `tests/run_all.sh` (server up via `./start.sh`, no job running, about 3 minutes; needs Google Chrome for the page tests).
`tests/test_server_internals.py` runs the real server code against a fake mflux (no GPU). Your generated pictures are never committed (`outputs/`, `uploads/`, `work/` are git-ignored); the 13 tone-card samples in `template_previews/` ship with the project (`make_template_previews.py` remakes them).

## Scope

Do not generate, test or help configure content that sexualises minors or depicts real, identifiable people in sexual or non-consensual imagery, and do not edit photos of real people toward either.
The models have no filter, so this is the operator's responsibility.
