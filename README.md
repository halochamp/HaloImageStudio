# HaloImageStudio

A local image studio for Apple Silicon: **text-to-image, instruction editing, multi-picture reference, click-to-select object removal and background cut-out** with
[Qwen Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (4-bit) on [MLX](https://github.com/ml-explore/mlx), driven through [mflux](https://github.com/filipstrand/mflux).
A web page at `http://127.0.0.1:8095` and a command-line channel (`imagestudio.py`) that an AI agent can use to order pictures by query.
Everything runs on your Mac: no remote image API, no account.

![HaloImageStudio, create mode](docs/images/generate.png)

## Features

- **Create** from a prompt, with 13 tone cards (photo, portrait, golden hour, cinematic, film, B&W, neon, anime, watercolour, oil, product, pastel, dark), 8 ratios, 4 sizes (256-1024 px), up to 8 pictures per order.
- **Three qualities**: **quick** (4 steps with the 67 MB [Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning) add-on, about 25 s for a 1024 px picture, the default once it is downloaded), **standard** (the full model; steps, CFG and LoRAs are yours to set) and **high** (the full model at about 1344 px).
- **Continue in detail**: press one button under a picture you like and the full model finishes it: same people, same pose, same scene, larger and sharper, in about 1.5 minutes.
- **Edit** a picture with an instruction: free edit, remove an object, replace, face, outfit, background, outpaint, restyle.
- **Click to select** (SAM 2.1 Tiny): click an object to get a mask, then remove it (the validated "box + 8 % margin" recipe) or cut it out in seconds without any AI repaint.
- **Words on a picture**: nine ready templates (cover, video thumbnail, poster, quote, promotion, list, caption band, greeting card, meme) with a live preview; the program places the words away from faces and main objects, in Thai and English fonts that come with it. Takes about 2 seconds and uses no AI model.
- **Free design** for agents: write HTML and CSS, get a PNG (infographic, menu, invitation, table). Small slips in the code are repaired; text that is cut off or overlaps is reported with its place, and a correction sends only the changed words.
- **Reference** mode: up to 4 pictures plus a prompt ("the person in image 1 wearing the jacket from image 2").
- **See it being drawn**: after every step the page shows the picture as it looks so far, for new pictures, edits, removals and references. The first steps are blurred; it takes no measurable extra time and no extra model.
- **Low memory**: every job runs through `lowram.py`: about 6.4 GiB at 1024 px for a new picture and about 14.9 GiB for an edit (stock mflux needs about 36 GiB). One job at a time, the model leaves RAM after each picture.
- **Models window**: download, pause and delete models (to the Trash) with buttons on the page, with size, RAM and licence of each; a download goes on where it stopped and every big file is checked.
- **Agent-friendly CLI**: every command prints one JSON object and failures carry a `hint`.
- Bring your own **LoRAs**: drop `*.safetensors` into `~/Models/ImageStudio/loras` and they appear in the page and `imagestudio.py loras`. None is bundled.

![HaloImageStudio, edit mode](docs/images/edit.png)

![HaloImageStudio, words on a picture](docs/images/text.png)

![HaloImageStudio, the Models window](docs/images/models.png)

## Requirements

- A Mac with Apple Silicon (M1 or newer), macOS, **16 GB RAM or more** (32 GB+ recommended for edits), free disk: 20 GB for creating pictures, 11 GB more for editing, 0.2 GB for click-select.
- Python 3.10+ (`brew install python@3.12`). Google Chrome only if you run the page tests.

## Install

```bash
git clone https://github.com/halochamp/HaloImageStudio.git
cd HaloImageStudio
./install.sh              # .venv + packages (about 1 GB), then lists the models
./start.sh                # opens the page: press "โมเดล" (Models), then "ดาวน์โหลด" (Download)
```

Or double-click `Setup HaloImageStudio.command`, which does both. From the command line: `imagestudio.py models`, then `models download|cancel|delete ID` (`qwen-image`, `qwen-image-quick`, `qwen-image-edit`, `sam`).
Weights live **outside** the repository in `$HALO_MODELS_DIR/ImageStudio` (default `~/Models/ImageStudio`). Creating and editing use two layouts converted from the same 10.5 GB download; the second one needs no new download.

## Use it

```bash
./start.sh                       # or double-click "Start HaloImageStudio.command"; opens http://127.0.0.1:8095
.venv/bin/python imagestudio.py gen  "an orange cat on a windowsill, soft morning light" --ratio 16:9 --tier 512
.venv/bin/python imagestudio.py continue --image outputs/20260101-120000-ab12.png   # a picture you like, finished in detail
.venv/bin/python imagestudio.py gen  "a lighthouse in a storm" --quality high       # quick | standard | high
.venv/bin/python imagestudio.py edit "change the shirt to red" --image photo.png
.venv/bin/python imagestudio.py ref  "person from image 1 wearing the jacket from image 2" --image a.png --image b.png
.venv/bin/python imagestudio.py grid --image photo.png                          # labelled grid to read coordinates from
.venv/bin/python imagestudio.py segment --image photo.png --object "0.5,0.4"   # click-select: mask + green overlay
.venv/bin/python imagestudio.py remove  --image photo.png --object "0.5,0.4" --name "the man" --dry-run
.venv/bin/python imagestudio.py cutout  --image photo.png --object "0.5,0.4" --bg transparent
.venv/bin/python imagestudio.py text-templates                                 # the nine templates and their fields (--guide: the guide for agents)
.venv/bin/python imagestudio.py add-text --image photo.png --template cover --title "Weekend *by the sea*" --subtitle "one day, one bag"
.venv/bin/python imagestudio.py design  --html menu.html --width 1080 --height 1350 --image photo.png --out menu.png
.venv/bin/python imagestudio.py stop                                           # closes the program and returns all RAM
```

Quick edits take about 45 s and may slide the picture sideways by 4-8 %; standard edits (3-4 minutes) keep everything in its place, high ones take about 13 minutes: add `--no-wait` and then `wait <id>`. A new 512 px 16:9 picture took about 45 s on an M5. Thai guide: [`GUIDE_TH.md`](GUIDE_TH.md). Measurements: [`docs/NOTES.md`](docs/NOTES.md).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HALO_MODELS_DIR` | `~/Models` | parent of the `ImageStudio/` weights folder |
| `IMAGESTUDIO_PORT` | `8095` | web page and API port |
| `IMAGESTUDIO_MODEL`, `IMAGESTUDIO_EDIT_MODEL`, `IMAGESTUDIO_SAM`, `IMAGESTUDIO_LORAS`, `IMAGESTUDIO_QUICK_LORA` (a file) | inside the weights folder | override a single place |

## Tests

`tests/run_all.sh` (server up, no job running, about 3 minutes, needs Chrome) and `.venv/bin/python tests/test_server_internals.py` (real server code against a fake mflux, no GPU).

## Licence and responsible use

The code is MIT. **The Qwen Image 2.1 weights are under the Qwen Research License (non-commercial)** and are not included: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
The models have no content filter. Do not create sexual or non-consensual imagery of real people, do not sexualise minors, and only edit photographs of people with their consent.
