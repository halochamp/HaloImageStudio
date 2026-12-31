# Technical notes (measurements)

Measurements and decisions behind HaloImageStudio, taken on an Apple M5 / 48 GB Mac with mflux 0.24.0 (MLX 0.32.4) and Qwen Image 2.1 4-bit. Numbers are from one machine and one judge: treat them as a starting point, not a benchmark. Section numbers are from the original lab notebook (gaps are experiments that are not part of this release).

## 1. Setup facts that are not obvious

**Weights.** `mlx-community/Qwen-Image-2.1-MLX-4bit` (rev `4db4e8c0`, 10.5 GB: transformer 4.0, text_encoder 5.13, vae 1.35 GB)
does **not** load in mflux as downloaded. Why, and the fix (`add_mflux_metadata.py <mflux_version> [--keep-vision]`):

- mflux treats a safetensors file as already MLX-converted only if its header metadata has `mflux_version`; mlx-community writes just
  `{"format":"mlx"}`, so mflux transposes the conv weights a second time (error: `vae checkpoint mismatch ... shapes=[...]`).
- Parameter names differ: transformer `modulation.0.*` → `modulation.layers.1.*`, `time_text_embed.linear_N` →
  `time_text_embed.timestep_embedder.linear_N`; text encoder `language_model.model.X` → `X` (generation) .
- **Edit** needs a different layout (the vision tower): `vision_tower.*` → `visual.*`, `language_model.lm_head.*` → `lm_head.*`,
  `language_model.model.*` → `language_model.*`; four transformer layers must be **dequantized** because mflux's edit pipeline
  leaves them unquantized (`modulation.layers.1`, `norm_out.linear`, `time_text_embed.timestep_embedder.linear_1/2`);
  `visual.patch_embed.proj.weight` (conv3d) must be transposed `(0,2,3,4,1)` (error otherwise: conv input channels mismatch).
- Result: `~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit-mflux` (generate) and `…-mflux-edit` (edit). **Keep the original folder**; it is the
  conversion source. mflux-native repos exist (`mlx-community/Qwen-Image-2.1-mflux-q4`, `OsaurusAI/Qwen-Image-2.1-mflux-4bit`) but
  were not downloaded (another ~10 GB at 0.4 MB/s).
- Download on this network ≈ 0.4 MB/s. The default `hf` xet transfer buffered data in RAM and a connection drop killed the process; what
  worked: `HF_HUB_DISABLE_XET=1` plus a retry/resume loop (today `model_manager.py`). 1 of 3 big files stalls at ~36 MB when the
  server closes the connection; the loop resumes it.



## 4. Things that cost time (so avoid them)

- **Never restart the server while a job runs**: the job disappears and a polling script crashes (`KeyError: 'status'`). `defaults.json` is read live and needs no restart.
- When picking "which setting is best", change one factor at a time; A vs B differed in CFG *and* steps, which is why stage 2 sweeps them separately.
- Verify the UI without a person: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-sandbox --window-size=900,1500 --virtual-time-budget=6000 --user-data-dir=<tmp> --enable-logging=stderr --v=0 --screenshot=out.png http://127.0.0.1:8095/`
  (console errors appear in stderr), and `node --check` on the extracted `<script>` for syntax. localStorage persistence was tested by reusing one `--user-data-dir` across runs.
- The 4-step Lightning LoRA is the quick mode now (section 21). Ideas considered but **not** tested: Lightning together with other LoRAs, the Turbo model (32 GB bf16), keeping the model resident, batching variations in one process.



## 5. Design of the tool (why it behaves this way)



## 6. Experiment: stage 2 (one-factor sweeps + feature coverage, 66 images)

Method: base = stage 1's config B (no LoRA, CFG 4, 25 steps, 1024²); each sweep changes one factor; blind contact sheets (random letters) ranked
by eye *before* the letter→variant mapping was opened (points = number of tiles .. 1 per sheet). Rules for turning results into defaults were
written beforehand (see 6.4). Same limits as stage 1: one seed per case, one judge.

### 6.1 Sweeps (points / mean seconds; B-time on the same cases in brackets)

| factor | result | seconds |
|---|---|---|
| **CFG** (4 cases, max 20) | **3 → 15**, 2 → 14, off → 12, 4 (base) → 12, **6 → 7** | off 91 s; 2/3/4/6 all ≈ 184 s (CFG costs ×2 whatever the value) |
| **steps** (4 cases, max 16) | **25 → 14**, 40 → 13, 18 → 9, 12 → 4 | 12: 93, 18: 133, 25: 185, 40: 268 (+45 %) |
| **negative prompt** (2 cases) | custom negative 4 vs none 2 (won both) | 157 vs 170 |
| **size** (2 cases) | **768 beat 1024 in both (4 vs 2)** | 83.5 vs 170 (×0.49) |
| **edit strength** (1 case) | 1.0 > 0.8 > 0.6 | 233 / 179 / 132 |
| **step cache** (3 cases) | tie, I could not tell them apart | 190 → 120 (×0.63) |

### 6.2 Feature tests (everything the web page offers; wording reproduced exactly)

| feature | result |
|---|---|
| 13 tone templates | **pass** — 13 clearly different looks (checked: not posterized; 59k–181k colours per image) |
| ratios 16:9 (1376×768) and 9:16 | **pass**, no distortion |
| Thai prompt vs English prompt (2 scenes) | **pass**; the Thai prompt gave an equally good, more culturally specific image (Thai silk dress, golden temple) |
| painted mask: fix eyes | **pass, subtle**; outside the mask identical to the source (mean 0.33/255, 0.00 % of pixels > 8) |
| painted mask: replace cup by a vase of flowers | **partial** — vase added, the paper cup partly remains; outside identical (0.39/255) |
| painted mask: remove the white pole | **fail** with the generic wording "remove the object in the marked area" — the pole stayed (inside mean change only 3.3); outside identical (0.44/255). Follow-up with the object named: see 6.5 |
| auto-mask `the paper cup` (bounding box) | **pass** — a clean red mug replaced the cup |
| reference images: person + blouse; cup + beach | **pass** both (both subjects/objects carried into the new image) |
| edit presets: outfit (navy suit), background (tropical beach), outpaint 16:9 (whole cafe), restyle (watercolour) | **pass** all four; identity, pose and layout preserved except where asked |

### 6.3 Seconds per image seen in stage 2 (1024², CFG on, 25 steps)
generate ≈ 156–172, edit/mask/outpaint ≈ 209–227, reference with 2 images ≈ 244.

### 6.5 Stage 3: confirmation with new seeds (22 images) → the final defaults
Why: size, step cache and negative-on-text had rested on 2–3 cases. Design: 6 pairs (portrait ×2, friends ×2, full body ×2; new seeds 101–106) each with three arms —
1024², 768², 1024² + step cache — ranked blind (3..1 points, ties share), plus two signboards (sign_en, sign_th) with and without the default negative.
Rules written before any image existed: **R1** tier 768 if 768 points ≥ 1024 points, else 1024 · **R2** keep the cache if cache points ≥ no-cache points, else off ·
**R3** clear the default negative if it gives more wrong letters than no negative on either sign.

| arm | points over 6 sheets (max 18) | mean seconds |
|---|---|---|
| 1024² | **15** | 156.5 |
| 1024² + step cache | 12 | 119.3 (−24 %) |
| 768² | 9 | 83.9 (−46 %) |

- **R1 → 1024.** 768 beat 1024 in 2 of 2 cases in stage 2 but came last in 4 of 6 sheets here (it won only friends/103). The "768 is as good" impression was a small-sample accident.
- **R2 → step cache OFF.** In the two pairs where I could see a difference the cached arm was a little softer; the other four I could not separate. It is 24 % faster
  (less than the 37 % seen in stage 2). It stays available as a checkbox.
- **R3 → keep the negative.** English: both arms spell `HAPPY BEAN COFFEE` and `OPEN 8AM - 6PM` correctly (with the negative the chalkboard also gets extra gibberish lines).
  Thai (read letter by letter at full size): with the negative the big sign was exact and `เปิดทุกวัน` came out as `เปิกทุกวัน` (1 wrong); without it `ไก่` became `โก่` (1 wrong)
  and `เปิดทุกวัน` was unclear — so it did not give more wrong letters. Evidence is thin (2 signs).
- **Follow-up: pole removal with the object named works.** `Remove the white pole completely and fill the area naturally …` + the same mask: inside-mask change 102/255
  (3.3 with the generic wording), pole gone, background continuous, outside the mask unchanged (0.44/255). **Name the thing you want removed.**

**Final `defaults.json`: no LoRA · CFG 3.0 · 25 steps · 1024² · negative `blurry, low quality, deformed hands, extra fingers, bad anatomy, distorted face, watermark, text artifacts` · step cache off.**
Cost: ≈ 156 s per 1024² image, ≈ 210–230 s for edits. Faster options the user can pick in the page, each with a measured price: CFG off ≈ half the time and scored the
same as CFG 4 in stage 2 (12 vs 12; CFG 3 got 15); step cache −24 % time; 768² −46 % time but weaker in the confirmation.

Limits of all three stages: one judge, mostly one seed per case (two in stage 3), 7–16 cases per question; ranks come from my eyes. Treat the ordering as evidence, not proof. Not tested: LoRA stacking,
the Turbo model, other seeds for CFG 3 vs CFG off, step counts between 25 and 40.



## 8. Edit mode made production-grade (2026-11-03): bugs, click-to-select, removal

Acceptance list (work only against this): (1) no dead ends in the edit page, covered by `tests/`; (2) removal leaves no remnant of the object and rebuilds what it hid (watch → wrist skin, shoes → feet, person → street); (3) the user can see and fix any automatic selection; (4) nothing silently depends on an undocumented package; (5) every claim below is marked tested or not.

Bugs found and fixed (all reproduced first, by driving the real page in headless Chrome, not by reading code):
- "ทั้งภาพ" (mask = whole image) was refused for the presets "ลบวัตถุ" and "เปลี่ยน/แทนที่" (`need: true` → "ต้องเลือกบริเวณก่อน"). The engine is fine with it: a fully white mask gave the same output as no mask (diff 11.49/255 both). Now allowed: whole-image wording (`buildWhole`), and a hint says it is less precise than selecting the area.
- Presets เปลี่ยนชุด/พื้นหลัง/สไตล์ with nothing typed used to send a broken prompt ("Change the outfit to . Keep…", ~4 min of GPU wasted). Now each says what to type (`req`).
- Gallery images ("แก้ต่อ", "เลือกจากภาพที่เคยสร้าง") have `src` = bare file name, and the paint canvas loaded it as `/name.png` → 404 → blank 300×150 canvas, nothing paintable. Fixed: `/outputs/` prefix. This probably blocked many real edits.
- Not a bug: mflux 0.24 applies the EXIF rotation itself (`open_oriented` in the Qwen 2.1 edit path), same as the browser canvas and `sam_start` (`exif_transpose`). Read from source, NOT yet run with a real iPhone JPEG.

Click-to-select (the page's "คลิก / วาดเอง" box, tools แปรง / ยางลบ / คลิกเลือก / คลิกเอาออก / ＋ เสริม / － ตัดออก):
- Model: `facebook/sam2.1-hiera-tiny` (156 MB, Apache-2.0) in `~/Models/ImageStudio/sam2.1-hiera-tiny` (model `sam` of the Models window); runs through transformers `Sam2Model` on MPS. Needs `torchvision` (only package beyond mflux's own; `requirements.txt`). Load + embed one image ≈ 4 s, each click 13–18 ms, ~1 GB. Loaded on first use and then stays resident (≈1 GB; restart the server to free it).
- The hover highlight is switched off while a job runs (the edit job needs ~19 GB); clicking still works.
- Lesson: several positive points sent in ONE request make SAM treat them as one object (watch: dial + strap + lug → whole watch, 4.1 %). Clicking parts separately and uniting the masks is fragile: one click on the case edge hit the skin and selected the whole arm (25.8 %). Hence ＋/－ (Shift/Alt+click): they replace the last object's mask with one asked from all its points.
- `clean_mask` removes islands/holes below 0.1 % of the image (SAM speckle in textured areas).
- Everything lands on the same black/white mask canvas, so a wrong automatic result is fixed with the eraser (remove excess) or the brush (add what is missing), and undo/redo covers all of it. The text-based "อัตโนมัติ" mode is only a hidden bounding box and cannot be edited: its hint says so and offers a button to the editable mode.

Removal findings so far:
- A mask cut tight to the object leaves a halo: pole removal with the SAM mask as-is left a white sliver (1,727 bright px in the footprint); `mask_grow` 9 px (1.2 % of the long side, `cv2.dilate`, server side) cut it to 434 (the rest is real hair). Grow alone was only the first step: the defaults were later replaced by the stage 5b–5d verdicts (§8.2): ลบวัตถุ = box + 8 %, เปลี่ยนที่เลือก = outline + 1.0 %, others none; the slider "ขยายขอบ" and the shape buttons override them (saved separately, reset button).
- Outside the mask the picture stays the same (1.2/255 in the 20 px ring around it).
- Remaining after the fill: the repainted patch can be a little darker/smoother than its surroundings and shows a faint seam at the mask edge.
- "ลบพื้นหลัง" preset = cut-out without any generative model (`/api/cutout`: erode 1 px against colour fringe + 1 px feather; transparent PNG or white/black/grey; CPU, well under a second). Tested on the server side only so far.

Regression suite (run after ANY change to `index.html` / `server.py`, server up, queue empty, ~2 min): `tests/run_all.sh` → `test_ui_presets.py` (8 presets × mask choices, nothing is generated) and `test_ui_pick.py` (real pointer events + real SAM: hover, pick, remove, undo, refine, brush, eraser, mask_grow in the request, cut-out; deletes its own cut-out picture). Shared helper `tests/ui_harness.py` serves the real `index.html` with a script appended.

### 8.1 Stage 5b: object removal, 4 ways × 3 objects (12 edits, blind, 1024², page defaults, seed 7)
Objects: a black wristwatch (must rebuild wrist skin), red sneakers (must rebuild bare feet), a bystander in a market (must rebuild the street). Prompt = the page's "ลบวัตถุ" wording with the object named. Ranked blind 4..1 per object on: gone completely, hidden part rebuilt, no seam/remnant, nothing else changed; mapping revealed afterwards.
| condition | points (max 12) | change away from the object (mean abs /255) |
|---|---|---|
| W whole image, no mask, name only | **11** | 4.8–7.0 (the whole picture is re-rendered: other faces change) |
| A auto-mask (text → bounding box) | 9 | 0.1 |
| M1 SAM mask + 1.2 % grow | 7 | 0.0 |
| M0 SAM mask as-is | 3 | 0.0 |
Reading: a mask that hugs the object makes the model redraw the object's OUTLINE (jeans silhouette left in the street, crack-like seams along the mask edge, a torn-paper skin patch on the wrist); a roomier region (the auto box) lets it rebuild the scene. Whole-image wins the beauty contest but alters everything else, so it is not usable for editing a photo. One seed per case, one judge: evidence, not proof. Times: 218–222 s per edit. Next: roomier masks built from the SAM selection (stage 5d), then reconstruct-wording prompts (stage 5c).

### 8.2 Stage 5d: roomier masks built from the SAM selection (6 new edits + A/M1 reused, blind, same objects/prompt/seed)
| condition | points (max 12) | change away from the object |
|---|---|---|
| **BX** rectangle around each SAM part (parts < 3 % of the long side apart count as one) + 8 % margin | **11** | 0.1–0.4 |
| G4 SAM outline widened by 4 % | 10 | 0.0 |
| A auto-mask (bounding box from the name) | 5 | 0.0 |
| M1 SAM outline + 1.2 % | 4 | 0.0 |
Verdict (decided from these numbers): the default for "ลบวัตถุ" is **box + 8 %** (`PRESETS.remove`: `shape: 'box', grow: 8`; `mask_shape` / `mask_grow` in the request; `shape_mask()` in `server.py`). BX and G4 both removed the watch, shoes and bystander cleanly with the hidden part rebuilt (wrist skin, bare feet, street); BX won only on the watch (G4 left a faint skin-fold ridge). Ties on shoes and crowd (scored 3.5 each). Other presets keep their old values (no evidence yet): "เปลี่ยน/แทนที่" outline + 1 %, others none. The user can switch shape and the "ขยายขอบ" slider (0–12 %), saved separately, reset button. The page draws the exact region the job will repaint in yellow (`/api/mask/preview`, same function as the job).
Limits: three objects, one seed, one judge. G4 vs BX is a one-point gap. Not tried: other margins (4 %, 12 %), seeds, tiny objects, objects touching the picture edge.

### 8.4 End-to-end check through the real page (2026-11-03), and what is still NOT tested
Also checked the same day (after the advisor's review):
- Naming the object is OPTIONAL once a region is chosen: watch + box mask + "the object in the marked area" → dark share 0.69 → 0.05, change elsewhere 0.03/255, skin continuous; the Thai name "นาฬิกาข้อมือ" gave an almost identical picture. So the earlier rule "without the name the model does not remove" (pole, stage 2) only held for the tight mask + old wording. The page now accepts a clicked region with nothing typed (the name is still required for "ทั้งภาพ"); `tests/test_e2e_remove.py` runs exactly this one-click path and passes (221.7 s).
- Background cut-out looked at full size: SAM selection of the woman in the green jacket (4 points in one request, 30.8 %) exported over a magenta field and over white: hair edge clean, no light halo, the neighbours not selected. The 1 px erode + 1 px feather is still a guess, judged on this one portrait.
- EXIF: a 400×300 JPEG with orientation 6 reads 300×400 in the browser canvas, in `/api/segment/start` and in mflux `oriented_size()`, so masks line up. (Sizes compared; an edit on a rotated photo was not run.)
- HEIC: the server used to accept a HEIC reference and fail only when the job ran. It now answers 400 with the way out at request time, and the page says so when such a file is dropped. (The file picker only offers png/jpeg/webp; iOS converts photos picked from the Photos app.)
- Generate mode: `tests/test_ui_generate.py` captures what the page would send for prompt + template + 16:9 + 2 variations + LoRA at 0.8 + seed. Quality evidence for generation is stages 1–3 (§3, §6), not this test.
- A first run of `test_ui_pick.py` failed because it used the newest gallery image; it now builds its own synthetic picture. Lesson: tests must not depend on what is in the gallery.
Not tested: removal with NO mask and the new wording (the whole-image result in stage 5b changed other faces by 5–7/255, so the page says it is less precise); other margins/seeds; tiny objects; objects at the picture edge; an edit run on an EXIF-rotated JPEG; click-to-select on a phone (touch: tap commits without the hover preview); SAM on busy scenes beyond the objects here; cut-out quality on fur/glass/transparent objects; removal when the box covers something that must stay (the page warns and offers "ตามขอบวัตถุ", which scored 10/12).
Housekeeping: `outputs/` still holds the study's ~60 images; delete them from the gallery when no longer needed.





## 14. The CLI as Claude's channel: audit "as the user" and the agent commands (2026-11-04)

Method: used the CLI the way a Claude session would (gen → find an object → remove it) and wrote down every place where a coordinate or a mask had to be guessed or a call could not fit the tool's 2-minute Bash timeout. Gaps found in the old CLI: no way to read coordinates off a picture, no way to select an object (the click-select existed only in the page), no `--mask` for `edit`, the validated removal recipe could be reproduced only by hand-writing a prompt, and a 4-minute job could not be waited for inside one Bash call.

Verified end to end on a generated 512² market scene (man in a yellow raincoat): `grid` → one point `"0.52,0.5"` → SAM selected the whole figure (20.5 %, score 0.91, 0.35 s) → `--dry-run` showed the box covering him → `remove --name "the man" --seed 3` took 218 s and gave a clean street with the background people untouched (one seed, one judge). Tests: `tests/test_cli_tools.py` (point parsing, mask union/minus, request bodies, --mask skip, wait ETA, grid from system python3, live SAM on a synthetic two-disc picture; fails against the old CLI) and the whole `run_all.sh` passes.
Two mistakes of mine caught by the test itself, not by the CLI: a point like `0.5,2` is by design read as pixels (values above 1), and a cutout check must ask for `--bg transparent` before testing alpha.



## 18. Low-RAM jobs: `lowram.py` (2026-11-05)

Goal (user): HaloImageStudio stands on its own, uses much less RAM, and keeps the quality and the speed of the stock mflux CLI. Managing
RAM next to other programs is the user's job: the server never refuses a job on memory grounds and knows nothing about other programs.

**Method.** Footprint = peak `phys_footprint` of the job process (libproc, what Activity Monitor shows; `ru_maxrss` misses MLX's GPU
buffers), printed by `lowram.py` as `[lowram] ... footprint_peak_gib=`. M5 48 GB, mflux 0.24.0, mlx 0.32.4, 1024 px, CFG 3, the default
negative. Memory from 2-step runs, time and quality from 25-step runs with seed 7 (stock = the mflux CLI untouched, `LOWRAM_OFF=1`).
Quality = mean / p99 absolute pixel difference (0-255) against the stock picture; the stock CLI is deterministic (two runs: 0.000).
Timings of the same command drift by about ±10 % on this Mac between runs (stock generate: 160 s and 179 s).

**Why stock needs ~36 GiB.** The untiled VAE decode of a 1024 px picture needs ~19 GiB, and MLX keeps every freed buffer in its cache
(no cap), so the process footprint reaches 36 GiB although MLX's own peak is 14-18 GiB.

**What `lowram.py` does** (wraps mflux's Qwen 2.1 CLIs; `server.py` starts it instead of `mflux-generate-qwen-2.1[-edit]`):
1. evaluates the prompt embeddings right after encoding, the CFG negative too (mflux only evaluates the positive one in edit); a lazy
   embedding graph keeps the 4-5 GB text encoder alive next to the transformer;
2. adds `--low-ram` (frees the transformer before the decode, 1 GB MLX cache cap) and `--vae-tile-size 512` (tiled decode);
3. edit K/V cache: always ON (2026-11-05: the earlier auto-off from two references was dropped, see "Reference pictures" below).

| job (1024 px) | stock | `lowram.py` | time, stock → low-RAM | picture vs stock |
|---|---|---|---|---|
| generate | 36.0 GiB | **6.4 GiB** | 160 / 179 s → 161-182 s (no difference beyond the noise) | mean 0.35, p99 4 |
| generate + LoRA (baked) | 36.1 | 11.8 | 188 s (stock) | identical method (baked, as in every LoRA study) |
| edit, 1 reference | 36.1 | **14.9** | 235 s → 244 s (+4 %) | mean 0.63, p99 5 |
| edit with mask (inpaint) | n/a | 14.9 | | |
| edit, 2 references, read at 1024, cache auto-off (superseded) | | 9.5 | ~+50 % vs cache on | |
| edit, 4 references at 1024 (cache forced on / auto-off, superseded) | | 27.8 / 8.6 | +62 % when off | |

**Reference pictures: 512 px, at most 4, cache on (2026-11-05, user decision).** Mode `reference` ("use reference pictures") reads every picture at 512 px
(`--output-resolution 512`, `server.REFERENCE_PX`; the result keeps its own size from `--ratio`/`--tier`) and refuses more than 4 pictures
(`server.MAX_REFERENCES`, the page and the CLI say so before sending). The cache holds ~4.5 GiB per 1024 px picture and scales with the picture's
area, so 512 px costs ~1.1 GiB. Measured, 2 pictures, output 1024², 2 steps: reference 1024 → 19.13 GiB, 768 → 15.25, 512 → **12.75**; 25 steps (seed 7,
armchair + fern scene): 512 px 212 s / 12.75 GiB against 1024 px 278 s / 19.20 GiB. Real 4-picture job through the server (2 steps): **14.90 GiB**.
Quality, one scene and one seed: both placed the fern beside the chair and kept the room; mean difference between the two results 6.6/255, 12.5 inside the
fern's box and 4.8 in the rest; against the original picture the untouched room differs by 4.5 (reference 1024) vs 6.4 (reference 512) on average: a little
less faithful, not visibly worse. **Not tested: faces and fine detail**, where small references should hurt most; test with a portrait before relying on it.

**Size of an edit (2026-11-05, user rules).** Before, an edit without a size let mflux choose ~1 MP in the picture's shape (400x300 → 1184x896): not the
original size. Now `server.py` works on the picture's own size (`work_dims`: multiples of 32; above 1024x1024 the same shape scaled to that area) and, for a
picture **within 1024x1024**, `restore_original_size` resamples the result to the exact original size (Lanczos; with a mask `Image.composite` takes everything
outside the mask from the original, so those pixels stay identical: measured on a real removal of a fern from a 900x700 picture, 140,085 pixels outside the
repainted box, 0 changed). A picture **bigger than 1024x1024 is never refused** (the old 30 MB per picture / 80 MB body / Pillow bomb limits are gone):
`shrunk_inputs` decodes it once (a JPEG with `draft`, at reduced size) and hands the model a copy at the work size, the mask shrunk to match, and the
result stays at that ~1024 size (user: "the output is then 1024"). Mode `reference` pictures are shrunk to 512x512 the same way. Jobs with their own size
(a ratio, e.g. widening) are left alone except for the shrinking. Side effect: a small picture is cheaper (700x500: 79 s, 11.64 GiB; a 1024 edit takes
~240 s and 14.9 GiB). Before the shrinking a 6000x4500 input made the job 15.15 GiB against 12.88 GiB for 900x700 (2 steps). Tests: M5-M9 in
`test_server_internals.py` (M9: the model never gets more than 1024² / 512², 54 MP accepted, copies cleaned up), `test_cli_tools.py`.



## 19. Page: up to 8 pictures per order, status card, zoom viewer (2026-11-05)

- **Pictures per order:** 1 / 2 / 4 / 6 / 8 (`COUNTS` in `index.html`; before 1 / 2 / 4). Each picture is its own job with its own random seed (a typed seed
  counts up from there); the server accepts 1-8 and clamps more (test M2b). 8 pictures of 1024 px take ~8 x 3 minutes.
- **Status is its own card** above the preview card: progress bar, text ("ภาพที่ 4/8 · กำลังทำงาน 45%"), one chip per picture
  ("ภาพ 3: เสร็จ / 45% / รอคิว / ผิดพลาด") and the cancel button. The preview card holds only the picture, its actions and the strip of finished pictures
  to choose from. Starting an order no longer clears the picture on show: it stays until a new result replaces it.
- **Zoom viewer:** click the large preview (or "ขยาย / zoom"). Mouse wheel / trackpad pinch / two-finger pinch zoom around the pointer, drag to pan,
  double click toggles fit and a closer look, buttons − + พอดีจอ 100%, keys + − 0 1, ← → step through the pictures of the order, Esc closes. "Fit" never
  enlarges past 100 % (that only blurs); zoom range is half of fit up to max(800 %, 4 x fit); a resize keeps the zoom the user chose.
- Tests: `tests/test_ui_zoom.py` (page logic with synthetic pictures it writes and deletes) and M2b in `test_server_internals.py`; layout checked by
  screenshots of headless Chrome (8 jobs in progress, viewer at 220 %).



## 20. Tone cards show real sample pictures; tier 256 (2026-11-05)

- **Tier 256 ("จิ๋ว / เร็วสุด")** joins 512 / 768 / 1024 in the page and `--tier 256` in the CLI: 1:1 = 256 x 256, 4:3 = 288 x 224 in ~12 s (model load
  included). The smallest side is now 128 instead of 256 (`dims_for`, the page's `dims()`, the width/height clamp), otherwise a wide ratio lost its shape
  (16:9 became 352 x 256); at tier 256 16:9 = 352 x 192. Quality at this size is enough for samples and thumbnails; not for finished work.
- **Sample pictures for the 13 tone cards** (`template_previews/<id>.jpg`, 288 x 224, ~16 KB each, NOT tracked in git: generated pictures stay out of the repository; after a clone the cards show their colour wash until `make_template_previews.py` is run, ~3 min) were made by the program itself: the
  template alone (its own subject + tone), 4:3, tier 256, seed 1 (`dark` seed 3: seed 1 was nearly black). The page puts the picture over the old colour wash
  (`url(/template_previews/<id>.jpg), linear-gradient(...)`), so a missing file still shows the colours; the server serves only `*.jpg` directly inside
  that folder (test M2d: no path tricks). Regenerate after changing a template: `.venv/bin/python make_template_previews.py [id ...]`.


## 21. Quality modes and "continue in detail"

Measured on an M5 with 48 GB through `lowram.py`, beside a running 35B chat model (process footprint, seed 11, mflux 0.24.0; the other quick rows are from the 4 steps used until 2026-12-31):

| Run | Time | Footprint |
|---|---|---|
| quick, new picture 1024 x 1024 | 30 s (4 steps: 24 s) | 5.5 GiB |
| quick edit 1024 x 1024, K/V cache off (chosen) | 60 s (4 steps: 43 s) | 8.3-8.7 GiB |
| quick edit, K/V cache on | 32 s | 10.7 GiB |
| quick, 2 references read at 768 px, cache off (chosen) | 43 s | 8.1 GiB |
| quick, 2 references read at 512 px | 30 s | 7.1 GiB |
| quick removal inside a box mask | 44 s | 9.3 GiB |
| continue: 1024 -> 1328 px, steps 19-25 of 25 | 88 s | 6.3 GiB |
| high, new picture 1536 x 1152, 25 steps | 300 s | 6.3 GiB |
| high edit at 1344 px, cache off (chosen) | 32 s a step | 10.8 GiB |
| high edit at 1344 px, cache on | 17 s a step | 17.9 GiB |
| high, 2 references read at 1024 px, cache off (chosen) | 34 s a step | 9.3 GiB |

- **Quick** = the distilled LoRA [lightx2v/Qwen-Image-2.1-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning) in 6 even steps (resolution shift, no terminal rescale), guidance 1, applied beside the 4-bit weights and never baked into them. CFG does not fit what it was trained for, and steps and
  strength go together (below), so neither is offered.
- **A mask starts at standard:** the quick removal took the man away but left a seam in the sky and a doubled net; the removal recipe of section 8 was
  tuned with the full model. An explicit `--quality quick` still works there.
- **Continue** = image to image from 76 % of the steps by the full model with the picture's own prompt, seed and LoRA (from its `.json`). The source is
  encoded in ONE piece in its own process: encoding in tiles changes the latents and gives milky eyes. An edited picture has only an instruction, not a
  description, so `continue` asks for one.
- **A quick edit moves less than 1 % since 2026-12-31.** As trained (4 steps, strength 1.0) the add-on slid the whole picture 4-8 % of its width to the left. The
  weaker it is, the smaller the shift: 5-7 % at 1.0 and 0.8, 3.7 % at 0.6, about none at 0.4 (measured in MCP-ImageGen). Here, same 1024 px picture and seed: a portrait
  6.1 % before, 0.0 % now; a house by a lake 64-77 px before, 2-8 px now. To the pixel: standard. So edits, references and masks use 6 steps at 0.4. The K/V cache, the wording or leaving the add-on out of the first steps had not cured it.
- **New pictures: 6 even steps at strength 0.8** instead of 4 at 1.0, which left double edges and a haze in hair, leaves and rigging and followed the prompt
  less exactly. More steps at 1.0 clear the edges but keep the hard, rough skin. 1024 x 1024: 30 s and 5.5 GiB (was 21 s); an edit 60 s and 8.3 GiB (was 43 s).
- **A reference picture's place stays unless the words remove it** (quick and standard, same seed): "the old man from image 1 drinks tea in a small
  kitchen" gave a kitchen standing on his pier. "A new photo indoors: ... sits at the table of a small kitchen ... The pier, the sea and the net are gone."
  gave the kitchen.
- The picture after each step is shown in every mode.

### 9.1 Stage 6b result: the bar was MISSED (7/12 PASS = 58 %, bar 80 %; two objects never passed)
Recipe as shipped (SAM selection, box + 8 %, reconstruct wording, nothing typed, seeds 7 and 11), 1024², ~225 s per edit; every edit left everything outside the repainted box untouched (0.0/255). Rated by one judge at full size (criteria in §9).
| object | seed 7 | seed 11 | what happened |
|---|---|---|---|
| gold earring (tiny) | PASS | PASS | ear lobe rebuilt as natural skin |
| black sunglasses | PASS | PASS | eyes rebuilt plausibly (they are invented: the identity of the eyes is not recoverable) |
| red handbag | PASS | PASS | coat, pocket and hand rebuilt |
| blue bicycle | PASS | **FAIL** | s7: brick wall continues with no trace; s11: front wheel and half the fork left behind |
| glass bottle cut by the picture edge | **FAIL** | **FAIL** | nothing was removed (the box covers it; the model left it as it was) |
| large foreground man (25 % of the picture) | **FAIL** | **FAIL** | the man stays, the model repainted the street around him |
Side report, whole-image no-mask named edit (3 objects, seed 7): rebuilt the earring/glasses/bag area cleanly too but changed the rest of the picture by 5.1–7.0/255 (not usable for photo editing).
Reading: the recipe works for small and medium objects with simple structure (watch, shoes, earring, glasses, bag, one bystander); it does NOT work for a very large subject, for a transparent bottle at the border, and is seed-dependent on a rigid multi-part object (bicycle). So the page must not promise "any object": see the in-page hints, "2 ภาพ" (variations, pick the better) for multi-part objects, and §9.2 for the diagnosis.



### 9.3 Cut-out (ลบพื้นหลัง), touch and EXIF results (stage 6, same day)
- Cut-out v1 (binary mask, erode 1 px + feather 1 px): woman with long hair PASS-ish; long-haired cat **PARTIAL** (no halo, but blocky/jagged outline, fine strands at the ears lost); wine glass: shape right, **transparency lost** (the table's orange shows through the glass on a dark background): an opaque SAM mask cannot keep it. That limit stays.
- Cut-out v2 (now in `server.py`: `refine_alpha` = guided filter, narrow band ≈ 0.5 % of the long side, eps 1e-4, then `decontaminate` = edge colour taken from the solid interior): cat edge soft and natural on magenta and on dark; woman's hair clean except a faint glow at the crown and 2–3 bright specks. Two earlier parameter guesses (0.8 % / eps 1e-3) were worse (wide "smoke" halo) and were discarded after looking. `tests/test_cutout_edges.py` guards it on a synthetic disc (mean green of the edge on black 15; with `decontaminate` disabled it is 61 and the test fails: its first threshold, 70, could not tell the two apart and was tightened to 35 after that control).
- Touch (emulated `pointerType: 'touch'`, `tests/test_ui_touch.py`, passing): a tap selects at once, no hover preview from touch, ＋/－ buttons replace Shift/Alt, a finger stroke paints, canvas has `touch-action:none`. Not a real phone.
- EXIF: sizes of canvas, SAM and mflux agree for an orientation-6 JPEG (see §8.4); an edit on a rotated photo was not run.



### 9.2 Stage 6c diagnosis of the two objects that never passed (seed 7; NOT a pass, these are the failing images)
- Glass bottle at the edge: unnamed + box 8 % (6b): not removed. Unnamed + outline 4 %: not removed. **Named** ("the glass water bottle") + box 8 %: removed cleanly, table and chair continue. So for a transparent object the deciding factor is the name, not the mask shape and not the picture edge. (n = 1 picture.)
- Large foreground man (25 % of the picture): outline 4 % and box 4 % both leave him in place, like box 8 %. Not a mask-shape problem: the model does not remove a very large main subject. Treated as unsupported and said so in the page.
Hypothesis registered BEFORE stage 6d: on two NEW transparent objects (a clear plastic bottle on a desk, a glass jar of cookies), the shipped recipe with nothing typed fails at least once and the same edit with the object named passes on both. Stage 6d runs 2 sources + 4 edits (unnamed and named, seed 7); if it holds, the page says "type the name for transparent objects", if not, this paragraph is corrected.



### 9.4 Stage 6d (new images): does naming the object fix transparent objects? (seed 7, box + 8 %, 4 edits)
Hypothesis registered in §9.2 before the run: unnamed fails at least once, named passes on both. Result: clear plastic bottle: unnamed PASS, named PASS (desk rebuilt cleanly; selection had to cover the whole bottle first). Glass jar of cookies (32 % of the picture): unnamed **FAIL** (jar and cookies stay, re-rendered), named **PASS** (jar and cookies gone, counter and tiles continue; the granite texture is a little smoother where the jar stood). Hypothesis held: named 2/2 (and the edge bottle in 6c), unnamed 1/2 here and 0/1 in 6c.
Two findings that change earlier text:
1. SAM selects a transparent object only partially from one or two clicks (bottle: top 60 %; jar: part of the cookies). The box is built from what was selected, so an incomplete selection means an incomplete repaint: for glass the user must click until the yellow box covers the whole object.
2. My 6c sentence "the model does not remove a very large main subject" was premature: the man had only been tried UNNAMED, and the jar (32 %, larger than the man) was removed when named. The man is retried named in stage 6e before anything is claimed.



### 9.5 Stage 6e/6f: the "large objects cannot be removed" claim was wrong; the wording was the problem (seed 7 unless stated; diagnosis on the failing images, not passes)
- Bicycle seed 11 (unnamed in 6b: wheel and fork left): **named PASS** (whole bicycle gone, bricks continue).
- Large foreground man: named "the man in the yellow raincoat" → only the raincoat disappeared, head and bare shoulder stayed (the model removes what the descriptive phrase points at). Named with a plain noun, **"the man" → PASS** (whole man gone, street rebuilt, a faint dark smudge on the road). So it was never a size limit.
Lesson for users and for the page: type a SHORT PLAIN NOUN ("the man", "the bicycle", "the glass jar"), no clothing or colour attributes; unnamed works for simple opaque objects but failed on 4 of the 7 harder cases tried (edge bottle, jar, bicycle s11, man).


### 9.6 Stage 6g confirmation, registered BEFORE the run
Recipe = box + 8 %, reconstruct wording, object named with a short plain noun typed by me, seed 7, 1024², 25 steps, CFG 3, no LoRA. Six NEW objects that appear nowhere above: a dog on a sofa (fur), a coffee cup held in a hand (hidden fingers), a floor lamp, a straw hat on a woman (hair underneath), a parked red car (large rigid), a backpack on a person's back (body underneath). Rating as in §9 (PASS needs: object gone, hidden part plausible, no seam/halo, outside the box unchanged < 0.5/255). Bar: ≥ 5 of 6 PASS. One seed, one judge: this can show the recipe is not tuned to the earlier images, not that it is reliable on every scene. A miss is reported as a miss.



### 9.7 Stage 6g result: **6 of 6 PASS** (bar ≥ 5/6 met) on six objects that appear nowhere else
Recipe: SAM selection, box + 8 %, reconstruct wording, short plain noun typed ("the dog", "the coffee cup", "the floor lamp", "the hat", "the car", "the backpack"), seed 7, 1024², 25 steps, CFG 3, no LoRA, ~220 s each. Full-size ratings by one judge:
| object | result |
|---|---|
| dog on sofa (46 % of the picture) | PASS: dog gone, sofa back and seat rebuilt without seam. Note: the whole picture lay inside the box, so "unchanged outside" is not measurable, and the sofa's grey drifted toward blue-grey |
| coffee cup held in a hand | PASS: cup gone, thumb and fingers rebuilt (a slightly odd pinch pose), blurred cafe continuous |
| floor lamp | PASS: wall, rug and floor continue |
| straw hat on a woman | PASS: hat gone, hair top rebuilt (bangs added), background sky/sea continuous; the face was inside the box and is subtly re-rendered (not the same pixels) |
| parked red car | PASS: road, kerb and trees continue |
| backpack on a person's back | PASS: shirt and arms rebuilt, no trace of straps |
Outside the box: 0.0/255 in the five measurable cases.
Overall tally on stage 6 (everything the shipped recipe was tried on, each image once per row): unnamed, the 12 edits of 6b: 7 PASS; named plain noun, where tried: bottle PASS, jar PASS, bicycle (s11) PASS, man PASS, six new objects 6/6 PASS. What this supports: with a short plain noun typed, the recipe removed 10 of 10 objects tried (a mix of tuning-set and new images). What it does NOT support: reliability on every scene (one seed per object for 6g, one judge, 6 + 4 objects, generated by this model so not "real photos"), or that unnamed is acceptable for anything but simple opaque objects.



