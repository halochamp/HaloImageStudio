# Third-party software and model licences

HaloImageStudio's own code is MIT (see `LICENSE`). It does **not** contain or redistribute any model weights; it downloads them
from Hugging Face when you press Download (or run `models download`). **You are responsible for following each licence below.**

| Component | Used for | Licence |
|---|---|---|
| [mflux](https://github.com/filipstrand/mflux) 0.24.0 | runs Qwen Image on MLX (generation and editing) | MIT |
| [MLX](https://github.com/ml-explore/mlx) | Apple-Silicon array framework | MIT |
| PyTorch / torchvision, transformers, OpenCV, Pillow, NumPy | pulled in by mflux and the click-select tool | BSD / Apache-2.0 / HPND (see each project) |
| **Qwen Image 2.1** weights (`mlx-community/Qwen-Image-2.1-MLX-4bit`, from `Qwen/Qwen-Image-2.1`) | text-to-image and editing | **Qwen Research License** (`license: other`) - research / non-commercial; read the licence on the model card before any other use |
| **Lightning** add-on (`lightx2v/Qwen-Image-2.1-Lightning`, optional, downloaded by the user) | pictures and edits in 4 steps | its page names no licence of its own; it is made from Qwen Image 2.1, so treat it like the weights above: research / non-commercial |
| SAM 2.1 Tiny (`facebook/sam2.1-hiera-tiny`) | click-to-select | Apache-2.0 |
| [Playwright](https://github.com/microsoft/playwright-python) 1.60.0 and its headless Chromium (downloaded by `install.sh`) | draws words over pictures and designs | Apache-2.0 / BSD-3-Clause and others (see Chromium's credits) |
| [PyObjC](https://github.com/ronaldoussoren/pyobjc) | asks Apple Vision where the faces and main objects are | MIT |
| Fonts in `pictext/text_templates/fonts`: Kanit, Sarabun, Trirong, Itim, Prompt, Mitr, IBM Plex Sans Thai, Chakra Petch, Chonburi, Charm | words over pictures and designs | SIL Open Font License 1.1 (each `OFL-*.txt` beside them) |
| LoRA files you add yourself | optional styles | whatever licence each LoRA carries - none is bundled or downloaded |

## Responsible use

The image models have no content filter. Do not use this software to create sexual or non-consensual imagery of real people,
to sexualise minors, or to deceive. Only edit photographs of people with their consent. You are responsible for what you generate.
