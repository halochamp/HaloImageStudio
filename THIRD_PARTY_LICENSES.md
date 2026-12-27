# Third-party software and model licences

HaloImageStudio's own code is MIT (see `LICENSE`). It does **not** contain or redistribute any model weights; it downloads them
from Hugging Face when you press Download (or run `models download`). **You are responsible for following each licence below.**

| Component | Used for | Licence |
|---|---|---|
| [mflux](https://github.com/filipstrand/mflux) 0.24.0 | runs Qwen Image on MLX (generation and editing) | MIT |
| [MLX](https://github.com/ml-explore/mlx) | Apple-Silicon array framework | MIT |
| PyTorch / torchvision, transformers, OpenCV, Pillow, NumPy | pulled in by mflux and the click-select tool | BSD / Apache-2.0 / HPND (see each project) |
| **Qwen Image 2.1** weights (`mlx-community/Qwen-Image-2.1-MLX-4bit`, from `Qwen/Qwen-Image-2.1`) | text-to-image and editing | **Qwen Research License** (`license: other`) - research / non-commercial; read the licence on the model card before any other use |
| SAM 2.1 Tiny (`facebook/sam2.1-hiera-tiny`) | click-to-select | Apache-2.0 |
| LoRA files you add yourself | optional styles | whatever licence each LoRA carries - none is bundled or downloaded |

## Responsible use

The image models have no content filter. Do not use this software to create sexual or non-consensual imagery of real people,
to sexualise minors, or to deceive. Only edit photographs of people with their consent. You are responsible for what you generate.
