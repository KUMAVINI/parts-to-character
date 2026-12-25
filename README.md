# Parts to Character

**English** · [한국어](README.ko.md)

An experiment: how far can pictures be turned into 3D characters **without a 3D-generating AI**? Code builds all the geometry;
AI only looks at 2D pictures and, if you like, chooses the parts and their measurements.

It grew out of [Sculta](https://github.com/wrong-nebula/sculta), a CAD engine in Rust, and is not an official part of it. The
automatic way uses Sculta's core to reduce, check and export meshes. The characters from parts and the MCP tools are almost
entirely new code; its Rust part uses Sculta's basic mesh types.

> **What to expect**
> - **The quality is below that of dedicated 3D-generating AI models.** If you only want the best-looking model from a
>   picture, use one of those. This is a study of what code plus a language model can do; in return the parts stay separate,
>   named and editable.
> - **For characters from parts we recommend a strong commercial model** (Claude, for example) through the
>   [MCP tools](#use-it-from-another-ai-mcp). The local Qwen4 works, but its result was clearly worse:
>   [comparison](#commercial-or-local-the-same-task).

## Made with Claude

Claude looked at each drawing, chose the parts and measured them; the code in this repository built the models. Orange: the
original drawing. Everything else is the 3D model.

**Silver hair**

![Silver-haired girl: drawing and 3D model](character-studio/docs/claude_silver.jpg)

**Cat person**

![Cat person: drawing and 3D model](character-studio/docs/claude_cat.jpg)

**Black hair**

![Black-haired girl: drawing and 3D model](character-studio/docs/claude_black_hair.jpg)

**Boy**

![Boy: drawing and 3D model](character-studio/docs/claude_boy.jpg)

*The first three took many rounds, while the building code itself was still being improved. The boy was made with the finished
tools in three edits. For the same boy made by the local Qwen4, see [the comparison](#commercial-or-local-the-same-task).*

## Two ways to build

| | Automatic | From parts |
|---|---|---|
| Input | any picture(s): character, animal, object | pictures **and** a `character.json` with measurements |
| Work for you | none | an AI (or you) measures and chooses the parts, through tools |
| Result | one closed, textured solid; good from the front, soft faces, no separate hair or clothes | clean face, hair, clothes and outlines, anime shading |
| Needs an LLM | no | recommended for a new character; not to build a finished one |
| Start | the web page | `python character.py silver` |

The goal is to close the gap between the two. An AI can now measure and choose the parts itself; a program that measures for it is **not done yet**.

## Install

You need Python 3.11 to 3.13 and [Rust](https://rustup.rs).

```
git clone https://github.com/KUMAVINI/parts-to-character
cd parts-to-character/character-studio
python install.py            # packages, 2D models (about 6 GB), Rust engine
python install.py --all      # also the picture generator (about 9 GB more)
```

Start `start.bat` (Windows) or `sh start.sh` (Linux, macOS) and open http://127.0.0.1:8770. The page is in English and
Korean (button at the top). An NVIDIA card is used if there is one; without it everything runs on the CPU, much slower.

**Tested:** Windows 11 with an RTX 5070 (12 GB) only. Linux, macOS, AMD and Intel are written for but untested; reports are welcome.

## Use

**A picture → 3D.** Drop a picture on the page. Front, side and back views (separately or on one sheet) make it much more
accurate. Save as GLB, OBJ, STL, 3MF or STEP.

**A character from parts.**

```
python character.py all --preview        # characters/* -> output/characters/*.glb and a picture of each
python character.py cat --detail 1       # finer cloth, more triangles
```

To make your own, let an AI do it (next section), or copy a folder in `characters/`, replace the pictures and edit
`character.json` by hand. All numbers are pixels of `front.png`.

## Use it from another AI (MCP)

`mcp_server.py` gives any AI program that speaks MCP and can see pictures the tools to build a character: it looks at drawing
and model side by side, changes numbers, and looks again. You do not run a server: the AI program starts it and ends it.

Claude Code:

```
claude mcp add --scope user parts-to-character -- C:/path/parts-to-character/character-studio/.venv/Scripts/python.exe C:/path/parts-to-character/character-studio/mcp_server.py
```

Other programs (Cursor, Claude Desktop ...); on Linux and macOS the Python is `.venv/bin/python`:

```json
{"mcpServers": {"parts-to-character": {
  "command": "C:/path/parts-to-character/character-studio/.venv/Scripts/python.exe",
  "args": ["C:/path/parts-to-character/character-studio/mcp_server.py"]}}}
```

Then ask, for example: *"Make a character called hero from front.png, side.png and back.png with the parts-to-character tools."*

| Tool | What it does |
|---|---|
| `list` | examples, your characters and the guide to the format |
| `new` | copies an example and puts your drawing in |
| `look` | drawing and model side by side with a ruler, any angle, any part |
| `colours` | exact colours and edges in the drawing |
| `read`, `edit`, `undo` | the numbers and parts; an edit that does not build is refused |
| `export` | GLB |

Characters are kept in `output/my_characters`. The tools run on your computer, but the AI sees your drawings: with a commercial
model they are sent to its provider. The same tools with the local model:

```
python engines.py start
python qwen_character.py boy2 --example silver --front characters/boy/front.png --side characters/boy/side.png --back characters/boy/back.png
```

To remove it: `claude mcp remove parts-to-character -s user`.

*Tested in Claude Code 2.1.357 on Windows: it connects, and `list` and `look` work, pictures included. The other tools were
tested by a script that speaks the protocol. Cursor, Claude Desktop and other programs are untested.*

## Local AI: Qwen4 (optional)

The automatic way works without it. It has two jobs: building a character with the tools above (`qwen_character.py`), and
reviewing the **block model** on the page, where it may only change a fixed list of settings.

Choose the engine and model size under "Local AI" on the page, or in a terminal:

```
python engines.py status                 # your computer, what is found, what is recommended
python engines.py install                # the recommended one; lists every file and its size, then asks
python engines.py install llama.cpp --pack UD-IQ2_M
python engines.py start                  # and: stop
python engines.py use /path/to/folder    # engines and models you already have
```

| Engine | Runs on | Model sizes offered |
|---|---|---|
| [Basalt](https://github.com/jesdga95/basalt) (MIT) | NVIDIA Blackwell (RTX 50) only, Windows and Linux | for 6, 8, 12, 16, 24 GB cards; 23 to 30 GB on disk |
| [Strata](https://github.com/Niko1221/Strata) (MIT) | NVIDIA, AMD, Intel, Apple | Compact, Balanced, Ultra; 28 to 47 GB on disk |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | almost anything, also CPU only | 21 to 35 GB on disk |

The recommendation follows your graphics memory and RAM. Files come from the projects' own releases and from Hugging Face,
are checked by SHA-256, and broken downloads go on where they stopped. The model runs only on your computer. Any other
OpenAI-compatible server that reads images works with `QWEN_URL` and `QWEN_MODEL`.

*Tested end to end: starting, asking and stopping Basalt 0.8.0 with a pack that was already there. The download code was
tested against a local test server; a complete first installation of each engine was not.*

## Commercial or local: the same task

Same drawing, same tools, same starting point: the silver-haired girl from the examples, which each AI had to turn into
the boy in the drawing. Each worked until it was satisfied. One run each.

![Top: Qwen4. Bottom: Claude. The drawing is on the left.](character-studio/docs/qwen4_vs_claude.jpg)

*Left: the drawing. Top row: the result of Qwen4. Bottom row: the result of Claude.*

| | Untouched example | Qwen4 (local) | Claude Opus 5.6 (commercial) |
|---|---|---|---|
| Time | | 173 s (+ 28 s to start) | 176 s |
| Edits | | 16 | 3, each with many changes |
| Overlap front / side / back | .82 / .83 / .81 | .83 / .84 / .82 | **.91 / .92 / .90** |
| Hair | | right colour, but a solid bob instead of short hair | short, spiky fringe, ears free |
| Face | | green eyes, but too far apart; skin still white | eyes, brows and skin close to the drawing |
| Clothes | | bow removed, colours right; old collar, net pattern and shoes left | collar, belt, bracers and boots built anew |

**We recommend the commercial model.** Qwen4 used the tools without a single refused call and named sensible goals, but it
looked only at the front, spent 11 of its 16 edits on the hair locks and never measured the head's outline. In its favour:
no cost per use, and the drawings stay on your computer.

**Not a neutral test.** Claude had already read the code and another example before its run; Qwen4 only had the guide. Claude's time runs from its first to its last tool call. After
the runs, advice to measure the hair outline first was added to the guide. Claude's result has flaws too: striped side hair, a
simplified ear, a plain skirt hem. No dedicated 3D AI was measured here.

Both runs: [docs/results_tools.json](character-studio/docs/results_tools.json). Claude's result is in `characters/boy`.

## Measured: the automatic way, with Qwen4 as reviewer

Front, side and back pictures, exactly as drawn. RTX 5070 12 GB, 32 GB RAM, Windows 11, Basalt 0.8.0, a community NVFP4
pack of Qwen4-35B-A3B (32 GB), 512 blocks high. One run each. Repeat it with `python bench_qwen.py`.

| Seconds | silver | cat | black hair |
|---|---:|---:|---:|
| Pictures → smooth model (first run, loads the 2D models) | 34 | 35 | 36 |
| Block model | 50 | 15 | 50 |
| Start Qwen4 | 28 | 23 | 26 |
| Qwen4 checks and corrects | 98 | 44 | 176 |
| **All, with program start** | **213** | **119** | **290** |
| Qwen4's own score for the first block model | 6/10 | 7/10 | 7/10 |
| What Qwen4 changed | nothing | nothing | smoothing 1.2, clothes closer to the body |

**How to read the next table.** Each cell has three numbers: front / side / back. They say how much the model's silhouette
overlaps the drawing's: 1 is identical, .98 is about 98 %. Only the outline counts, not the face, hair or colours, so **a higher
number does not mean a better-looking model.**

| | silver | cat | black hair |
|---|---|---|---|
| Smooth model | .98 / .96 / .93 | .91 / .92 / .82 | .98 / .96 / .92 |
| Blocks | .97 / .90 / .94 | .90 / .68 / .84 | .94 / .90 / .90 |
| Blocks + Qwen4 | .97 / .90 / .94 | .90 / .68 / .84 | .94 / .90 / .90 |
| From parts (measured by hand, 3 to 4 s to build) | .86 / .86 / .84 | .89 / .62 / .82 | .92 / .90 / .90 |

![Black hair: smooth model, blocks, blocks after Qwen4](character-studio/docs/qwen_black_hair.jpg)

<details><summary>Silver and cat</summary>

![Silver](character-studio/docs/qwen_silver.jpg)
![Cat](character-studio/docs/qwen_cat.jpg)
</details>

**What this shows**

- **Qwen4's review did not visibly improve the result.** Twice it was undecided and changed nothing; once it changed two
  settings and the overlap stayed the same. It names real faults ("hair too bulky from the side"), but the settings it may
  change cannot fix them.
- **Outline overlap does not measure looks.** The parts characters score lower and look far better: the number knows nothing
  about faces, clean hair or line work.
- The automatic models are convincing from the front and weak at an angle: smeared colours on the sides, a second tail on
  the cat because the front and back drawings disagree, hands printed onto the shorts.

Raw numbers: [docs/results.json](character-studio/docs/results.json).

## Known limits

- Parts characters: faces follow the VRoid sample, so eyes and profile differ from the drawing; the sides show less detail
  than front and back; 350,000 to 450,000 triangles plus outlines; no skeleton, no VRM yet.
- Automatic: one picture cannot tell how deep a thing is or what its back looks like.

Next: automatic measuring, so that weaker models have less to guess → skeleton and VRM, fewer triangles.

## Files

In `character-studio/`:

| File | What it does |
|---|---|
| `install.py`, `download_models.py`, `engines.py` | setup, 2D models, the local AI |
| `server.py`, `web/` | the page and its server; `web/en.json` holds the English texts |
| `intake.py`, `sculpt.py`, `normals.py`, `body.py`, `figure.py` | pictures → smooth model |
| `blocks.py`, `surface.py`, `paint.py`, `review.py`, `render.py` | the block model and its review |
| `character.py`, `template_head.py`, `outfit.py`, `animal.py`, `parts.py`, `drawn.py` | characters from parts |
| `mcp_server.py`, `qwen_character.py` | the tools for other AIs, and Qwen4 using them |
| `engine.py`, `crates/sculta-image`, `crates/sculta-core` | the Rust side: solids, clay, simplification, patterns, baking, rendering |
| `bench_qwen.py`, `preview.py` | measurements and pictures |

More: [docs/how-it-works.md](character-studio/docs/how-it-works.md)

## Licences

Code: [GPL-3.0-or-later](LICENSE), like Sculta, whose core is included in `crates/sculta-core`. Models and weights are
downloaded, never included. **The automatic way uses a non-commercial model.** Everything in detail: [THIRD_PARTY.md](THIRD_PARTY.md).

| What | Licence |
|---|---|
| Body, face and hands: VRoid Studio sample "Sendagaya Shino" | CC0 (stated in the file) |
| Depth Anything V2 Large | **CC-BY-NC-4.0, non-commercial** |
| Lotus normal v1.1 | Apache-2.0 (from Stable Diffusion 2; its OpenRAIL++-M terms may also apply) |
| rembg `isnet-anime`, `isnet-general-use` | MIT / Apache-2.0 |
| Animagine XL 4.0, SDXL ControlNet depth, VAE (`--all` only) | Open RAIL++-M / Apache-2.0 / MIT |
| Qwen4 packs (optional) | Apache-2.0 |
| NVIDIA run-time libraries (fetched with Basalt or llama.cpp) | NVIDIA CUDA EULA |

The drawings in `characters/` were generated with Animagine XL 4.0 for this experiment; they show no existing character on purpose.
