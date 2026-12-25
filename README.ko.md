# Parts to Character

[English](README.md) · **한국어**

**3D 생성 AI 없이** 그림을 어디까지 3D 캐릭터로 만들 수 있는지 알아보는 실험입니다. 3D 형태는 모두 코드가 만들고, AI는 2D 그림을
보는 일과, 원할 때 부품과 수치를 고르는 일만 합니다.

Rust로 만든 CAD 엔진 [Sculta](https://github.com/wrong-nebula/sculta)에서 출발했으며, Sculta의 공식 프로젝트는 아닙니다. 자동 방식은
메시를 줄이고 검사하고 저장할 때 Sculta 핵심 엔진을 씁니다. 부품 조립 캐릭터와 MCP 도구는 거의 다 새로 만든 코드이고, 그중 Rust
부분이 Sculta의 기본 메시 자료형을 씁니다.

> **미리 알아 두세요**
> - **품질은 3D 모델링 전용 AI보다 떨어집니다.** 그림으로 가장 보기 좋은 모델을 얻는 것이 목적이라면 전용 AI를 쓰세요.
>   이 프로젝트는 코드와 언어 모델만으로 어디까지 되는지 보는 연구입니다. 대신 부품이 이름별로 나뉘어 있어 고칠 수 있습니다.
> - **부품 조립 캐릭터에는 성능 좋은 상용 모델(예: Claude)을 추천합니다.** [MCP 도구](#다른-ai에서-쓰기-mcp)로 연결합니다.
>   로컬 Qwen4로도 되지만 결과가 눈에 띄게 떨어졌습니다: [비교](#상용-모델과-로컬-모델-비교)

## Claude로 만든 결과

Claude가 그림을 보고 부품을 고르고 수치를 쟀으며, 모델은 이 저장소의 코드가 만들었습니다. 주황색 칸이 원본 그림이고, 나머지는 모두
3D 모델입니다.

**은발**

![은발 여자 캐릭터: 원본 그림과 3D 모델](character-studio/docs/claude_silver.jpg)

**고양이 수인**

![고양이 수인: 원본 그림과 3D 모델](character-studio/docs/claude_cat.jpg)

**흑발**

![흑발 여자 캐릭터: 원본 그림과 3D 모델](character-studio/docs/claude_black_hair.jpg)

**소년**

![소년: 원본 그림과 3D 모델](character-studio/docs/claude_boy.jpg)

*앞의 셋은 제작 코드를 함께 개선하면서 여러 번 고친 결과입니다. 소년은 완성된 도구로 세 번 수정해 만들었습니다. 같은 소년을 로컬
Qwen4로 만든 결과는 [비교](#상용-모델과-로컬-모델-비교)에 있습니다.*

## 만드는 방법 두 가지

| | 자동 | 부품 조립 |
|---|---|---|
| 넣는 것 | 아무 그림 (캐릭터, 동물, 물건) | 그림 **그리고** 수치를 적은 `character.json` |
| 직접 할 일 | 없음 | AI(또는 사람)가 도구로 수치를 재고 부품을 고름 |
| 결과 | 색이 입혀진 한 덩어리. 정면은 좋지만 얼굴이 뭉개지고 머리·옷이 나뉘지 않음 | 깔끔한 얼굴·머리·옷과 외곽선, 애니풍 명암 |
| LLM 필요 | 아니요 | 새 캐릭터에는 권장, 완성된 것을 다시 만들 때는 아니요 |
| 시작 | 웹 화면 | `python character.py silver` |

둘 사이를 잇는 것이 목표입니다. 이제 AI가 직접 수치를 재고 부품을 고를 수 있지만, 프로그램이 수치를 대신 재 주는 것은 **아직 되지 않습니다.**

## 설치

Python 3.11~3.13과 [Rust](https://rustup.rs)가 필요합니다.

```
git clone https://github.com/KUMAVINI/parts-to-character
cd parts-to-character/character-studio
python install.py            # 패키지, 2D 모델(약 6GB), Rust 엔진
python install.py --all      # 그림 생성 모델까지 (약 9GB 추가)
```

`start.bat`(Windows) 또는 `sh start.sh`(Linux, macOS)로 켜고 http://127.0.0.1:8770 을 엽니다. 화면 위쪽 버튼으로
한국어와 영어를 바꿀 수 있습니다. NVIDIA 그래픽카드가 있으면 쓰고, 없으면 CPU로 돌아가며 많이 느립니다.

**확인한 환경:** Windows 11 + RTX 5070(12GB)뿐입니다. Linux, macOS, AMD, Intel도 고려해 만들었지만 시험하지 못했습니다. 결과를 알려 주시면 도움이 됩니다.

## 사용법

**그림 → 3D.** 화면에 그림을 끌어다 놓습니다. 정면·측면·뒷면이 있으면(따로든 한 장이든) 훨씬 정확합니다. GLB, OBJ, STL, 3MF, STEP으로 저장합니다.

**부품으로 캐릭터 만들기.**

```
python character.py all --preview        # characters/* -> output/characters/*.glb 와 미리보기 그림
python character.py cat --detail 1       # 옷을 더 촘촘하게 (삼각형이 늘어남)
```

새 캐릭터는 AI에게 맡기거나(다음 항목), `characters/` 안의 폴더를 복사해 그림을 바꾸고 `character.json`을 직접 고치면 됩니다.
숫자는 모두 `front.png`의 픽셀입니다.

## 다른 AI에서 쓰기 (MCP)

`mcp_server.py`는 MCP를 지원하고 그림을 볼 수 있는 AI 프로그램에 캐릭터 제작 도구를 줍니다. AI가 그림과 모델을 나란히 보고,
수치를 고치고, 다시 봅니다. 서버를 직접 켜 둘 필요는 없습니다. AI 프로그램이 알아서 켜고 끕니다.

Claude Code:

```
claude mcp add --scope user parts-to-character -- C:/경로/parts-to-character/character-studio/.venv/Scripts/python.exe C:/경로/parts-to-character/character-studio/mcp_server.py
```

다른 프로그램(Cursor, Claude Desktop 등). Linux와 macOS에서는 Python 경로가 `.venv/bin/python`입니다.

```json
{"mcpServers": {"parts-to-character": {
  "command": "C:/경로/parts-to-character/character-studio/.venv/Scripts/python.exe",
  "args": ["C:/경로/parts-to-character/character-studio/mcp_server.py"]}}}
```

그다음 이렇게 부탁하면 됩니다: *"parts-to-character 도구로 front.png, side.png, back.png를 보고 hero라는 캐릭터를 만들어 줘."*

| 도구 | 하는 일 |
|---|---|
| `list` | 예제, 내 캐릭터, 형식 설명서 |
| `new` | 예제를 복사하고 내 그림을 넣음 |
| `look` | 그림과 모델을 눈금과 함께 나란히 보기 (각도와 부위 선택) |
| `colours` | 그림의 정확한 색과 가장자리 위치 |
| `read`, `edit`, `undo` | 수치와 부품 읽기·고치기·되돌리기. 만들어지지 않는 수정은 거절함 |
| `export` | GLB로 저장 |

캐릭터는 `output/my_characters`에 저장됩니다. 도구는 내 PC에서 돌지만 AI가 그림을 보기 때문에, 상용 모델을 쓰면 그림이 그 회사로
전송됩니다. 같은 도구를 로컬 모델로 쓰려면 이렇게 합니다.

```
python engines.py start
python qwen_character.py boy2 --example silver --front characters/boy/front.png --side characters/boy/side.png --back characters/boy/back.png
```

지울 때는 `claude mcp remove parts-to-character -s user`를 실행합니다.

*Windows의 Claude Code 2.1.357에서 연결과 `list`, `look`(사진 포함)이 되는 것을 확인했습니다. 나머지 도구는 프로토콜대로 대화하는
시험 스크립트로 확인했습니다. Cursor, Claude Desktop 등 다른 프로그램에서는 시험하지 않았습니다.*

## 로컬 AI: Qwen4 (선택)

자동 방식은 이것 없이 동작합니다. Qwen4가 하는 일은 두 가지입니다. 위의 도구로 캐릭터 만들기(`qwen_character.py`), 그리고
웹 화면에서 **블록 모델** 검수하기입니다. 검수에서는 정해진 설정만 바꿀 수 있습니다.

화면의 "로컬 AI"에서 엔진과 모델 크기를 고르거나, 터미널에서 실행합니다.

```
python engines.py status                 # 내 PC, 찾은 것, 추천
python engines.py install                # 추천 조합. 받을 파일과 크기를 보여 주고 물어봄
python engines.py install llama.cpp --pack UD-IQ2_M
python engines.py start                  # 끌 때는 stop
python engines.py use 폴더경로            # 이미 있는 엔진과 모델 쓰기
```

| 엔진 | 되는 곳 | 고를 수 있는 모델 |
|---|---|---|
| [Basalt](https://github.com/jesdga95/basalt) (MIT) | NVIDIA Blackwell(RTX 50)만, Windows·Linux | 그래픽 메모리 6·8·12·16·24GB용, 디스크 23~30GB |
| [Strata](https://github.com/Niko1221/Strata) (MIT) | NVIDIA, AMD, Intel, Apple | Compact·Balanced·Ultra, 디스크 28~47GB |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | 거의 모든 PC, CPU만 있어도 됨 | 디스크 21~35GB |

추천은 그래픽 메모리와 RAM을 보고 정합니다. 파일은 각 프로젝트의 공식 배포와 Hugging Face에서 받고 SHA-256으로 확인하며,
끊기면 이어서 받습니다. 모델은 내 PC에서만 돕니다. 이미지를 읽는 다른 OpenAI 호환 서버도 `QWEN_URL`, `QWEN_MODEL`로 쓸 수 있습니다.

*실제로 확인한 것: 이미 있던 Basalt 0.8.0과 모델로 시작, 질문, 정지. 다운로드 코드는 로컬 시험 서버로 확인했고, 각 엔진을
처음부터 끝까지 새로 설치해 보지는 않았습니다.*

## 상용 모델과 로컬 모델 비교

같은 그림, 같은 도구, 같은 출발점에서 시작했습니다. 예제에 있는 은발 여자 캐릭터를 그림 속 소년으로 바꾸는 일이고, 각 AI가 만족할
때까지 고쳤습니다. 각각 한 번씩 했습니다.

![위는 Qwen4, 아래는 Claude, 왼쪽은 원본 그림](character-studio/docs/qwen4_vs_claude.jpg)

*왼쪽: 원본 그림. 윗줄: Qwen4의 결과. 아랫줄: Claude의 결과.*

| | 고치기 전 예제 | Qwen4 (로컬) | Claude Opus 5.6 (상용) |
|---|---|---|---|
| 시간 | | 173초 (시작 28초 별도) | 176초 |
| 수정 횟수 | | 16번 | 3번 (한 번에 여러 곳) |
| 윤곽 겹침 (정면 / 측면 / 뒷면) | .82 / .83 / .81 | .83 / .84 / .82 | **.91 / .92 / .90** |
| 머리 | | 색은 맞지만 짧은 머리가 아니라 한 덩어리 단발 | 짧은 머리, 뾰족한 앞머리, 귀가 드러남 |
| 얼굴 | | 눈은 초록색이지만 간격이 너무 넓고, 피부는 하얀 그대로 | 눈, 눈썹, 피부색이 그림에 가까움 |
| 옷 | | 리본을 없애고 색을 맞춤. 옷깃, 그물무늬, 구두는 예제 그대로 | 옷깃, 벨트, 팔 보호대, 부츠를 새로 만듦 |

**상용 모델을 추천합니다.** Qwen4는 거절된 호출 없이 도구를 썼고 목표도 그럴듯하게 세웠지만, 정면만 봤고, 수정 16번 중 11번을
머리카락에 썼으며, 머리 윤곽은 한 번도 고치지 않았습니다. 대신 쓸 때마다 드는 비용이 없고 그림이 내 PC에만 남습니다.

**공정한 시험은 아닙니다.** Claude는 코드와 다른 예제를 미리 읽은 상태였고, Qwen4는 설명서만 받았습니다. Claude의 시간은 첫 도구 호출부터 마지막 호출까지입니다. 시험 뒤에 머리 윤곽을 먼저 재라는 조언을 설명서에
추가했습니다. Claude의 결과에도 흠이 있습니다. 옆머리에 줄무늬가 있고, 귀가 단순하고, 치맛단이 밋밋합니다.
3D 모델링 전용 AI는 여기서 직접 재 보지 않았습니다.

두 실행의 기록: [docs/results_tools.json](character-studio/docs/results_tools.json). Claude의 결과는 `characters/boy`에 있습니다.

## 측정: 자동 방식 + Qwen4 검수

정면·측면·뒷면 그림을 그대로 넣었습니다. RTX 5070 12GB, RAM 32GB, Windows 11, Basalt 0.8.0, Qwen4-35B-A3B의 커뮤니티 NVFP4
모델(32GB), 높이 512블록. 각각 한 번씩 쟀습니다. `python bench_qwen.py`로 다시 잴 수 있습니다.

| 걸린 시간(초) | 은발 | 고양이 | 흑발 |
|---|---:|---:|---:|
| 그림 → 매끈한 모델 (첫 실행, 2D 모델 읽기 포함) | 34 | 35 | 36 |
| 블록 모델 | 50 | 15 | 50 |
| Qwen4 시작 | 28 | 23 | 26 |
| Qwen4 검수와 수정 | 98 | 44 | 176 |
| **전체 (프로그램 시작 포함)** | **213** | **119** | **290** |
| 첫 블록 모델에 Qwen4가 준 점수 | 6/10 | 7/10 | 7/10 |
| Qwen4가 바꾼 것 | 없음 | 없음 | 표면 다듬기 1.2, 옷을 몸에 더 가깝게 |

**다음 표 읽는 법.** 한 칸의 숫자 세 개는 정면 / 측면 / 뒷면입니다. 모델의 윤곽이 그림의 윤곽과 얼마나 겹치는지를 나타내며, 1이면
똑같고 .98이면 약 98% 겹칩니다. 얼굴, 머리카락, 색은 보지 않으므로 **숫자가 높다고 더 보기 좋은 모델은 아닙니다.**

| | 은발 | 고양이 | 흑발 |
|---|---|---|---|
| 매끈한 모델 | .98 / .96 / .93 | .91 / .92 / .82 | .98 / .96 / .92 |
| 블록 | .97 / .90 / .94 | .90 / .68 / .84 | .94 / .90 / .90 |
| 블록 + Qwen4 | .97 / .90 / .94 | .90 / .68 / .84 | .94 / .90 / .90 |
| 부품 조립 (수치는 직접 정함, 만드는 데 3~4초) | .86 / .86 / .84 | .89 / .62 / .82 | .92 / .90 / .90 |

![흑발: 매끈한 모델, 블록, Qwen4 검수 뒤의 블록](character-studio/docs/qwen_black_hair.jpg)

<details><summary>은발과 고양이</summary>

![은발](character-studio/docs/qwen_silver.jpg)
![고양이](character-studio/docs/qwen_cat.jpg)
</details>

**알게 된 것**

- **Qwen4의 검수로 결과가 눈에 띄게 좋아지지 않았습니다.** 두 번은 확신하지 못해 아무것도 바꾸지 않았고, 한 번은 설정 두 개를
  바꿨지만 겹침은 그대로였습니다. "옆에서 머리가 너무 두껍다"처럼 문제는 맞게 짚는데, 바꿀 수 있는 설정으로는 고칠 수 없습니다.
- **윤곽 겹침은 보기 좋은 정도를 재지 못합니다.** 부품 조립은 점수가 더 낮지만 훨씬 보기 좋습니다. 이 숫자는 얼굴, 머리카락, 선을 모릅니다.
- 자동 모델은 정면은 그럴듯하지만 비스듬히 보면 약합니다. 옆면 색이 번지고, 고양이는 앞뒤 그림의 꼬리 위치가 달라 꼬리가 둘이 되고, 반바지에 손이 찍혔습니다.

원본 숫자: [docs/results.json](character-studio/docs/results.json)

## 알려진 한계

- 부품 조립: 얼굴이 VRoid 샘플을 따라가서 눈과 옆모습이 그림과 다릅니다. 옆면은 앞뒤보다 덜 자세합니다. 삼각형이 35만~45만 개에
  외곽선이 더 붙습니다. 뼈대와 VRM은 아직 없습니다.
- 자동: 그림 한 장으로는 두께와 뒷모습을 알 수 없습니다.

다음 순서: 자동 측정(약한 모델이 눈대중할 일을 줄임) → 뼈대와 VRM, 삼각형 줄이기.

## 파일

`character-studio/` 안에 있습니다.

| 파일 | 하는 일 |
|---|---|
| `install.py`, `download_models.py`, `engines.py` | 설치, 2D 모델, 로컬 AI |
| `server.py`, `web/` | 화면과 서버. 영어 문구는 `web/en.json` |
| `intake.py`, `sculpt.py`, `normals.py`, `body.py`, `figure.py` | 그림 → 매끈한 모델 |
| `blocks.py`, `surface.py`, `paint.py`, `review.py`, `render.py` | 블록 모델과 검수 |
| `character.py`, `template_head.py`, `outfit.py`, `animal.py`, `parts.py`, `drawn.py` | 부품 조립 캐릭터 |
| `mcp_server.py`, `qwen_character.py` | 다른 AI용 도구, 그 도구를 쓰는 Qwen4 |
| `engine.py`, `crates/sculta-image`, `crates/sculta-core` | Rust 부분: 입체, 찰흙, 단순화, 무늬, 텍스처, 렌더링 |
| `bench_qwen.py`, `preview.py` | 측정과 사진 |

자세한 원리(영어): [docs/how-it-works.md](character-studio/docs/how-it-works.md)

## 라이선스

코드는 Sculta와 같은 [GPL-3.0-or-later](LICENSE)이고, Sculta의 핵심 코드가 `crates/sculta-core`에 들어 있습니다. 모델과 가중치는 들어 있지
않고 설치할 때 받습니다. **자동 방식은 비상업용 모델을 씁니다.** 자세한 내용: [THIRD_PARTY.md](THIRD_PARTY.md#한국어-요약)

| 무엇 | 라이선스 |
|---|---|
| 몸·얼굴·손: VRoid Studio 샘플 "Sendagaya Shino" | CC0 (파일 안에 적혀 있음) |
| Depth Anything V2 Large | **CC-BY-NC-4.0, 상업적 사용 불가** |
| Lotus normal v1.1 | Apache-2.0 (Stable Diffusion 2 기반이라 OpenRAIL++-M 조건도 적용될 수 있음) |
| rembg `isnet-anime`, `isnet-general-use` | MIT / Apache-2.0 |
| Animagine XL 4.0, SDXL ControlNet depth, VAE (`--all`만) | Open RAIL++-M / Apache-2.0 / MIT |
| Qwen4 모델 (선택) | Apache-2.0 |
| NVIDIA 실행 라이브러리 (Basalt·llama.cpp와 함께 받음) | NVIDIA CUDA EULA |

`characters/`의 그림은 이 실험을 위해 Animagine XL 4.0으로 만들었고, 기존 캐릭터를 의도하지 않았습니다.
