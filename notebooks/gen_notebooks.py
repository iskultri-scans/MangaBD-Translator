#!/usr/bin/env python3
"""Generate two clean, CLI-only notebooks (Colab + Kaggle) for running the
ORIGINAL manga-image-translator in `local` mode (no web server)."""
import json, os
try:
    import nbformat
except Exception:
    nbformat = None

# Write next to this script (notebooks/) so the generator is reproducible
# from a fresh clone on any machine, not just the original device path.
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

GPU_CHECK = """\
# Step 0 — Confirm a GPU is attached BEFORE installing anything.
# Colab: Runtime -> Change runtime type -> T4 GPU (or better)
# Kaggle: Settings -> Accelerator -> GPU
!nvidia-smi
"""

REPO_SETUP = """\
# Step 1 — Repository setup (edit REPO_URL / REPO_BRANCH to point at your fork).
# Phase 0 uses the ORIGINAL upstream repo as the baseline.
import os, subprocess, sys

REPO_URL   = "https://github.com/iskultri-scans/MangaBD-Translator.git"  # <-- our repo
REPO_BRANCH = "main"                                                  # <-- change if needed

# Auto-detect Colab (/content) vs Kaggle (/kaggle/working) unless REPO_DIR was preset.
if "REPO_DIR" not in globals():
    REPO_DIR = "/kaggle/working/manga-image-translator" if os.path.isdir("/kaggle") \\
               else "/content/manga-image-translator"

if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    !git clone --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
else:
    print(f"Repo already present at {REPO_DIR} (skipping clone)")

os.chdir(REPO_DIR)  # every later `!` command runs from the repo root
print("cwd:", os.getcwd())
# Sanity: confirm we are in the right repo (same 4 checks used in the audit)
!git remote -v
!git rev-parse --show-toplevel
!git log -1 --oneline
"""

INSTALL = """\
# Step 2 — Install pinned dependencies from requirements.txt (cwd is already REPO_DIR).
# NOTE: requirements.txt pins torch==2.14.1 / torchvision==0.29.1. Transitive deps
# (manga-ocr, open_clip_torch, timm, kornia, accelerate, bitsandbytes, ...) can pull in a
# CPU-only torch. We verify + repair CUDA in the NEXT cell.
REQ = os.path.join(REPO_DIR, "requirements.txt")
print("Installing:", REQ)
!{sys.executable} -m pip install -r {REQ}
"""

CUDA_PROTECT = """\
# Step 3 — Verify CUDA AFTER installing requirements.txt, and repair it if a CPU-only
# torch was pulled in by a transitive dependency. We check in a FRESH interpreter so the
# result is never a stale module.
import shutil, subprocess, sys

def _cuda_ok():
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", "import torch;print(torch.cuda.is_available())"],
            text=True,
        )
        return out.strip() == "True"
    except Exception as e:
        print("cuda check failed:", e)
        return False

def _has_gpu():
    return shutil.which("nvidia-smi") is not None

def _detect_cuda_index():
    # Map the driver's reported CUDA version to an existing PyTorch wheel index.
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True)
        for line in out.splitlines():
            if "CUDA Version" in line:
                ver = line.split("CUDA Version:")[1].strip().split()[0]  # e.g. "12.4"
                major, minor = (int(x) for x in ver.split(".")[:2])
                if (major, minor) >= (12, 8): return "cu128"
                if (major, minor) >= (12, 6): return "cu126"
                if (major, minor) >= (12, 4): return "cu124"
                if (major, minor) >= (12, 1): return "cu121"
                return "cu121"
    except Exception as e:
        print("Could not parse nvidia-smi:", e)
    return "cu124"  # Colab T4 default

print("torch CUDA available after requirements install:", _cuda_ok())

if _cuda_ok():
    print("[ok] CUDA torch already active — nothing to do.")
elif not _has_gpu():
    print("[warn] No GPU detected (nvidia-smi missing). CUDA will stay unavailable; run will be CPU-only.")
else:
    idx = _detect_cuda_index()
    print(f"[fix] GPU present but torch is CPU-only -> force-reinstalling torch+torchvision from {idx}")
    # --no-deps keeps the repair from cascading into other packages; both packages come from
    # the SAME index so their versions stay matched.
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "torch", "torchvision",
        "--force-reinstall", "--no-deps",
        "--index-url", f"https://download.pytorch.org/whl/{idx}",
    ])
    print("[recheck] torch CUDA available now:", _cuda_ok())
"""

CUDA_FINAL = """\
# Step 4 — Final, clean CUDA confirmation (fresh import). This is the authoritative check.
import torch
print(f"PyTorch : {torch.__version__}")
print(f"CUDA    : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU     : {torch.cuda.get_device_name(0)}")
else:
    print("!! CUDA NOT available — make sure a GPU runtime is attached, then re-run Steps 3-4.")
"""

API_KEYS = """\
# Step 5 — (Optional) Translator API keys.
# NOT needed for the free/offline translators used by default (nllb, m2m100, mbart50, none).
# Set these BEFORE running the CLI: the repo reads them at import time, and os.environ is
# inherited by the `python -m manga_translator local` child process.
#
#   translator = "chatgpt"  ->  OPENAI_API_KEY   (OPENAI_MODEL is hardcoded in translators/keys.py)
#   translator = "gemini"   ->  GEMINI_API_KEY   (optional: GEMINI_MODEL)
#
# Both GPT translators use VALID_LANGUAGES as their language map, so target_lang = "BEN"
# works with them without any extra configuration.
import os

# --- chatgpt ---------------------------------------------------------------
# os.environ["OPENAI_API_KEY"] = "sk-..."

# --- gemini ----------------------------------------------------------------
# os.environ["GEMINI_API_KEY"] = "..."
# os.environ["GEMINI_MODEL"]   = "gemini-1.5-flash-002"   # optional override

# NOTE: deepl is deliberately not offered here — DeepL has no Bengali target language.
"""

# ---------------------------------------------------------------------------
# Colab-specific cells
# ---------------------------------------------------------------------------

COLAB_PATHS = """\
# Step 6 — Input / Output locations (Google Colab).
# (Optional) Mount Drive first if your pages live there and you want results to persist.
# from google.colab import drive
# drive.mount("/content/drive")

import os

INPUT_DIR  = "/content/mit_input"       # <-- put your English manga pages here
                                            # e.g. "/content/drive/MyDrive/manga_pages"
OUTPUT_DIR = "/content/mit_output"      # <-- translated images are written here
CONFIG_FILE = "/content/mit_baseline_config.json"  # generated in the config step

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("INPUT_DIR  :", INPUT_DIR)
print("OUTPUT_DIR :", OUTPUT_DIR)
print("CONFIG_FILE:", CONFIG_FILE)
"""

# ---------------------------------------------------------------------------
# Kaggle-specific cells
# ---------------------------------------------------------------------------

KAGGLE_PATHS = """\
# Step 6 — Input / Output locations (Kaggle).
# Kaggle paths:
#   /kaggle/input/  -> READ-ONLY. Your attached datasets appear here as
#                      /kaggle/input/<dataset-slug>/...
#   /kaggle/working/ -> READ-WRITE. Scratch space; saved when you "Save & Submit".
#
# To add input data:
#   (a) In the notebook editor click "Add Data" (the + in the left sidebar) and pick a
#       dataset -> it mounts under /kaggle/input/<slug>/, OR
#   (b) In the Kaggle UI: Datasets -> New Dataset -> upload your pages, then "Add Data"
#       to this notebook, OR
#   (c) Just drop files into /kaggle/working/mit_input below (ephemeral).
# Remember: Internet must be ON (Settings -> Internet) to clone the repo and pip install.

import os

# Point this at your attached dataset, e.g. "/kaggle/input/<your-dataset-slug>"
INPUT_DIR   = "/kaggle/working/mit_input"
OUTPUT_DIR  = "/kaggle/working/mit_output"
CONFIG_FILE = "/kaggle/working/mit_baseline_config.json"

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("INPUT_DIR  :", INPUT_DIR)
print("OUTPUT_DIR :", OUTPUT_DIR)
print("CONFIG_FILE:", CONFIG_FILE)
"""

SAMPLE = """\
# Step 7 — (Optional) Create a small sample input folder with 2-3 English test pages.
# These are SYNTHETIC black-on-white "bubble" pages so text detection has something to
# find without any licensing concerns. Replace them with your own pages any time.
import os
from PIL import Image, ImageDraw, ImageFont

def find_font():
    candidates = [
        os.path.join(REPO_DIR, "fonts", "anime_ace_3.ttf"),          # bundled comic font
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",       # Colab / Kaggle
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

FONT_PATH = find_font()
print("Font:", FONT_PATH)

pages = [
    ("sample_01.png", ["HELLO THERE!", "THIS IS A TEST", "OF THE PIPELINE."]),
    ("sample_02.png", ["GOOD MORNING.", "LET US TRANSLATE", "SOME MANGA TEXT."]),
    ("sample_03.png", ["WOW!", "ENGLISH PAGES IN,", "TARGET-LANG OUT."]),
]

for fname, lines in pages:
    img = Image.new("RGB", (900, 700), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT_PATH, 44) if FONT_PATH else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    y = 110
    for ln in lines:
        bbox = d.textbbox((0, 0), ln, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (900 - w) // 2
        d.rounded_rectangle([x - 28, y - 14, x + w + 28, y + h + 14],
                            radius=24, outline="black", width=4)
        d.text((x, y), ln, fill="black", font=font)
        y += h + 80
    img.save(os.path.join(INPUT_DIR, fname))

print(f"Wrote {len(pages)} sample pages -> {INPUT_DIR}")
# To use your own pages instead, just copy them into INPUT_DIR:
#   !cp /path/to/your/pages/*.png {INPUT_DIR}/
"""

CONFIG_STEP = """\
# Step 8 — Write the config file (translator / target_lang / ocr / detector / inpainter).
#
# IMPORTANT (verified against args.py): --translator, --target-lang, --source-lang, --ocr,
# --detector and --inpainter are NOT command-line flags in this repo. Passing them on the
# CLI fails with "unrecognized arguments". They are pydantic Config fields and must be set
# in a JSON/TOML file passed with  --config-file  (mode/local.py -> Config(**dict)).
# Source language is auto-detected; there is no source_lang setting.
import json

TRANSLATOR = "nllb"        # FREE & offline. Also: m2m100, sugoi, none (see list below)
TARGET_LANG = "BEN"        # Bengali. Any code in VALID_LANGUAGES:
                           # BEN CHS CHT CSY NLD ENG FRA DEU HUN ITA JPN KOR POL PTB ROM
                           # RUS ESP TRK UKR VIN ARA CNR SRP HRV THA IND FIL
OCR = "48px"               # 32px | 48px | 48px_ctc | mocr   (source pages are English)
DETECTOR = "default"       # default | dbconvnext | ctd | craft | paddle | none
INPAINTER = "lama_large"   # default | lama_large | lama_mpe | sd | none | original

# --- Translator choices -----------------------------------------------------
#   "none"     free, offline. Returns EMPTY text -> inpaint-only smoke test (no rendered text).
#   "nllb"     free, offline, downloads facebook/nllb-200-distilled-600M.
#              Supports BEN as "ben_Beng".  <-- DEFAULT
#   "m2m100"   free, offline (ctranslate2). Supports BEN as "__bn__".
#   "mbart50"  free, offline. Supports BEN as "bn_IN".
#   "sugoi"    free, offline, JPN-oriented (no BEN -> not usable for this baseline).
#   "chatgpt"  needs OPENAI_API_KEY     -> uncomment the API-key cell above
#   "gemini"   needs GEMINI_API_KEY     -> uncomment the API-key cell above
#              Both GPT translators inherit VALID_LANGUAGES, so BEN works out of the box.
# ---------------------------------------------------------------------------

config = {
    "translator": {"translator": TRANSLATOR, "target_lang": TARGET_LANG},
    "ocr":        {"ocr": OCR},
    "detector":   {"detector": DETECTOR},
    "inpainter":  {"inpainter": INPAINTER},
}
with open(CONFIG_FILE, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print("Wrote config ->", CONFIG_FILE)
print(json.dumps(config, indent=2))
"""

RUN_CLI = """\
# Step 9 — Run the ORIGINAL translator in `local` (batch) mode. NO web server, NO gradio,
# NO ngrok/localtunnel. Everything below is plain `python -m manga_translator local`.
import os, sys

os.chdir(REPO_DIR)  # `python -m manga_translator` must run from the repo root
assert os.path.isdir(INPUT_DIR), f"INPUT_DIR does not exist: {INPUT_DIR}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# The exact command (verified against args.py: -i/-o/--config-file/--overwrite are `local`
# flags; --use-gpu/-v are global flags and are accepted after the subcommand too):
CMD = (
    f"{sys.executable} -m manga_translator local "
    f"-i {INPUT_DIR} -o {OUTPUT_DIR} "
    f"--config-file {CONFIG_FILE} "
    f"--overwrite --use-gpu -v"
)
print("Command:\\n ", CMD, "\\n")

# Run it (output streams live; --overwrite lets you re-run the cell).
!{CMD}
"""

INSPECT = """\
# Step 10 — Visual inspection: show original vs translated side by side, in-notebook.
import os, glob
import matplotlib.pyplot as plt
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")

orig = sorted(p for p in glob.glob(os.path.join(INPUT_DIR, "*")) if p.lower().endswith(IMG_EXT))
# Output may be nested (batch mode preserves subfolders) -> search recursively.
trans = sorted(p for p in glob.glob(os.path.join(OUTPUT_DIR, "**", "*"), recursive=True)
               if p.lower().endswith(IMG_EXT))

print(f"originals: {len(orig)}   translated: {len(trans)}")
if not trans:
    print("No translated images found. Check the CLI output above for errors,")
    print("and make sure OUTPUT_DIR is correct.")

def stem(p): return os.path.splitext(os.path.basename(p))[0]

for o in orig:
    t = next((x for x in trans if stem(x) == stem(o)), None)
    if t is None:
        continue
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    ax[0].imshow(Image.open(o)); ax[0].set_title(f"Original  ·  {stem(o)}"); ax[0].axis("off")
    ax[1].imshow(Image.open(t)); ax[1].set_title("Translated");               ax[1].axis("off")
    plt.tight_layout(); plt.show()
"""

PHASE2_MD = """\
## 7 · Zero-API copy-paste translation (Phase 2)

A **human-in-the-loop** pipeline that never calls a translation API:

| Step | What happens | Cost |
|---|---|---|
| **11 · Extract** | detect → OCR → inpaint → write `<page>.mtcache.pkl` + `<page>.manual.txt`, **skip rendering** | one heavy pass |
| **12 · Paste** | you fill in the Bengali after each `->` (file editor, upload, or paste box) | free |
| **12b · Coverage** | parser reports what is translated / still empty / unparsed | instant |
| **13 · Render** | load the cache + your text → render only. **No detection, OCR, translation or inpainting.** | seconds per page |
| **14 · Export** | zip the rendered pages (+ side-by-side preview) | instant |

`--save-cache`, `--load-cache` and `--paste-text` are new `local` flags from Phase 2.
**When none of them are passed the pipeline is byte-for-byte the same as before.**

> **Two modes:**
> - `TRANSLATOR = "nllb"` (default in Step 8) → extraction **pre-fills Bengali**, you only correct it.
> - `TRANSLATOR = "none"` → the payload is **empty**, so you translate purely by hand. Re-run Step 8 first.
"""

EXTRACT = """\
# Step 11 — EXTRACT (Phase 2): detect + OCR + inpaint, then STOP before rendering.
#
# --save-cache writes two files next to each output image in OUTPUT_DIR:
#     <page>.mtcache.pkl   pickled render payload (geometry + inpainted image)
#     <page>.manual.txt    the fill-in translation payload you edit in Step 12
# and skips rendering entirely, so no font/layout work happens yet.
import glob, os, sys

os.chdir(REPO_DIR)
assert os.path.isdir(INPUT_DIR), f"INPUT_DIR does not exist: {INPUT_DIR}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXTRACT_CMD = (
    f"{sys.executable} -m manga_translator local "
    f"-i {INPUT_DIR} -o {OUTPUT_DIR} "
    f"--config-file {CONFIG_FILE} "
    f"--overwrite --save-cache --use-gpu -v"
)
print("Command:\\n ", EXTRACT_CMD, "\\n")
!{EXTRACT_CMD}

CACHES   = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.mtcache.pkl")))
PAYLOADS = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.manual.txt")))
print(f"\\n{len(CACHES)} render cache(s), {len(PAYLOADS)} payload(s):")
for p in PAYLOADS:
    print("  ", p)
if not PAYLOADS:
    print("Nothing was extracted. Check the CLI output above for errors.")
"""

PASTE = """\
# Step 12 — PASTE your Bengali translations into OUTPUT_DIR/<page>.manual.txt
#
# Any route below ends in the same file:
#   A. Edit the .txt directly  (Colab: Files panel on the left / Kaggle: right pane)
#   B. Download -> edit in any editor -> re-upload (Colab only, next cell)
#   C. Quick single-page box (ipywidgets)
#
# Keep the  [001.jpg:1]  tag and the  ->  arrow; only replace what is AFTER the arrow.
# Leave the translation empty to leave that region untouched.
import glob, os

PAYLOADS = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.manual.txt")))
assert PAYLOADS, "No payload found in OUTPUT_DIR - run Step 11 first."
print(f"{len(PAYLOADS)} payload(s):")
for p in PAYLOADS:
    print("  ", p)

print("\\n" + "=" * 72)
print(open(PAYLOADS[0], encoding="utf-8").read())
print("=" * 72)

# --- Route B: Colab download / re-upload -----------------------------------
try:
    import google.colab.files  # noqa: F401
    print("\\nColab: Files panel -> right-click the .txt -> Download, edit it,")
    print("then run the next cell to upload it back.")
except Exception:
    print("\\nNot Colab: edit the .txt files in the file browser, or use the box below.")

# --- Route C: quick paste box ----------------------------------------------
try:
    import ipywidgets as widgets
    from IPython.display import display

    _page = widgets.Dropdown(options=[os.path.basename(p) for p in PAYLOADS], description="page:")
    _box = widgets.Textarea(
        value="",
        placeholder="[001.jpg:1] HELLO THERE -> \\u09b9\\u09be\\u09b2\\u09cb \\u099c\\u09be\\u09a8\\u09c1\\u09a8",
        layout=widgets.Layout(width="95%", height="260px"),
    )
    _out  = widgets.Output()
    _btn  = widgets.Button(description="\\u2705 Write this page", button_style="success")

    def _write(_):
        if not _box.value.strip():
            with _out:
                print("nothing pasted yet")
            return
        path = os.path.join(OUTPUT_DIR, _page.value)
        with open(path, "w", encoding="utf-8") as f:
            f.write(_box.value)
        with _out:
            print("wrote", path)

    _btn.on_click(_write)
    display(widgets.VBox([_page, _box, _btn, _out]))
except Exception as e:
    print(f"\\n[widgets unavailable: {e}] - edit the .txt files directly instead.")
"""

UPLOAD = """\
# Step 12 (route B) — Re-upload a payload you edited outside the notebook (Colab).
# Skip this cell if you edited the .txt in the file browser or used the paste box.
import glob, os

try:
    import google.colab.files as colab_files

    uploaded = colab_files.upload()          # {filename: bytes}
    for name, data in uploaded.items():
        dest = os.path.join(OUTPUT_DIR, os.path.basename(name))
        with open(dest, "wb") as f:
            f.write(data)
        print(f"wrote {dest} ({len(data)} bytes)")
except Exception as e:
    print(f"[not available here: {e}] - edit OUTPUT_DIR/*.manual.txt in the file browser instead.")
"""

COVERAGE = """\
# Step 12b — COVERAGE CHECK: what the parser actually understood of your paste.
# Loads manga_translator/text_io.py straight from disk, so no torch/cv2 needed.
import glob, importlib.util, os

_spec = importlib.util.spec_from_file_location(
    "mit_text_io", os.path.join(REPO_DIR, "manga_translator", "text_io.py"))
text_io = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(text_io)

payloads = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.manual.txt")))
assert payloads, "No payload found - run Step 11 first."

print(f"{'page':<32} {'translated':>10} {'empty':>6} {'skipped':>8} {'unparsed':>9}")
print("-" * 70)
total = 0
for p in payloads:
    parsed = text_io.parse_payload(text_io.read_payload(p))
    applied = sum(1 for k in parsed.translations if k != text_io.SENTINEL_KEY)
    total += applied
    print(f"{os.path.basename(p):<32} {applied:>10} {len(parsed.empty):>6} "
          f"{len(parsed.skipped):>8} {len(parsed.unparsed):>9}")
print("-" * 70)
print(f"{'TOTAL translated regions':<32} {total:>10}")

if any(text_io.parse_payload(text_io.read_payload(p)).unparsed for p in payloads):
    print("\\nUnparsed lines (they will be IGNORED):")
    for p in payloads:
        for line in text_io.parse_payload(text_io.read_payload(p)).unparsed:
            print("   ", os.path.basename(p), "->", line)

print("\\nRegion-level coverage (which regions still render blank) is printed by Step 13.")
"""

RENDER_ONLY = """\
# Step 13 — FAST RENDER-ONLY pass (Phase 2).
#
# --load-cache <dir> --paste-text <dir> restores every page's saved payload and jumps
# straight to rendering: detection, OCR, textline merging, translation and inpainting
# are ALL skipped, and no model weights are even loaded.
import glob, os, sys, time

os.chdir(REPO_DIR)
CACHES = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.mtcache.pkl")))
assert CACHES, "No render cache found - run Step 11 first. Rendered pages with no text are skipped."

RENDER_DIR = os.path.join(OUTPUT_DIR, "rendered")
os.makedirs(RENDER_DIR, exist_ok=True)

RENDER_CMD = (
    f"{sys.executable} -m manga_translator local "
    f"-i {INPUT_DIR} -o {RENDER_DIR} "
    f"--config-file {CONFIG_FILE} "
    f"--load-cache {OUTPUT_DIR} --paste-text {OUTPUT_DIR} "
    f"--overwrite --use-gpu -v"
)
print("Command:\\n ", RENDER_CMD, "\\n")

_t0 = time.time()
!{RENDER_CMD}
print(f"\\nrender-only pass: {time.time() - _t0:.1f}s for {len(CACHES)} cached page(s)")
"""

EXPORT_ZIP = """\
# Step 14 — EXPORT: zip the rendered pages + payloads, and preview side by side.
import glob, os, time, zipfile
import matplotlib.pyplot as plt
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
RENDER_DIR = os.path.join(OUTPUT_DIR, "rendered")

pages = sorted(p for p in glob.glob(os.path.join(RENDER_DIR, "*")) if p.lower().endswith(IMG_EXT))
assert pages, f"No rendered images in {RENDER_DIR} - run Step 13 first."

STAMP   = time.strftime("%Y%m%d-%H%M%S")
ZIP_PATH = os.path.join(OUTPUT_DIR, f"MangaBD-{STAMP}.zip")
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in pages:
        zf.write(p, arcname=os.path.relpath(p, RENDER_DIR))
    for extra in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.manual.txt"))):
        zf.write(extra, arcname=os.path.basename(extra))
print(f"wrote {ZIP_PATH}  ({os.path.getsize(ZIP_PATH) / 1e6:.1f} MB, {len(pages)} pages)")

# --- side-by-side preview ---------------------------------------------------
src_by_stem = {os.path.splitext(os.path.basename(p))[0]: p
               for p in glob.glob(os.path.join(INPUT_DIR, "*")) if p.lower().endswith(IMG_EXT)}

for out_p in pages:
    stem = os.path.splitext(os.path.basename(out_p))[0]
    src = src_by_stem.get(stem)
    if src is None:
        continue
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    ax[0].imshow(Image.open(src));   ax[0].set_title(f"Original - {stem}"); ax[0].axis("off")
    ax[1].imshow(Image.open(out_p)); ax[1].set_title("Bengali (rendered)");  ax[1].axis("off")
    plt.tight_layout(); plt.show()

# --- download (Colab one-tap; Kaggle: grab it from the file browser) --------
try:
    import google.colab.files as colab_files
    colab_files.download(ZIP_PATH)
except Exception:
    print("Download:", ZIP_PATH)
"""

VERIFIED_FLAGS_MD = """\
### Verified CLI flags (from `manga_translator/args.py`)

**Global** (accepted before *or* after `local`): `-v/--verbose`, `--attempts`, `--ignore-errors`,
`--model-dir`, `--use-gpu` | `--use-gpu-limited` (mutually exclusive), `--font-path`,
`--pre-dict`, `--post-dict`, `--kernel-size`, `--context-size`, `--batch-size`,
`--batch-concurrent`, `--disable-memory-optimization`.

**`local` subcommand**: `-i/--input` (required, must exist), `-o/--dest`, `-f/--format`
(`png|webp|jpg|jpeg|xcf|psd|pdf`), `--overwrite`, `--skip-no-text`, `--use-mtpe`,
`--save-text` | `--load-text` | `--save-text-file`, `--prep-manual`, `--save-quality`,
`--config-file`.

**Phase 2 (zero-API copy/paste workflow)**:
- `--save-cache` — extraction: after inpainting, write `<output>.mtcache.pkl` +
  `<output>.manual.txt` and **skip rendering**. Mutually exclusive with `--load-cache`.
- `--load-cache <path-or-dir>` — render-only: replay a saved payload and skip
  detection, OCR, textline merging, translation and inpainting (no models are loaded).
  A **directory** resolves `<output>.mtcache.pkl` per page.
- `--paste-text <path-or-dir>` — the filled-in `.manual.txt` applied before rendering;
  the coverage report is printed. Requires `--load-cache`.
- Requires `--batch-size 1` (the default).

> **Known upstream quirks (left untouched):**
> - `--save-text-file <path>` accepts a path but **ignores it** — the real path variable
>   is `text_output_file`, which is not a CLI arg.
> - `--prep-manual` forces `translator = none` and returns **before** `--load-text` is read,
>   so `--prep-manual --load-text` silently does nothing.
> - `--save-text` writes JSON while `--prep-manual`/`--save-text-file` write a
>   human-readable format; `--load-text` only reads the JSON one.

> **Not CLI flags** (verified: rejected with `unrecognized arguments`):
> `--translator`, `--target-lang`, `--source-lang`, `--ocr`, `--detector`, `--inpainter`.
> Set them in a JSON/TOML config file and pass it with `--config-file`.
"""


# ---------------------------------------------------------------------------
# Assemble notebooks
# ---------------------------------------------------------------------------

def build(platform):
    if platform == "colab":
        paths_cell = code(COLAB_PATHS)
        paths_md = md(
            "## Input / Output\n"
            "Set `INPUT_DIR` (your English manga pages) and `OUTPUT_DIR` (where translated "
            "images go). Optionally mount Google Drive first to read pages from / persist results."
        )
        setup_md = md(
            "## 1 · Environment & repository\n"
            "Check the GPU, clone the repo, install `requirements.txt`, and guard against a "
            "CPU-only PyTorch being pulled in by transitive dependencies."
        )
        kaggle_note = None
        meta = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"name": "custom_colab_cli.ipynb", "provenance": []},
        }
        title = "# Manga Image Translator — Google Colab (CLI-only)"
        intro = (
            "Run the **original** `manga-image-translator` end-to-end on **Google Colab** using "
            "only the `local` batch CLI.\n\n"
            "**No web server** — no `server/main.py`, no `--mode web`, no Gradio, no ngrok/localtunnel.\n\n"
            "⚠️ Select a GPU first: **Runtime → Change runtime type → T4 GPU** (or better).\n\n"
            "> Baseline: the default config translates **English → Bengali (`BEN`)** with the free, "
            "offline `nllb` translator. Source pages are English, so OCR stays on `48px`.\n\n"
            "Phase 1 added `BEN` language plumbing and HarfBuzz (`khatt`) rendering, so Bengali "
            "conjuncts (যুক্তাক্ষর) and vowel signs (কার/ফলা) shape correctly.\n\n"
            "**Phase 2 (Steps 11–14)** adds a zero-API, human-in-the-loop copy/paste workflow: "
            "extract once, paste your Bengali by hand, then re-render in seconds."
        )
    else:  # kaggle
        paths_cell = code(KAGGLE_PATHS)
        paths_md = md(
            "## Input / Output (Kaggle)\n"
            "`/kaggle/input/` is **read-only** (attached datasets); `/kaggle/working/` is "
            "**read-write** scratch. Point `INPUT_DIR` at an attached dataset, or drop files into "
            "`/kaggle/working/mit_input`.\n\n"
            "**Add data:** notebook sidebar **Add Data** → pick a dataset (mounts at "
            "`/kaggle/input/<slug>/`), or upload via **Datasets → New Dataset**.\n\n"
            "**Enable:** *Settings → Internet* (clone + pip) and *Settings → Accelerator → GPU*."
        )
        setup_md = md(
            "## 1 · Environment & repository\n"
            "Check the GPU, clone the repo into `/kaggle/working`, install `requirements.txt`, and "
            "guard against a CPU-only PyTorch being pulled in by transitive dependencies.\n\n"
            "> Requires **Internet ON** (Settings → Internet)."
        )
        kaggle_note = md(
            "### Kaggle notes\n"
            "- Kernel must have **Internet** enabled to `git clone` and `pip install`.\n"
            "- Choose a **GPU** accelerator (Settings → Accelerator → GPU).\n"
            "- `/kaggle/working/` is wiped when the kernel restarts — Save & Submit to keep outputs.\n"
            "- To use your own pages: **Add Data** and set `INPUT_DIR` to `/kaggle/input/<slug>/...`."
        )
        meta = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "GPU",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        }
        title = "# Manga Image Translator — Kaggle (CLI-only)"
        intro = (
            "Run the **original** `manga-image-translator` end-to-end on **Kaggle** using only the "
            "`local` batch CLI.\n\n"
            "**No web server** — no `server/main.py`, no `--mode web`, no Gradio, no ngrok.\n\n"
            "⚠️ Enable **Internet** (Settings → Internet) and a **GPU** (Settings → Accelerator → GPU).\n\n"
            "> Baseline: the default config translates **English → Bengali (`BEN`)** with the free, "
            "offline `nllb` translator. Source pages are English, so OCR stays on `48px`.\n\n"
            "Phase 1 added `BEN` language plumbing and HarfBuzz (`khatt`) rendering, so Bengali "
            "conjuncts (যুক্তাক্ষর) and vowel signs (কার/ফলা) shape correctly.\n\n"
            "**Phase 2 (Steps 11–14)** adds a zero-API, human-in-the-loop copy/paste workflow: "
            "extract once, paste your Bengali by hand, then re-render in seconds."
        )

    cells = [
        md(title + "\n\n" + intro),
        md("## 0 · GPU check"),
        code(GPU_CHECK),
        setup_md,
        code(REPO_SETUP),
        code(INSTALL),
        code(CUDA_PROTECT),
        code(CUDA_FINAL),
    ]
    if kaggle_note:
        cells.append(kaggle_note)
    cells += [
        md("## 2 · (Optional) Translator API keys"),
        code(API_KEYS),
        paths_md,
        paths_cell,
        md("## 3 · (Optional) Sample English input pages"),
        code(SAMPLE),
        md("## 4 · Config file (translator / target language / OCR)\n\n"
           "These are **not** CLI flags — they go in a JSON file passed with `--config-file`."),
        code(CONFIG_STEP),
        md("## 5 · Run the CLI (`local` mode, no web server)"),
        code(RUN_CLI),
        md("## 6 · Visual inspection (original vs translated)"),
        code(INSPECT),
        md(PHASE2_MD),
        code(EXTRACT),
        md("### 12 · Paste your Bengali\n\n"
           "Fill in everything **after** each `->`. Keep the `[page:N]` tag and the arrow. "
           "Leave a translation blank to leave that region untouched. Any of the three "
           "routes below writes to the same `OUTPUT_DIR/*.manual.txt` file."),
        code(PASTE),
        code(UPLOAD),
        md("### 12b · Coverage check\n\n"
           "Confirms what the parser understood of your paste — translated, still empty, "
           "skipped OCR failures, and any lines it could not parse (those are ignored)."),
        code(COVERAGE),
        md("### 13 · Render-only pass\n\n"
           "`--load-cache` + `--paste-text` replay the saved payload: **no detection, no OCR, "
           "no translation, no inpainting, no model weights loaded.** Seconds per page. "
           "The region-level coverage report (which regions still render blank) is printed here."),
        code(RENDER_ONLY),
        md("### 14 · Export\n\n"
           "Zips the rendered pages plus the `.manual.txt` payloads, previews original vs "
           "Bengali side by side, and offers a one-tap download on Colab."),
        code(EXPORT_ZIP),
        md("## Appendix · Verified CLI flags"),
        md(VERIFIED_FLAGS_MD),
    ]

    return {
        "cells": cells,
        "metadata": meta,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for platform, name in (("colab", "custom_colab_cli.ipynb"),
                           ("kaggle", "custom_kaggle_cli.ipynb")):
        nb = build(platform)
        path = os.path.join(OUT_DIR, name)
        # validate with nbformat if available, else just dump JSON
        if nbformat is not None:
            try:
                nbformat.validate(nb)
                print(f"[nbformat OK] {path}")
            except Exception as e:
                print(f"[nbformat note] {path}: {e}")
        else:
            print(f"[nbformat skipped - not installed] {path}")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
