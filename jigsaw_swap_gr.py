"""Swap-style jigsaw: load an image, cut it into a grid, shuffle, then
click one piece and then a destination to swap them.

The board is built from real HTML elements (one per piece) so that a click
always maps exactly to the piece under the cursor."""

import itertools
import random
import tempfile
from pathlib import Path

# Suppress Starlette deprecation warnings for Gradio routes, which are triggered by deprecated HTTP status codes
import warnings
from starlette.exceptions import StarletteDeprecationWarning

warnings.filterwarnings(
    "ignore",
    message=r"'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated\.",
    category=StarletteDeprecationWarning,
    module=r"gradio\.routes",
)

import gradio as gr
from PIL import Image, ImageOps

# Largest board shown at 100% on a 4K screen, leaving room for the browser chrome and controls
MAX_W = 3600
MAX_H = 1400

TMP_DIR = Path(tempfile.mkdtemp(prefix="jigsaw_"))
_counter = itertools.count()

HEAD = """
<style>
#click_box { display: none !important; }
.jg-board { display: grid; user-select: none; background: #111; margin: 0 auto; }
.jg-slot { position: relative; }
.jg-travel { z-index: 4; animation: jg-travel 0.25s linear; }
.jg-moving { animation: jg-block-clicks 0.25s; }
.jg-cell { box-sizing: border-box; cursor: pointer; position: relative;
           width: 100%; height: 100%; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.55); }
.jg-cell.jg-ok { box-shadow: none; }
.jg-pick .jg-cell { cursor: crosshair; }
.jg-cell:hover { outline: 3px solid #4da3ff; outline-offset: -3px; z-index: 2; }
.jg-pick .jg-cell:hover { outline: 4px solid #ff9f1a; outline-offset: -4px; }
.jg-sel { outline: 5px solid #ffd400 !important; outline-offset: -5px; z-index: 3;
          animation: jg-pulse 0.9s ease-in-out infinite; }
.jg-new { animation: jg-flash 0.4s ease-out 0.25s 1; z-index: 4; }
.jg-moved { animation: jg-moved 0.5s ease-out 0.25s 1; }
@keyframes jg-travel { from { transform: translate(var(--jg-dx), var(--jg-dy)); }
                       to { transform: translate(0, 0); } }
@keyframes jg-block-clicks { from, to { pointer-events: none; } }
@keyframes jg-pulse { 0%,100% { filter: brightness(1.0); } 50% { filter: brightness(1.5); } }
@keyframes jg-flash {
  0% { box-shadow: inset 0 0 0 40px rgba(0,255,0,0.9); transform: scale(1.25); }
  100% { box-shadow: inset 0 0 0 0 rgba(0,255,0,0); transform: scale(1); } }
@keyframes jg-moved {
  0% { box-shadow: inset 0 0 0 40px rgba(77,163,255,0.8); }
  100% { box-shadow: inset 0 0 0 1px rgba(0,0,0,0.55); } }
.jg-banner { font-size: 28px; font-weight: 700; padding: 14px 22px; border-radius: 10px;
             color: #fff !important; margin-bottom: 6px; }
.jg-banner * { color: #fff !important; }
.jg-b1 { background: #1f6fd1; }
.jg-b2 { background: #d97a00; }
.jg-b3 { background: #0a8f2e; }
.jg-b0 { background: #555; }
.jg-sub { font-size: 20px; font-weight: 400; margin-top: 4px; }
.jg-bar { height: 12px; background: rgba(255,255,255,0.3); border-radius: 6px; margin-top: 8px; }
.jg-bar > div { height: 100%; background: #00e600; border-radius: 6px; }
</style>
<script>
let jgCount = 0;
function jigsawClick(slot) {
  const box = document.querySelector('#click_box textarea, #click_box input');
  if (!box) return;
  jgCount += 1;
  const proto = box.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, 'value').set.call(box, slot + ':' + jgCount);
  box.dispatchEvent(new Event('input', { bubbles: true }));
}
</script>
"""


def prepare_image(img, grid):
    """Fit the image and its border within the board, with sides divisible by grid."""
    img = img.convert("RGB")
    scale = min(1.0, (MAX_W - 8) / img.width, (MAX_H - 8) / img.height)
    min_side = ((9 + grid - 1) // grid) * grid
    w = max(min_side, int(img.width * scale + 8) // grid * grid)
    h = max(min_side, int(img.height * scale + 8) // grid * grid)
    img = img.resize((w - 8, h - 8), Image.LANCZOS)
    return ImageOps.expand(img, border=4, fill="white")


def correct_count(perm):
    return sum(1 for s, p in enumerate(perm) if s == p)


def render_board(state):
    """perm[slot] = index of the piece currently in that slot."""
    w, h = state["size"]
    grid = state["grid"]
    pw, ph = w // grid, h // grid
    perm, sel = state["perm"], state["sel"]
    new, moved = state["new"], state["moved"]
    cells = []
    for slot, piece in enumerate(perm):
        px, py = (piece % grid) * pw, (piece // grid) * ph
        slot_cls, slot_style = "jg-slot", ""
        if slot in moved:
            origin = next(other for other in moved if other != slot)
            dx = (origin % grid - slot % grid) * pw
            dy = (origin // grid - slot // grid) * ph
            slot_cls += " jg-travel"
            slot_style = f"--jg-dx:{dx}px;--jg-dy:{dy}px;"
        cls = ["jg-cell"]
        style = ""
        if piece == slot:
            cls.append("jg-ok")
            row, col = divmod(slot, grid)
            edges = []
            for dr, dc, dx, dy in ((-1, 0, 0, 3), (1, 0, 0, -3), (0, -1, 3, 0), (0, 1, -3, 0)):
                r2, c2 = row + dr, col + dc
                if not (0 <= r2 < grid and 0 <= c2 < grid) or perm[r2 * grid + c2] != r2 * grid + c2:
                    edges.append(f"inset {dx}px {dy}px 0 #00e600")
            if edges:
                style = "box-shadow:" + ",".join(edges) + ";"
        if slot == sel:
            cls.append("jg-sel")
        if slot in new:
            cls.append("jg-new")
        elif slot in moved:
            cls.append("jg-moved")
        cells.append(
            f'<div class="{slot_cls}" style="{slot_style}">'
            f'<div class="{" ".join(cls)}" onclick="jigsawClick({slot})" '
            f'style="{style}background-image:url(\'{state["url"]}\');'
            f'background-size:{w}px {h}px;background-position:-{px}px -{py}px;"></div></div>'
        )
    mode = "jg-pick" if sel is not None else "jg-moving" if moved else ""
    return (
        f'<div class="jg-board {mode}" style="width:{w}px;height:{h}px;'
        f'grid-template-columns:repeat({grid},{pw}px);grid-template-rows:repeat({grid},{ph}px);">'
        + "".join(cells)
        + "</div>"
    )


def render_banner(state, message=""):
    if state is None:
        return '<div class="jg-banner jg-b0">Load an image and press Shuffle and start.</div>'
    grid = state["grid"]
    total = grid * grid
    n = correct_count(state["perm"])
    pct = 100 * n / total
    bar = f'<div class="jg-bar"><div style="width:{pct:.1f}%"></div></div>'
    count = f"Pieces in correct place: {n} of {total}"
    if n == total:
        head, cls = f"Puzzle solved. All {total} pieces are in place.", "jg-b3"
    elif state["sel"] is None:
        head, cls = "STEP 1 of 2: Click the piece you want to move.", "jg-b1"
    else:
        row, col = divmod(state["sel"], grid)
        head = (f"STEP 2 of 2: Piece at row {row + 1}, column {col + 1} is selected (yellow). "
                "Click where it should go, or click it again to cancel.")
        cls = "jg-b2"
    sub = f'<div class="jg-sub">{message + "  |  " if message else ""}{count}</div>'
    return f'<div class="jg-banner {cls}">{head}{sub}{bar}</div>'


def new_game(file, grid):
    if file is None:
        return None, "", render_banner(None), None
    grid = int(grid)
    with Image.open(file) as original:
        img = prepare_image(original, grid)
    path = TMP_DIR / f"board_{next(_counter)}.png"
    img.save(path)
    perm = list(range(grid * grid))
    while correct_count(perm) > 4:
        random.shuffle(perm)
    state = {"size": img.size, "grid": grid, "url": f"/gradio_api/file={path}", "perm": perm,
             "sel": None, "new": set(), "moved": set()}
    return state, render_board(state), render_banner(state, "New game started."), file


def on_click(value, state):
    if state is None or not value:
        return state, gr.skip(), gr.skip()
    slot = int(value.split(":")[0])
    perm = state["perm"]
    state["new"], state["moved"] = set(), set()
    if correct_count(perm) == state["grid"] * state["grid"]:
        return state, render_board(state), render_banner(state)

    if state["sel"] is None:
        state["sel"] = slot
        return state, render_board(state), render_banner(state, "Piece picked up.")

    first = state["sel"]
    state["sel"] = None
    if first == slot:
        return state, render_board(state), render_banner(state, "Selection cancelled.")

    was_ok = {first: perm[first] == first, slot: perm[slot] == slot}
    perm[first], perm[slot] = perm[slot], perm[first]
    state["moved"] = {first, slot}
    state["new"] = {s for s in (first, slot) if perm[s] == s and not was_ok[s]}
    if state["new"]:
        msg = f"Correct placement: {len(state['new'])} piece(s) locked in (green)."
    else:
        msg = "Pieces swapped (blue flash)."
    return state, render_board(state), render_banner(state, msg)


with gr.Blocks(title="Jigsaw Swap", fill_width=True) as demo:
    state = gr.State(None)
    with gr.Row():
        file = gr.File(label="Image", file_types=["image"], type="filepath")
        grid = gr.Slider(minimum=6, maximum=16, value=10, step=1,
                         label="Grid size (applies when starting a game)")
        start = gr.Button("Shuffle and start", variant="primary", scale=0, min_width=240)
    show_reference = gr.Checkbox(label="Show original image", value=False)
    reference = gr.Image(label="Original image", interactive=False, visible=False, height=180)
    banner = gr.HTML(render_banner(None))
    board = gr.HTML("")
    click_box = gr.Textbox(elem_id="click_box", container=False)

    start.click(new_game, [file, grid], [state, board, banner, reference])
    file.upload(new_game, [file, grid], [state, board, banner, reference])
    show_reference.change(lambda visible: gr.update(visible=visible), show_reference, reference)
    click_box.change(on_click, [click_box, state], [state, board, banner])

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=gr.themes.Soft(), head=HEAD, allowed_paths=[str(TMP_DIR)])
