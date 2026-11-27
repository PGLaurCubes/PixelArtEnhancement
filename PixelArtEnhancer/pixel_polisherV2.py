"""
Pixel Polisher - prototype v4
Refines messy / blurry / upscaled / AI-generated pixel art, GIFs and frame sets.

Pipeline (every frame gets identical settings, palettes are shared -> no flicker):
  1. detect grid + snap to true pixels
  2. ONE shared palette for the whole animation
  3. cluster refinement  (remove specks / fill holes)
  4. palette-level contrast + selective saturation
  5. edge lighting (top-left highlights, bottom-right shade) + optional inner outline
  6. nearest-neighbor resize back to the ORIGINAL canvas size

Preserved: canvas size, transparency, frame count/order, frame timing, GIF looping.

Input : image, animated GIF, folder of frames, or several dropped image files
Output: PNG (1 frame) | GIF (animation) | spritesheet PNG | folder of PNG frames

Install : pip install pillow numpy tkinterdnd2     (tkinterdnd2 = drag & drop)
GUI     : python pixel_polisher.py
CLI     : python pixel_polisher.py in.gif out.gif --preset refined
          python pixel_polisher.py in.png out.png --colors 12 --lighting 60 --contrast 30
          python pixel_polisher.py frames_folder/ out_folder/
"""
import argparse
import colorsys
import os
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image, ImageSequence

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif")


# ---------------------------------------------------------------- core ----
def detect_grid(img, min_ratio=1.8):
    """Guess the size of one 'fake pixel' in an upscaled image (1 = already clean).
    Looks for the spacing k where color edges pile up on multiples of k."""
    a = np.asarray(img.convert("RGBA")).astype(float)
    cx = np.abs(np.diff(a, axis=1)).sum((0, 2))
    cy = np.abs(np.diff(a, axis=0)).sum((1, 2))
    ratios = {}
    for k in range(2, min(65, len(cx) // 8, len(cy) // 8) + 1):  # need >= 8 blocks
        on = off = 0.0
        for c in (cx, cy):
            pos = np.arange(1, len(c) + 1)
            m = pos % k == 0
            on += c[m].mean(); off += c[~m].mean()
        ratios[k] = on / (off + 1e-9)
    if not ratios or max(ratios.values()) < min_ratio:
        return 1
    top = max(ratios.values())
    return min(k for k, r in ratios.items() if r >= 0.9 * top)


def snap_to_grid(img, k):
    """Collapse each k x k block into one pixel (median = robust to blur/noise)."""
    a = np.asarray(img.convert("RGBA"))
    if k <= 1:
        return Image.fromarray(a, "RGBA")
    ph, pw = (-a.shape[0]) % k, (-a.shape[1]) % k
    if ph or pw:  # pad edges so odd canvas sizes still divide evenly
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge")
    h, w = a.shape[:2]
    out = np.median(a.reshape(h // k, k, w // k, k, 4), axis=(1, 3)).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _pack(a):
    a = a.astype(np.uint32)
    return (a[..., 0] << 24) | (a[..., 1] << 16) | (a[..., 2] << 8) | a[..., 3]


def add_outline(img, color=(20, 16, 28, 255), pad=True):
    """1px outer outline on transparent pixels touching the sprite.
    pad=False keeps the canvas size (outline only drawn inside the canvas)."""
    a = np.asarray(img.convert("RGBA"))
    if pad:
        a = np.pad(a, ((1, 1), (1, 1), (0, 0)))
    solid = a[..., 3] > 0
    n = np.zeros_like(solid)
    n[1:] |= solid[:-1]; n[:-1] |= solid[1:]
    n[:, 1:] |= solid[:, :-1]; n[:, :-1] |= solid[:, 1:]
    a = a.copy()
    a[n & ~solid] = color
    return Image.fromarray(a, "RGBA")


def global_palette(imgs, n):
    """ONE palette shared by every frame -> colors never flicker between frames."""
    px = np.concatenate([np.asarray(i).reshape(-1, 4) for i in imgs])
    px = px[px[:, 3] >= 128][:, :3]
    if len(px) == 0:
        return None
    if len(px) > 400000:
        px = px[np.random.default_rng(0).choice(len(px), 400000, replace=False)]
    # Group near-identical colors into bins and give EVERY distinct color one vote, so a tiny but
    # important color (a gold sword guard, a gem) isn't drowned out by a large flat area.
    k = px.astype(np.int32)
    key = ((k[:, 0] >> 3) << 10) | ((k[:, 1] >> 3) << 5) | (k[:, 2] >> 3)
    _, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv)
    px = np.stack([np.bincount(inv, weights=k[:, c]) / cnt for c in range(3)], 1).round().astype(np.uint8)
    strip = Image.fromarray(px.reshape(1, -1, 3), "RGB")
    q = strip.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()).reshape(-1, 3)
    used = sorted(idx for _, idx in q.getcolors())
    return pal[used].astype(np.uint8)


def to_index(img, pal):
    """Pixels -> palette index map (-1 = transparent)."""
    a = np.asarray(img.convert("RGBA"))
    opaque = a[..., 3] >= 128
    flat = a[..., :3].reshape(-1, 1, 3).astype(int)
    idx = ((flat - pal[None].astype(int)) ** 2).sum(2).argmin(1).reshape(a.shape[:2])
    return np.where(opaque, idx, -1)


def clean_clusters(ix, max_size, pal=None, max_dist=80):
    """Pixel-cluster refinement: any same-color island of <= max_size pixels is absorbed by the
    neighbor color that surrounds it (removes specks, fills 1px holes). 0 = off.
    High-contrast islands (eyes, gems, glints) are deliberate details and are KEPT."""
    if max_size <= 0:
        return ix
    L = ix.tolist()
    H, W = len(L), len(L[0])
    seen = [[False] * W for _ in range(H)]
    out = [row[:] for row in L]
    for y0 in range(H):
        for x0 in range(W):
            if seen[y0][x0]:
                continue
            v = L[y0][x0]
            stack, comp, border = [(y0, x0)], [], Counter()
            seen[y0][x0] = True
            while stack:
                cy, cx = stack.pop(); comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < H and 0 <= nx < W:
                        w = L[ny][nx]
                        if w == v:
                            if not seen[ny][nx]:
                                seen[ny][nx] = True; stack.append((ny, nx))
                        else:
                            border[w] += 1
            if len(comp) <= max_size and border:
                best, cnt = border.most_common(1)[0]
                near = True
                if pal is not None and v >= 0 and best >= 0:
                    d = pal[v].astype(int) - pal[best].astype(int)
                    near = (d * d).sum() <= max_dist * max_dist
                if near and cnt * 2 >= sum(border.values()):   # similar color + mostly surrounded
                    for cy, cx in comp:
                        out[cy][cx] = best
    return np.array(out, dtype=int)


def _shift(pal, dl=0.0, ds=0.0, mul=1.0):
    out = []
    for r, g, b in pal / 255.0:
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        l = min(0.97, max(0.03, l * mul + dl)); s = min(1.0, max(0.0, s * (1 + ds)))
        out.append([round(v * 255) for v in colorsys.hls_to_rgb(h, l, s)])
    return np.array(out, np.uint8)


def enhance_palette(pal, contrast, saturation):
    """Palette-level (so identical for every frame): spread light/dark apart and boost
    saturation ONLY on mid-saturated colors (grays and already-vivid colors barely move)."""
    hls = [colorsys.rgb_to_hls(*(c / 255.0)) for c in pal]
    mean = float(np.mean([l for _, l, _ in hls]))
    out = []
    for h, l, s in hls:
        l2 = min(0.96, max(0.04, mean + (l - mean) * (1 + 0.8 * contrast / 100)))
        s2 = min(1.0, s * (1 + 0.8 * (saturation / 100) * 4 * s * (1 - s)))
        out.append([round(v * 255) for v in colorsys.hls_to_rgb(h, l2, s2)])
    return np.array(out, np.uint8)


def render_shaded(ix, pal, lighting, edge):
    """Index map -> RGBA with directional edge lighting (light from top-left).
    Shades are fixed variants of the SAME palette colors, so every frame stays consistent."""
    L, E = lighting / 100.0, edge / 100.0
    n = len(pal)
    allpal = np.concatenate([pal, _shift(pal, 0.16 * L, 0.05 * L),          # 1 = highlight
                             _shift(pal, -0.16 * L, 0.08 * L),               # 2 = shadow
                             _shift(pal, 0, 0.1 * E, 1 - 0.55 * E)])        # 3 = inner outline
    op = ix >= 0
    safe = np.where(op, ix, 0)
    lum = (0.299 * pal[:, 0] + 0.587 * pal[:, 1] + 0.114 * pal[:, 2])[safe]
    pi, pl = np.pad(ix, 1, mode="edge"), np.pad(lum, 1, mode="edge")
    nb = {k: (pi[sl] >= 0, pl[sl]) for k, sl in {
        "u": (slice(0, -2), slice(1, -1)), "d": (slice(2, None), slice(1, -1)),
        "l": (slice(1, -1), slice(0, -2)), "r": (slice(1, -1), slice(2, None))}.items()}
    T = 28
    v = np.zeros(ix.shape, int)
    if L > 0:
        rim_tl = ~nb["u"][0] | ~nb["l"][0]
        rim_br = ~nb["d"][0] | ~nb["r"][0]
        up = (nb["u"][0] & (lum - nb["u"][1] > T)) | (nb["l"][0] & (lum - nb["l"][1] > T))
        dn = (nb["d"][0] & (lum - nb["d"][1] < -T)) | (nb["r"][0] & (lum - nb["r"][1] < -T))
        hi = op & (lum >= 60) & (rim_tl | up)
        lo = op & (lum >= 50) & (rim_br | dn)
        v[hi & ~lo] = 1
        v[lo & ~hi] = 2
    if E > 0:
        on_edge = op & (lum >= 60) & (~nb["u"][0] | ~nb["d"][0] | ~nb["l"][0] | ~nb["r"][0])
        v[on_edge] = 3
    rgb = allpal[v * n + safe]
    out = np.dstack([rgb, np.where(op, 255, 0).astype(np.uint8)])
    out[~op] = 0
    return Image.fromarray(out, "RGBA")


PRESETS = {
    "Faithful": dict(cluster=1, contrast=0, saturation=0, lighting=0, edge=0),
    "Refined": dict(cluster=1, contrast=20, saturation=15, lighting=40, edge=0),
    "Max polish": dict(cluster=2, contrast=40, saturation=30, lighting=70, edge=40),
}


def polish_frames(frames, grid=0, colors=16, cluster=1, contrast=20, saturation=15, lighting=40,
                  edge=0, outline=False, scale=1, keep_size=True):
    """Polish one or many frames with a shared grid + shared palette + identical settings.
    Returns (small_frames, output_frames, grid_used)."""
    if grid <= 0:
        samples = frames[:: max(1, len(frames) // 5)][:6]
        grid = Counter(detect_grid(f) for f in samples).most_common(1)[0][0]
    small = [snap_to_grid(f, grid) for f in frames]
    pal = global_palette(small, max(2, colors if colors > 0 else 64))
    if pal is not None:
        idxs = [clean_clusters(to_index(f, pal), cluster, pal) for f in small]
        pal2 = enhance_palette(pal, contrast, saturation)
        small = [render_shaded(ix, pal2, lighting, edge) for ix in idxs]
    if outline:
        small = [add_outline(f, pad=not keep_size) for f in small]
    if keep_size:                      # back to the ORIGINAL canvas size
        W, H = frames[0].size
        big = [f.resize((f.width * grid, f.height * grid), Image.NEAREST).crop((0, 0, W, H))
               if grid > 1 else f for f in small]
    elif scale > 1:
        big = [f.resize((f.width * scale, f.height * scale), Image.NEAREST) for f in small]
    else:
        big = small
    return small, big, grid


def count_colors(frames):
    keys = []
    for f in frames:
        a = np.asarray(f)
        keys.append(_pack(a)[a[..., 3] > 0].ravel())
    return len(np.unique(np.concatenate(keys))) if keys else 0


# ------------------------------------------------------- GIF / frames ----
def _natural_key(f):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", f)]


def load_frame_files(files):
    files = sorted((f for f in files if f.lower().endswith(IMG_EXT)),
                   key=lambda f: _natural_key(os.path.basename(f)))
    if not files:
        raise ValueError("No images found")
    frames = [Image.open(f).convert("RGBA") for f in files]
    return frames, [100] * len(frames), 0


def load_frames(path):
    """Returns (RGBA frames, durations in ms, GIF loop count or None)."""
    if os.path.isdir(path):
        return load_frame_files([os.path.join(path, f) for f in os.listdir(path)])
    im = Image.open(path)
    if getattr(im, "is_animated", False):
        frames, durs = [], []
        for fr in ImageSequence.Iterator(im):
            frames.append(fr.convert("RGBA"))
            durs.append(fr.info.get("duration", 100) or 100)
        return frames, durs, im.info.get("loop")      # None = the GIF plays once
    return [im.convert("RGBA")], [100], 0


def save_frames(frames, durations, path, loop=0):
    low = path.lower()
    if low.endswith(".gif"):
        kw = {} if loop is None else {"loop": loop}
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                       disposal=2, optimize=False, **kw)
    elif low.endswith(".png"):
        if len(frames) == 1:
            frames[0].save(path)
        else:  # spritesheet, frames side by side
            w, h = frames[0].size
            sheet = Image.new("RGBA", (w * len(frames), h))
            for i, f in enumerate(frames):
                sheet.paste(f, (i * w, 0))
            sheet.save(path)
    else:  # folder of PNG frames
        os.makedirs(path, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(os.path.join(path, f"frame_{i + 1:04d}.png"))


# ----------------------------------------------------------------- CLI ----
def run_cli(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image, .gif, or folder of frames")
    ap.add_argument("output", help=".png / .gif / folder")
    ap.add_argument("--preset", choices=["faithful", "refined", "max"], default="refined")
    ap.add_argument("--grid", type=int, default=0, help="0 = auto-detect")
    ap.add_argument("--colors", type=int, default=16)
    ap.add_argument("--cluster", type=int, help="remove specks up to N pixels (0-4)")
    ap.add_argument("--contrast", type=int, help="0-100")
    ap.add_argument("--saturation", type=int, help="0-100")
    ap.add_argument("--lighting", type=int, help="0-100")
    ap.add_argument("--edge", type=int, help="inner outline strength 0-100")
    ap.add_argument("--scale", type=int, default=0, help="0 = keep original size, N = enlarge Nx")
    ap.add_argument("--outline", action="store_true", help="1px outer outline")
    a = ap.parse_args(argv)
    opts = dict(PRESETS[{"faithful": "Faithful", "refined": "Refined", "max": "Max polish"}[a.preset]])
    for k in ("cluster", "contrast", "saturation", "lighting", "edge"):
        if getattr(a, k) is not None:
            opts[k] = getattr(a, k)
    frames, durs, loop = load_frames(a.input)
    small, big, g = polish_frames(frames, a.grid, a.colors, outline=a.outline, scale=a.scale,
                                  keep_size=a.scale < 2, **opts)
    save_frames(big, durs, a.output, loop)
    print(f"{len(frames)} frame(s) -> {a.output} | grid {g}px | true size {small[0].width}x{small[0].height} "
          f"| output {big[0].width}x{big[0].height} | {count_colors(small)} colors")


# ----------------------------------------------------------------- GUI ----
BG, PANEL, FIELD, LINE = "#0e1015", "#161a22", "#202533", "#2a3040"
FG, MUTED, ACCENT, ACCENT_HI = "#e8eaf0", "#8a90a2", "#4f8cff", "#7aa8ff"
GREEN, GREEN_HI, RED = "#34d27b", "#5fe39b", "#ff6b6b"
DIM = "#3f4558"      # muted text at roughly 35% opacity (Tk has no real text alpha)
GRIDC = "#1b202a"
S = 380              # preview square size


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, ttk
    from PIL import ImageTk

    try:  # crisp text on Windows high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        from tkinterdnd2 import TkinterDnD, DND_FILES
        root, dnd = TkinterDnD.Tk(), True
    except Exception:
        root, dnd = tk.Tk(), False
    root.title("Pixel Polisher")
    root.configure(bg=BG)
    root.geometry("1230x820")
    root.minsize(1150, 760)

    sty = ttk.Style(root)
    sty.theme_use("clam")
    sty.configure("Pix.Horizontal.TScale", background=ACCENT, troughcolor=FIELD, bordercolor=PANEL,
                  lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=PANEL)
    sty.configure("Vertical.TScrollbar", background=FIELD, troughcolor=PANEL, bordercolor=PANEL,
                  arrowcolor=MUTED, lightcolor=FIELD, darkcolor=FIELD)
    sty.map("Pix.Horizontal.TScale", background=[("disabled", LINE), ("active", ACCENT_HI)],
            lightcolor=[("disabled", LINE)], darkcolor=[("disabled", LINE)])

    st = {"src": [], "durs": [], "loop": 0, "big": [], "i": 0, "job": None, "name": "image"}
    F, FB = ("Segoe UI", 10), ("Segoe UI", 10, "bold")
    FS, FSB = ("Segoe UI", 8), ("Segoe UI", 8, "bold")

    def button(parent, text, cmd, kind="secondary"):
        base, over, fg, edge = {
            "primary": (GREEN, GREEN_HI, "#06210f", GREEN),
            "secondary": (FIELD, LINE, FG, LINE),
            "danger": (FIELD, "#3a2229", RED, "#5a2a33"),
        }[kind]
        b = tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, cursor="hand2", bg=base, fg=fg,
                      activebackground=over, activeforeground=fg, highlightthickness=1,
                      highlightbackground=edge, highlightcolor=edge,
                      font=("Segoe UI", 11, "bold") if kind == "primary" else F,
                      padx=22 if kind == "primary" else 14, pady=8 if kind == "primary" else 6)
        b.bind("<Enter>", lambda e: b.configure(bg=over))
        b.bind("<Leave>", lambda e: b.configure(bg=base))
        return b

    # ---- status bar (packed first so it stays at the bottom) -----------
    statusbar = tk.Frame(root, bg=PANEL); statusbar.pack(side="bottom", fill="x")
    tk.Frame(root, height=1, bg=LINE).pack(side="bottom", fill="x")
    status = tk.Label(statusbar, text="Drop a file to start", bg=PANEL, fg=MUTED, font=F, anchor="w")
    status.pack(side="left", padx=20, pady=8)
    tk.Label(statusbar, bg=PANEL, fg=DIM, font=FS,
             text="Drag & drop enabled" if dnd else "Tip: pip install tkinterdnd2  to enable drag & drop"
             ).pack(side="right", padx=20)

    def setstatus(text, color=MUTED):
        status.configure(text=text, fg=color)

    # ---- header ---------------------------------------------------------
    head = tk.Frame(root, bg=BG, height=62); head.pack(fill="x", padx=20); head.pack_propagate(False)
    logo = tk.Canvas(head, width=28, height=28, bg=BG, highlightthickness=0); logo.pack(side="left")
    for gx, gy, col in [(0, 0, ACCENT), (1, 0, BG), (2, 0, ACCENT), (0, 1, BG), (1, 1, ACCENT_HI), (2, 1, BG),
                        (0, 2, ACCENT), (1, 2, BG), (2, 2, ACCENT)]:
        logo.create_rectangle(2 + gx * 8, 2 + gy * 8, 10 + gx * 8, 10 + gy * 8, fill=col, outline="")
    tk.Label(head, text="PIXEL POLISHER", bg=BG, fg=FG, font=("Segoe UI", 15, "bold")).pack(side="left", padx=(10, 0))
    tk.Label(head, text="clean up AI pixel art, sprites & GIFs", bg=BG, fg=MUTED, font=F).pack(side="left", padx=(12, 0))
    dl = tk.Frame(head, bg=BG); dl.pack(side="right")
    tk.Frame(root, height=1, bg=LINE).pack(fill="x")

    body = tk.Frame(root, bg=BG); body.pack(fill="both", expand=True, padx=20, pady=18)
    side = tk.Frame(body, bg=PANEL, width=312, highlightthickness=1, highlightbackground=LINE)
    side.pack(side="left", fill="y"); side.pack_propagate(False)
    views = tk.Frame(body, bg=BG); views.pack(side="left", fill="both", expand=True, padx=(20, 0))
    views.grid_columnconfigure((0, 1), weight=1)

    # ---- sidebar: bottom items first, then settings --------------------
    ranges, checks = {}, []
    debounce = {"j": None, "ready": False}

    def reset_settings():
        for sc, sv, lo, hi, d in ranges.values():
            sc.set(d); sv.set(str(d))
        for v, d in checks:
            v.set(d)
        apply_scale_state()
        if st["src"]:
            update()
        setstatus("Settings reset to defaults")

    button(side, "\u21BA  Reset settings", reset_settings).pack(side="bottom", fill="x", padx=16, pady=(0, 16))
    tk.Label(side, text="One shared palette + identical settings on every\nframe, so animations never flicker.",
             bg=PANEL, fg=DIM, font=FS, justify="left").pack(side="bottom", anchor="w", padx=16, pady=(0, 12))

    # scrollable settings area (the reset button above stays pinned to the bottom)
    sc_canvas = tk.Canvas(side, bg=PANEL, highlightthickness=0)
    vsb = ttk.Scrollbar(side, orient="vertical", command=sc_canvas.yview)
    sc_canvas.configure(yscrollcommand=vsb.set)
    vsb.pack(side="right", fill="y"); sc_canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(sc_canvas, bg=PANEL)
    win = sc_canvas.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: sc_canvas.configure(scrollregion=sc_canvas.bbox("all")))
    sc_canvas.bind("<Configure>", lambda e: sc_canvas.itemconfigure(win, width=e.width))

    def wheel(e):
        w = root.winfo_containing(e.x_root, e.y_root)
        while w is not None and w is not side:
            w = w.master
        if w is side:
            sc_canvas.yview_scroll(-1 if (getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0) else 1, "units")
    for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        root.bind_all(ev, wheel)

    def soon(*_):
        if not debounce["ready"]:      # ignore events while the window is still being built
            return
        if debounce["j"]:
            root.after_cancel(debounce["j"])
        debounce["j"] = root.after(280, update)

    def section(text, first=False):
        f = tk.Frame(inner, bg=PANEL); f.pack(fill="x", padx=16, pady=(16 if first else 20, 0))
        tk.Label(f, text=text, bg=PANEL, fg=MUTED, font=FSB).pack(side="left")
        tk.Frame(f, height=1, bg=LINE).pack(side="left", fill="x", expand=True, padx=(10, 0))

    def add_slider(name, label, lo, hi, default, hint=""):
        sv = tk.StringVar(value=str(default))   # text box has its OWN variable, so typing never breaks the slider
        row = tk.Frame(inner, bg=PANEL); row.pack(fill="x", padx=16, pady=(9, 0))
        top = tk.Frame(row, bg=PANEL); top.pack(fill="x")
        tk.Label(top, text=label, bg=PANEL, fg=FG, font=F).pack(side="left")
        sp = tk.Spinbox(top, from_=lo, to=hi, width=5, textvariable=sv, justify="right", font=F,
                        bg=FIELD, fg=FG, insertbackground=FG, buttonbackground=FIELD, relief="flat",
                        highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT,
                        disabledbackground=FIELD, disabledforeground=DIM)
        sp.pack(side="right")

        def from_slider(val):
            t = str(round(float(val)))
            if sv.get() != t:
                sv.set(t)
            soon()
        sc = ttk.Scale(row, from_=lo, to=hi, orient="horizontal", command=from_slider, style="Pix.Horizontal.TScale")
        sc.set(default); sc.pack(fill="x", pady=(5, 0))
        if hint:
            tk.Label(row, text=hint, bg=PANEL, fg=DIM, font=FS).pack(anchor="w", pady=(2, 0))

        def from_text(*_):                       # typed number -> move slider
            try:
                n = max(lo, min(hi, int(float(sv.get()))))
            except ValueError:
                return                           # empty / half-typed: ignore for now
            if n != round(float(sc.get())):
                sc.set(n)

        def clamp(_e=None):                      # Enter / click away -> fix the text
            try:
                n = max(lo, min(hi, int(float(sv.get()))))
            except ValueError:
                n = round(float(sc.get()))
            sv.set(str(n)); sc.set(n)
        sv.trace_add("write", from_text)
        sp.bind("<Return>", clamp); sp.bind("<FocusOut>", clamp)
        ranges[name] = (sc, sv, lo, hi, default)
        return [sp, sc]

    def get(name):
        return round(float(ranges[name][0].get()))

    def check(text, default, cmd=None):
        v = tk.BooleanVar(value=default)
        tk.Checkbutton(inner, text=text, variable=v, command=cmd or soon, bg=PANEL, fg=FG, font=F,
                       selectcolor=FIELD, activebackground=PANEL, activeforeground=FG,
                       highlightthickness=0, bd=0, anchor="w").pack(fill="x", padx=14, pady=(8, 0))
        checks.append((v, default))
        return v

    def apply_scale_state():
        for w in scale_w:
            w.configure(state="disabled" if keep_v.get() else "normal")

    def sync_scale():
        apply_scale_state()
        soon()

    def apply_preset(name):
        for k, v in PRESETS[name].items():
            sc, sv, lo, hi, d = ranges[k]
            sc.set(v); sv.set(str(v))
        setstatus(f"Preset applied: {name}")
        if st["src"]:
            update()

    section("PRESET", first=True)
    prow = tk.Frame(inner, bg=PANEL); prow.pack(fill="x", padx=16, pady=(10, 0))
    for i, name in enumerate(PRESETS):
        b = button(prow, name, lambda n=name: apply_preset(n)); b.configure(padx=6, font=FS)
        b.pack(side="left", fill="x", expand=True, padx=(0 if i == 0 else 4, 0))
    section("DETECTION")
    add_slider("grid", "Pixel grid size", 0, 64, 0, "0 = auto-detect")
    section("COLOR")
    add_slider("colors", "Base palette colors", 2, 64, 16, "shading adds a few extra shades")
    add_slider("contrast", "Contrast", 0, 100, PRESETS["Refined"]["contrast"], "separates lights from darks")
    add_slider("saturation", "Selective saturation", 0, 100, PRESETS["Refined"]["saturation"], "only mid-tone colors")
    section("PIXEL CLUSTERS")
    add_slider("cluster", "Speck cleanup (px)", 0, 4, PRESETS["Refined"]["cluster"], "0 = off. High-contrast details are kept")
    section("LIGHTING  (light from top-left)")
    add_slider("lighting", "Edge lighting", 0, 100, PRESETS["Refined"]["lighting"], "highlights top-left, shade bottom-right")
    add_slider("edge", "Inner outline", 0, 100, PRESETS["Refined"]["edge"], "darkens silhouette edge pixels")
    section("OUTPUT")
    keep_v = check("Keep original canvas size", True, sync_scale)
    out_v = check("Add 1px outer outline", False)
    scale_w = add_slider("scale", "Export scale  x", 1, 16, 8, "used only when 'keep original size' is off")
    tk.Frame(inner, bg=PANEL, height=14).pack()
    apply_scale_state()

    # ---- preview cards --------------------------------------------------
    def make_card(col, title):
        card = tk.Frame(views, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        card.grid(row=0, column=col, sticky="n", padx=(0, 10) if col == 0 else (10, 0))
        bar = tk.Frame(card, bg=PANEL); bar.pack(fill="x", padx=14, pady=(11, 9))
        t = tk.Label(bar, text=title, bg=PANEL, fg=MUTED, font=FSB); t.pack(side="left")
        info = tk.Label(bar, text="", bg=PANEL, fg=MUTED, font=FS); info.pack(side="right")
        tk.Frame(card, height=1, bg=LINE).pack(fill="x")
        cv = tk.Canvas(card, width=S, height=S, bg=PANEL, highlightthickness=0); cv.pack()
        return cv, t, info

    src_cv, src_title, src_info = make_card(0, "ORIGINAL")
    out_cv, out_title, out_info = make_card(1, "POLISHED")

    def draw_grid(cv):
        cv.delete("all")
        for x in range(0, S + 1, 20):
            cv.create_line(x, 0, x, S, fill=GRIDC); cv.create_line(0, x, S, x, fill=GRIDC)

    def draw_empty():
        draw_grid(src_cv); draw_grid(out_cv)
        src_cv.create_rectangle(12, 12, S - 12, S - 12, outline=ACCENT, dash=(7, 5), width=2, tags="zb")
        c = S // 2
        src_cv.create_line(c - 30, c - 20, c + 30, c - 20, fill=ACCENT, width=7, tags="zp")
        src_cv.create_line(c, c - 50, c, c + 10, fill=ACCENT, width=7, tags="zp")
        src_cv.create_text(c, c + 50, text="Drop image / GIF / frames here", fill=FG, font=FB)
        src_cv.create_text(c, c + 74, text="or click to browse", fill=MUTED, font=FS)
        out_cv.create_text(S // 2, S // 2, text="Result will appear here", fill=DIM, font=("Segoe UI", 11),
                           anchor="center", justify="center")
        src_title.configure(text="ORIGINAL"); src_info.configure(text=""); out_info.configure(text="")

    def checker(w, h, c=8):
        yy, xx = np.mgrid[:h, :w]
        m = ((yy // c + xx // c) % 2 == 0)[..., None]
        return Image.fromarray(np.where(m, [52, 57, 68, 255], [40, 44, 54, 255]).astype(np.uint8), "RGBA")

    def fit(im):
        if im.width > S or im.height > S:
            im = im.copy(); im.thumbnail((S, S), Image.NEAREST)
        else:
            k = max(1, min(S // im.width, S // im.height))
            im = im.resize((im.width * k, im.height * k), Image.NEAREST)
        return Image.alpha_composite(checker(im.width, im.height), im.convert("RGBA"))

    def show(cv, im):
        ph = ImageTk.PhotoImage(fit(im))
        cv.delete("img")
        cv.create_image(S // 2, S // 2, image=ph, tags="img")
        cv.ph = ph

    def tick():
        if not st["big"]:
            return
        i = st["i"] % len(st["big"])
        show(src_cv, st["src"][i]); show(out_cv, st["big"][i])
        st["i"] = i + 1
        if len(st["big"]) > 1:
            st["job"] = root.after(max(20, st["durs"][i]), tick)

    def update(*_):
        debounce["j"] = None
        if not st["src"]:
            return
        if st["job"]:
            root.after_cancel(st["job"]); st["job"] = None
        try:
            small, big, g = polish_frames(
                st["src"], get("grid"), get("colors"), get("cluster"), get("contrast"), get("saturation"),
                get("lighting"), get("edge"), out_v.get(), get("scale"), keep_size=keep_v.get())
        except Exception as e:
            setstatus(f"Error: {e}", RED); return
        st["big"], st["i"] = big, 0
        n = len(big)
        src_info.configure(text=f"{st['src'][0].width}\u00d7{st['src'][0].height} px" + (f"  \u00b7  {n} frames" if n > 1 else ""))
        out_info.configure(text=f"{big[0].width}\u00d7{big[0].height} px")
        setstatus(f"{n} frame(s)   |   grid used: {g}px   |   true pixel size: {small[0].width}x{small[0].height}"
                  f"   |   {count_colors(small)} colors in output")
        tick()

    # ---- load / remove / save ------------------------------------------
    def clear_buttons():
        for w in dl.winfo_children():
            w.destroy()

    def show_downloads():
        clear_buttons()
        button(dl, "\u2193  Download", save_file, "primary").pack(side="right")
        if len(st["big"]) > 1:
            button(dl, "Frames folder", save_folder).pack(side="right", padx=(0, 8))
            button(dl, "Spritesheet", save_sheet).pack(side="right", padx=(0, 8))
        button(dl, "\u2715  Remove image", remove_image, "danger").pack(side="right", padx=(0, 14))

    def remove_image():
        for key in ("job",):
            if st[key]:
                root.after_cancel(st[key]); st[key] = None
        if debounce["j"]:
            root.after_cancel(debounce["j"]); debounce["j"] = None
        st.update(src=[], durs=[], loop=0, big=[], i=0, name="image")
        draw_empty(); clear_buttons()
        setstatus("Image removed. Drop a new file to start.")

    def load(paths):
        try:
            paths = [p for p in paths if os.path.isdir(p) or p.lower().endswith(IMG_EXT)]
            if not paths:
                setstatus("That file type isn't supported (use PNG, JPG, GIF, WEBP or BMP)", RED); return
            if len(paths) == 1:
                src, durs, loop = load_frames(paths[0])
                name = os.path.splitext(os.path.basename(paths[0].rstrip("/\\")))[0]
            else:
                src, durs, loop = load_frame_files(paths); name = "frames"
        except Exception as e:
            setstatus(f"Couldn't open: {e}", RED); return
        if st["job"]:
            root.after_cancel(st["job"]); st["job"] = None
        st.update(src=src, durs=durs, loop=loop, name=name, big=[], i=0)
        draw_grid(src_cv); draw_grid(out_cv)
        src_title.configure(text="ORIGINAL  \u00b7  click or drop to replace")
        update()
        show_downloads()

    def open_file(_e=None):
        ps = filedialog.askopenfilenames(filetypes=[("Images / GIF", "*.png *.jpg *.jpeg *.bmp *.gif *.webp")])
        if ps:
            load(list(ps))

    def save_file():
        multi = len(st["big"]) > 1
        ext = ".gif" if multi else ".png"
        p = filedialog.asksaveasfilename(initialfile=f"{st['name']}_polished{ext}", defaultextension=ext,
                                         filetypes=[("GIF", "*.gif")] if multi else [("PNG", "*.png")])
        if p:
            save_frames(st["big"], st["durs"], p, st["loop"]); setstatus(f"Saved: {p}", GREEN)

    def save_sheet():
        p = filedialog.asksaveasfilename(initialfile=f"{st['name']}_sheet.png", defaultextension=".png",
                                         filetypes=[("PNG", "*.png")])
        if p:
            save_frames(st["big"], st["durs"], p, st["loop"]); setstatus(f"Saved: {p}", GREEN)

    def save_folder():
        p = filedialog.askdirectory()
        if p:
            save_frames(st["big"], st["durs"], os.path.join(p, st["name"] + "_polished_frames"))
            setstatus(f"Saved frames in: {p}", GREEN)

    src_cv.bind("<Button-1>", open_file); src_cv.configure(cursor="hand2")
    def hover(on):
        if src_cv.find_withtag("zb"):
            src_cv.itemconfigure("zb", outline=ACCENT_HI if on else ACCENT)
            src_cv.itemconfigure("zp", fill=ACCENT_HI if on else ACCENT)
    src_cv.bind("<Enter>", lambda e: hover(True)); src_cv.bind("<Leave>", lambda e: hover(False))
    if dnd:
        def on_drop(e):
            load(list(root.tk.splitlist(e.data)))
        for w in (src_cv, root):
            w.drop_target_register(DND_FILES); w.dnd_bind("<<Drop>>", on_drop)

    draw_empty()
    debounce["ready"] = True
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_cli(sys.argv[1:])
    else:
        run_gui()
