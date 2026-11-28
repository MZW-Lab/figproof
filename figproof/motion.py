"""figproof.motion — slide animations built from the same glyph vocabulary as the static figures.

  * **One beat, one claim.** A beat carries one caption and holds long enough to read it out loud; `render` refuses a hold shorter than
    the time its caption needs (`READ_CPS`).
  * **Motion is held, not looped.** The last beat stays on screen for `TAIL_S`, because a talk slide is looked at for longer than the
    animation runs, and a loop makes a viewer watch for a change that is not coming.
  * **Burned-in type has no scaling to hide behind, and no audit can see inside a video** (§2.3). `render` solves the caption size against
    the placement width, prints it, and REFUSES to write below the default floor.
  * **A movie poster is a real frame**, so it matches the movie's aspect exactly. A wide still is a different figure and is not this.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import matplotlib

from . import tokens as T

FPS = 25
TAIL_S = 2.5              # the final state stays on screen after the last beat
READ_CPS = 13.0           # characters a listener follows per second, so a caption sets its own minimum hold
MIN_HOLD_S = 1.2
CAPTION_PT = 16.0         # at the placement width; render() scales it and refuses to go below the floor
FLOOR_PT = 7.5            # the default type floor (a 1.89 mm cap), which burned-in type must clear at PLACEMENT size
TITLE_PT = 20.0


def ease(t):
    """Smoothstep. A beat that moves should start and stop, because a linear move reads as a slide transition, not as a mechanism."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class _PlacementType:
    """Scale the default TYPE and STROKE dicts so burned-in ink survives the placement, then restore.

    🔴 A STORYBOARD IS DRAWN AT `W` INCHES AND SHOWN AT `place_in`, AND EVERY MARK SHRINKS BY THAT
    RATIO. `render` solved the caption against it from the start and left every other string alone,
    so the first MAGESTIC storyboard drew its glyph labels at the default 7.5 pt annotation size on a
    9 in canvas and put them on the slide at 5.58 pt -- a quarter under the floor, in a medium where
    nobody can zoom in. The caller cannot fix this by choosing a type scale, because the scale that
    is right on the canvas is wrong on the slide; only the storyboard knows both numbers.

    The multiplier is solved, not chosen: the SMALLEST entry in any type dict is put exactly on the
    floor at placement size, and everything else rises with it. Strokes take the same multiplier, so
    the type-to-stroke relationship the figure standard sets is preserved rather than re-tuned.
    """

    def __init__(self, W, place_in):
        from . import _legacy
        P, G, M = _legacy.panels(), _legacy.glyphs(), _legacy.molecules()
        self.saved_rc = matplotlib.rcParams.copy()
        types = {id(x): x for x in (P.TYPE, G.TYPE, getattr(M, "TYPE", G.TYPE))}.values()
        strokes = {id(x): x for x in (P.STROKE, G.STROKE, getattr(M, "STROKE", G.STROKE))}.values()
        self.saved = [(d, dict(d)) for d in list(types) + list(strokes)]
        P.apply(matplotlib, slide=True)
        smallest = min(v for d in types for v in d.values() if v > 0)
        self.mult = max(1.0, (FLOOR_PT * W / place_in) / smallest)
        for d in list(types) + list(strokes):
            for k in d:
                d[k] = d[k] * self.mult
        matplotlib.rcParams.update({k: matplotlib.rcParams[k] * self.mult for k in
                                    ("font.size", "axes.labelsize", "xtick.labelsize",
                                     "ytick.labelsize", "legend.fontsize")})
        # 🔴 GEOMETRY THAT IS SET BY THE TYPE HAS TO SCALE WITH THE TYPE. `RAIL_GAP` is not a drawing
        # preference: its own docstring says "The floor is set by the type, not by the drawing --
        # two stacked polarity labels need the rails at least ~0.15 in apart". Scaling type and
        # leaving the gap alone put every duplex's 5' and 3' labels on top of each other, at both
        # ends of every track, in nine beats out of eleven -- and the type check passed, because each
        # label was the right size. A constant derived from a number we just changed must change too.
        self.M, self.saved_rail = M, getattr(M, "RAIL_GAP", None)
        if self.saved_rail is not None:
            M.RAIL_GAP = self.saved_rail * self.mult

    def restore(self):
        matplotlib.rcParams.update(self.saved_rc)
        for d, orig in self.saved:
            d.clear(); d.update(orig)
        if self.saved_rail is not None:
            self.M.RAIL_GAP = self.saved_rail


class Beat:
    def __init__(self, caption, draw, hold, move):
        self.caption, self.draw, self.hold, self.move = caption, draw, hold, move

    def min_hold(self):
        return max(MIN_HOLD_S, len(self.caption) / READ_CPS)


class Storyboard:
    """A sequence of beats over one canvas. `place_in` is the width the movie will occupy on the slide, which is what decides whether
    the burned-in type is legible; it is not the render width."""

    def __init__(self, title, *, width_in=9.0, height_in=5.0, place_in=6.7, dpi=200):
        self.title, self.W, self.H, self.place_in, self.dpi = title, width_in, height_in, place_in, dpi
        self.beats = []

    def beat(self, caption, draw, *, hold=None, move=0.0):
        """`draw(ax, p)` is called once per frame with p in 0..1 across this beat's MOVE portion (1.0 while it holds). `move` is the
        seconds of motion before the hold; a beat with move=0 appears complete and simply holds."""
        self.beats.append(Beat(caption, draw, hold, move))
        return self

    def _plan(self):
        bad, plan = [], []
        for i, b in enumerate(self.beats):
            hold = b.hold if b.hold is not None else b.min_hold()
            if hold < b.min_hold() - 1e-6:
                bad.append(f"beat {i + 1} holds {hold:.1f} s for a caption that needs {b.min_hold():.1f} s to read out loud")
            plan.append((b, b.move, hold))
        if bad:
            raise ValueError("figproof.motion refused to render:\n  " + "\n  ".join(bad))
        return plan

    def type_at_placement(self):
        """The caption's point size as it will appear once the movie is placed at `place_in` inches wide."""
        return CAPTION_PT * (self.place_in / self.W)

    def audit(self):
        """Every burned-in string, measured at PLACEMENT size. Returns a list of problems.

        🔴 `render` ALREADY REFUSED A CAPTION BELOW THE TYPE FLOOR, AND THAT CHECKED ONE STRING OUT OF
        FIFTY. Everything a beat draws is burned into the video too: a glyph's label, a span bar's
        name, a spacer's nucleotide count. None of it can be zoomed, selected or audited once the
        frames are encoded (§2.3), and all of it shrinks by the same `place_in / W` the caption does.
        The first MAGESTIC storyboard rendered clean and had annotation labels at 6.7 pt on the slide,
        under the 7.5 pt floor, and five captions running off the right edge into the frame margin --
        neither visible in a poster frame, and neither reported by anything.

        Two questions, both answerable only from a real draw: does every string clear the floor at
        placement, and does every string FIT inside the canvas.
        """
        import matplotlib.pyplot as plt
        from matplotlib.text import Text
        scale = self.place_in / self.W
        ink = T.colour("neutral.ink")
        small, over, hit = {}, {}, {}
        ts = _PlacementType(self.W, self.place_in)
        try:
            for i, (b, _m, _h) in enumerate(self._plan()):
                fig = plt.figure(figsize=(self.W, self.H), layout="none")
                ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
                if self.title:
                    ax.text(0.035, 0.945, self.title, ha="left", va="top", fontsize=TITLE_PT,
                            fontweight="bold", color=ink)
                b.draw(ax, 1.0)
                ax.text(0.035, 0.055, b.caption, ha="left", va="center", fontsize=CAPTION_PT, color=ink)
                fig.canvas.draw()
                r = fig.canvas.get_renderer()
                boxes = []
                for t in fig.findobj(match=lambda o: isinstance(o, Text)):
                    s = t.get_text().strip()
                    if not s:
                        continue
                    pt = t.get_fontsize() * scale
                    if pt < FLOOR_PT - 1e-6:
                        small.setdefault(round(pt, 2), set()).add(s)
                    bb = t.get_window_extent(r)
                    # the caption band ends where the beat number begins; the rest has the canvas
                    lim = fig.bbox.x1 * (0.95 if t.get_position()[1] < 0.10 else 0.995)
                    if bb.x1 > lim or bb.x0 < 0.0 or bb.y1 > fig.bbox.y1 or bb.y0 < 0.0:
                        over.setdefault(i + 1, []).append(s if len(s) < 60 else s[:57] + "...")
                    boxes.append((s, bb))
                # 🔴 AND WHETHER ANY TWO OF THEM LAND ON EACH OTHER. A storyboard beat is built by
                # placing independent glyphs on one canvas, so its labels collide constantly, and the
                # beat that reads worst is always the one carrying the most mechanism. `figproof.qa`
                # would find these, but it takes a FIGURE: it never sees a frame, because a frame is
                # written and closed inside the render loop. So the check comes here.
                for a in range(len(boxes)):
                    for b2 in range(a + 1, len(boxes)):
                        (sa, ba), (sb, bbx) = boxes[a], boxes[b2]
                        if ba.overlaps(bbx):
                            hit.setdefault(i + 1, set()).add(f"{sa!r} on {sb!r}")
                plt.close(fig)
        finally:
            ts.restore()
        bad = []
        for pt in sorted(small):
            names = ", ".join(sorted(small[pt])[:4]) + ("..." if len(small[pt]) > 4 else "")
            bad.append(f"burned-in type at {pt} pt once placed at {self.place_in:.2f} in, under the "
                       f"{FLOOR_PT} pt floor: {names}")
        for beat in sorted(over):
            bad.append(f"beat {beat}: text outside the canvas: {'; '.join(over[beat])}")
        for beat in sorted(hit):
            bad.append(f"beat {beat}: text on text: {'; '.join(sorted(hit[beat]))}")
        return bad

    def stills(self, outdir, name, *, cols=2, dpi=110):
        """One still per beat at its FINAL state, plus a single contact sheet of all of them.

        Returns ``{"sheet": path, "stills": [paths], "beats": n}``.
        
        """
        import matplotlib.pyplot as plt
        from matplotlib import image as mpimg
        os.makedirs(outdir, exist_ok=True)
        ts = _PlacementType(self.W, self.place_in)
        try:
            ink = T.colour("neutral.ink")
            paths = []
            for i, (b, _move, _hold) in enumerate(self._plan()):
                fig = plt.figure(figsize=(self.W, self.H), layout="none")
                fig.patch.set_facecolor(T.colour("neutral.paper"))
                ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
                if self.title:
                    ax.text(0.035, 0.945, self.title, ha="left", va="top", fontsize=TITLE_PT,
                            fontweight="bold", color=ink)
                b.draw(ax, 1.0)
                ax.text(0.035, 0.055, b.caption, ha="left", va="center", fontsize=CAPTION_PT, color=ink)
                # the beat number, so a review comment can name the beat it is about
                ax.text(0.972, 0.055, f"{i + 1}", ha="right", va="center", fontsize=CAPTION_PT,
                        color=T.colour("neutral.rule"))
                p = os.path.join(outdir, f"{name}_beat{i + 1:02d}.png")
                fig.savefig(p, dpi=dpi, facecolor=fig.get_facecolor())
                plt.close(fig)
                paths.append(p)
        finally:
            ts.restore()
        rows = (len(paths) + cols - 1) // cols
        sheet = plt.figure(figsize=(self.W * cols / 2.2, self.H * rows / 2.2), layout="none")
        for k, p in enumerate(paths):
            a = sheet.add_subplot(rows, cols, k + 1)
            a.imshow(mpimg.imread(p)); a.set_axis_off()
        sheet.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004, wspace=0.02, hspace=0.02)
        out = os.path.join(outdir, f"{name}_contact_sheet.png")
        sheet.savefig(out, dpi=dpi, facecolor=T.colour("neutral.paper"))
        plt.close(sheet)
        return {"sheet": out, "stills": paths, "beats": len(paths)}

    def render(self, outdir, name, *, keep_frames=False):
        import matplotlib.pyplot as plt
        pt = self.type_at_placement()
        if pt < FLOOR_PT - 1e-6:
            raise ValueError(f"figproof.motion refused to render: the caption would read at {pt:.2f} pt once this movie is placed at "
                             f"{self.place_in:.2f} in wide, below the default floor of {FLOOR_PT} pt. Place it wider, or raise the canvas "
                             f"scale so the burned-in type survives the placement")
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("figproof.motion needs ffmpeg on PATH; the cluster env carries it (deploy/conda.lock)")
        bad = self.audit()
        if bad:
            raise ValueError("figproof.motion refused to render:\n  " + "\n  ".join(bad))
        plan = self._plan()
        os.makedirs(outdir, exist_ok=True)
        # 🔴 FRAMES ARE TRANSIENT AND NEVER GO TO SHARED STORAGE. A seven-second beat set is hundreds of PNGs; writing them beside the
        # the system temp dir, and only the mp4 and its poster are written to `outdir`.
        scratch = os.environ.get("HOUSEFIG_FRAMES") or os.environ.get("SCRATCH") or os.environ.get("TMPDIR") or None
        if scratch:
            os.makedirs(scratch, exist_ok=True)
        frames_parent = tempfile.mkdtemp(prefix=f"figproof_frames_{name}_", dir=scratch)
        frames_dir = os.path.join(frames_parent, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        ts = _PlacementType(self.W, self.place_in)
        try:
            ink = T.colour("neutral.ink")
            n, poster_at = 0, None
            for b, move, hold in plan:
                n_move, n_hold = int(round(move * FPS)), int(round(hold * FPS))
                for k in range(n_move + n_hold):
                    p = ease((k + 1) / n_move) if (n_move and k < n_move) else 1.0
                    fig = plt.figure(figsize=(self.W, self.H), layout="none")
                    fig.patch.set_facecolor(T.colour("neutral.paper"))
                    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
                    if self.title:
                        ax.text(0.035, 0.945, self.title, ha="left", va="top", fontsize=TITLE_PT, fontweight="bold", color=ink)
                    b.draw(ax, p)
                    ax.text(0.035, 0.055, b.caption, ha="left", va="center", fontsize=CAPTION_PT, color=ink)
                    fig.savefig(os.path.join(frames_dir, f"f{n:05d}.png"), dpi=self.dpi, facecolor=fig.get_facecolor())
                    plt.close(fig)
                    if poster_at is None and p >= 1.0:
                        poster_at = n                      # the first fully-drawn frame: a real frame, so the poster matches the aspect
                    n += 1
        finally:
            ts.restore()
        last = os.path.join(frames_dir, f"f{n - 1:05d}.png")
        for k in range(int(round(TAIL_S * FPS))):      # the final state is HELD, never looped
            shutil.copyfile(last, os.path.join(frames_dir, f"f{n + k:05d}.png"))
        n += int(round(TAIL_S * FPS))
        mp4 = os.path.join(outdir, f"{name}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(frames_dir, "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", mp4], check=True)
        poster = os.path.join(outdir, f"{name}_poster.png")
        shutil.copyfile(os.path.join(frames_dir, f"f{poster_at or 0:05d}.png"), poster)
        files = [mp4, poster]
        if keep_frames:
            kept = os.path.join(outdir, f"{name}_frames")
            shutil.move(frames_dir, kept)
            files.append(kept)
        else:
            for f in os.listdir(frames_dir):
                os.remove(os.path.join(frames_dir, f))
            os.rmdir(frames_dir)
        if os.path.isdir(frames_parent) and not os.listdir(frames_parent):
            os.rmdir(frames_parent)
        return {"files": files, "smallest_pt": round(pt, 2), "frames": n, "seconds": round(n / FPS, 2),
                "poster_aspect": round(self.W / self.H, 3), "frames_dir": frames_parent}
