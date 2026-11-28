"""figproof.revdiff — the scope check for a "change exactly this" revision: what changed OUTSIDE the regions that were asked for?

    python -m figproof.revdiff --before before.png --after after.png --allow "x,y,w,h;x,y,w,h" --out diff.png [--tol 32]

Regions are fractions 0..1 of the BEFORE image, measured from its top-left. The diff image is grey where nothing changed, red where a pixel
changed outside every allowed region, blue where it changed inside one, with the allowed regions boxed in green; `<out>.json` holds the
numbers. A change of the figure's SHAPE is reported first, because resizing moves everything and is itself a layout change.

How to use it on a revision: render the current figure and keep that PNG as `before`, write down the regions the request covers, make the
change, render again, and run this. Every red pixel is a change nobody asked for: undo it, or keep it only if the requested change forced
it and say so. For a figure-wide request (one colour everywhere), make that change first, render it as the new `before`, then the rest.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

GRID = 8                 # the hot-spot report divides the page into GRID x GRID cells
SCOPE_PX = 16            # more changed pixels than this outside the allowed regions is a scope finding. STRICTER than upstream, which
                         # flagged only above 0.05 % of the page: a stray 7 pt word at 600 dpi changes ~0.02 % of a 183 mm figure and
                         # passed it (caught by this module's own plant test). 16 px leaves room for a few anti-aliasing pixels above tol.


def _rgb_on_white(im):
    im = im.convert("RGBA")
    page = Image.new("RGBA", im.size, (255, 255, 255, 255))
    page.alpha_composite(im)
    return page.convert("RGB")


def _parse_allow(allow):
    if isinstance(allow, str):
        allow = [tuple(float(v) for v in part.split(",")) for part in allow.split(";") if part.strip()]
    regions = [tuple(r) for r in (allow or ())]
    for r in regions:
        if len(r) != 4:
            raise ValueError(f"an allowed region is x,y,w,h in fractions of the before image, not {r}")
    return regions


def diff(before, after, allow=(), tol=32, out=None):
    """Compare two renders. Returns {before, after, size_changed, aspect_changed, outside_pct, inside_pct, hot, scope_clean}; writes the
    diff PNG and `<out>.json` when `out` is given."""
    a = _rgb_on_white(Image.open(before))
    b0 = Image.open(after)
    W, H = a.size
    b = _rgb_on_white(b0)
    if b.size != (W, H):
        b = b.resize((W, H), Image.BILINEAR)
    da = np.asarray(a, dtype=np.int16)
    db = np.asarray(b, dtype=np.int16)
    changed = np.abs(da - db).max(axis=2) > tol

    regions = _parse_allow(allow)
    inside = np.zeros((H, W), dtype=bool)
    boxes = []
    for x, y, w, h in regions:
        x0, y0, x1, y1 = int(round(x * W)), int(round(y * H)), int(round((x + w) * W)), int(round((y + h) * H))
        inside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        boxes.append((x0, y0, x1, y1))
    outside = ~inside

    n_out, n_in = int(outside.sum()), int(inside.sum())
    outside_px = int((changed & outside).sum())
    outside_pct = 100.0 * outside_px / max(1, n_out)
    inside_pct = 100.0 * int((changed & inside).sum()) / max(1, n_in)

    hot = []
    for gy in range(GRID):
        for gx in range(GRID):
            ys = slice(gy * H // GRID, (gy + 1) * H // GRID)
            xs = slice(gx * W // GRID, (gx + 1) * W // GRID)
            tot = int(outside[ys, xs].sum())
            if tot:
                frac = int((changed[ys, xs] & outside[ys, xs]).sum()) / tot
                if frac > 0.002:
                    hot.append({"region": [round(gx / GRID, 3), round(gy / GRID, 3), round(1 / GRID, 3), round(1 / GRID, 3)],
                                "changed": round(100 * frac, 2)})
    hot = sorted(hot, key=lambda q: -q["changed"])[:12]

    ar = lambda s: s[0] / s[1]   # noqa: E731
    res = {"before": [W, H], "after": list(b0.size), "size_changed": b0.size != (W, H),
           "aspect_changed": abs(ar((W, H)) / ar(b0.size) - 1) > 0.002,
           "outside_px": outside_px, "outside_pct": round(outside_pct, 4), "inside_pct": round(inside_pct, 2), "hot": hot, "tol": tol,
           "allow": [list(r) for r in regions]}
    res["scope_clean"] = not (outside_px > SCOPE_PX or res["aspect_changed"])

    if out:
        grey = (235 - (255 - da.mean(axis=2)) * 0.35).clip(0, 255).astype(np.uint8)
        img = np.repeat(grey[:, :, None], 3, axis=2)
        img[changed & outside] = (230, 30, 30)
        img[changed & inside] = (40, 90, 220)
        im = Image.fromarray(img, "RGB")
        d = ImageDraw.Draw(im)
        for box in boxes:
            d.rectangle(box, outline=(26, 158, 58), width=max(2, W // 600))
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        im.save(out)
        with open(os.path.splitext(out)[0] + ".json", "w") as fh:
            json.dump(res, fh, indent=1)
    return res


def report(res, out=None):
    lines = []
    if res["aspect_changed"]:
        lines.append(f"SIZE: the figure's shape changed ({res['before']} -> {res['after']}); every position moved. Was a resize asked for?")
    elif res["size_changed"]:
        lines.append(f"size: rendered at a different resolution ({res['before']} -> {res['after']}); compared after scaling.")
    lines.append(f"outside the allowed regions: {res['outside_px']} pixels changed ({res['outside_pct']:.3f}%); "
                 f"inside: {res['inside_pct']:.1f}%.")
    lines += [f"  changed {h['changed']}% in region {','.join(str(v) for v in h['region'])}" for h in res["hot"]]
    lines.append("scope: clean (nothing outside the allowed regions changed)." if res["scope_clean"] else
                 "SCOPE: changes outside what was asked. Look at the red in " + (out or "the diff image") +
                 " and undo each one nobody asked for, or say why the requested change forced it.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--allow", default="", help='"x,y,w,h;..." in fractions of the before image')
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=int, default=32, help="largest per-channel difference (0-255) that still counts as unchanged")
    a = ap.parse_args(argv)
    res = diff(a.before, a.after, a.allow, a.tol, a.out)
    print(report(res, a.out))
    print("wrote", a.out)
    return 0 if res["scope_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
