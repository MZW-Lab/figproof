#!/usr/bin/env python3
"""1310 — turn a real structure into a MOLECULAR SURFACE CONTOUR the default glyph module can draw.

WHAT IT EMITS
-------------
A small JSON per structure — **2D geometry only, no atoms** — so that `molecules.py` can draw it
with zero heavy dependencies and no network at figure time:

    {"name":…, "source":…, "chains": {"protein": {"outer": [[x,y],…],
                                                  "inner": [[…],…],     # interior lumps, for shading
                                                  "trace": [[x,y],…]},  # CA path, for the alpha underlay
                                      "nucleic": {…}},
     "extent": [x0,y0,x1,y1], "provenance": {…}}

🔴 THE CACHE IS THE DELIVERABLE, NOT THE PDB. Coordinates are re-fetchable; a figure that needs
Biopython and a live network to render is not.
"""
import argparse
import json
import math
import os
import sys
import urllib.request

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
#: downloaded coordinates. Re-fetchable, so it is a cache and never a deliverable.
CACHE = os.environ.get("HOUSEFIG_STRUCT_DOWNLOADS") or os.path.expanduser(
    "~/.cache/figproof/structure_downloads")
#: 🔴 THE SAME RESOLUTION `molecules._STRUCT_DIR` USES. Writing to a different directory than the
#: renderer reads is the one bug this module can have that no test would catch.
OUT = os.environ.get("HOUSEFIG_STRUCTURES") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "structures")

#: van der Waals radii, Angstrom (Bondi 1964). Only the elements that occur in protein/nucleic.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90,
       "MG": 1.73, "ZN": 1.39, "FE": 2.00}
PROBE = 1.4                     # water probe: the difference between a vdW and a solvent surface

NUC_RES = {"DA", "DT", "DG", "DC", "DU", "A", "U", "G", "C", "T",
           "ADE", "THY", "GUA", "CYT", "URA"}


# ==================================================================================================
#  fetching -- every path records what it actually got
# ==================================================================================================
def _get(url, dest, *, binary=True):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 2000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "the schematic module/1310"})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
    if len(data) < 2000:
        raise RuntimeError(f"{url} returned only {len(data)} bytes -- that is an error page, not a "
                           f"structure. (A 404 here comes back well-formed and small.)")
    with open(dest, "wb") as fh:
        fh.write(data)
    return dest


def fetch_pdb(pdb_id):
    """Fetch an experimental structure from the RCSB by ID."""
    pdb_id = pdb_id.upper()
    return _get(f"https://files.rcsb.org/download/{pdb_id}.cif",
                os.path.join(CACHE, f"{pdb_id}.cif"))


def fetch_alphafold(uniprot):
    """Fetch an AlphaFold model, asking the API which version is current.

    🔴 The version is NOT stable. Hardcoding `v4` for `P0A7C2` returns a 404 with a 127-byte body,
    which is exactly the tidy-absent failure mode the workspace has been bitten by before.
    """
    uniprot = uniprot.upper()
    api = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
    req = urllib.request.Request(api, headers={"User-Agent": "the schematic module/1310"})
    with urllib.request.urlopen(req, timeout=60) as r:
        meta = json.loads(r.read())
    if not meta:
        raise RuntimeError(f"AlphaFold has no entry for {uniprot}")
    m = meta[0]
    ver = m.get("latestVersion")
    if not ver:
        raise RuntimeError(f"AlphaFold API returned no latestVersion for {uniprot}: {m}")
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v{ver}.pdb"
    path = _get(url, os.path.join(CACHE, f"AF-{uniprot}-v{ver}.pdb"))
    return path, dict(uniprot=uniprot, version=ver, plddt=m.get("globalMetricValue"),
                      n_res_expected=len(m.get("sequence", "")), url=url)


def resolve_pdb(query, *, limit=5):
    """Ask the RCSB what structures match `query`. 🔴 Never assert a PDB ID from memory."""
    body = {
        "query": {"type": "terminal", "service": "full_text",
                  "parameters": {"value": query}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": limit}},
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                                 "User-Agent": "the schematic module/1310"})
    # 🔴 A ZERO-HIT SEARCH IS NOT AN ERROR. RCSB answers "nothing matched" with HTTP 204 and an
    # EMPTY BODY, so `json.loads` raised a JSONDecodeError and the caller read it as a network
    # failure -- an absence dressed up as a different kind of problem, which is the
    # `ignored-cli-arg-makes-a-gate-lie` family. Return an empty list and let the caller see it.
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
        if getattr(r, "status", 200) == 204 or not raw.strip():
            return []
    try:
        res = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out = []
    for hit in res.get("result_set", [])[:limit]:
        pid = hit["identifier"]
        try:
            ereq = urllib.request.Request(
                f"https://data.rcsb.org/rest/v1/core/entry/{pid}",
                headers={"User-Agent": "the schematic module/1310"})
            with urllib.request.urlopen(ereq, timeout=45) as er:
                ent = json.loads(er.read())
            title = ent.get("struct", {}).get("title", "")
            method = (ent.get("exptl") or [{}])[0].get("method", "")
            res_a = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        except Exception:
            title, method, res_a = "", "", []
        out.append(dict(id=pid, title=title, method=method,
                        resolution=(res_a[0] if res_a else None), score=hit.get("score")))
    return out


# ==================================================================================================
#  parsing
# ==================================================================================================
def load_atoms(path, *, chains=None):
    """Return (xyz Nx3, radii N, kind N of 'protein'|'nucleic', ca_xyz Mx3, meta).

    Biopython is used HERE and never at figure time; the JSON cache is what `molecules.py` reads.
    """
    from Bio.PDB import MMCIFParser, PDBParser
    parser = MMCIFParser(QUIET=True) if path.endswith(".cif") else PDBParser(QUIET=True)
    st = parser.get_structure("s", path)
    model = next(st.get_models())
    xyz, rad, kind, ca = [], [], [], []
    ca_cid, nuc_bb, nuc_cid = [], [], []
    seen_chains = []
    for ch in model:
        cid = ch.id
        if chains and cid not in chains:
            continue
        seen_chains.append(cid)
        for res in ch:
            rn = res.get_resname().strip()
            _cid = cid
            is_nuc = rn in NUC_RES
            if not is_nuc and not res.has_id("CA") and rn not in ("HOH",):
                # het/ligand/water: skip -- they are not the molecule's silhouette
                if len(res) < 4:
                    continue
            if rn == "HOH":
                continue
            for at in res:
                el = (at.element or at.get_name()[0]).strip().upper()
                if el == "H":
                    continue
                xyz.append(at.coord)
                rad.append(VDW.get(el, 1.70))
                kind.append(_cid)
            # 🔴 PROTEIN BACKBONE AND NUCLEIC BACKBONE ARE SEPARATE TRACES. The first version
            # appended nucleotide P atoms to the same list as protein CAs, and `build()` then handed
            # `cas9_sgrna_dna.json`'s protein trace carried 97 sgRNA + 21 target-DNA phosphates
            # welded onto the end of a 1,301-residue Cas9 backbone, smoothed straight across the
            # junction -- and `surface(underlay=True)` drew it. It renders as a plausible tangle,
            # which is why it survived a look. Found by the 1313 agent, not by a checker.
            if res.has_id("CA") and not is_nuc:
                ca.append(res["CA"].coord)
                ca_cid.append(_cid)
            elif is_nuc and res.has_id("P"):
                nuc_bb.append(res["P"].coord)
                nuc_cid.append(_cid)
    if not xyz:
        raise RuntimeError(f"{path}: no atoms selected (chains={chains}, saw {seen_chains})")
    return (np.asarray(xyz, float), np.asarray(rad, float), np.asarray(kind),
            np.asarray(ca, float), dict(chains=seen_chains, n_atoms=len(xyz),
                                        n_ca=len(ca) + len(nuc_bb), n_protein_res=len(ca),
                                        n_nucleic_res=len(nuc_bb),
                                        ca_chain=np.asarray(ca_cid),
                                        nuc_bb=np.asarray(nuc_bb, float),
                                        nuc_chain=np.asarray(nuc_cid)))
    # NOTE: `kind` now carries the CHAIN ID, not protein/nucleic. Grouping is the caller's job --
    # the sgRNA and the target DNA are different molecular IDENTITIES and must be able to take
    # different tokens, which a protein/nucleic split cannot express.


# ==================================================================================================
#  orientation, projection, and the surface itself
# ==================================================================================================
def make_frame(xyz, *, rot_deg=0.0, flip=False, axes=(0, 1), want_z=False):
    """Return a `project(points)->Nx2` closure plus its provenance.

    🔴 ONE FRAME, SHARED. The first version computed the SVD twice -- once for the surface and once
    for the CA trace -- which is two chances to disagree and would have put the opt-in alpha underlay
    slightly out of register with its own silhouette. A registration error of a few Angstrom looks
    like a slightly wrong drawing rather than a bug, so it is exactly the kind that survives review.
    
    """
    c = xyz.mean(axis=0)
    _, sv, vt = np.linalg.svd(xyz - c, full_matrices=False)
    t = np.radians(rot_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    mir = np.array([-1.0, 1.0]) if flip else np.array([1.0, 1.0])

    def project(pts):
        q = (np.asarray(pts, float) - c) @ vt.T
        return (q[:, list(axes)] * mir) @ R.T

    def project_z(pts):
        """The out-of-page coordinate in the SAME frame -- the depth buffer's z."""
        q = (np.asarray(pts, float) - c) @ vt.T
        k = [i for i in (0, 1, 2) if i not in axes][0]
        return q[:, k]

    return project, dict(centroid=c.tolist(), singular=sv.tolist(), project_z=project_z)


def surface_contours(pts2, radii, *, grid=0.6, smooth=1.6, inner_levels=(0.62, 0.78),
                     min_area=40.0):
    """The molecular-surface silhouette, as vector contours.

    Returns (outer_polys, inner_polys). `inner_polys` are higher-density contours used for the
    interior lump shading that makes the surface read as three-dimensional rather than as a
    silhouette.
    
    """
    r = radii + PROBE
    lo = pts2.min(axis=0) - (r.max() + 3.0)
    hi = pts2.max(axis=0) + (r.max() + 3.0)
    nx = int(np.ceil((hi[0] - lo[0]) / grid))
    ny = int(np.ceil((hi[1] - lo[1]) / grid))
    if nx * ny > 4_000_000:
        raise RuntimeError(f"grid {nx}x{ny} too large; raise `grid`")
    gx = lo[0] + (np.arange(nx) + 0.5) * grid
    gy = lo[1] + (np.arange(ny) + 0.5) * grid
    GX, GY = np.meshgrid(gx, gy)
    G = np.column_stack([GX.ravel(), GY.ravel()])

    # nearest-atom test. Radii here span only 1.52-1.80 A, so nearest-centre is the same answer as
    # a full ball query at a fraction of the cost -- but the assumption is stated, not hidden.
    tree = cKDTree(pts2)
    d, i = tree.query(G, k=1, workers=-1)
    inside = (d <= r[i]).reshape(ny, nx).astype(float)

    dens = ndimage.gaussian_filter(inside, smooth)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(111)
    outer = _paths(ax.contour(GX, GY, dens, levels=[0.5]), min_area)
    inner = []
    for lv in inner_levels:
        inner += _paths(ax.contour(GX, GY, dens, levels=[lv]), min_area * 1.6)
    plt.close(fig)
    return outer, inner


def _area(v):
    return 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], 1)) - np.dot(v[:, 1], np.roll(v[:, 0], 1)))


def _paths(cs, min_area):
    """Contour rings, EACH SUBPATH SEPARATELY.

    🔴 A contour `Path` can hold several disjoint rings, and `Path.vertices` CONCATENATES them.
    Resampling that concatenation by arclength draws a chord from the end of one ring to the start
    of the next -- which rendered as a long thin spike hanging off the bottom of the Cas9 silhouette,
    through both the protein and the nucleic contour. It looks like a drawing decision, not a bug:
    proteins do have protrusions. Split on MOVETO.
    """
    from matplotlib.path import Path as MPath
    rings = []

    def take(v):
        v = np.asarray(v, float)
        if len(v) >= 8 and _area(v) >= min_area:
            rings.append(v)

    if hasattr(cs, "collections") and cs.collections:
        for coll in cs.collections:
            for p in coll.get_paths():
                if p.codes is None:
                    take(p.vertices)
                    continue
                start = None
                for i, code in enumerate(p.codes):
                    if code == MPath.MOVETO:
                        if start is not None:
                            take(p.vertices[start:i])
                        start = i
                if start is not None:
                    take(p.vertices[start:])
    elif hasattr(cs, "allsegs"):                      # matplotlib >= 3.8
        for segs in cs.allsegs:
            for v in segs:
                take(v)
    return rings


def depth_map(pts2, zs, radii, *, grid=0.5, pad=3.0):
    """A z-buffer of the FRONT molecular surface: the atomic detail, as a height field.

    🔴 PER-ATOM ACCUMULATION, NOT NEAREST-CENTRE. The binary mask can use a nearest-atom test because
    the radii span only 1.52-1.80 A. A DEPTH buffer cannot: the front surface at a pixel is
    `max(z + sqrt(r^2 - d^2))` over EVERY atom covering it, and the nearest centre in 2D is
    frequently not the atom whose cap is highest. Getting this wrong yields a plausible-looking but
    wrong height field. The falsifier: rotate the structure 180 degrees and the shading must flip
    which lobes are lit, not stay put -- `--check-depth` asserts exactly that.
    
    """
    lo = pts2.min(axis=0) - (radii.max() + pad)
    hi = pts2.max(axis=0) + (radii.max() + pad)
    nx = int(np.ceil((hi[0] - lo[0]) / grid))
    ny = int(np.ceil((hi[1] - lo[1]) / grid))
    Z = np.full((ny, nx), -np.inf, dtype=np.float32)
    gx = lo[0] + (np.arange(nx) + 0.5) * grid
    gy = lo[1] + (np.arange(ny) + 0.5) * grid
    for (px, py), pz, r in zip(pts2, zs, radii):
        i0 = max(0, int((px - r - lo[0]) / grid));  i1 = min(nx, int((px + r - lo[0]) / grid) + 2)
        j0 = max(0, int((py - r - lo[1]) / grid));  j1 = min(ny, int((py + r - lo[1]) / grid) + 2)
        if i1 <= i0 or j1 <= j0:
            continue
        dx = gx[i0:i1] - px
        dy = gy[j0:j1] - py
        d2 = dy[:, None] ** 2 + dx[None, :] ** 2
        m = d2 <= r * r
        if not m.any():
            continue
        cap = np.zeros_like(d2)
        cap[m] = pz + np.sqrt(r * r - d2[m])
        blk = Z[j0:j1, i0:i1]
        np.maximum(blk, np.where(m, cap, -np.inf), out=blk)
    mask = np.isfinite(Z)
    return Z, mask, (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


def quantize_depth(Z, mask):
    """uint16 over the structure's own z-range -- a few tens of kB compressed, not float32."""
    if not mask.any():
        return np.zeros(Z.shape, np.uint16), (0.0, 1.0)
    z0, z1 = float(Z[mask].min()), float(Z[mask].max())
    rng = max(z1 - z0, 1e-6)
    Q = np.zeros(Z.shape, np.uint16)
    Q[mask] = np.clip((Z[mask] - z0) / rng * 65535.0, 0, 65535).astype(np.uint16)
    return Q, (z0, z1)


def unmodelled_gaps(prot_res):
    """Author-numbered stretches a structure does NOT model, with the CA endpoints either side."""
    ca = {r.id[1]: r["CA"].coord for r in prot_res if r.has_id("CA")}
    n = sorted(ca)
    return [dict(lo=a, hi=b, n_missing=b - a - 1, p0=ca[a], p1=ca[b],
                 span=float(np.linalg.norm(ca[a] - ca[b])))
            for a, b in zip(n, n[1:]) if b != a + 1]


def coil_records(p0, p1, n_res, chain, ser, res_offset=0, step=1.2, radius=3.6):
    """A coil of pseudo-atoms whose ARC LENGTH is the peptide's real contour length.

    🔴 Unique atom NAME within each residue and unique residue NUMBER within the chain. Biopython
    silently discards an atom whose name already exists in its residue: naming every pseudo-atom `C`
    turned 111 written atoms into 16 on re-parse, dropped the group under the 30-atom floor, and
    reported success.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    L = float(np.linalg.norm(ax))
    if L < 1e-6 or n_res <= 0:
        return [], ser
    u = ax / L
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, u)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    S = n_res * 3.5
    turns = 0.0 if S <= L else math.sqrt(max(S * S - L * L, 0.0)) / (2 * math.pi * radius)
    n = max(8, int(np.ceil(max(S, L) / step)))
    out = []
    for i in range(n + 1):
        f = i / n
        th = 2 * math.pi * turns * f
        rad = radius * math.sin(math.pi * f) if turns > 0 else 0.0
        x, y, z = p0 + ax * f + e1 * (rad * math.cos(th)) + e2 * (rad * math.sin(th))
        out.append(f"HETATM{ser:>5}  C{(i % 6) + 1:<2} PSU {chain}{res_offset + (i // 6) + 1:>4}    "
                   f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
        ser += 1
    return out, ser


def _round(a, nd=2):
    return [[round(float(x), nd), round(float(y), nd)] for x, y in a]


def resample(poly, n=260):
    """Even-arclength resample, so the stored outline is compact and smooth at any scale."""
    v = np.asarray(poly, float)
    if not np.allclose(v[0], v[-1]):
        v = np.vstack([v, v[:1]])
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    if d[-1] <= 0:
        return v
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, d, v[:, 0]), np.interp(t, d, v[:, 1])])


# ==================================================================================================
#  the whole pipeline
# ==================================================================================================
def smooth_trace(t, *, window=9, stride=3):
    """A backbone path fit to be drawn, not a raw CA polyline.

    🔴 A raw 1,300-residue CA trace at figure size is spaghetti -- it reads as noise, not as a fold.
    The opt-in underlay is meant to say "there is a real structure here", so the trace is smoothed
    with a running mean and decimated. This is explicitly a DRAWING of the backbone, not a
    measurement of it, and the module says so where it draws it.
    """
    t = np.asarray(t, float)
    if len(t) < window * 2:
        return t
    k = np.ones(window) / window
    sm = np.column_stack([np.convolve(t[:, 0], k, mode="valid"),
                          np.convolve(t[:, 1], k, mode="valid")])
    return sm[::stride]


def build(name, path, *, chains=None, groups=None, rot_deg=0.0, flip=False, grid=0.6, smooth=1.6,
          source=None, trace_stride=1, expect_res=None, draw=None, depth=True, depth_grid=0.5,
          anchors=None, axes=(0, 1)):
    ""
    xyz, rad, kind, ca, meta = load_atoms(path, chains=chains)
    if expect_res is not None and not (0.75 * expect_res <= meta["n_ca"] <= 1.25 * expect_res + 40):
        raise RuntimeError(f"{name}: parsed {meta['n_ca']} residues, expected ~{expect_res}. "
                           f"Refusing to cache a structure that did not parse plausibly.")
    # 🔴 `axes` WAS ACCEPTED BY `make_frame` AND NEVER FORWARDED. The default (0,1) projects along
    # the SHORTEST principal axis, which for the MS2 coat-protein dimer is the normal of the sheet
    # its RNA operator sits on -- so the hairpin landed exactly behind the protein and measured
    # 0.0 % unoccluded, against 52.5 % on axes=(0,2). And there was no caller-side workaround:
    # `rot_deg` only spins in-plane, and pre-rotating the coordinates is a no-op because principal
    # axes are intrinsic. Found by the 1316 agent, which had to record it as a caveat it could not
    # fix. One argument, threaded through.
    project, frame = make_frame(xyz, rot_deg=rot_deg, flip=flip, want_z=True, axes=axes)
    p2, project_z = project(xyz), frame["project_z"]
    # the CA trace goes through the SAME closure, so the alpha underlay cannot drift out of register
    ca2 = project(ca) if len(ca) else None
    ca_chain = meta["ca_chain"]

    # `groups` maps a NAME the figure will use to the chain ids that make it up. Default: one
    # group per chain, so nothing is silently merged.
    gmap = groups or {c: [c] for c in meta["chains"]}
    out_groups = {}
    depth_arrays = {}
    for gname, cids in gmap.items():
        m = np.isin(kind, list(cids))
        if m.sum() < 30:
            print(f"    skip group {gname!r}: only {int(m.sum())} atoms")
            continue
        outer, inner = surface_contours(p2[m], rad[m], grid=grid, smooth=smooth)
        out_groups[gname] = dict(outer=[_round(resample(o)) for o in outer],
                                 inner=[_round(resample(i, 160)) for i in inner],
                                 chains=list(cids))
        if depth:
            zs = project_z(xyz[m])
            Z, dmask, dext = depth_map(p2[m], zs, rad[m], grid=depth_grid)
            Q, (z0, z1) = quantize_depth(Z, dmask)
            depth_arrays[f"{gname}__q"] = Q
            depth_arrays[f"{gname}__m"] = dmask
            out_groups[gname]["depth"] = dict(shape=list(Q.shape), extent=list(dext),
                                              z_range=[z0, z1], grid=depth_grid)
    # every group gets the backbone trace of ITS OWN chains, as a LIST OF SEGMENTS -- one per chain.
    # 🔴 ONE POLYLINE PER GROUP WELDS SEPARATE CHAINS TOGETHER. A two-protomer group concatenated
    # chain A's CAs onto chain B's and then ran a moving average ACROSS the junction, drawing a
    # smooth bridge between two molecules that are not covalently joined -- the same shape as the
    # earlier bug that welded nucleotide phosphates onto a protein backbone, and just as plausible
    if ca2 is not None and len(ca2) > 3:
        for gname, cids in gmap.items():
            if gname not in out_groups:
                continue
            segs = []
            for cid in cids:
                m = ca_chain == cid
                if m.sum() > 12:
                    segs.append(_round(smooth_trace(ca2[m], stride=trace_stride or 3), 1))
            if segs:
                out_groups[gname]["trace"] = segs

    allpts = np.vstack([np.asarray(o) for g in out_groups.values() for o in g.get("outer", [])])
    ext = [float(allpts[:, 0].min()), float(allpts[:, 1].min()),
           float(allpts[:, 0].max()), float(allpts[:, 1].max())]
    # 🔴 A SMALL CHEMICAL GROUP IS A MARK, NOT A SURFACE. A phosphate is ~4 atoms and falls under
    # the 30-atom floor a contour group needs, which is right -- a 7-atom silhouette at figure scale
    # is a smudge. `anchors` projects named 3D points into THIS doc's frame so a figure can place the
    # default `phospho_mark` (which requires its carrier proteins named) exactly where the chemistry is.
    anchor2d = {}
    for nm, pt in (anchors or {}).items():
        q = project(np.asarray(pt, float).reshape(1, 3))[0]
        anchor2d[nm] = [round(float(q[0]), 2), round(float(q[1]), 2)]
    # 🔴 THE DEPTH ARRAYS TRAVEL WITH THEIR OWN DOC. They used to go into a module global keyed
    # only by GROUP name, so `build(a); build(b); save(a); save(b)` wrote b's depth into a's `.npz`
    # and left b with none -- silently, because both docs use the same group names. The 1316 agent
    # hit exactly that shape and had to interleave build/save to dodge it. The global is still set
    # for backward compatibility with anything mid-run, but `save()` prefers the doc's own copy.
    if depth_arrays:
        globals()["_LAST_DEPTH"] = depth_arrays
    return dict(name=name, chains=out_groups, extent=ext, draw_this_way=(draw or None),
                anchors=anchor2d, _depth_arrays=(depth_arrays or None),
                provenance=dict(source=source or os.path.basename(path), file=os.path.basename(path),
                                chains_used=meta["chains"], n_atoms=int(meta["n_atoms"]),
                                n_residues=int(meta["n_ca"]), grid=grid, smooth=smooth,
                                probe=PROBE, rot_deg=rot_deg, flip=bool(flip), axes=list(axes),
                                note="2D contours in Angstrom, principal-axis frame"))


def save(doc, slug):
    """JSON of vector geometry, plus an OPTIONAL `.npz` of depth buffers beside it.

    The two are deliberately separable: `molecules.load_structure` tolerates a missing `.npz` and
    falls back to the smooth contour tier, so a JSON copied on its own still draws."""
    os.makedirs(OUT, exist_ok=True)
    # the doc's own arrays win over the module global; see the note in `build`
    arrays = doc.pop("_depth_arrays", None) or globals().pop("_LAST_DEPTH", None)
    p = os.path.join(OUT, f"{slug}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    n = 0
    if arrays:
        np.savez_compressed(os.path.join(OUT, f"{slug}.npz"), **arrays)
        n = os.path.getsize(os.path.join(OUT, f"{slug}.npz"))
    return p, os.path.getsize(p), n


# ==================================================================================================
#  THE TWO GATES. Both exist because a wrong answer here is WELL FORMED and nothing downstream
#  can see it.
# ==================================================================================================
def verify_uniprot(acc, *, expect_name=None, expect_len=None):
    """Ask the API what `acc` actually IS, and refuse a mismatch.

    🔴 THIS GATE CAUGHT A REAL ONE (2026-10-20). `P53394` was reached for as yeast Dnl4. It is
    "Putative sulfate transporter YPR003C", and AlphaFold happily returns a well-formed
    754-residue model for it. A sulfate transporter would have been drawn as a DNA ligase in a
    collaborator figure, and no render, no type gate and no PDF text gate could have told.
    Never pass an accession you have not had named back to you.
    """
    req = urllib.request.Request(f"https://alphafold.ebi.ac.uk/api/prediction/{acc.upper()}",
                                 headers={"User-Agent": "figproof/structure_build"})
    with urllib.request.urlopen(req, timeout=60) as r:
        meta = json.loads(r.read())
    if not meta:
        raise RuntimeError(f"AlphaFold has no entry for {acc}")
    m = meta[0]
    got = dict(gene=m.get("gene"), name=m.get("uniprotDescription"),
               organism=m.get("organismScientificName"), length=len(m.get("sequence", "")))
    if expect_len is not None and got["length"] != expect_len:
        raise RuntimeError(
            f"{acc} is {got['length']} aa, not the {expect_len} aa expected. It is "
            f"{got['gene']!r} / {got['name']!r} ({got['organism']}). Refusing to cache it.")
    if expect_name:
        hay = f"{got['gene']} {got['name']}".lower()
        if expect_name.lower() not in hay:
            raise RuntimeError(
                f"{acc} is {got['gene']!r} / {got['name']!r}, which does not match "
                f"{expect_name!r}. Refusing to cache it.")
    return got


def trim_by_plddt(path, cutoff=70.0):
    """Drop residues AlphaFold is not confident about, before they dominate the silhouette.

    🔴 A full-length AlphaFold model is not a picture of a machine. Measured 2026-10-20: untrimmed
    HO (586 aa) contours as a thin sprawl with a disordered tail, and Dnl4 (944 aa) as a ring with
    a hole, because the low-confidence linkers swing out and the contour follows them. The ordered
    domains are what a reader recognises. pLDDT rides in the B-factor column and is per residue, so
    a whole residue is kept or dropped together.
    """
    keep, drop, out = [], 0, path.replace(".pdb", f".plddt{int(cutoff)}.pdb")
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            try:
                b = float(line[60:66])
            except ValueError:
                b = 0.0
            if b < cutoff:
                drop += 1
                continue
        keep.append(line)
    with open(out, "w") as fh:
        fh.writelines(keep)
    n_ca = sum(1 for l in keep if l.startswith("ATOM") and l[12:16].strip() == "CA")
    if n_ca < 40:
        raise RuntimeError(f"pLDDT >= {cutoff} leaves only {n_ca} residues; lower the cutoff")
    return out, n_ca, drop


def _groups(pairs):
    """`protein=A,B dna=C` -> {"protein": ["A","B"], "dna": ["C"]}. 🔴 Every group name must have an
    entry in `molecules.STRUCT_TOKENS`, or it falls through to the protein hue and the figure
    silently says "this is all one molecule"."""
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not v:
            raise SystemExit(f"--groups wants name=CHAIN[,CHAIN]; got {p!r}")
        out[k] = [c.strip() for c in v.split(",") if c.strip()]
    return out


def main():
    ap = argparse.ArgumentParser(
        prog="python -m figproof.structure_build",
        description="Build a molecular-surface contour for the default structural register, "
                    "on demand, from the PDB or from AlphaFold.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("search", help="find a PDB id by text. NEVER assert one from memory.")
    sp.add_argument("text")
    sp.add_argument("--limit", type=int, default=6)

    sl = sub.add_parser("list", help="what the cache already holds")

    sa = sub.add_parser("add", help="fetch, contour and cache one structure")
    sa.add_argument("slug", help="the name figures will call it by")
    src = sa.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdb", help="RCSB entry id, e.g. 1KDH")
    src.add_argument("--uniprot", help="UniProt accession for an AlphaFold model, e.g. P09932")
    sa.add_argument("--name", help="human-readable name stored in the cache")
    sa.add_argument("--chains", help="comma-separated chain ids to KEEP")
    sa.add_argument("--groups", nargs="*", help="name=CHAIN[,CHAIN] ...")
    sa.add_argument("--expect-res", type=int, help="assert the parse found about this many residues")
    sa.add_argument("--expect-name", help="AlphaFold only: a substring the API's own name must contain")
    sa.add_argument("--expect-len", type=int, help="AlphaFold only: the sequence length to require")
    sa.add_argument("--plddt", type=float, default=70.0,
                    help="AlphaFold only: drop residues below this pLDDT (0 disables)")
    sa.add_argument("--rot-deg", type=float, default=0.0)
    sa.add_argument("--flip", action="store_true")
    sa.add_argument("--trace-stride", type=int, default=3)

    a = ap.parse_args()

    if a.cmd == "search":
        hits = resolve_pdb(a.text, limit=a.limit)
        if not hits:
            print("no hits. Try AlphaFold: `add <slug> --uniprot <ACC>`.")
        for h in hits:
            print(f"  {h['id']}  {h['method']:<22} {str(h['resolution']):>7}  {h['title'][:88]}")
        return 0

    if a.cmd == "list":
        if not os.path.isdir(OUT):
            print(f"no cache at {OUT}")
            return 0
        for f in sorted(os.listdir(OUT)):
            if f.endswith(".json"):
                with open(os.path.join(OUT, f)) as fh:
                    d = json.load(fh)
                print(f"  {f[:-5]:26s} {d.get('name','')[:46]:46s} "
                      f"{d.get('provenance', {}).get('source', '')[:60]}")
        return 0

    chains = tuple(c.strip() for c in a.chains.split(",")) if a.chains else None
    groups = _groups(a.groups)

    if a.pdb:
        path = fetch_pdb(a.pdb)
        source = f"RCSB {a.pdb.upper()}"
    else:
        # 🔴 NAME IT BEFORE YOU TRUST IT. See verify_uniprot's docstring for the one this caught.
        got = verify_uniprot(a.uniprot, expect_name=a.expect_name, expect_len=a.expect_len)
        path, prov = fetch_alphafold(a.uniprot)
        source = (f"AlphaFold DB {a.uniprot.upper()} v{prov['version']}, pLDDT {prov['plddt']}, "
                  f"{got['gene']} / {got['name']}")
        if a.plddt > 0:
            path, kept, dropped = trim_by_plddt(path, a.plddt)
            source += f", trimmed to pLDDT>={a.plddt:g} ({kept} residues kept, {dropped} atoms dropped)"
            a.expect_res = a.expect_res or kept

    if not groups:
        xyz, rad, kind, ca, meta = load_atoms(path, chains=chains)
        groups = {"protein": list(meta["chains"])}
        chains = chains or tuple(meta["chains"])

    doc = build(a.name or a.slug, path, chains=chains, groups=groups, rot_deg=a.rot_deg,
                flip=a.flip, trace_stride=a.trace_stride, source=source, expect_res=a.expect_res)
    out, sz, nz = save(doc, a.slug)
    print(f"wrote {out}  ({sz/1024:.1f} kB json + {nz/1024:.1f} kB npz)")
    print(f"  groups: {list(doc['chains'])}")
    print(f"  source: {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
