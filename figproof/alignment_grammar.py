"""alignment_grammar — THE default implementation of the MAGESTIC donor-alignment figure.

🔴 FOUR RULES THAT ARE NOT NEGOTIABLE
  1. **Draw the product, not the oligo.** The `designed` row is the REPAIRED ALLELE — arms with the
     real 420-nt cassette spliced in, `FLANK` nt shown at each junction and the middle elided. A
     donor oligo is not what the cell carries, and a figure of the oligo answers a question nobody
     asked. (`the schematic module` §8.4 rule 5 already said this; 1212 violated it.)
  2. **Draw the PAMs that were AVAILABLE, not only the one used.** Open boxes over every NGG (sense,
     `+` above) and CCN (antisense, `-` below) in the window; the chosen one filled. Without this a
     reader cannot check the guide that was *not* chosen, which is the entire guide-selection
     argument.
  3. **Draw the best residual site, ALWAYS.** The shipped grammar drew it only when the insertion
     splits the protospacer. That condition is wrong: `YPR010C_RPA135_res218` splits its protospacer
     and still carries a CFD 0.676 site elsewhere in the arms. Whatever window the scorer actually
     returns is marked, or the number on the figure is unverifiable from the figure.
  4. **Nothing is hand-transcribed.** A separate extractor pulls every base from the order file and
     the designer's own loaders. This module only draws what it is handed.

USAGE
    from alignment_grammar import AlignmentPanel, draw_panel
    draw_panel(ax, AlignmentPanel(**payload_from_your_extractor))
See `the schematic module` §8 for the grammar, `the figure standard` for the footer/legend/sidecar rules that
still apply on top, and run `figproof.qa` after rendering.
"""
from dataclasses import dataclass, field

from . import glyphs as _G
from .core import data_text

# --- the semantic colour contract (the schematic module §1 + §8.3; do not hard-code elsewhere) --------
# grammar); the rest are DECLARED layer-local constants, unchanged, so the 719 style stays as it was. Two of them share a hex with another
_SEM, _STR = _G.TOK["palette"]["semantic"], _G.TOK["palette"]["structural"]
INK = _STR["ink"]       # linework and text (token neutral ink)
AA = _SEM["guide"]      # amino-acid rows (token guide)
GUIDE = _SEM["guide"]   # protospacer shading (token guide)
PAMC = _SEM["pam"]      # PAM (token pam) -- was #E69F00, the SAME hex as `barcode`: one hue, two
                        # molecular identities. Promoted to a searched token 2026-09-04; see
                        # tokens.json `meaning.pam` for the search and the failed first pick.
CHG_GUIDE = _SEM["edit"]    # a base change that breaks the guide match (token edit)
CHG_OTHER = "#D55E00"   # layer-local: a base change made for another reason
CASS = "#CC79A7"    # layer-local: the inserted cassette
BLOCK = "#7A0E2E"   # layer-local: unrecodable Trp/Met
RESID = _STR["rule"]    # the best residual site box (token rule)
MM_WOBBLE = "#7FB069"   # a guide:target mismatch Cas9 largely TOLERATES (see is_wobble)
MM_BLOCK = "#B22222"    # a guide:target mismatch that actually costs cleavage
FAINT = "#9A9A9A"   # native context echoed beside a junction
MONO = {"family": "DejaVu Sans Mono"}

_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {}
for _a in "TCAG":
    for _b in "TCAG":
        for _c in "TCAG":
            CODON[_a + _b + _c] = _AA[len(CODON)]


#: Which identities count as "tolerated". "paper" = the four named in Jones 2021 Fig. 5c;
#: "strict" = rG:dT only, which is what that paper's OWN fitted parameters support. See `is_wobble`.
WOBBLE_SET = "paper"


def is_wobble(guide_base, target_base):
    """Is this guide:target mismatch one Cas9 TOLERATES?

    Why this matters for reading a figure: synonymous recoding is biased toward wobble-position
    changes, so a naive recoder produces disproportionately many of exactly the mismatch that does
    NOT block re-cutting. Drawing all mismatches in one colour hides that.
    
    """
    if WOBBLE_SET == "strict":
        return (guide_base, target_base) == ("G", "A")
    return {guide_base, target_base} in ({"G", "A"}, {"C", "T"})


def translate(c):
    """One codon -> one letter, or '' if it is incomplete/ambiguous. Never guesses."""
    return CODON.get((c or "").upper(), "")

FLANK = 21          # nt of real cassette drawn at each junction — 7 codons, frame-clean
CTX = 30            # minimum native context each side, so available PAMs are checkable
SEED = 12           # PAM-proximal band the designer's own re-cut gate tests
SEED_CORE = 8


@dataclass
class AlignmentPanel:
    """Everything ONE panel needs. Every field comes from an extractor, never from a literal."""
    native: str                 # native concat: left arm window + right arm window
    left_arm: str               # the design's left arm (same length as its native span)
    right_arm: str
    cassette: str
    first_res: int              # residue of native[0:3]
    insertion_res: int          # cassette goes in AFTER this residue
    guide: str
    strand: str                 # '+' or '-'
    guide_off: int              # protospacer start, native-concat coords
    pam_off: int                # PAM start, native-concat coords
    cut_off: int                # blunt cut, native-concat coords
    title: str = ""
    subtitle: str = ""
    cfd: float = None           # graded re-cut score on the REPAIRED ALLELE
    residual: dict = None       # {'lo','hi','strand','n_mm','n_seed_mm'} best residual site, or None
    #: guide-vs-target mismatches INSIDE the residual site, as
    #: (kind, index, guide_base, target_base, cfd_penalty) where kind is 'nat' (native-concat index)
    #: or 'cas' (index into the cassette). 🔴 BOTH are needed: a residual site frequently spans the
    #: arm/cassette JUNCTION, and 38.6 % of the chunk-0 designs above CFD 0.2 are of that kind — an
    #: earlier version keyed only on 'nat' and silently dropped every mismatch of the worst case it
    #: was built to explain. Supplied by the extractor; never re-derived here.
    residual_mm: tuple = ()
    recoded_res: tuple = ()     # residues the design recoded
    unrecodable_res: tuple = () # Trp/Met residues in the window
    available_pams: tuple = ()  # (offset, '+'|'-') for every NGG/CCN in the window
    #: reside in the legend, not as comments on the panel."* With this True the panel draws only
    #: STRUCTURAL labels -- row names, residue numbers, bases, `PAMs available`, `Cas9 cut` -- and
    #: every PROSE caption (the seed band caption, the residual-site caption, the subtitle) is
    #: suppressed and pushed onto `captions` for the caller to place in the legend instead.
    prose_in_legend: bool = False
    #: filled by `draw_panel` when `prose_in_legend` -- the captions it did NOT draw, in order.
    captions: list = field(default_factory=list)

    def pos_from_pam(self, i):
        """Protospacer position counted FROM THE PAM, 1 = PAM-proximal.

        🔴 The direction INVERTS by strand: an antisense guide's PAM sits at LOWER coordinates, so
        position runs forward from `guide_off`; a sense guide's PAM is 3' of the spacer, so it runs
        backward. Applying the sense formula to an antisense guide returns a plausible mirror image.
        FALSIFIER, always available: the blunt cut is 3 nt from the PAM, so `pos_from_pam(cut)` must
        land at 3-4. Assert it rather than trusting the arithmetic.
        """
        j = i - self.guide_off
        return (j + 1) if self.strand == "-" else (20 - j)

    def cfd_position(self, i):
        """CFD's own numbering, 1 = PAM-DISTAL, 20 = PAM-proximal — the INVERSE of `pos_from_pam`.
        Kept as a separate method because conflating the two is how a seed edit gets reported as
        distal and a design rationale comes out backwards."""
        return 21 - self.pos_from_pam(i)


# ==================================================================================================
# The column model. kind: 'L' left arm · 'CL' cassette left flank · 'E' elision · 'CR' cassette
# right flank · 'R' right arm. Codons are grouped visually; the elision never splits a codon.
# ==================================================================================================
def build_columns(p, lo, hi):
    la = len(p.left_arm)
    cl = len(p.cassette)
    cols = []
    # 🔴 RECODING-ONLY DESIGNS (added 2026-09-02). A MAGESTIC library that makes its edit with codon
    # changes alone -- the QTL natural-variant and NNS synonymous-recoding libraries -- inserts
    # NOTHING, so there is no cassette, no junction and nothing to elide. `cassette=""` selects a
    # straight native-vs-designed alignment over the whole window. The four non-negotiable rules are
    # unaffected: rule 1 ("draw the product") is satisfied trivially because for these designs the
    # repaired allele IS the donor, and rules 2-4 do not mention the cassette.
    # Callers pass left_arm = the whole designed window, right_arm = "", cassette = "".
    if cl == 0:
        for i in range(lo, min(hi, la)):
            cols.append(dict(kind="L", nat_i=i, cas_i=None))
        n = len(p.native)
        for c in cols:
            c["nat"] = p.native[c["nat_i"]] if (c["nat_i"] is not None and 0 <= c["nat_i"] < n) else None
            c["faint"] = False
        return cols
    for i in range(lo, la):
        cols.append(dict(kind="L", nat_i=i, cas_i=None))
    for k in range(FLANK):
        cols.append(dict(kind="CL", nat_i=la + k, cas_i=k))
    cols.append(dict(kind="E", nat_i=None, cas_i=None))
    for k in range(cl - FLANK, cl):
        cols.append(dict(kind="CR", nat_i=la - (cl - k), cas_i=k))
    for i in range(la, hi):
        cols.append(dict(kind="R", nat_i=i, cas_i=None))
    n = len(p.native)
    for c in cols:
        c["nat"] = p.native[c["nat_i"]] if (c["nat_i"] is not None and 0 <= c["nat_i"] < n) else None
        c["faint"] = c["kind"] in ("CL", "CR")     # native context echoed beside the junction
    return cols


def _groups(cols):
    g, run = [], []
    for j, c in enumerate(cols):
        if c["kind"] == "E":
            if run:
                g.append(run); run = []
            g.append(None); continue
        run.append(j)
        if len(run) == 3:
            g.append(run); run = []
    if run:
        g.append(run)
    return g


def draw_panel(ax, p, gap=0.55, egap=2.4, fs=6.4):
    """Draw ONE alignment panel. Returns the x extent used.

    `the figure standard` still owns the panel letter, the ONE combined legend, the provenance footer,
    the date+time stamp and the `_fig.md` sidecar — this draws the axes content only.
    """
    from matplotlib.patches import Rectangle
    la, ra = len(p.left_arm), len(p.right_arm)
    lo = max(0, min(la - CTX, p.guide_off - 3, p.pam_off - 3) // 3 * 3)
    hi = min(la + ra, max(la + CTX, p.guide_off + 23, p.pam_off + 6))
    hi = la + -(-(hi - la) // 3) * 3
    cols = build_columns(p, lo, hi)
    grp = _groups(cols)
    xs, x = {}, 0.0
    for g in grp:
        if g is None:
            x += egap; continue
        for j in g:
            xs[j] = x; x += 1.0
        x += gap
    xmax = x - gap
    arms = p.left_arm + p.right_arm
    rep_of = lambda c: (p.cassette[c["cas_i"]] if c["cas_i"] is not None      # noqa: E731
                        else (arms[c["nat_i"]] if c["nat_i"] is not None else None))
    proto = set(range(p.guide_off, p.guide_off + 20))
    pam = set(range(p.pam_off, p.pam_off + 3))
    site = proto | pam
    straddles = any(i >= la for i in site) and any(i < la for i in site)
    yPAM, yRES, yNAT, yNAA, yDES, yDAA = 7.10, 6.25, 5.05, 4.25, 2.90, 2.10

    def echo(c):
        """Native context beside a junction is drawn ONLY where the insertion splits the site —
        otherwise it duplicates bases already drawn and reads as a second, inadvertent site."""
        if c["cas_i"] is None:
            return c["nat"]
        if not straddles:
            return None
        return c["nat"] if (c["nat_i"] is not None and c["nat_i"] in site) else None

    # --- available PAMs: every NGG (+, above) and CCN (-, below); the chosen one filled ----------
    for off, sd in p.available_pams:
        js = [j for j, c in enumerate(cols) if c["nat_i"] == off and not c["faint"]]
        if not js or js[0] + 2 not in xs:
            continue
        j = js[0]
        chosen = (off == p.pam_off)
        x0, x1 = xs[j], xs[j + 2] + 1.0
        ax.add_patch(Rectangle((x0, yPAM - 0.13), x1 - x0, 0.26,
                               fc=PAMC if chosen else "#F3F5F7",
                               ec=PAMC if chosen else "#98A0AA",
                               lw=1.3 if chosen else 0.7, zorder=2 if chosen else 1))
        ax.text((x0 + x1) / 2, yPAM + (0.28 if sd == "+" else -0.28), sd, ha="center", va="center",
                fontsize=5.0, fontweight="bold", color=PAMC if chosen else "#98A0AA")
    ax.text(-0.9, yPAM, "PAMs available", ha="right", va="center", fontsize=5.8, color="0.35")

    # --- inline guide shading on the native row, seed darker ------------------------------------
    for j, c in enumerate(cols):
        if c["nat_i"] is None or echo(c) is None:
            continue
        x0 = xs[j]
        if c["nat_i"] in pam:
            ax.add_patch(Rectangle((x0, yNAT - 0.36), 1.0, 0.72, fc=PAMC,
                                   alpha=0.30 if c["faint"] else 0.85, ec="none", zorder=1))
        elif c["nat_i"] in proto:
            k = p.pos_from_pam(c["nat_i"])
            a = 0.46 if k <= SEED_CORE else (0.30 if k <= SEED else 0.14)
            if c["faint"]:
                a *= 0.45
            ax.add_patch(Rectangle((x0, yNAT - 0.36), 1.0, 0.72, fc=GUIDE, alpha=a,
                                   ec="none", zorder=1))
    sj = [j for j, c in enumerate(cols) if c["nat_i"] is not None and not c["faint"]
          and c["nat_i"] in proto and p.pos_from_pam(c["nat_i"]) <= SEED]
    if len(sj) >= 3:
        x0, x1 = xs[min(sj)], xs[max(sj)] + 1.0
        ax.plot([x0, x1], [yNAT + 0.46, yNAT + 0.46], color=GUIDE, lw=1.6,
                solid_capstyle="butt", zorder=4)
        _seedcap = "seed = the %d nt nearest the PAM (shaded)" % SEED
        if p.prose_in_legend:
            p.captions.append(_seedcap)
        else:
            ax.text((x0 + x1) / 2, yNAT + 0.54, "seed (%d nt nearest the PAM)" % SEED, ha="center",
                va="bottom", fontsize=5.6, color=GUIDE, fontweight="bold")

    # --- codon frames, residue ruler, the two base rows and their aa rows ------------------------
    for g in grp:
        if g is None:
            continue
        j0 = g[0]
        iscas = cols[j0]["kind"] in ("CL", "CR")
        x0, x1 = xs[j0] - 0.12, xs[g[-1]] + 1.12
        ax.add_patch(Rectangle((x0, yDES - 0.36), x1 - x0, (yNAT + 0.44) - (yDES - 0.36),
                               fc="none", ec=CASS if iscas else "#DDE1E6",
                               lw=0.7 if iscas else 0.5, zorder=0))
        if iscas:
            ax.add_patch(Rectangle((x0, yDES - 0.36), x1 - x0, 0.72, fc=CASS, alpha=0.16,
                                   ec="none", zorder=0))
        res = None
        if cols[j0]["kind"] == "L":
            res = p.first_res + cols[j0]["nat_i"] // 3
        elif cols[j0]["kind"] == "R":
            res = p.insertion_res + 1 + (cols[j0]["nat_i"] - la) // 3
        if res is not None:
            unrec = res in p.unrecodable_res
            if unrec:
                ax.add_patch(Rectangle((x0, yDES - 0.36), x1 - x0, (yNAT + 0.44) - (yDES - 0.36),
                                       fc=BLOCK, alpha=0.15, ec=BLOCK, hatch="////", lw=0.8, zorder=0))
            data_text(ax.text((x0 + x1) / 2, yRES, str(res), ha="center", va="center", fontsize=6.2,
                              color=BLOCK if res in p.recoded_res else INK,
                              fontweight="bold" if res in p.recoded_res else "normal"))
        # 🔴 §8.2/§8.4 rule 3: BOTH aa rows, adjacent to their own base rows, so "synonymous" is
        # VISIBLE as two identical letters rather than asserted in the caption.
        nat_cod = "".join((echo(cols[j]) or "") for j in g)
        des_cod = "".join((rep_of(cols[j]) or "") for j in g)
        if len(nat_cod) == 3:
            data_text(ax.text((x0 + x1) / 2, yNAA, translate(nat_cod), ha="center", va="center",
                              fontsize=6.6, color=AA, fontweight="bold"))
        if len(des_cod) == 3:
            syn = (len(nat_cod) == 3 and translate(des_cod) == translate(nat_cod))
            data_text(ax.text((x0 + x1) / 2, yDAA, translate(des_cod), ha="center", va="center",
                              fontsize=6.6, color=CASS if iscas else (AA if syn else CHG_GUIDE),
                              fontweight="bold"))
        # the cassette carries its OWN residue numbering, magenta, from the Gly-Ser linker
        if iscas and cols[j0]["cas_i"] is not None and cols[j0]["cas_i"] % 3 == 0:
            data_text(ax.text((x0 + x1) / 2, yRES, "+%d" % (cols[j0]["cas_i"] // 3 + 1), ha="center",
                              va="center", fontsize=5.6, color=CASS))
        for j in g:
            c = cols[j]
            x = xs[j] + 0.5
            nb, db = echo(c), rep_of(c)
            if nb is not None:
                data_text(ax.text(x, yNAT, nb, ha="center", va="center", zorder=3, fontsize=fs,
                                  color=FAINT if c["faint"] else "#1a1a1a",
                                  alpha=0.75 if c["faint"] else 1.0, **MONO))
            if db is not None:
                changed = (c["cas_i"] is None and nb is not None and db != nb)
                in_site = c["nat_i"] in site if c["nat_i"] is not None else False
                col = (CHG_GUIDE if in_site else CHG_OTHER) if changed else (
                    CASS if c["cas_i"] is not None else "#1a1a1a")
                data_text(ax.text(x, yDES, db, ha="center", va="center", zorder=3, fontsize=fs, color=col,
                                  fontweight="bold" if changed else "normal", **MONO))
                if changed:
                    ax.add_patch(Rectangle((x - 0.46, yDES - 0.30), 0.92, 0.60, fc=col, alpha=0.20,
                                           ec=col, lw=0.6, zorder=2))
                    ax.plot([x, x], [yNAT - 0.34, yDES + 0.32], ls=":", lw=0.7, color=col, zorder=3)
    for j, c in enumerate(cols):
        if c["kind"] == "E":
            ax.text(xs.get(j, 0) if j in xs else (xs[j - 1] + 1.0 + egap / 2), yDES, "…",
                    ha="center", va="center", fontsize=fs + 1, color=CASS)

    # --- the blunt cut, and the best residual site (ALWAYS drawn when one exists) ----------------
    jc = [j for j, c in enumerate(cols) if c["nat_i"] == p.cut_off and not c["faint"]]
    if jc:
        ax.plot([xs[jc[0]]] * 2, [yDES - 0.42, yPAM + 0.48], color=INK, lw=1.3, zorder=5)
        # the label goes in the clear band BETWEEN the available-PAM row and the residue ruler;
        # yNAT+1.12 put it on the ruler and yNAT+0.86 put it on the seed bracket label
        # 🔴 ABOVE the available-PAM row. Every lower band is occupied: yNAT+0.86 lands on the seed
        # bracket label, yNAT+1.12 and yRES+0.42 both land on the residue ruler — and figproof.qa
        # PASSED the last of those, because the label sits between two short ruler numbers so no
        # single pairwise intersection clears the fraction threshold. Look at the render too.
        ax.text(xs[jc[0]], yPAM + 0.52, "Cas9 cut", ha="center", va="bottom", fontsize=5.8,
                color=INK, fontweight="bold")
    if p.residual:
        # 🔴 A residual site spanning the RIGHT junction (cassette 3' end + right arm) cannot be
        # named by native-concat coords alone. CR columns carry `nat_i` running BACKWARDS
        # (la-FLANK .. la-1), which COLLIDES with the left-arm L columns of the same `nat_i`, and a
        # rep-index start inside the cassette has no concat coordinate at all — the 2026-09-02
        # `r_lo - len(cassette)` mapping silently yields a bogus left-arm index and the box straddles
        # the elision. The extractor may therefore also supply `cas_lo`/`cas_hi`, the CASSETTE
        # indices the site covers. OPT-IN: when those keys are absent the selection is byte-for-byte
        # first junction-spanning case drawn.
        span = p.residual.get("cas_lo") is not None
        # A site lying WHOLLY inside the cassette has no native-concat coordinate at all, so the
        # extractor supplies lo/hi = None and only cas_lo/cas_hi. Seen first at
        # `YMR061W_RNA14_res167` (2026-09-09), a design that recodes NOTHING: its best residual
        # is -- when lo/hi are present this selection is byte-for-byte the previous rule.
        has_nat = p.residual.get("lo") is not None
        rj = [j for j, c in enumerate(cols)
              if has_nat and c["nat_i"] is not None
              and p.residual["lo"] <= c["nat_i"] < p.residual["hi"]
              and not (span and c["faint"])]
        if span:
            rj += [j for j, c in enumerate(cols) if c["cas_i"] is not None
                   and p.residual["cas_lo"] <= c["cas_i"] < p.residual["cas_hi"]]
        if rj:
            x0, x1 = xs[min(rj)], xs[max(rj)] + 1.0
            hot = p.residual.get("n_seed_mm", 9) <= 2
            ax.add_patch(Rectangle((x0, yDES - 0.46), x1 - x0, 0.92, fc="none",
                                   ec=CHG_GUIDE if hot else RESID, ls=(0, (3, 2)), lw=1.0, zorder=4))
            nw = sum(1 for _, _, g, t, _ in p.residual_mm if is_wobble(g, t))
            lab = "best residual site: %d mismatches, %d in the seed" % (
                p.residual.get("n_mm", 0), p.residual.get("n_seed_mm", 0))
            if p.residual_mm:
                lab += "  ·  %d wobble (tolerated), %d blocking" % (nw, len(p.residual_mm) - nw)
            if p.prose_in_legend:
                p.captions.append(lab)
            else:
                ax.text((x0 + x1) / 2, yDAA - 0.62, lab, ha="center", va="top", fontsize=5.4,
                        color=CHG_GUIDE if hot else RESID, fontweight="bold" if hot else "normal")
    # --- guide-vs-target mismatches inside the residual site --------------------------------------
    # by Cas9, so a site carrying four of them is NOT four times disrupted. Colouring them alike is
    # what makes an unweighted mismatch COUNT look like evidence.
    for kind, idx, gb, tb, pen in p.residual_mm:
        if kind == "cas":
            jm = [j for j, c in enumerate(cols) if c["cas_i"] == idx]
        else:
            jm = [j for j, c in enumerate(cols) if c["nat_i"] == idx and not c["faint"]]
        if not jm:
            continue
        x = xs[jm[0]] + 0.5
        col = MM_WOBBLE if is_wobble(gb, tb) else MM_BLOCK
        ax.plot([x, x], [yNAT - 0.38, yDES + 0.36], ls=(0, (1.6, 1.4)), lw=1.3, color=col, zorder=6)
        ax.add_patch(Rectangle((x - 0.46, yNAT - 0.36), 0.92, 0.72, fc="none", ec=col,
                               lw=0.9, zorder=6))
        # 🔴 The per-mismatch CFD penalty is NOT printed here. At 4.6 pt in adjacent columns the
        # labels collide, and a number that small is unreadable at print size anyway. The colour
        # carries the load-bearing distinction (wobble vs blocking); the penalties belong in the
        # `_fig.md` sidecar, which `the figure standard` §4 requires for exactly this kind of detail.
    for lab, y in (("native + guide", yNAT), ("aa", yNAA), ("repaired allele", yDES), ("aa", yDAA)):
        ax.text(-0.9, y, lab, ha="right", va="center", fontsize=5.9,
                color=AA if lab == "aa" else "0.30")
    if p.title:
        ax.text(-0.9, yPAM + 1.72, p.title, ha="left", va="bottom", fontsize=8.2,
                color=INK, fontweight="bold")
    if p.subtitle:
        if p.prose_in_legend:
            p.captions.append(p.subtitle)
        else:
            ax.text(-0.9, yPAM + 1.24, p.subtitle, ha="left", va="bottom", fontsize=6.0,
                    color="0.35")
    ax.set_xlim(-9.0, xmax + 0.6)
    # With the prose gone the panel needs less headroom above the PAM row; dropping it is what
    # actually SEPARATES stacked schematics rather than just shrinking the type.
    ax.set_ylim(1.05, yPAM + (2.35 if p.prose_in_legend else 3.1))
    ax.axis("off")
    return xmax, cols, xs, (yNAT, yNAA, yDES, yDAA)
