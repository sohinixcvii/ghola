"""
Figure geometry and typography for MNRAS.

Paper figures are drawn at their printed width (COL_W for \\columnwidth,
TXT_W for \\textwidth) so LaTeX includes them 1:1 and the font sizes set
here are the printed sizes.  Use the @mnras decorator (or context()) to draw
a figure under these rcParams, and save() to write it: save() first
multiplies every piece of text by FONT_SCALE.
"""

import functools
import os

# Fixed PDF timestamp, so that redrawing a figure that has not changed gives the
# same bytes (matplotlib honours SOURCE_DATE_EPOCH).  An explicit value wins.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib as mpl

# MNRAS two-column geometry, in inches.
COL_W = 3.32    # \columnwidth  (240.0 pt)
TXT_W = 6.97    # \textwidth    (504.0 pt)
MAX_H = 8.60    # usable \textheight, for sanity-checking tall figures

# Typography: sizes are final printed point sizes because we draw 1:1.
RC = {
    "font.size":         8.0,
    "axes.titlesize":    8.0,
    "axes.labelsize":    8.0,
    "xtick.labelsize":   7.0,
    "ytick.labelsize":   7.0,
    "legend.fontsize":   6.0,
    "figure.titlesize":  8.5,

    "axes.linewidth":      0.6,
    "grid.linewidth":      0.4,
    "lines.linewidth":     1.1,
    "lines.markersize":    3.0,
    "patch.linewidth":     0.5,

    "xtick.major.width":   0.6,
    "ytick.major.width":   0.6,
    "xtick.major.size":    2.5,
    "ytick.major.size":    2.5,
    "xtick.minor.width":   0.4,
    "ytick.minor.width":   0.4,
    "xtick.minor.size":    1.4,
    "ytick.minor.size":    1.4,

    "legend.frameon":      True,
    "legend.framealpha":   0.85,
    "legend.borderpad":    0.3,
    "legend.labelspacing": 0.25,
    "legend.handlelength": 1.4,
    "legend.handletextpad": 0.5,

    "savefig.dpi":       600,   # only affects rasterised artists
    "figure.dpi":        600,
    "pdf.fonttype":      42,    # embed TrueType, keeps text selectable
    "ps.fonttype":       42,
    "savefig.bbox":      "standard",
}


def context():
    """rcParams as a context manager, so the style does not leak into other
    figures drawn in the same process."""
    return mpl.rc_context(RC)


def mnras(fn):
    """Decorator: draw this figure under the MNRAS print-size rcParams."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with context():
            return fn(*a, **kw)
    return wrapper


def use_mnras():
    """Apply the rcParams globally.  Prefer @mnras / context(); this leaks into
    every subsequent figure drawn in the same process."""
    mpl.rcParams.update(RC)


# Global font multiplier for every paper figure (the co-authors asked for the
# font sizes to be doubled).  Applied once per figure, at save time, to every text artist --
# tick labels, axis labels, titles, legends, annotations, colour bars -- so both
# rcParams-derived sizes and explicit fontsize= values are scaled uniformly.
FONT_SCALE = 2.0


def scale_fonts(fig, factor=None):
    """Multiply the size of every piece of text in `fig` by `factor`
    (default FONT_SCALE).  Idempotent: a figure is scaled at most once."""
    from matplotlib.text import Text
    factor = FONT_SCALE if factor is None else factor
    if factor == 1 or getattr(fig, "_mnras_fonts_scaled", False):
        return fig
    fig.canvas.draw()                      # materialise ticks / offset texts
    tick_ids = set()
    for ax in fig.axes:
        for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            for which, ticks in (("major", axis.get_major_ticks()),
                                 ("minor", axis.get_minor_ticks())):
                for t in ticks:
                    tick_ids.update((id(t.label1), id(t.label2)))
                if ticks:
                    size = ticks[0].label1.get_fontsize()
                    ax.tick_params(axis=name, which=which,
                                   labelsize=size * factor)
    seen = set()
    for txt in fig.findobj(Text):
        if id(txt) in tick_ids or id(txt) in seen:
            continue
        seen.add(id(txt))
        txt.set_fontsize(txt.get_fontsize() * factor)
    fig._mnras_fonts_scaled = True
    return fig


def save(fig, path, **kw):
    """Save at exactly the canvas size -- no bbox_inches='tight' cropping,
    so the figure keeps the width it was designed for.  Fonts are scaled by
    FONT_SCALE first (see scale_fonts)."""
    scale_fonts(fig)
    fig.savefig(path, **kw)
    print(f"  Saved: {path}  ({fig.get_size_inches()[0]:.2f} x "
          f"{fig.get_size_inches()[1]:.2f} in)")
