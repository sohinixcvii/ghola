"""
architecture_fig.py — paper Fig. 1 (figures/architecture.pdf).

Adapted 2026-12-16 from EMU_project/Cross_Emu/emulator_v2/architecture_fig.py.
Changes from that version:
  * text inside every box is 3x larger (54 / 46.8 pt instead of 18 / 15.6 pt);
    boxes are sized from the measured text, so they grow with it.  The canvas
    is wider (14.8 in instead of 12.2 in) so that three boxes fit per row,
    which makes the printed box text about 2.5x the old printed size; a full
    3x in print would need about 1100 pt of page height;
  * to fit the page, the forward chain is two rows and the six residual
    blocks are drawn as one stacked box; the expanded block is two rows;
  * the footnote sentence inside the panel is dropped (it is in the caption);
  * text outside the boxes keeps its old printed size;
  * scale factors are written sigma_i, as in Eq. (7) of the paper.
The network drawn is unchanged and mirrors train_v2.build_model / _res_block:
Dense(64, elu) -> 6 x [BN -> Dense(64, elu) -> BN -> Dense(64) -> Dropout(0.05)
-> Add(skip) -> ELU] -> BN -> Dense(5, linear); output in arcsinh space.

Run:  python architecture_fig.py [out.pdf]   (default figures/architecture.pdf)

Copied 2026-12-17 from cross_emu_paper/scripts/architecture_fig.py.
Changed 2026-12-17: every piece of text (box labels, notes, panel title) is
one size, 36 pt on the canvas, which is 2/3 of the old 54 pt box text (about
16.6 pt in print).  The panel title is split over two lines to fit.  Rows are
placed from the measured box heights, top down, and the canvas is cropped
below the panel.
"""
import sys
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.patches

RC = {"font.family": "serif", "font.size": 12, "mathtext.fontset": "dejavuserif"}

W, H = 14.8, 16.0                     # inches; 1 data unit == 1 inch (cropped on save)
FS = 9.0 * 2 * 3 * 2 / 3              # every piece of text: 36 pt on the canvas
                                      # (2/3 of the old 54 pt box text)

BOX = dict(boxstyle='round,pad=0.25', facecolor='#e8f4f8', edgecolor='#2c6e8f', lw=2.5)
RES = dict(boxstyle='round,pad=0.25', facecolor='#fff3e0', edgecolor='#d4800a', lw=2.5)
OUT = dict(boxstyle='round,pad=0.25', facecolor='#e8f5e9', edgecolor='#2e7d32', lw=2.5)
LAY = dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#999', lw=1.8)
ADD = dict(boxstyle='circle,pad=0.1', facecolor='white', edgecolor='#d4800a', lw=2.5)
ORANGE, BROWN, GREY = '#d4800a', '#7a4f00', '#555'
ALW, MS = 2.5, 30                     # arrow line width, arrow-head size


def row(fig, ax, items, top, x0, x1):
    """Place (label, style) boxes in one row whose tallest box has its top at
    `top`, spread between x0 and x1 with equal gaps.
    Returns list of (left, right, bottom, top, text)."""
    ts = [ax.text(0, 0, lab, ha='center', va='center', fontsize=FS, bbox=st, zorder=3)
          for lab, st in items]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = [t.get_bbox_patch().get_window_extent(r) for t in ts]
    ws = [e.width / fig.dpi for e in ext]
    hs = [e.height / fig.dpi for e in ext]
    y = top - max(hs) / 2
    gap = (x1 - x0 - sum(ws)) / max(len(ts) - 1, 1)
    if gap < 0.35:
        sys.exit(f"row at top={top} does not fit: widths {[round(w, 2) for w in ws]}")
    out, x = [], x0
    for t, w, h in zip(ts, ws, hs):
        t.set_position((x + w / 2, y))
        out.append((x, x + w, y - h / 2, y + h / 2, t))
        x += w + gap
    return out


def note(ax, x, y, s, **kw):
    return ax.text(x, y, s, ha='center', va='center', fontsize=FS, color=BROWN, **kw)


def arrow(ax, p0, p1, color=GREY, ls='solid'):
    ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(
        arrowstyle='-|>', lw=ALW, color=color, linestyle=ls, mutation_scale=MS,
        shrinkA=0, shrinkB=0))


def hchain(ax, boxes, pad=0.08):
    for a, b in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (a[1] + pad, (a[2] + a[3]) / 2), (b[0] - pad, (b[2] + b[3]) / 2))


def wrap(ax, a, b, y_mid, pad=0.08):
    """Elbow from the right end of box a down to the top of box b."""
    ya = (a[2] + a[3]) / 2
    xr = a[1] + 0.3
    xb = (b[0] + b[1]) / 2
    kw = dict(color=GREY, lw=ALW, solid_capstyle='round', solid_joinstyle='round')
    ax.plot([a[1] + pad, xr, xr, xb], [ya, ya, y_mid, y_mid], **kw)
    arrow(ax, (xb, y_mid), (xb, b[3] + pad))


def bottom(boxes):
    return min(b[2] for b in boxes)


def main(save_path="figures/architecture.pdf"):
    with matplotlib.rc_context(RC):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
        line = FS / 72 * 1.25                 # one line of text, in inches

        # ---- forward chain, row A ----------------------------------------
        A = row(fig, ax, [
            ('Input $\\boldsymbol{\\theta}$\n$[M_{\\rm h,min},$\n$N_{\\rm ion}, R_{\\rm mfp}]$', BOX),
            ('Standard\nScaler', BOX),
            ('Dense(64)\nELU', BOX),
        ], H - 0.2, 0.25, W - 0.75)
        hchain(ax, A)

        # elbow, then the note, then row B
        y_elbow = bottom(A) - 0.45
        y_note = y_elbow - 0.25 - line / 2
        B = row(fig, ax, [
            ('Res Block\n$\\times\\,6$', RES),
            ('BatchNorm\nDense(5)\nlinear', BOX),
            ('Output $\\tilde{\\mathbf{y}}$\n$\\times\\,\\sigma_i\\sinh(\\cdot)$\n'
             '$\\rightarrow\\Delta^2_{\\times}(k)$', OUT),
        ], y_note - line / 2 - 0.25, 0.45, W - 0.25)
        # stacked look for the six blocks
        l, r_, b, t, _ = B[0]
        for d in (0.24, 0.12):
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (l + 0.07 + d, b + 0.07 + d), r_ - l - 0.14, t - b - 0.14,
                boxstyle='round,pad=0.07', fc='#fff3e0', ec=ORANGE, lw=2.0, zorder=2))
        hchain(ax, B)
        wrap(ax, A[-1], B[0], y_elbow)
        note(ax, (B[1][0] + B[2][1]) / 2, y_note,
             '$N_{\\rm res} = 6$ residual blocks, width $N_u = 64$', style='italic')

        # ---- detail panel: one pre-activation residual block -------------
        px0, pw = 0.15, W - 0.3
        ptop = bottom(B) - 0.7
        y_title = ptop - 0.2 - line
        note(ax, W / 2, y_title, 'Residual block (pre-activation),\nidentical for all six blocks',
             fontweight='bold', zorder=3, linespacing=1.1)

        D1 = row(fig, ax, [
            ('$\\boldsymbol{x}$', RES),
            ('BatchNorm', LAY),
            ('Dense(64)\nELU', LAY),
            ('BatchNorm', LAY),
        ], y_title - line - 0.3, px0 + 0.6, px0 + pw - 0.2)
        y_elbow2 = bottom(D1) - 0.3
        y_add = y_elbow2 - 0.25 - line / 2          # 'Add' label above the circle
        D2 = row(fig, ax, [
            ('Dense(64)\nlinear', LAY),
            ('Dropout\n$(p=0.05)$', LAY),
            ('$+$', ADD),
            ('ELU', LAY),
            ('$\\boldsymbol{x}_{\\rm out}$', RES),
        ], y_add - line / 2 - 0.1, px0 + 0.6, px0 + pw - 0.2)
        D2[2][4].set_color(ORANGE)
        hchain(ax, D1); hchain(ax, D2)
        wrap(ax, D1[-1], D2[0], y_elbow2)
        x_add = (D2[2][0] + D2[2][1]) / 2
        note(ax, x_add, max(y_add, D2[2][3] + 0.1 + line / 2), 'Add')

        # identity skip: x -> left margin -> under row D2 -> up into the add
        xa_l, ya = D1[0][0], (D1[0][2] + D1[0][3]) / 2
        y_s = bottom(D2) - 0.35
        xm = px0 + 0.3
        kw = dict(color=ORANGE, lw=ALW, ls='dashed', zorder=2)
        ax.plot([xa_l - 0.08, xm, xm, x_add], [ya, ya, y_s, y_s], **kw)
        arrow(ax, (x_add, y_s), (x_add, D2[2][2] - 0.08), color=ORANGE, ls='dashed')
        y_skip = y_s - 0.2 - line / 2
        note(ax, (xm + x_add) / 2, y_skip, 'identity skip connection', style='italic')

        pbot = y_skip - line / 2 - 0.25
        ax.add_patch(plt.Rectangle((px0, pbot), pw, ptop - pbot, facecolor='#fffdf7',
                                   edgecolor=ORANGE, lw=2.5, zorder=1))
        for xa, xb in [(l, px0), (r_, px0 + pw)]:
            ax.plot([xa, xb], [b - 0.1, ptop], color='#d4b483', lw=1.5,
                    ls='dashed', zorder=0)

        # drop the unused canvas below the panel (keeps 1 data unit == 1 inch)
        ymin = pbot - 0.1
        fig.set_size_inches(W, H - ymin)
        ax.set_ylim(ymin, H)
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
    print("Saved:", save_path)


plot_architecture = main


if __name__ == "__main__":
    main(*sys.argv[1:])
