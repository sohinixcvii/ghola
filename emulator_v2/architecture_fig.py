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

Copied 2026-12-17 from cross_emu_paper/scripts/architecture_fig.py, which made
the published figure; only this docstring and the plot_architecture alias differ.
"""
import sys
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.patches

RC = {"font.family": "serif", "font.size": 12, "mathtext.fontset": "dejavuserif"}

W, H = 14.8, 13.95                    # inches; 1 data unit == 1 inch
FS, FS_L = 9.0 * 2 * 3, 7.8 * 2 * 3  # box text: 3x the previous 18 / 15.6 pt
FS_NOTE = 8.2 * 2 * 1.22             # text outside boxes: same printed size as before
FS_TITLE = 8.8 * 2 * 1.22            # (canvas 1.22x wider than the old one)

BOX = dict(boxstyle='round,pad=0.25', facecolor='#e8f4f8', edgecolor='#2c6e8f', lw=2.5)
RES = dict(boxstyle='round,pad=0.25', facecolor='#fff3e0', edgecolor='#d4800a', lw=2.5)
OUT = dict(boxstyle='round,pad=0.25', facecolor='#e8f5e9', edgecolor='#2e7d32', lw=2.5)
LAY = dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#999', lw=1.8)
ADD = dict(boxstyle='circle,pad=0.1', facecolor='white', edgecolor='#d4800a', lw=2.5)
ORANGE, BROWN, GREY = '#d4800a', '#7a4f00', '#555'
ALW, MS = 2.5, 30                     # arrow line width, arrow-head size


def row(fig, ax, items, y, x0, x1):
    """Centre each (label, style, size) on y; spread between x0 and x1 with
    equal gaps.  Returns list of (left, right, bottom, top, text)."""
    ts = [ax.text(0, y, lab, ha='center', va='center', fontsize=fs, bbox=st, zorder=3)
          for lab, st, fs in items]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = [t.get_bbox_patch().get_window_extent(r) for t in ts]
    ws = [e.width / fig.dpi for e in ext]
    hs = [e.height / fig.dpi for e in ext]
    gap = (x1 - x0 - sum(ws)) / max(len(ts) - 1, 1)
    if gap < 0.35:
        sys.exit(f"row at y={y} does not fit: widths {[round(w, 2) for w in ws]}")
    out, x = [], x0
    for t, w, h in zip(ts, ws, hs):
        t.set_x(x + w / 2)
        out.append((x, x + w, y - h / 2, y + h / 2, t))
        x += w + gap
    return out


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


def main(save_path="figures/architecture.pdf"):
    with matplotlib.rc_context(RC):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

        # ---- forward chain, row A ----------------------------------------
        yA = 12.3
        A = row(fig, ax, [
            ('Input $\\boldsymbol{\\theta}$\n$[M_{\\rm h,min},$\n$N_{\\rm ion}, R_{\\rm mfp}]$', BOX, FS),
            ('Standard\nScaler', BOX, FS),
            ('Dense(64)\nELU', BOX, FS),
        ], yA, 0.25, W - 0.75)
        hchain(ax, A)

        # ---- forward chain, row B ----------------------------------------
        yB = 8.25
        B = row(fig, ax, [
            ('Res Block\n$\\times\\,6$', RES, FS),
            ('BatchNorm\nDense(5)\nlinear', BOX, FS),
            ('Output $\\tilde{\\mathbf{y}}$\n$\\times\\,\\sigma_i\\sinh(\\cdot)$\n'
             '$\\rightarrow\\Delta^2_{\\times}(k)$', OUT, FS),
        ], yB, 0.45, W - 0.25)
        # stacked look for the six blocks
        l, r_, b, t, _ = B[0]
        for d in (0.24, 0.12):
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (l + 0.07 + d, b + 0.07 + d), r_ - l - 0.14, t - b - 0.14,
                boxstyle='round,pad=0.07', fc='#fff3e0', ec=ORANGE, lw=2.0, zorder=2))
        hchain(ax, B)
        wrap(ax, A[-1], B[0], (A[0][2] + max(bb[3] for bb in B)) / 2 + 0.05)
        ax.text((B[1][0] + B[2][1]) / 2, max(bb[3] for bb in B) + 0.45,
                '$N_{\\rm res} = 6$ residual blocks, width $N_u = 64$',
                ha='center', va='center', fontsize=FS_NOTE, color=BROWN, style='italic')

        # ---- detail panel: one pre-activation residual block -------------
        px0, py0, pw, ph = 0.15, 0.1, W - 0.3, 6.0
        ax.add_patch(plt.Rectangle((px0, py0), pw, ph, facecolor='#fffdf7',
                                   edgecolor=ORANGE, lw=2.5, zorder=1))
        for xa, xb in [(l, px0), (r_, px0 + pw)]:
            ax.plot([xa, xb], [b - 0.1, py0 + ph], color='#d4b483', lw=1.5,
                    ls='dashed', zorder=0)
        ax.text(W / 2, py0 + ph - 0.32,
                'Residual block (pre-activation), identical for all six blocks',
                ha='center', va='center', fontsize=FS_TITLE, color=BROWN,
                fontweight='bold', zorder=3)

        y1, y2 = 4.55, 2.0
        D1 = row(fig, ax, [
            ('$\\boldsymbol{x}$', RES, FS_L),
            ('BatchNorm', LAY, FS_L),
            ('Dense(64)\nELU', LAY, FS_L),
            ('BatchNorm', LAY, FS_L),
        ], y1, px0 + 0.6, px0 + pw - 0.2)
        D2 = row(fig, ax, [
            ('Dense(64)\nlinear', LAY, FS_L),
            ('Dropout\n$(p=0.05)$', LAY, FS_L),
            ('$+$', ADD, FS_L),
            ('ELU', LAY, FS_L),
            ('$\\boldsymbol{x}_{\\rm out}$', RES, FS_L),
        ], y2, px0 + 0.6, px0 + pw - 0.2)
        D2[2][4].set_color(ORANGE)
        hchain(ax, D1); hchain(ax, D2)
        wrap(ax, D1[-1], D2[0], (min(d[2] for d in D1) + max(d[3] for d in D2)) / 2)

        # identity skip: x -> left margin -> under row D2 -> up into the add
        xa_l, ya = D1[0][0], (D1[0][2] + D1[0][3]) / 2
        x_add = (D2[2][0] + D2[2][1]) / 2
        y_s = min(d[2] for d in D2) - 0.35
        xm = px0 + 0.3
        kw = dict(color=ORANGE, lw=ALW, ls='dashed', zorder=2)
        ax.plot([xa_l - 0.08, xm, xm, x_add], [ya, ya, y_s, y_s], **kw)
        arrow(ax, (x_add, y_s), (x_add, D2[2][2] - 0.08), color=ORANGE, ls='dashed')
        ax.text((xm + x_add) / 2, y_s - 0.28, 'identity skip connection',
                ha='center', va='center', fontsize=FS_NOTE, color=BROWN, style='italic')
        ax.text(x_add, D2[2][3] + 0.35, 'Add', ha='center', va='center',
                fontsize=FS_NOTE, color=BROWN)

        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
    print("Saved:", save_path)


plot_architecture = main


if __name__ == "__main__":
    main(*sys.argv[1:])
