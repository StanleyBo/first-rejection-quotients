"""First-rejection sharing and the hidden-bit counterexample."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8.4})
ink, muted, accent = "#262625", "#585754", "#843F40"
fig = plt.figure(figsize=(7.04, 2.18))
a = fig.add_axes([.012, .04, .51, .91])
b = fig.add_axes([.575, .04, .413, .91])
for ax, title in [(a, "(a)  Sharing a recovery rollout"),
                  (b, "(b)  A hidden bit reverses the ranking")]:
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, .995, title, va="top", fontsize=10.3, weight="bold", color=ink)

# A vertical notch identifies each first-rejection checkpoint on the advice path.
a.text(.01, .62, "Advice", fontsize=8.1, color=muted)
a.plot([.01, .97], [.52, .52], color=muted, lw=.9)
a.plot([.20, .29, .97], [.52, .76, .76], color=accent, lw=1.6)
a.plot([.58, .67, .97], [.52, .34, .34], color=ink, lw=1.05)
for y, color in [(.52, muted), (.76, accent), (.34, ink)]:
    a.plot(.974, y, marker=">", ms=3.4, color=color, clip_on=False)
for x, q in [(.20, "1"), (.58, "2")]:
    a.plot([x, x], [.495, .55], color=ink, lw=.9)
    a.text(x-.012, .45, "$q_"+q+"$", ha="right", va="center", fontsize=9.2)
a.text(.30, .80, r"$g_1,g_2$   One rollout of $b$ at $q_1$", color=accent, fontsize=9)
a.text(.30, .65, r"Different charges: $k_\xi(g_1,b)\ne k_\xi(g_2,b)$", color=muted)
a.text(.99, .23, r"$g_3$   Separate rollout at $q_2$", ha="right", color=ink)
a.text(.00, .029, r"Net return   $Y_\xi^{\rm net}(g,b)=\rho_\xi(q,b)-k_\xi(g,b)$", color=ink, fontsize=9.0)

b.text(0, .79, r"Same physical state $x$ and fixed future coupling", color=muted)
cols = [.05, .55, .84]
for x, title, align in zip(cols, ["Hidden bit $Z$", "Read bit", "Return zero"], ["left", "center", "center"]):
    b.text(x, .636, title, ha=align, color=ink, fontsize=8.6)
for y in [.595, .242]:
    b.plot([0, 1], [y,y], color=muted, lw=.55)
for y, row, winner in [(.50, ["0", "\N{MINUS SIGN}1", "0"], 2), (.335, ["1", "+1", "0"], 1)]:
    for j, (x, val) in enumerate(zip(cols, row)):
        b.text(.16 if j==0 else x, y, val, ha="center", va="center",
               weight="bold" if j==winner else "normal", color=accent if j==winner else ink,
               fontsize=10.2)
b.text(0, .128, "Bold marks the higher suffix return.", color=muted)
b.text(0, .029, "The reduced key merges the two rows.", color=ink)
for ext in ["pdf","png"]:
    fig.savefig(Path(__file__).with_name("quotient."+ext), dpi=300)
plt.close(fig)

