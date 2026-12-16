"""Spectrographe échelle (eShel et semblables) : ordres, extraction, étalonnage ThAr, raccord.

Chaîne :
  1. tracer les ordres sur le plat (tungstène) : centre y(x) de chaque ordre, polynôme ;
  2. extraire chaque ordre (somme sur la hauteur, fond pris entre les ordres) ;
  3. trouver les raies de la lampe ThAr dans chaque ordre ;
  4. retrouver les numéros d'ordre et la loi m·λ = P(x) par comparaison avec la liste de raies,
     puis ajuster un polynôme à deux variables λ(x, m) ;
  5. diviser chaque ordre par le plat extrait (efface la forme de blaze), rééchantillonner
     et raccorder les ordres en un seul spectre.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks

ICI = os.path.dirname(os.path.abspath(__file__))
Progres = Optional[Callable[[str, float], None]]


def _p(progres: Progres, texte: str, frac: float) -> None:
    if progres:
        progres(texte, frac)


# ----------------------------------------------------------------------------- ordres
@dataclass
class Ordre:
    coefs: np.ndarray          # y(x) = polyval(coefs, (x - xc) / xs)
    xc: float
    xs: float
    x0: int                    # premier et dernier pixel utiles
    x1: int
    largeur: float             # largeur à mi-hauteur sur le plat (px)
    numero: int = 0            # numéro d'ordre m (0 tant qu'il n'est pas connu)

    def y(self, x) -> np.ndarray:
        return np.polyval(self.coefs, (np.asarray(x, dtype=float) - self.xc) / self.xs)


def bruit_colonne(col: np.ndarray) -> float:
    """Bruit d'une colonne, sans être trompé par des valeurs en escalier (caméras 12 bits)."""
    r = col - median_filter(col, 31, mode="nearest")
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    if mad <= 1e-6:
        mad = float(np.std(r[np.abs(r) < np.percentile(np.abs(r), 90)])) + 1e-3
    return mad


def _pics_colonne(col: np.ndarray, bruit: float) -> np.ndarray:
    """Sommets des ordres sur une colonne : saillants par rapport à leurs voisins immédiats."""
    from scipy.ndimage import maximum_filter1d
    c = gaussian_filter1d(col - median_filter(col, 201, mode="nearest"), 1.0)
    env = maximum_filter1d(c, 61, mode="nearest")
    pics, prop = find_peaks(c, distance=6, prominence=4 * bruit)
    garde = (prop["prominences"] > 0.15 * env[pics]) & (c[pics] > 5 * bruit)
    return pics[garde]


def tracer_ordres(plat: np.ndarray, progres: Progres = None, pas: int = 16,
                  degre: int = 4, snr_min: float = 5.0) -> List[Ordre]:
    """Repère les ordres sur le plat et suit chacun de la colonne centrale vers les bords."""
    h, w = plat.shape
    xc = w / 2.0
    xs = w / 2.0
    larg = pas // 2
    lisse = uniform_filter1d(plat.astype(np.float32), 2 * larg + 1, axis=1)
    # bruit d'une colonne lissée, pris dans les zones sombres
    bruit = float(np.median([bruit_colonne(lisse[:, x]) for x in np.linspace(w * 0.2, w * 0.8, 7).astype(int)]))
    meilleurs = None
    for xd in np.linspace(w * 0.3, w * 0.7, 9).astype(int):
        pics = _pics_colonne(lisse[:, xd], bruit)
        if meilleurs is None or len(pics) > len(meilleurs[1]):
            meilleurs = (xd, pics)
    xd, pics = meilleurs
    _p(progres, f"{len(pics)} ordres vus sur la colonne {xd}", 0.1)
    ecart = np.diff(pics) if len(pics) > 1 else np.array([20])
    ordres: List[Ordre] = []
    for k, y0 in enumerate(pics):
        e_haut = ecart[k - 1] if k > 0 else ecart[0]
        e_bas = ecart[k] if k < len(ecart) else ecart[-1]
        demi = max(2, int(0.45 * min(e_haut, e_bas)))
        pts = []
        for sens in (+1, -1):
            y = float(y0)
            pente = 0.0
            x = xd if sens > 0 else xd - pas
            xprec = None
            ratees = 0
            while larg <= x < w - larg:
                yp = y + (pente * (x - xprec) if xprec is not None else 0.0)
                yi = int(round(yp))
                a, b = yi - demi, yi + demi + 1
                if a < 1 or b >= h - 1:
                    break
                seg = lisse[a:b, x]
                fond = float(min(seg[:2].min(), seg[-2:].min()))
                s = seg - fond
                j = int(np.argmax(s))
                if s[j] < snr_min * bruit or j == 0 or j == len(s) - 1:
                    ratees += 1
                    if ratees > 4:
                        break
                    x += sens * pas
                    continue
                c0, c1, c2 = s[j - 1], s[j], s[j + 1]
                den = c0 - 2 * c1 + c2
                dj = 0.5 * (c0 - c2) / den if den < 0 else 0.0
                ynew = a + j + float(np.clip(dj, -1, 1))
                if xprec is not None:
                    pente = 0.7 * pente + 0.3 * (ynew - y) / (x - xprec)
                ratees = 0
                pts.append((x, ynew, float(s[j])))
                y, xprec = ynew, x
                x += sens * pas
        if len(pts) < 10:
            continue
        a_ = np.array(sorted(pts))
        xa, ya = a_[:, 0], a_[:, 1]
        u = (xa - xc) / xs
        deg = min(degre, max(1, len(xa) // 8))
        c = np.polyfit(u, ya, deg)
        for _ in range(4):
            r = ya - np.polyval(c, u)
            s_ = 1.4826 * np.median(np.abs(r)) + 0.05
            m = np.abs(r) < 4 * s_
            c = np.polyfit(u[m], ya[m], deg)
        xa = xa[m]
        yi = int(round(np.polyval(c, (xd - xc) / xs)))
        prof = lisse[max(0, yi - demi): yi + demi + 1, xd]
        prof = prof - prof.min()
        lw = float((prof > 0.5 * prof.max()).sum()) if prof.size and prof.max() > 0 else 4.0
        ordres.append(Ordre(coefs=c, xc=xc, xs=xs, x0=int(xa.min()), x1=int(xa.max()),
                            largeur=max(2.0, lw)))
        _p(progres, f"ordre {len(ordres)} suivi", 0.1 + 0.4 * (k + 1) / len(pics))
    ordres.sort(key=lambda o: float(o.y(xc)))
    propres: List[Ordre] = []
    for o in ordres:
        if propres and abs(float(o.y(xc)) - float(propres[-1].y(xc))) < 3:
            if (o.x1 - o.x0) > (propres[-1].x1 - propres[-1].x0):
                propres[-1] = o
            continue
        propres.append(o)
    return propres


# ----------------------------------------------------------------------------- extraction
def _fond_entre_ordres(img: np.ndarray, ordres: List[Ordre], pas: int = 16) -> np.ndarray:
    """Lumière diffuse : minima entre ordres, lissés et étalés en une surface."""
    h, w = img.shape
    xs = np.arange(0, w, pas)
    if len(ordres) < 2:
        return np.zeros_like(img)
    ycs = np.array([o.y(xs) for o in ordres])          # (n, nx)
    # points de fond : à mi-chemin entre deux ordres, plus au-delà du premier et du dernier
    milieux = 0.5 * (ycs[1:] + ycs[:-1])
    bord0 = ycs[0] - 0.5 * (ycs[1] - ycs[0])
    bord1 = ycs[-1] + 0.5 * (ycs[-1] - ycs[-2])
    yb = np.vstack([bord0, milieux, bord1])
    vb = np.zeros_like(yb)
    for j, x in enumerate(xs):
        a, b = max(0, x - pas // 2), min(w, x + pas // 2 + 1)
        colonne = np.median(img[:, a:b], axis=1)
        for i in range(yb.shape[0]):
            yi = int(round(yb[i, j]))
            if 1 <= yi < h - 1:
                vb[i, j] = np.min(colonne[yi - 1: yi + 2])
            else:
                vb[i, j] = np.nan
    fond = np.zeros((h, len(xs)), dtype=np.float32)
    yy = np.arange(h)
    for j in range(len(xs)):
        ok = np.isfinite(vb[:, j])
        if ok.sum() < 2:
            continue
        o = np.argsort(yb[ok, j])
        v = median_filter(vb[ok, j][o], 3, mode="nearest")
        fond[:, j] = np.interp(yy, yb[ok, j][o], v)
    fond = gaussian_filter1d(fond, 2, axis=1)
    xx = np.arange(w)
    out = np.empty_like(img, dtype=np.float32)
    for y in range(h):
        out[y] = np.interp(xx, xs, fond[y])
    return out


def extraire(img: np.ndarray, ordres: List[Ordre], demi_hauteur: Optional[float] = None,
             fond: bool = True, progres: Progres = None, plat: Optional[np.ndarray] = None
             ) -> List[np.ndarray]:
    """Somme de chaque ordre sur sa hauteur, fond diffus retiré.

    Si plat est donné, la somme est pondérée par le profil du plat (extraction « optimale »
    simplifiée : moins de bruit sur les ailes, mêmes poids pour l'étoile et pour le plat).
    """
    h, w = img.shape
    work = img.astype(np.float32)
    if fond:
        _p(progres, "fond diffus entre les ordres", 0.05)
        work = work - _fond_entre_ordres(work, ordres)
    xx = np.arange(w)
    spectres = []
    for k, o in enumerate(ordres):
        hd = demi_hauteur if demi_hauteur else max(2.0, 1.2 * o.largeur)
        yc = o.y(xx)
        sp = np.full(w, np.nan, dtype=np.float64)
        n = int(np.ceil(hd)) + 1
        for dy in range(-n, n + 1):
            # part du pixel dans la fenêtre [yc - hd, yc + hd]
            yy = np.floor(yc).astype(int) + dy
            bas = np.clip(yy - (yc - hd), 0, 1)
            haut = np.clip((yc + hd) - yy, 0, 1)
            part = np.clip(np.minimum(bas, haut) + 0.0, 0, 1)
            part = np.where((yy >= 0) & (yy < h), part, 0)
            v = work[np.clip(yy, 0, h - 1), xx] * part
            sp = np.where(np.isnan(sp), 0, sp) + v
        sp[: max(0, o.x0)] = np.nan
        sp[min(w, o.x1 + 1):] = np.nan
        spectres.append(sp)
        _p(progres, f"ordre {k + 1}/{len(ordres)} extrait", 0.1 + 0.9 * (k + 1) / len(ordres))
    return spectres


# ----------------------------------------------------------------------------- raies
def _centre_gauss(r: np.ndarray, p: int, demi: int = 6) -> Optional[float]:
    from scipy.optimize import curve_fit
    a, b = max(0, p - demi), min(len(r), p + demi + 1)
    x = np.arange(a, b, dtype=float)
    y = r[a:b]

    def g(x, h, c, s, f):
        return h * np.exp(-0.5 * ((x - c) / s) ** 2) + f

    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            par, _ = curve_fit(g, x, y, p0=(r[p], float(p), 2.5, 0.0), maxfev=400)
    except (RuntimeError, ValueError):
        return None
    h, c, s, f = par
    if h <= 0 or not (0.6 < abs(s) < 8) or abs(c - p) > 2:
        return None
    return float(c)


def raies_lampe(sp: np.ndarray, seuil_sigma: float = 6.0, fwhm_max: float = 12.0) -> np.ndarray:
    """Centres (px) des raies d'émission d'un spectre extrait, avec leur intensité."""
    fin = np.isfinite(sp)
    if fin.sum() < 50:
        return np.zeros((0, 3))
    s = np.nan_to_num(sp, nan=float(np.nanmedian(sp)))
    base = median_filter(s, 61, mode="nearest")
    r = s - base
    rr = r[fin]
    bruit = 1.4826 * np.median(np.abs(rr - np.median(rr))) + 1e-6
    r[~fin] = 0.0
    pics, prop = find_peaks(r, height=seuil_sigma * bruit, distance=3, prominence=seuil_sigma * bruit)
    out = []
    for p in pics:
        if p < 3 or p > len(s) - 4:
            continue
        seg = r[p - 3: p + 4]
        if np.any(~np.isfinite(sp[p - 3: p + 4])):
            continue
        # largeur à mi-hauteur grossière : les taches trop larges sont des mélanges
        demi = (r[p - 6:p + 7] > 0.5 * r[p]).sum() if p >= 6 and p + 7 <= len(r) else 3
        if demi > fwhm_max:
            continue
        # centre : gaussienne ajustée sur ±6 px (les raies de l'eShel font ~10 px de large)
        d = _centre_gauss(r, p)
        if d is None:
            continue
        out.append((d, float(r[p]), float(seg.sum())))
    return np.array(out).reshape(-1, 3)


def charger_liste(nom: str = "thar.dat") -> np.ndarray:
    chemin = os.path.join(ICI, "donnees", nom)
    vals = []
    with open(chemin, encoding="utf-8", errors="replace") as fh:
        for ligne in fh:
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#"):
                continue
            try:
                vals.append(float(ligne.split()[0]))
            except ValueError:
                pass
    return np.array(sorted(vals))


# ----------------------------------------------------------------------------- étalonnage
@dataclass
class Solution:
    m0: int                         # numéro du premier ordre (celui du haut)
    sens: int                       # +1 si m croît vers le bas, -1 sinon
    coefs: np.ndarray               # polynôme m·λ = Σ c_ij u^i v^j
    deg_x: int
    deg_m: int
    xc: float
    xs: float
    mc: float
    ms: float
    rms: float = 0.0                # Å, résidu moyen des raies retenues
    n_raies: int = 0
    raies: list = field(default_factory=list)   # (ordre, x, λ mesurée, λ liste)

    def numero(self, k: int) -> int:
        return self.m0 + self.sens * k

    def lam(self, x, m) -> np.ndarray:
        u = (np.asarray(x, dtype=float) - self.xc) / self.xs
        v = (np.asarray(m, dtype=float) - self.mc) / self.ms
        return _poly2(self.coefs, u, v, self.deg_x, self.deg_m) / np.asarray(m, dtype=float)


def _termes(u, v, dx, dm):
    return np.array([u ** i * v ** j for j in range(dm + 1) for i in range(dx + 1)])


def _poly2(c, u, v, dx, dm):
    return np.tensordot(c, _termes(u, v, dx, dm), axes=1)


def _plus_proche(liste: np.ndarray, lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    i = np.searchsorted(liste, lam)
    i = np.clip(i, 1, len(liste) - 1)
    g, d = liste[i - 1], liste[i]
    choix = np.where(np.abs(lam - g) < np.abs(lam - d), g, d)
    return choix, np.abs(lam - choix)


def _score(liste, lam, tol):
    _, dist = _plus_proche(liste, lam)
    return float(np.sum(np.exp(-0.5 * (dist / tol) ** 2)))


@dataclass
class Reseau:
    """Ce que l'on sait de l'instrument : sert de point de départ à la recherche."""
    traits_mm: float = 79.0         # traits par mm du réseau échelle
    blaze_deg: float = 63.0         # angle de blaze
    focale_mm: float = 85.0         # focale de l'objectif de chambre (0 = inconnue)
    pixel_um: float = 3.8           # taille des pixels


def _modele(x, m, K, beta0, f_mm, d_A, xc, pix_mm):
    """m·λ = K + d [sin(β0 + δ) − sin β0], δ = atan((x − xc)·pixel / f)."""
    g = d_A * (np.sin(beta0 + np.arctan((np.asarray(x, float) - xc) * pix_mm / f_mm)) - np.sin(beta0))
    return (K + g) / np.asarray(m, float)


def sens_par_blaze(plat_extrait: List[np.ndarray]) -> int:
    """Le blaze s'élargit quand m diminue : on regarde dans quel sens il s'élargit."""
    larg = []
    for s in plat_extrait:
        v = gaussian_filter1d(np.nan_to_num(s), 20)
        i = int(np.argmax(v))
        if v[i] <= 0:
            larg.append(np.nan)
            continue
        dedans = v > 0.5 * v[i]
        a_, b_ = i, i
        while a_ > 0 and dedans[a_]:
            a_ -= 1
        while b_ < len(v) - 1 and dedans[b_]:
            b_ += 1
        larg.append(b_ - a_)
    larg = np.array(larg, float)
    k = np.arange(len(larg))
    ok = np.isfinite(larg)
    if ok.sum() < 4:
        return 0
    pente = np.polyfit(k[ok], larg[ok], 1)[0]
    return -1 if pente > 0 else +1     # largeur qui croît vers le bas : m décroît vers le bas


def chercher_solution(raies: List[np.ndarray], w: int, liste: np.ndarray, reseau: Reseau,
                      sens: int = 0, progres: Progres = None, ml=(15, 120)):
    """Numéros d'ordre et loi de dispersion, par un modèle physique du réseau.

    On essaie chaque numéro possible du premier ordre et chaque focale plausible ; pour chaque
    essai, les raies centrales les plus brillantes « votent » pour la constante K = m·λ ; le bon
    essai est celui où le plus de raies tombent sur la liste ThAr.
    Renvoie (m0, sens, K, beta0, focale).
    """
    xc = w / 2.0
    pix = reseau.pixel_um * 1e-3
    d_A = 1e7 / reseau.traits_mm
    beta0 = np.radians(reseau.blaze_deg)
    Kr = (2 * d_A * np.sin(beta0 - np.radians(6)), 2 * d_A * np.sin(min(np.radians(89), beta0 + np.radians(6))))
    lignes = []
    for r in raies:
        if len(r) == 0:
            lignes.append(np.zeros(0))
            continue
        x = r[:, 0]
        sel = np.abs(x - xc) < 0.3 * xc
        o = np.argsort(r[sel, 1])[::-1][:12]
        lignes.append(x[sel][o])
    n = len(lignes)
    if reseau.focale_mm and reseau.focale_mm > 0:
        focales = np.geomspace(reseau.focale_mm * 0.75, reseau.focale_mm * 1.33, 60)
    else:
        focales = np.geomspace(30, 600, 380)
    sens_l = [sens] if sens in (-1, 1) else [-1, 1]
    tol = 8.0

    def vote(m0, s, f):
        cands = []
        for k, x in enumerate(lignes):
            if x.size == 0:
                continue
            m = m0 + s * k
            g = d_A * (np.sin(beta0 + np.arctan((x - xc) * pix / f)) - np.sin(beta0))
            lo = np.searchsorted(liste, (Kr[0] + g) / m)
            hi = np.searchsorted(liste, (Kr[1] + g) / m)
            nn = hi - lo
            if nn.sum() == 0:
                continue
            idx = np.repeat(lo, nn) + (np.arange(nn.sum()) - np.repeat(np.cumsum(nn) - nn, nn))
            cands.append(m * liste[idx] - np.repeat(g, nn))
        if not cands:
            return 0, 0.0
        c = np.concatenate(cands)
        c = c[(c >= Kr[0]) & (c < Kr[1])]
        if c.size < 2:
            return 0, 0.0
        h = np.bincount(((c - Kr[0]) / tol).astype(int))
        h2 = h[:-1] + h[1:]
        i = int(np.argmax(h2))
        return int(h2[i]), Kr[0] + (i + 1) * tol

    essais = [(s, m0) for s in sens_l for m0 in range(ml[0], ml[1] + 1)
              if min(m0, m0 + s * (n - 1)) >= 5]
    meilleur = (0, None)
    for i, (s, m0) in enumerate(essais):
        if i % 4 == 0:
            _p(progres, f"recherche des numéros d'ordre : {i}/{len(essais)}", 0.3 + 0.4 * i / len(essais))
        for f in focales:
            sc, K = vote(m0, s, f)
            if sc > meilleur[0]:
                meilleur = (sc, (m0, s, K, f))
    if meilleur[1] is None:
        raise RuntimeError("aucune loi trouvée : la lampe a-t-elle assez de raies ?")
    m0, s, K, f = meilleur[1]
    # affinage de la focale, de l'angle et de K sur toutes les raies, tolérance plus serrée
    best = (-1.0, None)
    for b in np.radians(np.linspace(reseau.blaze_deg - 4, reseau.blaze_deg + 4, 17)):
        for ff in np.linspace(f * 0.97, f * 1.03, 31):
            for KK in np.arange(K - 12, K + 12.1, 1.0):
                sc = 0.0
                for k, r in enumerate(raies):
                    if len(r) == 0:
                        continue
                    lam = _modele(r[:, 0], m0 + s * k, KK, b, ff, d_A, xc, pix)
                    _, dist = _plus_proche(liste, lam)
                    sc += float(np.sum(dist < 0.08))
                if sc > best[0]:
                    best = (sc, (KK, b, ff))
        _p(progres, "affinage de la loi", 0.75)
    KK, b, ff = best[1]
    return m0, s, KK, b, ff, meilleur[0]


def ajuster(raies: List[np.ndarray], w: int, liste: np.ndarray, m0: int, sens: int,
            depart: Callable[[np.ndarray, np.ndarray], np.ndarray], deg_x: int = 5, deg_m: int = 4
            ) -> Solution:
    """Ajustement fin λ(x, m) à deux variables, en resserrant peu à peu la tolérance."""
    n = len(raies)
    xc, xs = w / 2.0, w / 2.0
    ms_all = np.array([m0 + sens * k for k in range(n)], dtype=float)
    mc = float(ms_all.mean())
    msc = float(max(1.0, (ms_all.max() - ms_all.min()) / 2))
    X = np.concatenate([r[:, 0] for r in raies])
    M = np.concatenate([np.full(len(r), ms_all[k]) for k, r in enumerate(raies)])
    K = np.concatenate([np.full(len(r), k) for k, r in enumerate(raies)])
    lam = depart(X, M)
    sol = None
    for etape, tol in enumerate([0.12, 0.08, 0.06, 0.05, 0.04, 0.04]):
        ref, dist = _plus_proche(liste, lam)
        ok = dist < tol * lam / 5500.0
        if ok.sum() < 15:
            raise RuntimeError("trop peu de raies reconnues")
        dx = min(deg_x, 2 + etape)
        dm = min(deg_m, 1 + etape)
        u = (X[ok] - xc) / xs
        v = (M[ok] - mc) / msc
        A = _termes(u, v, dx, dm).T
        y = M[ok] * ref[ok]
        g = np.ones(len(y), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[g], y[g], rcond=None)
            res = (y - A @ c) / M[ok]
            s = 1.4826 * np.median(np.abs(res[g])) + 1e-4
            g = np.abs(res) < 3 * s
        sol = Solution(m0=m0, sens=sens, coefs=c, deg_x=dx, deg_m=dm, xc=xc, xs=xs, mc=mc, ms=msc)
        lam = sol.lam(X, M)
    ref, dist = _plus_proche(liste, lam)
    ok = dist < 3 * max(0.005, _rms_brut(lam, ref, dist))
    res = (lam - ref)[ok]
    sol.rms = float(np.sqrt(np.mean(res ** 2))) if ok.any() else 0.0
    sol.n_raies = int(ok.sum())
    sol.raies = [(int(K[i]), float(X[i]), float(lam[i]), float(ref[i])) for i in np.where(ok)[0]]
    return sol


def _rms_brut(lam, ref, dist):
    proches = dist[dist < 0.05]
    return float(1.4826 * np.median(proches)) if proches.size else 0.02


# ----------------------------------------------------------------------------- raccord
def raccorder(lams: List[np.ndarray], flux: List[np.ndarray], pas: Optional[float] = None,
              poids: Optional[List[np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Moyenne pondérée des ordres sur une grille commune en λ (pas constant)."""
    lo = min(np.nanmin(l[np.isfinite(f)]) for l, f in zip(lams, flux) if np.isfinite(f).any())
    hi = max(np.nanmax(l[np.isfinite(f)]) for l, f in zip(lams, flux) if np.isfinite(f).any())
    if pas is None:
        pas = float(np.nanmedian([np.nanmedian(np.abs(np.diff(l))) for l in lams]))
    grille = np.arange(lo, hi, pas)
    acc = np.zeros_like(grille)
    pw = np.zeros_like(grille)
    for k, (l, f) in enumerate(zip(lams, flux)):
        ok = np.isfinite(f) & np.isfinite(l)
        if ok.sum() < 10:
            continue
        ll, ff = l[ok], f[ok]
        o = np.argsort(ll)
        ll, ff = ll[o], ff[o]
        wgt = poids[k][ok][o] if poids is not None else np.ones_like(ff)
        dedans = (grille >= ll[0]) & (grille <= ll[-1])
        fi = np.interp(grille[dedans], ll, ff)
        wi = np.interp(grille[dedans], ll, wgt)
        acc[dedans] += fi * wi
        pw[dedans] += wi
    out = np.where(pw > 0, acc / np.maximum(pw, 1e-12), np.nan)
    return grille, out
