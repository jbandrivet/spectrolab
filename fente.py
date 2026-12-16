"""Spectrographe à fente longue (Star'Ex, LHIRES, Alpy, LISA…) : trace, extraction, étalonnage.

Chaîne :
  1. trouver la trace de l'étoile y(x) (et sa largeur) ;
  2. mesurer l'inclinaison des raies (sur la lampe, sinon sur le ciel) et la corriger ;
  3. extraire : somme sur la trace moins le fond de ciel pris de part et d'autre ;
  4. étalonner en longueur d'onde : lampe néon/argon, ou raies de Balmer d'une étoile chaude,
     ou points donnés à la main ;
  5. réponse instrumentale tirée d'une étoile de référence, appliquée aux autres objets.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, shift as ndshift
from scipy.signal import find_peaks

Progres = Optional[Callable[[str, float], None]]

BALMER = {"Hα": 6562.79, "Hβ": 4861.35, "Hγ": 4340.47, "Hδ": 4101.74, "Hε": 3970.07,
          "H8": 3889.05, "H9": 3835.38, "H10": 3797.90}
TELLURIQUE = {"O₂ A": 7605.0, "O₂ B": 6870.0}


def _p(progres: Progres, texte: str, frac: float) -> None:
    if progres:
        progres(texte, frac)


# ----------------------------------------------------------------------------- trace
@dataclass
class Trace:
    coefs: np.ndarray       # y(x) = polyval(coefs, (x - xc) / xs)
    xc: float
    xs: float
    x0: int
    x1: int
    fwhm: float             # largeur de la trace (px)

    def y(self, x) -> np.ndarray:
        return np.polyval(self.coefs, (np.asarray(x, float) - self.xc) / self.xs)


def position_trace(img: np.ndarray) -> float:
    """Ligne de la trace la plus brillante (sert aussi à aligner les poses entre elles)."""
    prof = np.median(img[:, img.shape[1] // 4: 3 * img.shape[1] // 4: 4], axis=1)
    prof = prof - median_filter(prof, 151, mode="nearest")
    prof = gaussian_filter1d(prof, 1.5)
    j = int(np.argmax(prof))
    if 1 <= j < len(prof) - 1:
        a, b, c = prof[j - 1], prof[j], prof[j + 1]
        den = a - 2 * b + c
        return j + (0.5 * (a - c) / den if den < 0 else 0.0)
    return float(j)


def trouver_trace(img: np.ndarray, y_depart: Optional[float] = None, pas: int = 32,
                  degre: int = 3) -> Trace:
    h, w = img.shape
    xc = xs = w / 2.0
    if y_depart is None:
        y_depart = position_trace(img)
    # le long de x : centre par barycentre autour du maximum
    pts = []
    demi = 20
    for x in range(pas // 2, w - pas // 2, pas):
        bloc = np.median(img[:, x - pas // 2: x + pas // 2], axis=1)
        yi = int(round(y_depart))
        a, b = max(0, yi - 3 * demi), min(h, yi + 3 * demi)
        seg = bloc[a:b]
        fond = np.median(np.concatenate([bloc[max(0, a - 60):a], bloc[b:b + 60]])) if b - a > 0 else 0
        s = gaussian_filter1d(seg - fond, 1.0)
        j = int(np.argmax(s))
        bruit = 1.4826 * np.median(np.abs(np.diff(bloc))) / np.sqrt(2) + 1e-3
        if s[j] < 8 * bruit / np.sqrt(pas):
            continue
        lo, hi = max(0, j - 6), min(len(s), j + 7)
        ww = np.clip(s[lo:hi], 0, None)
        if ww.sum() <= 0:
            continue
        yc = a + lo + float(np.sum(np.arange(hi - lo) * ww) / ww.sum())
        pts.append((x, yc, float(s[j])))
    if len(pts) < 5:
        raise RuntimeError("trace de l'étoile introuvable")
    p = np.array(pts)
    xa, ya, fa = p[:, 0], p[:, 1], p[:, 2]
    garde = fa > 0.05 * np.max(fa)
    xa, ya = xa[garde], ya[garde]
    u = (xa - xc) / xs
    c = np.polyfit(u, ya, min(degre, max(1, len(xa) // 5)))
    for _ in range(3):
        r = ya - np.polyval(c, u)
        s = 1.4826 * np.median(np.abs(r)) + 0.05
        m = np.abs(r) < 4 * s
        c = np.polyfit(u[m], ya[m], min(degre, max(1, m.sum() // 5)))
    # largeur à mi-hauteur sur le profil moyen redressé
    yy = np.arange(h)
    x_m = np.arange(int(xa.min()), int(xa.max()), 8)
    prof = np.zeros(61)
    for x in x_m:
        y0 = np.polyval(c, (x - xc) / xs)
        prof += np.interp(np.arange(-30, 31) + y0, yy, img[:, x])
    prof -= np.median(np.r_[prof[:8], prof[-8:]])
    fwhm = float((prof > 0.5 * prof.max()).sum()) if prof.max() > 0 else 4.0
    return Trace(coefs=c, xc=xc, xs=xs, x0=int(xa.min()), x1=int(xa.max()), fwhm=max(1.5, fwhm))


# ----------------------------------------------------------------------------- inclinaison
def inclinaison(img: np.ndarray, y_centre: float, demi: int = 150) -> float:
    """Pente des raies (px de x par px de y) mesurée sur une image à raies d'émission.

    On compare des bandes au-dessus et au-dessous de la trace : leur décalage en x
    divisé par leur écart en y donne la pente. 0 si rien de mesurable.
    """
    h, w = img.shape
    yc = int(round(y_centre))
    bandes = []
    for dy in (-demi, -demi // 2, demi // 2, demi):
        a, b = yc + dy - 15, yc + dy + 15
        if a < 0 or b > h:
            continue
        v = np.median(img[a:b], axis=0)
        v = v - median_filter(v, 51, mode="nearest")
        bandes.append((dy, v))
    if len(bandes) < 2:
        return 0.0
    ref = bandes[0][1]
    ys, dxs = [], []
    for dy, v in bandes[1:]:
        cc = np.fft.irfft(np.fft.rfft(v) * np.conj(np.fft.rfft(ref)), n=w)
        cc = np.roll(cc, w // 2)
        j = int(np.argmax(cc))
        if 1 <= j < w - 1:
            a, b_, c = cc[j - 1], cc[j], cc[j + 1]
            den = a - 2 * b_ + c
            dj = 0.5 * (a - c) / den if den < 0 else 0
        else:
            dj = 0
        ys.append(dy - bandes[0][0])
        dxs.append(j + dj - w // 2)
    ys, dxs = np.array(ys, float), np.array(dxs, float)
    if np.any(np.abs(dxs) > 0.2 * np.abs(ys) + 5):
        return 0.0
    return float(np.sum(ys * dxs) / np.sum(ys * ys))


def redresser(img: np.ndarray, pente: float, y_centre: float) -> np.ndarray:
    """Décale chaque ligne en x pour rendre les raies verticales."""
    if abs(pente) < 1e-5:
        return img
    out = np.empty_like(img)
    xx = np.arange(img.shape[1], dtype=float)
    for y in range(img.shape[0]):
        out[y] = np.interp(xx + pente * (y - y_centre), xx, img[y])
    return out


# ----------------------------------------------------------------------------- extraction
def extraire(img: np.ndarray, tr: Trace, largeur: Optional[float] = None, ecart_ciel: float = 3.0,
             hauteur_ciel: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Somme sur ±largeur autour de la trace, ciel = médiane de deux bandes de part et d'autre.

    Renvoie (spectre, ciel) en ADU par colonne.
    """
    h, w = img.shape
    hd = largeur if largeur else max(3.0, 1.5 * tr.fwhm)
    xx = np.arange(w)
    yc = tr.y(xx)
    sp = np.zeros(w)
    n = int(np.ceil(hd)) + 1
    base = np.floor(yc).astype(int)
    for dy in range(-n, n + 2):
        yy = base + dy
        bas = np.clip(yy + 1 - (yc - hd), 0, 1)
        haut = np.clip((yc + hd) - yy, 0, 1)
        part = np.clip(np.minimum(bas, haut), 0, 1)
        dedans = (yy >= 0) & (yy < h)
        sp += np.where(dedans, img[np.clip(yy, 0, h - 1), xx] * part, 0)
    # ciel par colonne
    d0 = hd + ecart_ciel * tr.fwhm
    ciel_pix = []
    for sgn in (-1, 1):
        for dy in range(int(d0), int(d0) + hauteur_ciel):
            yy = np.round(yc + sgn * dy).astype(int)
            ok = (yy >= 0) & (yy < h)
            v = np.where(ok, img[np.clip(yy, 0, h - 1), xx], np.nan)
            ciel_pix.append(v)
    ciel = np.nanmedian(np.array(ciel_pix), axis=0) * (2 * hd)
    ciel = np.nan_to_num(ciel)
    return sp - ciel, ciel


# ----------------------------------------------------------------------------- étalonnage
@dataclass
class Etalon:
    coefs: np.ndarray            # λ = polyval(coefs, (x - xc) / xs)
    xc: float
    xs: float
    rms: float = 0.0
    points: list = field(default_factory=list)   # (x, λ, nom)
    methode: str = ""
    note: str = ""

    def lam(self, x) -> np.ndarray:
        return np.polyval(self.coefs, (np.asarray(x, float) - self.xc) / self.xs)

    def dispersion(self) -> float:
        return float(abs(np.polyval(np.polyder(self.coefs), 0.0)) / self.xs)


def ajuster_points(points: Sequence[Tuple[float, float, str]], w: int, degre: int = 3,
                   methode: str = "points") -> Etalon:
    p = np.array([(x, l) for x, l, _ in points], float)
    xc = xs = w / 2.0
    deg = min(degre, len(p) - 1)
    if deg < 1:
        raise ValueError("il faut au moins deux raies")
    u = (p[:, 0] - xc) / xs
    c = np.polyfit(u, p[:, 1], deg)
    r = p[:, 1] - np.polyval(c, u)
    rms = float(np.sqrt(np.mean(r ** 2))) if len(p) > deg + 1 else 0.0
    return Etalon(coefs=c, xc=xc, xs=xs, rms=rms, points=list(points), methode=methode)


def continu(sp: np.ndarray, largeur: int = 151, iterations: int = 4) -> np.ndarray:
    """Continu d'un spectre : lissage qui ignore peu à peu les raies d'absorption."""
    s = np.nan_to_num(sp.astype(float))
    c = median_filter(s, largeur, mode="nearest")
    for _ in range(iterations):
        r = s - c
        sig = 1.4826 * np.median(np.abs(r)) + 1e-9
        m = np.where(r < -1.5 * sig, c, s)
        c = gaussian_filter1d(median_filter(m, largeur // 2 * 2 + 1, mode="nearest"), largeur / 6)
    return c


def creux(sp: np.ndarray, n_max: int = 14, lissage: float = 2.0, largeur_cont: int = 201
          ) -> List[Tuple[float, float]]:
    """Raies d'absorption les plus marquées : (x, profondeur relative)."""
    s = gaussian_filter1d(np.nan_to_num(sp.astype(float)), lissage)
    c = continu(s, largeur_cont)
    utile = c > 0.08 * np.max(c)
    n = np.where(utile, 1 - s / np.where(c > 0, c, 1), 0)
    pics, prop = find_peaks(n, prominence=0.03, distance=8)
    if pics.size == 0:
        return []
    o = np.argsort(prop["prominences"])[::-1][:n_max]
    out = []
    for i in o:
        p = pics[i]
        a, b, cc = n[p - 1], n[p], n[p + 1]
        den = a - 2 * b + cc
        d = 0.5 * (a - cc) / den if den < 0 else 0.0
        out.append((p + float(np.clip(d, -1, 1)), float(prop["prominences"][i])))
    return out


def etalonner_balmer(sp: np.ndarray, progres: Progres = None, degre: int = 2) -> Etalon:
    """Étalonnage sur une étoile chaude (types B, A, F) : raies de Balmer et bandes de l'air."""
    w = len(sp)
    xc = w / 2.0
    det = creux(sp, n_max=16, largeur_cont=301)
    if len(det) < 3:
        raise RuntimeError("trop peu de raies d'absorption : prendre une étoile chaude (type A)")
    xs_det = np.array([d[0] for d in det])
    ref = dict(BALMER)
    ref.update(TELLURIQUE)
    noms = list(ref)
    lref = np.array([ref[k] for k in noms])
    fortes = xs_det[:8]
    meilleur = (-1.0, None)
    balmer_fort = ["Hα", "Hβ", "Hγ", "Hδ", "Hε"]
    for i, j in itertools.combinations(range(len(fortes)), 2):
        for p_, q_ in itertools.permutations(balmer_fort, 2):
            xi, xj = fortes[i], fortes[j]
            D = (ref[q_] - ref[p_]) / (xj - xi)
            if not (0.02 < abs(D) < 20):
                continue
            l0 = ref[p_] - D * (xi - xc)
            lam = l0 + D * (xs_det - xc)
            # appariement : chaque raie détectée à la référence la plus proche
            dist = np.abs(lam[:, None] - lref[None, :])
            k = np.argmin(dist, axis=1)
            tol = max(abs(D) * 12, 6.0)
            ok = dist[np.arange(len(lam)), k] < tol
            # chaque référence ne compte qu'une fois
            pris = set()
            sc = 0.0
            for a in np.where(ok)[0]:
                if k[a] in pris:
                    continue
                pris.add(k[a])
                sc += 1.0 - dist[a, k[a]] / tol
            # la série de Balmer doit être dans l'ordre : Hα du côté des grandes λ
            if sc > meilleur[0]:
                meilleur = (sc, (l0, D))
    if meilleur[1] is None:
        raise RuntimeError("raies de Balmer non reconnues")
    l0, D = meilleur[1]
    lam = l0 + D * (xs_det - xc)
    points = []
    for x, l in zip(xs_det, lam):
        k = int(np.argmin(np.abs(lref - l)))
        if abs(lref[k] - l) < max(abs(D) * 12, 6.0) and all(p[2] != noms[k] for p in points):
            points.append((float(x), float(lref[k]), noms[k]))
    if len(points) < 3:
        raise RuntimeError("trop peu de raies de Balmer reconnues")
    et = ajuster_points(points, w, degre=min(degre, len(points) - 2), methode="Balmer")
    # deuxième passe avec la loi trouvée : on garde les raies qui tombent bien
    lam = et.lam(xs_det)
    pts2 = []
    for x, l in zip(xs_det, lam):
        k = int(np.argmin(np.abs(lref - l)))
        if abs(lref[k] - l) < max(et.dispersion() * 6, 4.0) and all(p[2] != noms[k] for p in pts2):
            pts2.append((float(x), float(lref[k]), noms[k]))
    if len(pts2) >= len(points):
        et = ajuster_points(pts2, w, degre=min(degre, len(pts2) - 2), methode="Balmer")
    _p(progres, f"{len(et.points)} raies reconnues", 1.0)
    return et


def raies_emission(sp: np.ndarray, seuil: float = 8.0) -> np.ndarray:
    s = np.nan_to_num(sp.astype(float))
    r = s - median_filter(s, 61, mode="nearest")
    bruit = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
    pics, prop = find_peaks(r, height=seuil * bruit, prominence=seuil * bruit, distance=4)
    out = []
    for p in pics:
        if 1 <= p < len(s) - 1:
            a, b, c = r[p - 1], r[p], r[p + 1]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den < 0 else 0
            out.append((p + float(np.clip(d, -1, 1)), float(r[p])))
    return np.array(out).reshape(-1, 2)


def etalonner_lampe(sp: np.ndarray, liste: np.ndarray, degre: int = 3, progres: Progres = None,
                    disp_min: float = 0.02, disp_max: float = 15.0) -> Etalon:
    """Étalonnage sur une lampe (néon, argon, ThAr).

    1. vote : chaque paire de raies brillantes, rapprochée de chaque paire de la liste, donne une
       loi linéaire valable autour d'elle ; on compte les raies voisines qui tombent juste ;
    2. la meilleure loi est étendue peu à peu vers les bords, en ajoutant la courbure.
    """
    w = len(sp)
    xc = w / 2.0
    r = raies_emission(sp)
    if len(r) < 4:
        raise RuntimeError("trop peu de raies sur la lampe")
    o = np.argsort(r[:, 1])[::-1]
    xs_all = r[:, 0]
    fortes = r[o[:14], 0]
    # zone où une loi linéaire suffit ; peu de raies (haute résolution) : toute la largeur
    rayon = 0.18 * w if len(r) >= 12 else float(w)
    meilleur = (-1, None)
    la, lb = np.meshgrid(liste, liste, indexing="ij")
    diff = (lb - la).ravel()
    la = la.ravel()
    for i, j in itertools.combinations(range(len(fortes)), 2):
        dx = fortes[j] - fortes[i]
        if abs(dx) < 15 or abs(dx) > 2 * rayon:
            continue
        D = diff / dx
        ok = (np.abs(D) > disp_min) & (np.abs(D) < disp_max)
        if not ok.any():
            continue
        Dk = D[ok]
        xm = 0.5 * (fortes[i] + fortes[j])
        lm = la[ok] + Dk * (xm - fortes[i])
        proches = xs_all[np.abs(xs_all - xm) < rayon]
        lam = lm[:, None] + Dk[:, None] * (proches - xm)[None, :]
        k = np.clip(np.searchsorted(liste, lam), 1, len(liste) - 1)
        dist = np.minimum(np.abs(lam - liste[k - 1]), np.abs(lam - liste[k]))
        tol = np.maximum(np.abs(Dk) * 1.5, 0.05)[:, None]
        sc = (dist < tol).sum(axis=1)
        c = int(np.argmax(sc))
        if sc[c] > meilleur[0]:
            meilleur = (int(sc[c]), (float(lm[c]), float(Dk[c]), float(xm)))
    if meilleur[1] is None or meilleur[0] < 3:
        raise RuntimeError("raies de la lampe non reconnues")
    lm, D, xm = meilleur[1]
    # loi de départ : droite passant par (xm, lm)
    et = Etalon(coefs=np.array([D * w / 2.0, lm + D * (xc - xm)]), xc=xc, xs=w / 2.0, methode="lampe")
    zone = rayon
    for etape in range(8):
        lam = et.lam(xs_all)
        dedans = np.abs(xs_all - xm) < zone
        k = np.clip(np.searchsorted(liste, lam), 1, len(liste) - 1)
        choix = np.where(np.abs(lam - liste[k - 1]) < np.abs(lam - liste[k]), liste[k - 1], liste[k])
        tol = (2.5 if etape < 4 else 1.5) * et.dispersion()
        ok = dedans & (np.abs(lam - choix) < tol)
        pts = [(float(xs_all[i]), float(choix[i]), f"{choix[i]:.2f}") for i in np.where(ok)[0]]
        # une raie de la liste ne sert qu'une fois
        vus = {}
        for p_ in pts:
            if p_[1] not in vus or abs(et.lam(p_[0]) - p_[1]) < abs(et.lam(vus[p_[1]][0]) - p_[1]):
                vus[p_[1]] = p_
        pts = list(vus.values())
        if len(pts) < 3:
            break
        etendue = (max(p_[0] for p_ in pts) - min(p_[0] for p_ in pts)) / w
        deg = max(1, min(degre, len(pts) - 2, 1 if etendue < 0.2 else (2 if etendue < 0.45 else degre)))
        et = ajuster_points(pts, w, degre=deg, methode="lampe")
        # raies mal reconnues (raie de la liste voisine) : écartées si elles s'éloignent trop
        for _ in range(3):
            res = np.array([et.lam(p_[0]) - p_[1] for p_ in pts])
            sig = max(1.4826 * float(np.median(np.abs(res))), 0.08 * et.dispersion())
            garde = np.abs(res) < 3.5 * sig
            if garde.all() or garde.sum() < deg + 2:
                break
            pts = [p_ for p_, g in zip(pts, garde) if g]
            et = ajuster_points(pts, w, degre=deg, methode="lampe")
        zone *= 1.6
    _p(progres, f"{len(et.points)} raies de lampe reconnues", 1.0)
    return et


def _normal(v: np.ndarray) -> np.ndarray:
    c = continu(v, 151)
    return np.where(c > 0, v / np.where(c > 0, c, 1), 1.0)


def _correlation(nr: np.ndarray, ns: np.ndarray, idx: np.ndarray, kmax: int):
    """Décalage (px, sous-pixel) qui superpose ns sur nr dans la zone idx, et netteté du pic."""
    ks = np.arange(-kmax, kmax + 1)
    ok = (idx + kmax < len(ns)) & (idx - kmax >= 0)
    idx = idx[ok]
    if idx.size < 20:
        return None, 0.0
    # on garde les détails fins (raies de la bande), pas la pente du continu
    hr = nr - gaussian_filter1d(nr, 12)
    hs = ns - gaussian_filter1d(ns, 12)
    a = hr[idx]
    cc = np.array([np.nansum(a * hs[idx + k]) for k in ks])
    j = int(np.argmax(cc))
    if cc[j] <= 0 or j in (0, len(ks) - 1):
        return None, 0.0
    d = cc[j - 1] - 2 * cc[j] + cc[j + 1]
    dj = 0.5 * (cc[j - 1] - cc[j + 1]) / d if d < 0 else 0.0
    loin = np.abs(ks - ks[j]) > 6
    fond = np.std(cc[loin]) if loin.sum() > 5 else np.std(cc)
    return float(ks[j] + dj), float(cc[j] / (fond + 1e-12))


def recaler(sp: np.ndarray, sp_ref: np.ndarray, et: Etalon, kmax_A: float = 80.0) -> Tuple[float, str]:
    """Décalage en x d'un objet par rapport à l'étoile qui a servi à l'étalonnage.

    Sans lampe, le spectre glisse pendant la nuit (flexions, température, étoile pas au même
    endroit dans la fente). On le retrouve avec ce qui ne bouge pas : les bandes de l'oxygène
    de l'air (7605 et 6870 Å), et on vérifie avec Hα quand il est en émission.
    Renvoie (décalage en px, explication) ; λ_objet(x) = λ_ref(x − décalage).
    """
    w = len(sp)
    x = np.arange(w)
    lam = et.lam(x)
    D = et.dispersion()
    kmax = int(max(8, kmax_A / D))
    nr, ns = _normal(np.nan_to_num(sp_ref)), _normal(np.nan_to_num(sp))
    estim = []
    for nom, (a, b) in (("bande A de l'oxygène", (7560, 7720)), ("bande B de l'oxygène", (6840, 6960))):
        idx = np.where((lam > a) & (lam < b))[0]
        k, net = _correlation(nr, ns, idx, kmax)
        if k is not None and net > 3:
            estim.append((k, nom, net))
    # Hα en émission (étoile Be, symbiotique, nébuleuse) : pointe nette près de 6563 Å
    m = np.where((lam > 6562.8 - kmax_A) & (lam < 6562.8 + kmax_A))[0]
    if m.size > 10:
        r = np.nan_to_num(sp) - continu(np.nan_to_num(sp), 151)
        j = m[int(np.argmax(r[m]))]
        bruit = 1.4826 * np.median(np.abs(r[m] - np.median(r[m]))) + 1e-9
        if r[j] > 10 * bruit and 1 <= j < w - 1:
            a_, b_, c_ = r[j - 1], r[j], r[j + 1]
            den = a_ - 2 * b_ + c_
            xj = j + (0.5 * (a_ - c_) / den if den < 0 else 0.0)
            # x où la loi de référence donne 6562.8 Å
            x_ha = float(np.interp(6562.8, lam, x)) if lam[0] < lam[-1] else float(np.interp(6562.8, lam[::-1], x[::-1]))
            estim.append((xj - x_ha, "Hα en émission", r[j] / bruit / 10))
    if not estim:
        return 0.0, "pas de recalage (ni bande de l'air ni Hα nets)"
    # on garde la valeur appuyée par le plus d'estimations à 3 px près
    meilleur = None
    for k, nom, net in estim:
        accord = [e for e in estim if abs(e[0] - k) < 3]
        score = (len(accord), sum(e[2] for e in accord))
        if meilleur is None or score > meilleur[0]:
            meilleur = (score, accord)
    accord = meilleur[1]
    k = float(np.average([e[0] for e in accord], weights=[e[2] for e in accord]))
    if len(accord) == 1 and len(estim) > 1:
        texte = f"recalé sur {accord[0][1]} seule (les autres repères ne sont pas d'accord)"
    else:
        texte = "recalé sur " + " et ".join(e[1] for e in accord)
    return k, texte


# ----------------------------------------------------------------------------- réponse
def corps_noir(lam_A: np.ndarray, T: float) -> np.ndarray:
    lam = lam_A * 1e-10
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    with np.errstate(over="ignore"):
        b = 1.0 / (lam ** 5 * (np.exp(h * c / (lam * k * T)) - 1))
    return b / np.nanmax(b)


TYPES_T = {"O5": 40000, "B0": 28000, "B5": 15000, "A0": 9600, "A5": 8100, "F0": 7200, "F5": 6500,
           "G0": 5900, "G5": 5600, "K0": 5200, "K5": 4400, "M0": 3800, "M5": 3200}


def masquer_raies(lam: np.ndarray, sp: np.ndarray, demi_A: float = 60.0) -> np.ndarray:
    """Remplace les raies de Balmer et les bandes de l'air par une interpolation."""
    m = np.isfinite(sp)
    for l0 in list(BALMER.values()):
        m &= np.abs(lam - l0) > demi_A * (1.0 if l0 > 4000 else 0.6)
    for a, b in ((6860, 6960), (7580, 7700), (7160, 7340), (8100, 8350), (5880, 5900)):
        m &= ~((lam > a) & (lam < b))
    m &= lam > 3700          # saut de Balmer : trop variable d'une étoile à l'autre
    if m.sum() < 10:
        return sp
    return np.interp(lam, lam[m], sp[m])


def reponse(lam: np.ndarray, sp_ref: np.ndarray, modele: np.ndarray, lissage_A: float = 120.0
            ) -> np.ndarray:
    """Réponse instrumentale : observé / modèle, raies masquées, fortement lissée."""
    ok = np.isfinite(sp_ref) & np.isfinite(modele) & (modele > 0)
    r = np.where(ok, sp_ref / np.where(modele > 0, modele, 1), np.nan)
    r = masquer_raies(lam, r)
    pas = float(np.nanmedian(np.abs(np.diff(lam))))
    r = gaussian_filter1d(np.nan_to_num(r), max(1.0, lissage_A / pas))
    r[r <= 0] = np.nan
    return r / np.nanmax(r)


def reechantillonner(lam: np.ndarray, sp: np.ndarray, pas: Optional[float] = None
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Grille à pas constant (comme demandé par les bases de spectres amateurs)."""
    ok = np.isfinite(sp) & np.isfinite(lam)
    l, s = lam[ok], sp[ok]
    o = np.argsort(l)
    l, s = l[o], s[o]
    if pas is None:
        pas = float(np.median(np.diff(l)))
    g = np.arange(l[0], l[-1], pas)
    return g, np.interp(g, l, s)
