"""Lecture des FITS, tri automatique des poses et empilement des poses de référence.

Le tri se fait d'abord par l'en-tête (IMAGETYP, FRAME, EXPTIME) puis par le nom du fichier,
et enfin par le contenu : une pose « Flat » qui montre des raies est rangée avec les lampes
(c'est le cas de l'eShel, dont l'unité d'étalonnage est notée Flat par certains logiciels).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from astropy.io import fits

# catégories, dans l'ordre d'affichage
OFFSET, NOIR, PLAT, LAMPE, ETOILE, IGNORE = "offset", "noir", "plat", "lampe", "etoile", "ignore"
CATEGORIES = [OFFSET, NOIR, PLAT, LAMPE, ETOILE]
NOMS = {
    OFFSET: "Offsets",
    NOIR: "Noirs",
    PLAT: "Plats (tungstène)",
    LAMPE: "Lampes (néon, ThAr)",
    ETOILE: "Objets",
    IGNORE: "Ignorés",
}


@dataclass
class Pose:
    chemin: str
    categorie: str
    objet: str = ""
    pose_s: float = 0.0
    temp: Optional[float] = None
    date: str = ""
    forme: tuple = ()
    instrument: str = ""
    camera: str = ""
    utilise: bool = True
    note: str = ""
    entete: dict = field(default_factory=dict, repr=False)

    @property
    def nom(self) -> str:
        return os.path.basename(self.chemin)


def lire(chemin: str) -> np.ndarray:
    """Image en float32, lignes de haut en bas comme sur l'écran."""
    with fits.open(chemin, memmap=False) as h:
        hdu = next((x for x in h if x.data is not None and getattr(x.data, "ndim", 0) >= 2), None)
        if hdu is None:
            raise ValueError(f"pas d'image dans {os.path.basename(chemin)}")
        d = np.asarray(hdu.data, dtype=np.float32)
        if d.ndim == 3:            # pile de couleurs : on garde la somme
            d = d.sum(axis=0)
    return d


def entete(chemin: str) -> fits.Header:
    with fits.open(chemin, memmap=False) as h:
        return h[0].header.copy()


_MOTS = [
    (OFFSET, r"(^|[^a-z])(bias|offset|o)([^a-z]|$)"),
    (NOIR, r"(^|[^a-z])(dark|noir|n)\d*([^a-z]|$)"),
    (PLAT, r"(flat|plat|tung|tungst|halog|led)"),
    (LAMPE, r"(thar|thor|neon|argon|hene|calib|lamp)|(^|[^a-z])(ne|ar|cal)([^a-z]|$)"),
]


def _par_nom(nom: str) -> Optional[str]:
    n = nom.lower()
    n = re.sub(r"\.fits?$|\.fit$|\.fts$", "", n)
    n = re.sub(r"[-_ ]\d+$", "", n)        # numéro de série en fin de nom
    for cat, motif in _MOTS:
        if re.search(motif, n):
            return cat
    return None


def _par_entete(h: fits.Header) -> Optional[str]:
    t = str(h.get("IMAGETYP", h.get("FRAME", ""))).lower()
    if "bias" in t or "offset" in t or "zero" in t:
        return OFFSET
    if "dark" in t:
        return NOIR
    if "flat" in t:
        return PLAT
    if "arc" in t or "lamp" in t or "calib" in t:
        return LAMPE
    if "light" in t or "object" in t or "science" in t:
        return ETOILE
    return None


def raies_ou_continu(d: np.ndarray) -> str:
    """'lampe' si l'image montre des raies, 'plat' si c'est un continu.

    Sur les pixels les plus éclairés, on compare la variation de gauche à droite à celle de
    haut en bas : un continu (ordres ou bande de tungstène) varie très peu le long de la
    dispersion, alors que des raies varient autant (taches) ou plus (fente) dans ce sens.
    """
    from scipy.ndimage import uniform_filter
    s = uniform_filter(d[::2, ::2].astype(np.float32), 3)
    gx = np.abs(np.diff(s, axis=1))[:-1, :]
    gy = np.abs(np.diff(s, axis=0))[:, :-1]
    masque = s[:-1, :-1] > np.percentile(s, 99)
    if masque.sum() < 50:
        return PLAT
    r = float(np.median(gx[masque]) / max(1e-6, float(np.median(gy[masque]))))
    return LAMPE if r > 0.4 else PLAT


def examiner(chemin: str) -> Pose:
    h = entete(chemin)
    nom = os.path.basename(chemin)
    exp = float(h.get("EXPTIME", h.get("EXPOSURE", 0.0)) or 0.0)
    cat_h = _par_entete(h)
    cat_n = _par_nom(nom)
    cat = None
    # l'en-tête dit souvent « Light » pour tout : le nom est alors plus parlant
    if cat_h in (OFFSET, NOIR):
        cat = cat_h
    elif cat_n is not None:
        cat = cat_n
    elif cat_h is not None:
        cat = cat_h
    else:
        cat = ETOILE
    if cat == ETOILE and exp <= 0.001:
        cat = OFFSET
    note = ""
    d = None
    if cat in (PLAT, LAMPE):
        try:
            d = lire(chemin)
            vrai = raies_ou_continu(d)
            if vrai != cat:
                note = f"rangé avec les {NOMS[vrai].split(' ')[0].lower()} : l'image montre " + \
                       ("des raies" if vrai == LAMPE else "un continu")
                cat = vrai
        except Exception:
            pass
    temp = h.get("CCD-TEMP", h.get("SET-TEMP"))
    try:
        temp = float(temp) if temp is not None else None
    except (TypeError, ValueError):
        temp = None
    forme = (int(h.get("NAXIS2", 0)), int(h.get("NAXIS1", 0)))
    objet = str(h.get("OBJECT", h.get("OBJNAME", "")) or "").strip()
    if not objet or cat in (OFFSET, NOIR, PLAT, LAMPE):
        objet = objet or ""
    if cat == ETOILE:
        if not objet or objet.lower() in ("o", "n"):
            objet = re.sub(r"[-_ ]\d+$", "", re.sub(r"\.fits?$", "", nom, flags=re.I))
    return Pose(chemin=chemin, categorie=cat, objet=objet, pose_s=exp, temp=temp,
                date=str(h.get("DATE-OBS", "")), forme=forme,
                instrument=str(h.get("INSTRUME", "") or ""), camera=str(h.get("CAMERA", "") or ""),
                note=note, entete={k: h[k] for k in h if k not in ("COMMENT", "HISTORY", "")})


def lister(dossier: str) -> List[str]:
    out = []
    for racine, _, fichiers in os.walk(dossier):
        for f in sorted(fichiers):
            if f.lower().endswith((".fits", ".fit", ".fts")):
                out.append(os.path.join(racine, f))
        break                      # pas de sous-dossiers : les résultats y sont rangés
    return out


def empiler(chemins: List[str], methode: str = "mediane", soustraire: Optional[np.ndarray] = None,
            progres: Optional[Callable[[int, int], None]] = None, bloc: int = 256) -> np.ndarray:
    """Empile des poses ligne par ligne pour garder peu de mémoire (médiane ou moyenne)."""
    if not chemins:
        raise ValueError("aucune pose à empiler")
    if methode == "moyenne" or len(chemins) < 3:
        acc = None
        for i, c in enumerate(chemins):
            d = lire(c)
            if soustraire is not None:
                d = d - soustraire
            acc = d.astype(np.float64) if acc is None else acc + d
            if progres:
                progres(i + 1, len(chemins))
        return (acc / len(chemins)).astype(np.float32)
    # médiane : toutes les poses en mémoire si elles tiennent, sinon par bandes
    premiere = lire(chemins[0])
    h, w = premiere.shape
    taille = h * w * 4 * len(chemins)
    if taille < 3.0e9:
        pile = np.empty((len(chemins), h, w), dtype=np.float32)
        for i, c in enumerate(chemins):
            pile[i] = premiere if i == 0 else lire(c)
            if progres:
                progres(i + 1, len(chemins))
        if soustraire is not None:
            pile -= soustraire[None]
        out = np.empty((h, w), dtype=np.float32)
        for y0 in range(0, h, bloc):
            out[y0:y0 + bloc] = np.median(pile[:, y0:y0 + bloc], axis=0)
        return out
    out = np.empty((h, w), dtype=np.float32)
    for y0 in range(0, h, bloc):
        tranche = []
        for c in chemins:
            with fits.open(c, memmap=True, do_not_scale_image_data=True) as hh:
                hdu = hh[0]
                z = float(hdu.header.get("BZERO", 0.0))
                s = float(hdu.header.get("BSCALE", 1.0))
                tranche.append(np.asarray(hdu.data[y0:y0 + bloc], dtype=np.float32) * s + z)
        t = np.array(tranche)
        if soustraire is not None:
            t -= soustraire[None, y0:y0 + bloc]
        out[y0:y0 + bloc] = np.median(t, axis=0)
        if progres:
            progres(min(h, y0 + bloc), h)
    return out


def empiler_sigma(chemins: List[str], soustraire: Optional[np.ndarray] = None,
                  aligner: Optional[Callable[[np.ndarray], float]] = None,
                  progres: Optional[Callable[[int, int], None]] = None, kappa: float = 3.0
                  ) -> np.ndarray:
    """Somme moyenne avec rejet des rayons cosmiques (kappa-sigma par pixel sur la pile)."""
    imgs = []
    for i, c in enumerate(chemins):
        d = lire(c)
        if soustraire is not None:
            d = d - soustraire
        imgs.append(d)
        if progres:
            progres(i + 1, len(chemins))
    if aligner is not None and len(imgs) > 1:
        ref = aligner(imgs[0])
        for i in range(1, len(imgs)):
            dy = aligner(imgs[i]) - ref
            if abs(dy) > 0.3:
                imgs[i] = decaler_y(imgs[i], -dy)
    if len(imgs) < 3:
        return np.mean(imgs, axis=0).astype(np.float32)
    pile = np.array(imgs, dtype=np.float32)
    del imgs
    out = np.empty(pile.shape[1:], dtype=np.float32)
    for y0 in range(0, pile.shape[1], 128):
        t = pile[:, y0:y0 + 128]
        med = np.median(t, axis=0)
        mad = np.median(np.abs(t - med), axis=0) * 1.4826 + 1e-3
        # bruit de photons : la MAD de quelques poses sous-estime, on prend le plus grand
        sig = np.maximum(mad, np.sqrt(np.abs(med)) + 5)
        bon = np.abs(t - med) <= kappa * sig
        n = bon.sum(axis=0)
        s = np.where(bon, t, 0).sum(axis=0)
        out[y0:y0 + 128] = np.where(n > 0, s / np.maximum(n, 1), med)
    return out


def decaler_y(d: np.ndarray, dy: float) -> np.ndarray:
    """Décale une image de dy pixels vers le bas (interpolation linéaire)."""
    i = int(np.floor(dy))
    f = dy - i
    a = np.roll(d, i, axis=0)
    b = np.roll(d, i + 1, axis=0)
    return ((1 - f) * a + f * b).astype(np.float32)


def classer(chemins: List[str], progres: Optional[Callable[[int, int], None]] = None) -> Dict[str, List[Pose]]:
    out: Dict[str, List[Pose]] = {c: [] for c in CATEGORIES + [IGNORE]}
    for i, c in enumerate(chemins):
        try:
            p = examiner(c)
        except Exception as e:  # fichier abîmé : on le montre quand même
            p = Pose(chemin=c, categorie=IGNORE, note=f"illisible : {e}", utilise=False)
        out[p.categorie].append(p)
        if progres:
            progres(i + 1, len(chemins))
    # une image de taille différente des objets ne sert à rien : on la décoche
    formes = [p.forme for p in out[ETOILE]]
    if formes:
        f0 = max(set(formes), key=formes.count)
        for cat in CATEGORIES:
            for p in out[cat]:
                if p.forme != f0:
                    p.utilise = False
                    p.note = (p.note + " ; " if p.note else "") + "taille d'image différente des objets"
    return out
