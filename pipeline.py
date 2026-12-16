"""Chaîne complète : poses brutes → spectres 1D étalonnés, pour la fente longue et l'échelle."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

import echelle as E
import fente as L
import fits_io as F

Journal = Callable[[str], None]
Progres = Callable[[str, float], None]


@dataclass
class Reglages:
    mode: str = "auto"                  # auto, fente, echelle
    # fente longue
    demi_largeur: float = 0.0           # px, 0 = automatique (1,5 × largeur de la trace)
    ecart_ciel: float = 3.0             # en largeurs de trace
    degre_lambda: int = 3
    liste_lampe: str = "henear.dat"
    etoile_ref: str = ""                # nom de l'objet de référence, vide = choisi tout seul
    type_ref: str = "A0"
    appliquer_reponse: bool = True
    # échelle
    traits_mm: float = 79.0
    blaze_deg: float = 63.0
    focale_mm: float = 85.0
    t_tungstene: float = 0.0            # K, 0 = pas de correction (la lampe de l'eShel est filtrée)
    seuil_blaze: float = 0.25           # part du blaze gardée dans chaque ordre
    # commun
    kappa: float = 3.0
    dossier_sortie: str = ""


@dataclass
class Resultat:
    objet: str
    mode: str
    lam: np.ndarray
    flux: np.ndarray
    n_poses: int
    expo_s: float
    date: str
    entete: dict
    etalon: str = ""
    image: Optional[np.ndarray] = None          # pose empilée (réduite pour l'affichage)
    reduction: int = 1
    traces: list = field(default_factory=list)  # [(x, y)] à dessiner sur l'image
    ordres: list = field(default_factory=list)  # échelle : [(m, λ, flux)]
    points_etalon: list = field(default_factory=list)   # (x, λ, nom, écart)
    v_helio: Optional[float] = None
    helio_appliquee: bool = False               # λ déjà ramenées au Soleil
    fichiers: list = field(default_factory=list)


class Arret(Exception):
    pass


def _reduire(img: np.ndarray, cible: int = 1400):
    r = max(1, int(np.ceil(max(img.shape) / cible)))
    if r == 1:
        return img.astype(np.float32), 1
    h, w = img.shape[0] // r * r, img.shape[1] // r * r
    return img[:h, :w].reshape(h // r, r, w // r, r).mean(axis=(1, 3)).astype(np.float32), r


def _grouper(poses: List[F.Pose]) -> Dict[str, List[F.Pose]]:
    g: Dict[str, List[F.Pose]] = {}
    for p in poses:
        if not p.utilise:
            continue
        cle = re.sub(r"\s+", " ", p.objet.strip()) or "objet"
        g.setdefault(cle, []).append(p)
    return g


def v_heliocentrique(h: dict) -> Optional[float]:
    """Correction héliocentrique (km/s) d'après l'en-tête ; None si l'en-tête ne suffit pas."""
    try:
        from astropy import units as u
        from astropy.coordinates import EarthLocation, SkyCoord
        from astropy.time import Time
        from astropy.utils import iers
        iers.conf.auto_download = False
        iers.conf.auto_max_age = None
        iers.conf.iers_degraded_accuracy = "warn"
        ra, dec = h.get("RA"), h.get("DEC")
        if ra is None or dec is None:
            return None
        lat, lon = h.get("SITELAT"), h.get("SITELONG")
        if lat is None or lon is None:
            return None
        lieu = EarthLocation(lat=float(lat) * u.deg, lon=float(lon) * u.deg, height=float(h.get("SITEELEV", 300)) * u.m)
        c = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
        t = Time(h["DATE-OBS"], scale="utc")
        return float(c.radial_velocity_correction("heliocentric", obstime=t, location=lieu).to(u.km / u.s).value)
    except Exception:
        return None


class Chaine:
    """Traitement d'une nuit. Les étapes envoient leur avancement par journal() et progres()."""

    def __init__(self, poses: Dict[str, List[F.Pose]], reglages: Reglages,
                 journal: Journal, progres: Progres, arret: Callable[[], bool] = lambda: False) -> None:
        self.poses = poses
        self.r = reglages
        self.journal = journal
        self._progres = progres
        self.arret = arret
        self.offset: Optional[np.ndarray] = None
        self.noirs: List[F.Pose] = []
        self.noir_maitre: Optional[np.ndarray] = None
        self.noir_pose = 0.0
        self.plat: Optional[np.ndarray] = None
        self.lampe: Optional[np.ndarray] = None
        self.mode = "fente"
        self.ordres: List[E.Ordre] = []
        self.solution: Optional[E.Solution] = None
        self.maitres: Dict[str, np.ndarray] = {}

    # -------------------------------------------------------------- outils
    def progres(self, texte: str, frac: float) -> None:
        if self.arret():
            raise Arret()
        self._progres(texte, frac)

    def _utiles(self, cat: str) -> List[str]:
        return [p.chemin for p in self.poses.get(cat, []) if p.utilise]

    def _noir_pour(self, pose_s: float) -> np.ndarray:
        h, w = self.offset.shape if self.offset is not None else (0, 0)
        base = self.offset if self.offset is not None else 0.0
        if self.noir_maitre is None or self.noir_pose <= 0:
            return base
        return base + self.noir_maitre * (pose_s / self.noir_pose)

    # -------------------------------------------------------------- maîtres
    def maitres_communs(self) -> None:
        offs = self._utiles(F.OFFSET)
        if offs:
            self.journal(f"Offset maître : médiane de {len(offs)} poses")
            self.offset = F.empiler(offs, "mediane", progres=lambda i, n: self.progres("offsets", 0.02 + 0.06 * i / n))
            self.maitres["Offset maître"] = self.offset
        else:
            self.journal("Pas d'offset : le niveau de noir de la caméra restera dans les poses")
        noirs = [p for p in self.poses.get(F.NOIR, []) if p.utilise]
        if noirs:
            # on prend les noirs de la pose la plus longue (moins de bruit relatif une fois ramenés)
            t = max(p.pose_s for p in noirs)
            choisis = [p.chemin for p in noirs if abs(p.pose_s - t) < 0.01 * t + 1e-3]
            self.journal(f"Noir maître : médiane de {len(choisis)} poses de {t:g} s")
            self.noir_maitre = F.empiler(choisis, "mediane", soustraire=self.offset,
                                         progres=lambda i, n: self.progres("noirs", 0.08 + 0.06 * i / n))
            self.noir_pose = t
            self.maitres["Noir maître"] = self.noir_maitre
        plats = [p for p in self.poses.get(F.PLAT, []) if p.utilise]
        if plats:
            t = float(np.median([p.pose_s for p in plats]))
            self.journal(f"Plat maître : médiane de {len(plats)} poses")
            self.plat = F.empiler([p.chemin for p in plats], "mediane", soustraire=self._noir_pour(t),
                                  progres=lambda i, n: self.progres("plats", 0.14 + 0.06 * i / n))
            self.maitres["Plat maître"] = self.plat
        lampes = [p for p in self.poses.get(F.LAMPE, []) if p.utilise]
        if lampes:
            t = float(np.median([p.pose_s for p in lampes]))
            self.journal(f"Lampe maîtresse : médiane de {len(lampes)} poses")
            self.lampe = F.empiler([p.chemin for p in lampes], "mediane", soustraire=self._noir_pour(t),
                                   progres=lambda i, n: self.progres("lampes", 0.20 + 0.08 * i / n))
            self.maitres["Lampe maîtresse"] = self.lampe

    def choisir_mode(self) -> str:
        if self.r.mode in ("fente", "echelle"):
            return self.r.mode
        instr = " ".join(p.instrument.lower() for c in F.CATEGORIES for p in self.poses.get(c, [])[:3])
        if "eshel" in instr or "echel" in instr or "échel" in instr:
            return "echelle"
        ref = self.plat
        if ref is None:
            objs = self._utiles(F.ETOILE)
            if objs:
                ref = F.lire(objs[0])
        if ref is None:
            return "fente"
        h, w = ref.shape
        n = []
        for x in (w // 3, w // 2, 2 * w // 3):
            col = np.mean(ref[:, x - 8:x + 9], axis=1)
            n.append(len(E._pics_colonne(col, E.bruit_colonne(col))))
        return "echelle" if sorted(n)[1] >= 6 else "fente"

    # -------------------------------------------------------------- en route
    def lancer(self) -> List[Resultat]:
        self.maitres_communs()
        self.mode = self.choisir_mode()
        self.journal("Instrument : " + ("échelle (plusieurs ordres)" if self.mode == "echelle" else "fente longue"))
        if self.mode == "echelle":
            return self._echelle()
        return self._fente()

    # -------------------------------------------------------------- échelle
    def _echelle(self) -> List[Resultat]:
        if self.plat is None:
            raise RuntimeError("Il faut des poses de tungstène (plats) pour tracer les ordres.")
        if self.lampe is None:
            raise RuntimeError("Il faut des poses de lampe ThAr pour l'étalonnage.")
        self.progres("tracé des ordres", 0.30)
        self.ordres = E.tracer_ordres(self.plat)
        self.journal(f"{len(self.ordres)} ordres suivis sur le plat")
        if len(self.ordres) < 3:
            raise RuntimeError("trop peu d'ordres sur le plat")
        plat_x = E.extraire(self.plat, self.ordres)
        lampe_x = E.extraire(self.lampe, self.ordres)
        raies = [E.raies_lampe(s) for s in lampe_x]
        self.journal(f"{sum(len(r) for r in raies)} raies vues sur la lampe")
        w = self.plat.shape[1]
        pix = 3.8
        for p in self.poses.get(F.ETOILE, []) + self.poses.get(F.LAMPE, []):
            v = p.entete.get("XPIXSZ", p.entete.get("PIXSIZE1"))
            if v:
                pix = float(v) * float(p.entete.get("XBINNING", 1) or 1)
                break
        res = E.Reseau(self.r.traits_mm, self.r.blaze_deg, self.r.focale_mm, pix)
        sens = E.sens_par_blaze(plat_x)
        liste = E.charger_liste("thar.dat")
        m0, s, K, b, f, score = E.chercher_solution(
            raies, w, liste, res, sens=sens, progres=lambda t, fr: self.progres(t, 0.32 + 0.2 * fr))
        self.journal(f"Ordres {m0} à {m0 + s * (len(self.ordres) - 1)}, focale trouvée {f:.1f} mm")
        d_A = 1e7 / res.traits_mm
        sol = E.ajuster(raies, w, liste, m0, s, lambda X, M: E._modele(X, M, K, b, f, d_A, w / 2.0, pix * 1e-3))
        self.solution = sol
        self.journal(f"Étalonnage ThAr : {sol.n_raies} raies, écart moyen {sol.rms:.3f} Å")
        for o_, k in zip(self.ordres, range(len(self.ordres))):
            o_.numero = sol.numero(k)
        xx = np.arange(w)
        lams = [sol.lam(xx, sol.numero(k)) for k in range(len(self.ordres))]
        # plat lissé : enlève la forme du blaze sans ajouter de bruit
        plat_l = [gaussian_filter1d(np.nan_to_num(t), 3) for t in plat_x]
        groupes = _grouper(self.poses.get(F.ETOILE, []))
        resultats = []
        bruts_e = []
        for gi, (nom, ps) in enumerate(groupes.items()):
            base = 0.55 + 0.43 * gi / max(1, len(groupes))
            self.progres(f"{nom} : empilement de {len(ps)} poses", base)
            t = float(np.median([p.pose_s for p in ps]))
            img = F.empiler_sigma([p.chemin for p in ps], soustraire=self._noir_pour(t), kappa=self.r.kappa)
            self.progres(f"{nom} : extraction", base + 0.1 / max(1, len(groupes)))
            sp = E.extraire(img, self.ordres)
            flux, poids, ordres_out = [], [], []
            plat_max = max(float(np.nanmax(t_)) for t_ in plat_l)
            for k in range(len(self.ordres)):
                tt = plat_l[k]
                mx = np.nanmax(tt)
                ok = (tt > self.r.seuil_blaze * mx) & (tt > 0.012 * plat_max)
                fk = np.where(ok, sp[k] / np.where(ok, tt, 1), np.nan)
                flux.append(fk)
                poids.append(np.where(ok, (tt / mx) ** 2, 0))
                ordres_out.append((sol.numero(k), lams[k], fk))
            g, fl = E.raccorder(lams, flux, poids=poids)
            if self.r.t_tungstene > 0:
                fl = fl * L.corps_noir(g, self.r.t_tungstene)
            bruts_e.append((nom, ps, img, g, fl, ordres_out))
        # réponse instrumentale : seulement si une étoile de référence est choisie
        rep = None
        if self.r.appliquer_reponse and self.r.etoile_ref:
            for nom, ps, img, g, fl, _ in bruts_e:
                if nom == self.r.etoile_ref:
                    T = L.TYPES_T.get(self.r.type_ref, 9600)
                    rep = (g, L.reponse(g, fl, L.corps_noir(g, T), lissage_A=200.0))
                    self.journal(f"Réponse instrumentale tirée de {nom} (type {self.r.type_ref}, {T} K)")
        for nom, ps, img, g, fl, ordres_out in bruts_e:
            if rep is not None:
                rr = np.interp(g, rep[0], rep[1], left=np.nan, right=np.nan)
                fl = np.where(rr > 0.03, fl / np.where(rr > 0, rr, 1), np.nan)
            fl = fl / np.nanpercentile(fl, 99)
            red, r = _reduire(img)
            traces = []
            for o_ in self.ordres:
                x = np.arange(o_.x0, o_.x1, 8)
                traces.append((x / r, o_.y(x) / r))
            h0 = dict(ps[0].entete)
            res_ = Resultat(objet=nom, mode="echelle", lam=g, flux=fl, n_poses=len(ps),
                            expo_s=sum(p.pose_s for p in ps), date=ps[len(ps) // 2].date, entete=h0,
                            etalon=f"ThAr, {sol.n_raies} raies, écart moyen {sol.rms:.3f} Å, "
                                   f"ordres {sol.numero(0)}–{sol.numero(len(self.ordres) - 1)}",
                            image=red, reduction=r, traces=traces, ordres=ordres_out,
                            points_etalon=[(x, lr, f"m{sol.numero(k)}", lm - lr) for k, x, lm, lr in sol.raies],
                            fichiers=[p.chemin for p in ps])
            res_.v_helio = v_heliocentrique(h0)
            resultats.append(res_)
            self.journal(f"{nom} : {len(ps)} poses, {g[0]:.0f}–{g[-1]:.0f} Å")
        return resultats

    # -------------------------------------------------------------- fente longue
    def _fente(self) -> List[Resultat]:
        groupes = _grouper(self.poses.get(F.ETOILE, []))
        if not groupes:
            raise RuntimeError("aucun objet à traiter")
        bruts = []
        for gi, (nom, ps) in enumerate(groupes.items()):
            base = 0.30 + 0.45 * gi / len(groupes)
            self.progres(f"{nom} : empilement de {len(ps)} poses", base)
            t = float(np.median([p.pose_s for p in ps]))
            img = F.empiler_sigma([p.chemin for p in ps], soustraire=self._noir_pour(t),
                                  aligner=L.position_trace, kappa=self.r.kappa)
            try:
                tr = L.trouver_trace(img)
            except RuntimeError as e:
                self.journal(f"{nom} : {e}, objet laissé de côté")
                continue
            pente = 0.0
            if self.lampe is not None:
                pente = L.inclinaison(self.lampe, float(tr.y(img.shape[1] / 2)))
                if abs(pente) > 1e-4:
                    img = L.redresser(img, pente, float(tr.y(img.shape[1] / 2)))
            sp, ciel = L.extraire(img, tr, self.r.demi_largeur or None, self.r.ecart_ciel)
            # plat : seulement les défauts fins (poussières, franges), pas la couleur de la lampe
            if self.plat is not None:
                pl, _ = L.extraire(L.redresser(self.plat, pente, float(tr.y(img.shape[1] / 2))), tr,
                                   self.r.demi_largeur or None, self.r.ecart_ciel)
                lisse = gaussian_filter1d(pl, 25)
                ok = lisse > 0.05 * np.nanmax(lisse)
                corr = np.where(ok, pl / np.where(ok, lisse, 1), 1.0)
                sp = sp / np.where(corr > 0.2, corr, 1.0)
            lampe_sp = None
            if self.lampe is not None:
                lampe_sp, _ = L.extraire(L.redresser(self.lampe, pente, float(tr.y(img.shape[1] / 2))), tr,
                                         self.r.demi_largeur or None, self.r.ecart_ciel)
            bruts.append((nom, ps, img, tr, sp, lampe_sp, pente))
            self.journal(f"{nom} : {len(ps)} poses, trace à y = {float(tr.y(img.shape[1] / 2)):.1f}, "
                         f"largeur {tr.fwhm:.1f} px" + (f", raies penchées de {pente:.4f}" if pente else ""))
        if not bruts:
            raise RuntimeError("aucune trace d'étoile trouvée")
        w = bruts[0][2].shape[1]
        # ---- étalonnage
        etalons: Dict[str, L.Etalon] = {}
        ref_nom = None
        if self.lampe is not None:
            liste = E.charger_liste(self.r.liste_lampe)
            for nom, ps, img, tr, sp, lsp, pente in bruts:
                self.progres(f"{nom} : étalonnage sur la lampe", 0.78)
                try:
                    etalons[nom] = L.etalonner_lampe(lsp, liste, degre=self.r.degre_lambda)
                except RuntimeError as e:
                    self.journal(f"{nom} : lampe non reconnue ({e})")
        if len(etalons) < len(bruts):
            # étalonnage sur une étoile chaude : on essaie toutes, on garde la meilleure
            self.progres("étalonnage sur les raies de Balmer", 0.80)
            essais = []
            for nom, ps, img, tr, sp, lsp, pente in bruts:
                if self.r.etoile_ref and nom != self.r.etoile_ref:
                    continue
                try:
                    et = L.etalonner_balmer(sp, degre=min(self.r.degre_lambda, 3))
                    essais.append((len(et.points) - et.rms / max(0.1, et.dispersion()), nom, et))
                except RuntimeError:
                    pass
            if not essais:
                raise RuntimeError("Pas de lampe et aucune étoile chaude reconnue : "
                                   "ajouter une lampe néon ou une étoile de type A.")
            essais.sort(key=lambda e: e[0], reverse=True)
            _, ref_nom, et_ref = essais[0]
            self.journal(f"Étalonnage sur {ref_nom} : {len(et_ref.points)} raies "
                         f"({', '.join(p[2] for p in sorted(et_ref.points))}), écart moyen {et_ref.rms:.2f} Å, "
                         f"{et_ref.dispersion():.3f} Å/px")
            sp_ref = next(b[4] for b in bruts if b[0] == ref_nom)
            for nom, ps, img, tr, sp, lsp, pente in bruts:
                if nom in etalons:
                    continue
                if nom == ref_nom:
                    etalons[nom] = et_ref
                    continue
                k, pourquoi = L.recaler(sp, sp_ref, et_ref)
                et = L.Etalon(coefs=et_ref.coefs, xc=et_ref.xc + k, xs=et_ref.xs, rms=et_ref.rms,
                              points=[(x + k, l, n) for x, l, n in et_ref.points], methode="Balmer")
                et.note = f"loi de {ref_nom}, {pourquoi}" + (f" : {k * et_ref.dispersion():+.1f} Å" if k else "")
                etalons[nom] = et
                self.journal(f"{nom} : {et.note}")
        # ---- réponse instrumentale
        rep = None
        if self.r.appliquer_reponse:
            choix = self.r.etoile_ref or ref_nom
            if choix is None:
                # avec une lampe : l'étoile la plus brillante parmi celles qui ont des raies de Balmer
                for nom, ps, img, tr, sp, lsp, pente in bruts:
                    try:
                        L.etalonner_balmer(sp)
                        choix = nom
                        break
                    except RuntimeError:
                        continue
            if choix is not None:
                for nom, ps, img, tr, sp, lsp, pente in bruts:
                    if nom == choix:
                        lam = etalons[nom].lam(np.arange(w))
                        T = L.TYPES_T.get(self.r.type_ref, 9600)
                        ok = (lam > 3650) & (lam < 10000)
                        rep = (lam, L.reponse(lam, np.where(ok, sp, np.nan), L.corps_noir(lam, T)))
                        self.journal(f"Réponse instrumentale tirée de {nom} (type {self.r.type_ref}, {T} K)")
        # ---- résultats
        resultats = []
        for nom, ps, img, tr, sp, lsp, pente in bruts:
            et = etalons[nom]
            x = np.arange(w)
            lam = et.lam(x)
            fl = sp.astype(float)
            if rep is not None:
                rr = np.interp(lam, rep[0], rep[1], left=np.nan, right=np.nan) if rep[0][0] < rep[0][-1] \
                    else np.interp(lam, rep[0][::-1], rep[1][::-1], left=np.nan, right=np.nan)
                fl = np.where(rr > 0.03, fl / np.where(rr > 0, rr, 1), np.nan)
            # zone utile : là où il y a de la lumière
            lisse = gaussian_filter1d(np.nan_to_num(sp), 15)
            utile = (lisse > 0.01 * np.nanmax(lisse)) & (lam > 3500) & (lam < 11000)
            fl = np.where(utile, fl, np.nan)
            g, f = L.reechantillonner(lam, fl)
            f = f / np.nanpercentile(f, 99)
            red, r = _reduire(img)
            xs_t = np.arange(0, w, 8)
            hd = self.r.demi_largeur or max(3.0, 1.5 * tr.fwhm)
            traces = [(xs_t / r, tr.y(xs_t) / r), (xs_t / r, (tr.y(xs_t) - hd) / r), (xs_t / r, (tr.y(xs_t) + hd) / r)]
            h0 = dict(ps[0].entete)
            pts = [(px, pl, pn, float(et.lam(px) - pl)) for px, pl, pn in et.points]
            r_ = Resultat(objet=nom, mode="fente", lam=g, flux=f, n_poses=len(ps),
                          expo_s=sum(p.pose_s for p in ps), date=ps[len(ps) // 2].date, entete=h0,
                          etalon=(f"{et.methode}, {len(et.points)} raies, écart moyen {et.rms:.2f} Å, "
                                  f"{et.dispersion():.3f} Å/px") + (f" ({et.note})" if getattr(et, "note", "") else ""),
                          image=red, reduction=r, traces=traces, points_etalon=pts,
                          fichiers=[p.chemin for p in ps])
            r_.v_helio = v_heliocentrique(h0)
            resultats.append(r_)
        return resultats


# ----------------------------------------------------------------------------- sortie
def ascii_fits(t: str) -> str:
    import unicodedata
    t = t.replace("Å", "A").replace("λ", "lambda").replace("₂", "2").replace("–", "-")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return "".join(c for c in t if 32 <= ord(c) < 127)


def nom_fichier(objet: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_fits(objet.strip())).strip("_")
    return s or "objet"


def enregistrer(res: Resultat, dossier: str) -> List[str]:
    """Spectre 1D en FITS (pas constant, mots-clés lus par les logiciels amateurs) et en texte."""
    os.makedirs(dossier, exist_ok=True)
    base = os.path.join(dossier, nom_fichier(res.objet) + ("_echelle" if res.mode == "echelle" else ""))
    ok = np.isfinite(res.flux)
    i0, i1 = np.argmax(ok), len(ok) - np.argmax(ok[::-1])
    lam, fl = res.lam[i0:i1], res.flux[i0:i1]
    fl = np.where(np.isfinite(fl), fl, 0.0).astype(np.float32)
    pas = float(np.median(np.diff(lam)))
    h = fits.Header()
    h["CRVAL1"] = (float(lam[0]), "longueur d'onde du premier pixel")
    h["CDELT1"] = (pas, "pas en Angstrom")
    h["CRPIX1"] = 1.0
    h["CTYPE1"] = "Wavelength"
    h["CUNIT1"] = "Angstrom"
    h["OBJNAME"] = ascii_fits(res.objet)
    h["OBJECT"] = ascii_fits(res.objet)
    for k in ("DATE-OBS", "OBSERVER", "TELESCOP", "INSTRUME", "CAMERA", "SITELAT", "SITELONG",
              "RA", "DEC", "OBJCTRA", "OBJCTDEC", "AIRMASS", "CCD-TEMP"):
        if k in res.entete:
            v = res.entete[k]
            try:
                h[k] = ascii_fits(v) if isinstance(v, str) else v
            except ValueError:
                pass
    h["DATE-OBS"] = res.date or res.entete.get("DATE-OBS", "")
    h["EXPTIME"] = (float(res.expo_s), "pose totale (s)")
    h["NFRAMES"] = res.n_poses
    if res.helio_appliquee:
        h["VHELIOAP"] = (True, "correction heliocentrique appliquee")
        if res.v_helio is not None:
            h["VHELIO"] = (round(res.v_helio, 3), "correction heliocentrique km/s (appliquee)")
            h["BSS_VHEL"] = (round(res.v_helio, 3), "correction heliocentrique appliquee km/s")
    elif res.v_helio is not None:
        h["VHELIO"] = (round(res.v_helio, 3), "correction heliocentrique km/s (non appliquee)")
    h["HISTORY"] = ascii_fits("SpectroLab : " + res.etalon)
    fits.PrimaryHDU(fl, h).writeto(base + ".fits", overwrite=True)
    with open(base + ".dat", "w", encoding="utf-8") as fh:
        fh.write(f"# {res.objet}  {res.date}  {res.n_poses} poses, {res.expo_s:g} s\n# lambda(A)  flux\n")
        for a, b in zip(lam, fl):
            fh.write(f"{a:.4f} {b:.6g}\n")
    return [base + ".fits", base + ".dat"]


def lire_spectre(chemin: str):
    """Spectre 1D d'un FITS (CRVAL1/CDELT1) ou d'un fichier texte à deux colonnes."""
    if chemin.lower().endswith((".fits", ".fit", ".fts")):
        with fits.open(chemin) as h:
            d = np.asarray(h[0].data, float).ravel()
            hd = h[0].header
            x = np.arange(len(d))
            lam = hd.get("CRVAL1", 0) + (x + 1 - hd.get("CRPIX1", 1)) * hd.get("CDELT1", 1)
            return lam, d, str(hd.get("OBJNAME", hd.get("OBJECT", os.path.basename(chemin))))
    a = np.loadtxt(chemin, comments="#", usecols=(0, 1))
    return a[:, 0], a[:, 1], os.path.basename(chemin)


def vitesse_fichier(chemin: str) -> tuple:
    """(correction héliocentrique en km/s à appliquer ou None, déjà appliquée ?) d'après l'en-tête FITS.

    SpectroLab écrit VHELIO (non appliquée) ou VHELIOAP = T ; les spectres au format BeSS
    portent BSS_VHEL, la correction déjà appliquée (0 si aucune).
    """
    if not chemin.lower().endswith((".fits", ".fit", ".fts")):
        return None, False
    try:
        hd = fits.getheader(chemin)
    except OSError:
        return None, False
    if hd.get("VHELIOAP") or float(hd.get("BSS_VHEL", 0) or 0) != 0:
        return None, True
    v = hd.get("VHELIO")
    if v is not None:
        return float(v), False
    if all(k in hd for k in ("RA", "DEC", "SITELAT", "SITELONG", "DATE-OBS")):
        return v_heliocentrique(dict(hd)), False
    return None, False


C_KMS = 299792.458


def ramener_au_soleil(lam: np.ndarray, v_kms: float) -> np.ndarray:
    """Longueurs d'onde corrigées du mouvement de la Terre : λ (1 + v/c)."""
    return np.asarray(lam, float) * (1.0 + v_kms / C_KMS)


# ----------------------------------------------------------------------------- combinaison
MODES_COMBI = {
    "raccord": "Raccord (domaines différents, jonctions fondues)",
    "moyenne": "Moyenne pondérée (même domaine)",
    "somme": "Somme des flux (nuits au même réglage)",
}


def combiner(entrees: List[tuple], mode: str = "raccord", pas: Optional[float] = None
             ) -> tuple:
    """Assemble plusieurs spectres 1D, chacun avec son poids.

    entrees : [(λ, flux, poids)]. Les flux sont d'abord mis au même niveau que le premier
    sur la partie commune (sauf en somme). En raccord, le poids de chaque spectre diminue
    doucement vers ses bords pour que les jonctions ne fassent pas de marche.
    Renvoie (grille, flux combiné, facteurs d'échelle).
    """
    propres = []
    for lam, fl, w in entrees:
        lam = np.asarray(lam, float)
        fl = np.asarray(fl, float)
        ok = np.isfinite(lam) & np.isfinite(fl)
        if ok.sum() < 10 or w <= 0:
            continue
        o = np.argsort(lam[ok])
        propres.append((lam[ok][o], fl[ok][o], float(w)))
    if not propres:
        raise ValueError("aucun spectre à combiner")
    if pas is None:
        pas = min(float(np.median(np.diff(l))) for l, _, _ in propres)
    if mode == "somme":
        lo = max(l[0] for l, _, _ in propres)
        hi = min(l[-1] for l, _, _ in propres)
    else:
        lo = min(l[0] for l, _, _ in propres)
        hi = max(l[-1] for l, _, _ in propres)
    if hi <= lo:
        raise ValueError("les spectres n'ont pas de partie commune")
    g = np.arange(lo, hi, pas)
    if g.size > 400000:
        g = np.linspace(lo, hi, 400000)
    acc = np.zeros_like(g)
    pw = np.zeros_like(g)
    facteurs = []
    ref = None
    for l, f, w in propres:
        dedans = (g >= l[0]) & (g <= l[-1])
        fi = np.full_like(g, np.nan)
        fi[dedans] = np.interp(g[dedans], l, f)
        k = 1.0
        if mode != "somme":
            if ref is None:
                ref = fi.copy()
            else:
                commun = dedans & np.isfinite(ref)
                if commun.sum() > 10:
                    a, b = np.nanmedian(ref[commun]), np.nanmedian(fi[commun])
                    if b != 0 and np.isfinite(a) and np.isfinite(b):
                        k = a / b
                elif np.nanmedian(fi[dedans]) != 0:
                    k = np.nanmedian(ref[np.isfinite(ref)]) / np.nanmedian(fi[dedans])
                fi *= k
                ref = np.where(np.isfinite(ref), ref, fi)
        facteurs.append(k)
        if mode == "somme":
            acc[dedans] += fi[dedans] * w
            pw[dedans] = 1.0
            continue
        wi = np.where(dedans, w, 0.0)
        if mode == "raccord":
            # rampe sur 8 % de l'étendue de chaque spectre
            bord = 0.08 * (l[-1] - l[0])
            rampe = np.clip(np.minimum(g - l[0], l[-1] - g) / max(bord, pas), 0, 1)
            wi = wi * rampe + np.where(dedans, 1e-6, 0)
        acc[dedans] += fi[dedans] * wi[dedans]
        pw[dedans] += wi[dedans]
    out = np.where(pw > 0, acc / np.where(pw > 0, pw, 1), np.nan)
    return g, out, facteurs
