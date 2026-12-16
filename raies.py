"""Raies courantes à repérer sur les spectres, et couleur d'une longueur d'onde."""
from __future__ import annotations

import numpy as np

# (λ en Å, nom, famille)
RAIES = [
    (3933.66, "Ca II K", "metal"), (3968.47, "Ca II H", "metal"),
    (3970.07, "Hε", "H"), (4101.74, "Hδ", "H"), (4340.47, "Hγ", "H"), (4861.35, "Hβ", "H"),
    (6562.79, "Hα", "H"), (3889.05, "H8", "H"),
    (4026.19, "He I", "He"), (4471.48, "He I", "He"), (5875.62, "He I", "He"), (6678.15, "He I", "He"),
    (7065.19, "He I", "He"), (4685.71, "He II", "He"), (5411.52, "He II", "He"),
    (4958.91, "[O III]", "neb"), (5006.84, "[O III]", "neb"), (4363.21, "[O III]", "neb"),
    (6548.05, "[N II]", "neb"), (6583.45, "[N II]", "neb"), (6716.44, "[S II]", "neb"),
    (6730.82, "[S II]", "neb"), (3727.0, "[O II]", "neb"), (6300.30, "[O I]", "neb"),
    (5889.95, "Na I D2", "metal"), (5895.92, "Na I D1", "metal"),
    (5167.32, "Mg I b", "metal"), (5172.68, "Mg I b", "metal"), (5183.60, "Mg I b", "metal"),
    (4226.73, "Ca I", "metal"), (4307.9, "G (CH)", "metal"), (6162.17, "Ca I", "metal"),
    (8498.02, "Ca II", "metal"), (8542.09, "Ca II", "metal"), (8662.14, "Ca II", "metal"),
    (5696.0, "C III", "wr"), (5806.0, "C IV", "wr"), (4650.0, "C III", "wr"),
    (6867.0, "O₂ B", "air"), (7605.0, "O₂ A", "air"), (7186.0, "H₂O", "air"),
]

FAMILLES = {
    "H": ("Hydrogène", "#C00000"),
    "He": ("Hélium", "#8000C0"),
    "metal": ("Métaux", "#006000"),
    "neb": ("Nébuleuses", "#0060C0"),
    "wr": ("Wolf-Rayet", "#806000"),
    "air": ("Atmosphère", "#606060"),
}


def couleur(lam_A: np.ndarray) -> np.ndarray:
    """Couleur RVB (0..1) perçue pour chaque longueur d'onde, assombrie aux bords du visible."""
    l = np.asarray(lam_A, float) / 10.0      # nm
    r = np.zeros_like(l)
    g = np.zeros_like(l)
    b = np.zeros_like(l)
    m = (l >= 380) & (l < 440)
    r[m] = -(l[m] - 440) / 60
    b[m] = 1
    m = (l >= 440) & (l < 490)
    g[m] = (l[m] - 440) / 50
    b[m] = 1
    m = (l >= 490) & (l < 510)
    g[m] = 1
    b[m] = -(l[m] - 510) / 20
    m = (l >= 510) & (l < 580)
    r[m] = (l[m] - 510) / 70
    g[m] = 1
    m = (l >= 580) & (l < 645)
    r[m] = 1
    g[m] = -(l[m] - 645) / 65
    m = (l >= 645) & (l <= 780)
    r[m] = 1
    # intensité : baisse vers les bords du visible
    f = np.ones_like(l)
    m = (l < 420)
    f[m] = 0.3 + 0.7 * np.clip((l[m] - 380) / 40, 0, 1)
    m = (l > 700)
    f[m] = 0.3 + 0.7 * np.clip((780 - l[m]) / 80, 0, 1)
    f[(l < 380) | (l > 780)] = 0.25
    # hors du visible : gris foncé pour garder la place des raies
    hors = (l < 380) | (l > 780)
    rgb = np.stack([r * f, g * f, b * f], axis=-1)
    rgb[hors] = [0.25, 0.25, 0.25]
    return np.clip(rgb ** 0.8, 0, 1)
