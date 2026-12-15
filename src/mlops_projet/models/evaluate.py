from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike


def cout_metier(
    y_true: ArrayLike,
    proba: ArrayLike,
    seuil: float,
    cout_appel: float = 5.0,
    cout_manque: float = 50.0,
) -> float:
    """Calcule le coût des appels et des souscriptions manquées."""
    if not 0 <= seuil <= 1:
        raise ValueError(f"Le seuil doit être entre 0 et 1 : {seuil}")

    y = np.asarray(y_true)
    appels = np.asarray(proba) >= seuil
    manques = (y == 1) & ~appels

    return float(cout_appel * appels.sum() + cout_manque * manques.sum())


def meilleur_seuil(
    y_true: ArrayLike,
    proba: ArrayLike,
    seuils: Iterable[float],
) -> tuple[float, float]:
    """Renvoie le seuil et le coût associés à la campagne la moins chère."""
    couts = [(float(seuil), cout_metier(y_true, proba, seuil)) for seuil in seuils]
    return min(couts, key=lambda resultat: resultat[1])