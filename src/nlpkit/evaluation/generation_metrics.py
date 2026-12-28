"""Indicateurs de qualité de la génération (répétitions, diversité).

Limites à rappeler dans les notebooks : ces mesures détectent la dégénérescence (boucles) mais ne
disent rien de la justesse grammaticale ni du sens ; seule une relecture humaine le peut.
"""
from __future__ import annotations


def ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def repetition_rate(tokens: list[str], n: int = 3) -> float:
    """Part des n-grammes qui sont des répétitions d'un n-gramme déjà vu (0 = aucune)."""
    grams = ngrams(tokens, n)
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def distinct_n(tokens: list[str], n: int = 2) -> float:
    """Diversité : n-grammes uniques / n-grammes totaux (1 = tout est différent)."""
    grams = ngrams(tokens, n)
    return 1.0 if not grams else len(set(grams)) / len(grams)


def generation_summary(generations: list[list[str]], n: int = 3) -> dict:
    """Moyennes sur un lot de générations (listes de jetons)."""
    if not generations:
        return {"n_generations": 0}
    return {
        "n_generations": len(generations),
        f"repetition_rate_{n}gram": sum(repetition_rate(g, n) for g in generations) / len(generations),
        "distinct_1": sum(distinct_n(g, 1) for g in generations) / len(generations),
        "distinct_2": sum(distinct_n(g, 2) for g in generations) / len(generations),
        "mean_length": sum(len(g) for g in generations) / len(generations),
    }
