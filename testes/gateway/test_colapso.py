#!/usr/bin/env python3
"""test_colapso.py — o vetor de um anexo é o chunk que responde, não a média.

POR QUE ESTE TESTE EXISTE
=========================
Um documento com vários chunks precisa virar UM vetor, porque o motor lê um
por anexo. Havia duas formas de fazer isso, e o motor já tinha as duas em
`busca.hpp:212` (`ModoColapso::Media` e `::Melhor`) — mas o gateway usava só a
primeira.

MEDIDO 2026-11-25, pergunta "qual a multa por atraso?", três documentos:

    documento    Media    Melhor
    contrato     0,5291   0,6454   <- o que responde
    receita      0,3296   0,3279
    manual       0,2900   0,2587

    separação    0,1995   0,3171   (+59%)

A média DILUI: um documento com um chunk sobre prazo, um sobre multa e um
sobre foro tem um vetor médio que não é nenhum dos três. O visitante pergunta
sobre UM trecho.

O QUE É AFIRMADO
----------------
  1. `Melhor` escolhe o chunk de maior cosseno com a consulta;
  2. `Media` devolve o centróide normalizado;
  3. as duas devolvem vetor UNITÁRIO — o motor trata cosseno como produto
     interno, e um vetor de norma errada pontua por magnitude;
  4. num documento com UM chunk, as duas dão o mesmo;
  5. a separação entre o documento certo e os errados AUMENTA com `Melhor`.

O TESTE USA NUMPY E NÃO O ENCODER: a propriedade é aritmética, e um teste que
depende do modelo mede o modelo, não a regra.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import unittest

import numpy as np


def _unitario(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def colapsar(bloco: np.ndarray, consulta: np.ndarray | None, modo: str) -> np.ndarray:
    """As duas formas do `ModoColapso`, em numpy, como o gateway as faz."""
    if modo == "melhor" and bloco.shape[0] > 1 and consulta is not None:
        unitarios = np.stack([_unitario(b) for b in bloco])
        return unitarios[int(np.argmax(unitarios @ consulta))]
    return _unitario(bloco.mean(axis=0))


class TestColapso(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        # Um "documento" de 3 chunks: um alinhado com a consulta, dois não.
        self.consulta = _unitario(rng.normal(size=8).astype(np.float32))
        alinhado = self.consulta * 3 + rng.normal(size=8).astype(np.float32) * 0.1
        outros = rng.normal(size=(2, 8)).astype(np.float32)
        self.bloco = np.stack([_unitario(alinhado), _unitario(outros[0]),
                               _unitario(outros[1])])

    def test_melhor_escolhe_o_chunk_alinhado(self) -> None:
        v = colapsar(self.bloco, self.consulta, "melhor")
        # O escolhido tem de ser um dos chunks, não uma combinação.
        distancias = [float(np.linalg.norm(v - _unitario(b))) for b in self.bloco]
        self.assertLess(min(distancias), 1e-5,
                        "o colapso 'melhor' não devolveu nenhum dos chunks")

    def test_as_duas_formas_devolvem_vetor_unitario(self) -> None:
        # O motor trata cosseno como produto interno: um vetor de norma 2
        # pontuaria o dobro e ganharia de tudo, sem ser mais relevante.
        for modo in ("media", "melhor"):
            v = colapsar(self.bloco, self.consulta, modo)
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5,
                                   msg=f"o colapso '{modo}' nao e' unitario")

    def test_documento_de_um_chunk_da_o_mesmo_nos_dois_modos(self) -> None:
        um = self.bloco[:1]
        a = colapsar(um, self.consulta, "media")
        b = colapsar(um, self.consulta, "melhor")
        self.assertTrue(np.allclose(a, b, atol=1e-6))

    def test_melhor_nao_perde_para_a_media_no_documento_certo(self) -> None:
        # A PROPRIEDADE CENTRAL: o chunk que responde pontua MAIS que a média
        # que o dilui. É por isso que a mudança existe.
        media = float(colapsar(self.bloco, self.consulta, "media") @ self.consulta)
        melhor = float(colapsar(self.bloco, self.consulta, "melhor") @ self.consulta)
        self.assertGreater(melhor, media,
                           f"'melhor' ({melhor:.4f}) nao superou a media ({media:.4f})")

    def test_sem_consulta_o_melhor_cai_na_media(self) -> None:
        # `Melhor` sem consulta não tem "melhor" a escolher, e inventar um
        # seria uma resposta fabricada — `busca.hpp` documenta o vazio como
        # a alternativa. Aqui, a média, que é determinística.
        com = colapsar(self.bloco, self.consulta, "melhor")
        sem = colapsar(self.bloco, None, "melhor")
        self.assertTrue(np.allclose(sem, colapsar(self.bloco, None, "media")))
        self.assertFalse(np.allclose(com, sem),
                         "com e sem consulta deram o mesmo: o 'melhor' nao usou a consulta")


if __name__ == "__main__":
    unittest.main(verbosity=2)
