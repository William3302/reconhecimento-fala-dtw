"""Testes do DTW (execute na raiz: python -m unittest -v)."""
import unittest

import numpy as np

from dtw_fala import dtw_core as d


def dtw(custo):
    acumulado, escolha = d.programacao_dinamica(np.array(custo, float))
    return acumulado, d.backtracking(escolha)


class TestesDTW(unittest.TestCase):
    def test_exemplo_calculado_a_mao(self):
        x, y = np.array([1.0, 2, 3]), np.array([1.0, 2, 2, 3])
        acumulado, caminho = dtw(np.abs(x[:, None] - y[None, :]))
        self.assertEqual(acumulado[-1, -1], 0)
        self.assertEqual(caminho.tolist(), [[0, 0], [1, 1], [1, 2], [2, 3]])

    def test_caminho_soma_o_custo_total(self):
        c = np.random.default_rng(1).random((40, 55))
        acumulado, caminho = dtw(c)
        self.assertAlmostEqual(c[caminho[:, 0], caminho[:, 1]].sum(), acumulado[-1, -1])
        passos = np.diff(caminho, axis=0)
        self.assertTrue(((passos >= 0) & (passos <= 1)).all() and (passos.sum(1) > 0).all())

    def test_sinais_identicos_tem_distancia_zero(self):
        t = np.arange(16000) / d.TAXA
        voz = np.sin(2 * np.pi * (200 + 300 * t) * t) * np.hanning(len(t))
        audio = np.pad(voz, 4000)
        self.assertAlmostEqual(d.comparar(audio, audio).distancia_normalizada, 0, places=4)

    def test_silencio_e_recusado(self):
        with self.assertRaises(ValueError):
            d.cortar_silencio(np.zeros(16000))


if __name__ == "__main__":
    unittest.main()
