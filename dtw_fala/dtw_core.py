"""Processamento de sinal (MFCC) e Dynamic Time Warping, implementados do zero.

Fluxo: áudio -> corte de silêncio -> MFCC -> matriz de custo local ->
matriz de custo acumulado (programação dinâmica) -> backtracking.
"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

TAXA = 16000          # amostras por segundo
TAM_JANELA = 400      # 25 ms
PASSO = 160           # 10 ms entre quadros
N_FFT = 512
N_FILTROS = 26
N_MFCC = 12           # c1..c12 (c0, que é só volume, é descartado)
LIMIAR_PADRAO = 3.0   # distância normalizada máxima para "mesma palavra"

# Movimentos possíveis da programação dinâmica
DIAGONAL, CIMA, ESQUERDA = 0, 1, 2
NOMES_MOVIMENTO = {DIAGONAL: "diagonal", CIMA: "vertical", ESQUERDA: "horizontal"}


# --------------------------------------------------------------- pré-processamento
def detectar_fala(sinal, taxa=TAXA, margem_ms=60):
    """Detector de voz por energia: devolve (início, fim) da fala, em amostras."""
    sinal = np.asarray(sinal, dtype=float)
    if len(sinal) < TAM_JANELA:
        raise ValueError("Gravação curta demais.")
    sinal = sinal - sinal.mean()
    quadros = np.lib.stride_tricks.sliding_window_view(sinal, TAM_JANELA)[::PASSO]
    energia = np.sqrt((quadros ** 2).mean(axis=1))
    pico = np.percentile(energia, 98)
    if pico < 0.005:
        raise ValueError("Não ouvi nada. Verifique o microfone e fale mais perto.")
    ruido = np.percentile(energia, 10)
    limiar = max(min(ruido * 3.0, pico * 0.25), pico * 0.06)
    ativo = energia > limiar
    # exige 3 quadros seguidos, para ignorar cliques (ex.: o do botão "Parar")
    seguidos = np.convolve(ativo.astype(int), np.ones(3, int), mode="valid") == 3
    indices = np.flatnonzero(seguidos)
    if len(indices) == 0:
        raise ValueError("Não encontrei fala na gravação.")
    margem = int(taxa * margem_ms / 1000)
    inicio = max(indices[0] * PASSO - margem, 0)
    fim = min((indices[-1] + 2) * PASSO + TAM_JANELA + margem, len(sinal))
    return int(inicio), int(fim)


def cortar_silencio(sinal, taxa=TAXA):
    """Remove o silêncio do início e do fim."""
    inicio, fim = detectar_fala(sinal, taxa)
    sinal = np.asarray(sinal, dtype=float)
    return (sinal - sinal.mean())[inicio:fim]


# --------------------------------------------------------------- MFCC
def _banco_mel(taxa):
    """Filtros triangulares espaçados na escala Mel."""
    def hz_para_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_para_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    pontos = mel_para_hz(np.linspace(hz_para_mel(80), hz_para_mel(taxa / 2), N_FILTROS + 2))
    freqs = np.linspace(0, taxa / 2, N_FFT // 2 + 1)
    banco = np.zeros((N_FILTROS, len(freqs)))
    for k in range(N_FILTROS):
        esq, centro, dire = pontos[k:k + 3]
        subida = (freqs - esq) / (centro - esq)
        descida = (dire - freqs) / (dire - centro)
        banco[k] = np.maximum(0, np.minimum(subida, descida))
    return banco


def mfcc(sinal, taxa=TAXA):
    """Devolve uma matriz (quadros x 12) de coeficientes Mel-cepstrais normalizados."""
    enfatizado = np.append(sinal[0], sinal[1:] - 0.97 * sinal[:-1])
    if len(enfatizado) < TAM_JANELA:
        enfatizado = np.pad(enfatizado, (0, TAM_JANELA - len(enfatizado)))
    quadros = np.lib.stride_tricks.sliding_window_view(enfatizado, TAM_JANELA)[::PASSO]
    espectro = np.abs(np.fft.rfft(quadros * np.hamming(TAM_JANELA), N_FFT)) ** 2 / N_FFT
    energias = np.log(espectro @ _banco_mel(taxa).T + 1e-10)
    coef = dct(energias, type=2, axis=1, norm="ortho")[:, 1:N_MFCC + 1]
    # normalização de média e variância: reduz diferenças de microfone e volume
    return (coef - coef.mean(axis=0)) / (coef.std(axis=0) + 1e-8)


# --------------------------------------------------------------- DTW
def matriz_custo(a, b):
    """C[i, j] = distância euclidiana entre o quadro i de A e o quadro j de B."""
    quadrado = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(quadrado, 0))


def programacao_dinamica(custo):
    """Preenche a matriz de custo acumulado.

        D[i, j] = C[i, j] + min(D[i-1, j-1], D[i-1, j], D[i, j-1])

    Devolve (D, escolha), onde escolha[i, j] diz de qual vizinho veio o mínimo.
    """
    n, m = custo.shape
    c = custo.tolist()                      # listas são bem mais rápidas no laço
    D = [[0.0] * m for _ in range(n)]
    escolha = np.zeros((n, m), dtype=np.int8)
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                D[0][0] = c[0][0]
                continue
            candidatos = (
                D[i - 1][j - 1] if i and j else float("inf"),   # DIAGONAL
                D[i - 1][j] if i else float("inf"),             # CIMA
                D[i][j - 1] if j else float("inf"),             # ESQUERDA
            )
            menor = min(candidatos)
            D[i][j] = c[i][j] + menor
            escolha[i, j] = candidatos.index(menor)
    return np.array(D), escolha


def backtracking(escolha):
    """Volta do canto final até (0, 0) seguindo as escolhas: o caminho ótimo."""
    i, j = escolha.shape[0] - 1, escolha.shape[1] - 1
    caminho = [(i, j)]
    while i > 0 or j > 0:
        movimento = escolha[i, j]
        if movimento == DIAGONAL:
            i, j = i - 1, j - 1
        elif movimento == CIMA:
            i -= 1
        else:
            j -= 1
        caminho.append((i, j))
    return np.array(caminho[::-1])


@dataclass
class Resultado:
    sinal_a: np.ndarray      # áudio já sem silêncio
    sinal_b: np.ndarray
    mfcc_a: np.ndarray
    mfcc_b: np.ndarray
    custo: np.ndarray        # matriz de custo local C
    acumulado: np.ndarray    # matriz de programação dinâmica D
    escolha: np.ndarray
    caminho: np.ndarray      # pares (i, j) do caminho ótimo

    @property
    def distancia_total(self):
        return float(self.acumulado[-1, -1])

    @property
    def distancia_normalizada(self):
        return self.distancia_total / len(self.caminho)

    @property
    def custo_no_caminho(self):
        return self.custo[self.caminho[:, 0], self.caminho[:, 1]]


def comparar(audio_a, audio_b, taxa=TAXA):
    """Executa o reconhecimento completo entre duas gravações."""
    a, b = cortar_silencio(audio_a, taxa), cortar_silencio(audio_b, taxa)
    fa, fb = mfcc(a, taxa), mfcc(b, taxa)
    custo = matriz_custo(fa, fb)
    acumulado, escolha = programacao_dinamica(custo)
    return Resultado(a, b, fa, fb, custo, acumulado, escolha, backtracking(escolha))
