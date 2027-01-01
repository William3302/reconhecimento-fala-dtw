"""Gravação e reprodução de áudio no Windows, sem bibliotecas extras.

A gravação usa a API waveIn (winmm.dll) por meio do ctypes.
"""
import ctypes
import os
import tempfile
import winsound
from ctypes import wintypes

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .dtw_core import TAXA

SEGUNDOS_MAX = 15


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD),
                ("nSamplesPerSec", wintypes.DWORD), ("nAvgBytesPerSec", wintypes.DWORD),
                ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD)]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", wintypes.DWORD),
                ("dwBytesRecorded", wintypes.DWORD), ("dwUser", ctypes.c_size_t),
                ("dwFlags", wintypes.DWORD), ("dwLoops", wintypes.DWORD),
                ("lpNext", ctypes.c_void_p), ("reserved", ctypes.c_size_t)]


_winmm = ctypes.WinDLL("winmm")
_HWAVEIN = ctypes.c_void_p
_PHDR = ctypes.POINTER(_WAVEHDR)
_winmm.waveInOpen.argtypes = [ctypes.POINTER(_HWAVEIN), wintypes.UINT,
                              ctypes.POINTER(_WAVEFORMATEX), ctypes.c_size_t,
                              ctypes.c_size_t, wintypes.DWORD]
for _nome in ("waveInPrepareHeader", "waveInUnprepareHeader", "waveInAddBuffer"):
    getattr(_winmm, _nome).argtypes = [_HWAVEIN, _PHDR, wintypes.UINT]
for _nome in ("waveInStart", "waveInReset", "waveInClose"):
    getattr(_winmm, _nome).argtypes = [_HWAVEIN]


def _verificar(codigo):
    if codigo != 0:
        raise OSError(
            f"Erro {codigo} ao acessar o microfone. Confira se há um microfone conectado e se "
            "Configurações > Privacidade e segurança > Microfone permite apps da área de trabalho.")


class Gravador:
    """Grava mono, 16 kHz, 16 bits até parar() ou até SEGUNDOS_MAX."""

    def __init__(self):
        self._h = None

    def iniciar(self):
        fmt = _WAVEFORMATEX(1, 1, TAXA, TAXA * 2, 2, 16, 0)
        self._h = _HWAVEIN()
        # 0xFFFFFFFF = WAVE_MAPPER (microfone padrão do Windows)
        _verificar(_winmm.waveInOpen(ctypes.byref(self._h), 0xFFFFFFFF, ctypes.byref(fmt), 0, 0, 0))
        self._buffer = ctypes.create_string_buffer(TAXA * 2 * SEGUNDOS_MAX)
        self._hdr = _WAVEHDR(lpData=ctypes.addressof(self._buffer), dwBufferLength=len(self._buffer))
        tam = ctypes.sizeof(self._hdr)
        _verificar(_winmm.waveInPrepareHeader(self._h, ctypes.byref(self._hdr), tam))
        _verificar(_winmm.waveInAddBuffer(self._h, ctypes.byref(self._hdr), tam))
        _verificar(_winmm.waveInStart(self._h))

    def parar(self):
        """Encerra a gravação e devolve o áudio como float em [-1, 1]."""
        _winmm.waveInReset(self._h)   # devolve o buffer com o que já foi gravado
        _winmm.waveInUnprepareHeader(self._h, ctypes.byref(self._hdr), ctypes.sizeof(self._hdr))
        _winmm.waveInClose(self._h)
        self._h = None
        dados = self._buffer.raw[:self._hdr.dwBytesRecorded]
        return np.frombuffer(dados, dtype=np.int16).astype(float) / 32768


def salvar_wav(caminho, sinal):
    wavfile.write(caminho, TAXA, (np.clip(sinal, -1, 1) * 32767).astype(np.int16))


def carregar_wav(caminho):
    """Lê um WAV qualquer e converte para mono, 16 kHz, float."""
    taxa, dados = wavfile.read(caminho)
    if dados.dtype == np.uint8:
        dados = (dados.astype(float) - 128) / 128
    elif np.issubdtype(dados.dtype, np.integer):
        dados = dados.astype(float) / np.iinfo(dados.dtype).max
    else:
        dados = dados.astype(float)
    if dados.ndim > 1:
        dados = dados.mean(axis=1)
    if taxa != TAXA:
        dados = resample_poly(dados, TAXA, taxa)
    return dados


def tocar(sinal):
    caminho = os.path.join(tempfile.gettempdir(), "dtw_reproducao.wav")
    winsound.PlaySound(None, 0)
    salvar_wav(caminho, sinal)
    winsound.PlaySound(caminho, winsound.SND_FILENAME | winsound.SND_ASYNC)
