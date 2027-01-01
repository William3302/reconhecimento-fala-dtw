"""Interface gráfica do reconhecimento de fala com DTW.

Execute na raiz do projeto:  python -m dtw_fala
"""
import ctypes
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from . import audio_io, dtw_core
from .dtw_core import NOMES_MOVIMENTO, PASSO, TAM_JANELA, TAXA

COR_A, COR_B = "#1f77b4", "#e8710a"
RAIO = 3   # o "zoom" da programação dinâmica mostra (2*RAIO+1)² células


def tempo_quadros(n):
    """Instante central (s) de cada quadro de análise."""
    return (np.arange(n) * PASSO + TAM_JANELA / 2) / TAXA


def amostrar_quadros(sinal, n):
    """Índice da amostra central de cada quadro, limitado ao tamanho do sinal."""
    return np.minimum(np.arange(n) * PASSO + TAM_JANELA // 2, len(sinal) - 1)


class Aba(ttk.Frame):
    """Uma aba com uma figura do matplotlib e barra de zoom."""

    def __init__(self, caderno, titulo):
        super().__init__(caderno)
        caderno.add(self, text=titulo)
        self.controles = ttk.Frame(self)
        self.controles.pack(side="top", fill="x")
        self.fig = Figure(figsize=(11, 6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False).pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def aviso(self, texto):
        self.fig.clear()
        self.fig.text(0.5, 0.5, texto, ha="center", va="center", fontsize=13, color="gray")
        self.canvas.draw_idle()


class Aplicativo(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reconhecimento de fala com DTW")
        self.geometry(f"{min(1400, self.winfo_screenwidth() - 60)}x"
                      f"{min(900, self.winfo_screenheight() - 100)}")
        self.audios = [None, None]
        self.resultado = None
        self.gravador = audio_io.Gravador()
        self.gravando = None          # índice da gravação em andamento
        self.timer_gravacao = None
        self.timer_anim = None
        self.celula = 0               # próxima célula a calcular na animação
        self.passo_volta = 0          # quantos pontos do backtracking já apareceram
        self._montar_tela()
        self.protocol("WM_DELETE_WINDOW", self._fechar)

    # ================================================================ tela
    def _montar_tela(self):
        topo = ttk.Frame(self, padding=8)
        topo.pack(fill="x")
        self.botoes_gravar, self.botoes_ouvir, self.rotulos = [], [], []
        for k, nome in enumerate(("Gravação 1 (referência)", "Gravação 2 (teste)")):
            quadro = ttk.LabelFrame(topo, text=nome, padding=6)
            quadro.pack(side="left", padx=(0, 8))
            gravar = ttk.Button(quadro, text="● Gravar", width=11,
                                command=lambda k=k: self.alternar_gravacao(k))
            gravar.grid(row=0, column=0, padx=2)
            ouvir = ttk.Button(quadro, text="▶ Ouvir", state="disabled",
                               command=lambda k=k: audio_io.tocar(self.audios[k]))
            ouvir.grid(row=0, column=1, padx=2)
            ttk.Button(quadro, text="Abrir WAV",
                       command=lambda k=k: self.abrir_wav(k)).grid(row=0, column=2, padx=2)
            rotulo = ttk.Label(quadro, text="vazia", foreground="gray")
            rotulo.grid(row=1, column=0, columnspan=3, sticky="w")
            self.botoes_gravar.append(gravar)
            self.botoes_ouvir.append(ouvir)
            self.rotulos.append(rotulo)

        direita = ttk.Frame(topo)
        direita.pack(side="left", fill="both", expand=True)
        linha = ttk.Frame(direita)
        linha.pack(anchor="w")
        self.botao_comparar = ttk.Button(linha, text="Reconhecer (DTW)", state="disabled",
                                         command=self.reconhecer)
        self.botao_comparar.pack(side="left", ipady=4)
        ttk.Label(linha, text="   Limiar:").pack(side="left")
        self.limiar = tk.DoubleVar(value=dtw_core.LIMIAR_PADRAO)
        ttk.Spinbox(linha, from_=0.5, to=8.0, increment=0.1, width=5, textvariable=self.limiar,
                    command=self.mostrar_veredito).pack(side="left")
        self.limiar.trace_add("write", lambda *_: self.mostrar_veredito())
        # o resultado ocupa uma linha inteira, para não ser cortado em telas menores
        self.veredito = tk.Label(self, font=("Segoe UI", 11, "bold"), anchor="w", justify="left",
                                 padx=10, text="Grave a mesma palavra ou frase duas vezes.")
        self.veredito.pack(fill="x", pady=(0, 4))

        caderno = ttk.Notebook(self)
        caderno.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.aba_ondas = Aba(caderno, "1. Formas de onda")
        self.aba_custo = Aba(caderno, "2. Matriz de custo")
        self.aba_pd = Aba(caderno, "3. Programação dinâmica")
        self.aba_alinha = Aba(caderno, "4. Alinhamento das ondas")
        self.aba_pontos = Aba(caderno, "5. Menor custo por ponto")
        self.caderno = caderno

        c = self.aba_pd.controles
        ttk.Button(c, text="▶ Animar", command=self.animar).pack(side="left", padx=2)
        ttk.Button(c, text="⏸ Pausar", command=self.pausar).pack(side="left", padx=2)
        ttk.Button(c, text="Próxima célula", command=self.um_passo).pack(side="left", padx=2)
        ttk.Button(c, text="⏮ Reiniciar", command=self.reiniciar_anim).pack(side="left", padx=2)
        ttk.Button(c, text="⏭ Ir ao fim", command=self.ir_ao_fim).pack(side="left", padx=2)
        ttk.Label(c, text="  Velocidade:").pack(side="left")
        self.velocidade = tk.DoubleVar(value=35)
        ttk.Scale(c, from_=0, to=100, variable=self.velocidade, length=180).pack(side="left")

        self.limpar_graficos()

    def limpar_graficos(self):
        self.aba_ondas.aviso("As formas de onda aparecem aqui.")
        for aba in (self.aba_custo, self.aba_pd, self.aba_alinha, self.aba_pontos):
            aba.aviso("Faça as duas gravações e clique em “Reconhecer (DTW)”.")

    # ================================================================ áudio
    def alternar_gravacao(self, k):
        if self.gravando is None:
            try:
                self.gravador.iniciar()
            except OSError as erro:
                messagebox.showerror("Microfone", str(erro))
                return
            self.gravando = k
            self.botoes_gravar[k].config(text="■ Parar")
            self.botoes_gravar[1 - k].config(state="disabled")
            self.botao_comparar.config(state="disabled")
            self.rotulos[k].config(text="gravando... fale e clique em Parar", foreground="red")
            self.timer_gravacao = self.after(audio_io.SEGUNDOS_MAX * 1000,
                                             lambda: self.alternar_gravacao(k))
        elif self.gravando == k:
            self.after_cancel(self.timer_gravacao)
            sinal = self.gravador.parar()
            self.gravando = None
            self.botoes_gravar[k].config(text="● Gravar")
            self.botoes_gravar[1 - k].config(state="normal")
            self.definir_audio(k, sinal)

    def abrir_wav(self, k):
        if self.gravando is not None:
            return
        caminho = filedialog.askopenfilename(filetypes=[("Áudio WAV", "*.wav")])
        if not caminho:
            return
        try:
            self.definir_audio(k, audio_io.carregar_wav(caminho))
        except (OSError, ValueError) as erro:
            messagebox.showerror("Arquivo", f"Não consegui ler o WAV:\n{erro}")

    def definir_audio(self, k, sinal):
        try:
            dtw_core.cortar_silencio(sinal)
        except ValueError as erro:
            self.audios[k] = None
            self.rotulos[k].config(text="vazia", foreground="gray")
            messagebox.showwarning("Gravação", str(erro))
        else:
            self.audios[k] = sinal
            self.rotulos[k].config(text=f"pronta ({len(sinal) / TAXA:.1f} s)", foreground="green")
        self.botoes_ouvir[k].config(state="normal" if self.audios[k] is not None else "disabled")
        completo = all(a is not None for a in self.audios)
        self.botao_comparar.config(state="normal" if completo else "disabled")

        # um áudio mudou: o resultado anterior não vale mais
        self.pausar()
        self.resultado = None
        self.limpar_graficos()
        self.veredito.config(text="Clique em “Reconhecer (DTW)”." if completo
                             else "Falta uma gravação.", fg="black")
        self.desenhar_ondas()

    # ================================================================ DTW
    def reconhecer(self):
        self.pausar()
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            self.resultado = dtw_core.comparar(*self.audios)
            self.mostrar_veredito()
            self.desenhar_custo()
            self.preparar_pd()
            self.desenhar_alinhamento()
            self.desenhar_pontos()
            self.caderno.select(self.aba_pd)
            self.ir_ao_fim()
        except (ValueError, MemoryError) as erro:
            messagebox.showerror("Reconhecimento", str(erro))
        finally:
            self.config(cursor="")

    def mostrar_veredito(self):
        r = self.resultado
        if r is None:
            return
        try:
            limiar = self.limiar.get()
        except tk.TclError:          # campo vazio durante a digitação
            return
        igual = r.distancia_normalizada <= limiar
        frase = "✔ RECONHECIDO: é a mesma palavra/frase" if igual else "✘ NÃO RECONHECIDO: parecem diferentes"
        self.veredito.config(
            fg="#1a7f37" if igual else "#c62828",
            text=f"{frase}\nDistância DTW total = {r.distancia_total:.1f}  |  "
                 f"caminho = {len(r.caminho)} passos  |  normalizada = "
                 f"{r.distancia_normalizada:.2f} (limiar {limiar:.2f})")

    # ================================================================ gráficos
    def desenhar_ondas(self):
        if all(a is None for a in self.audios):
            return
        fig = self.aba_ondas.fig
        fig.clear()
        eixos = fig.subplots(2, 2, width_ratios=[1, 1])
        for k, (sinal, cor) in enumerate(zip(self.audios, (COR_A, COR_B))):
            bruto, cortado = eixos[k]
            bruto.set_title(f"Gravação {k + 1} – original (área verde = fala detectada)")
            cortado.set_title(f"Gravação {k + 1} – sem silêncio")
            if sinal is None:
                continue
            centrado = sinal - sinal.mean()
            util = dtw_core.cortar_silencio(sinal)
            inicio = dtw_core.detectar_fala(sinal)[0]
            bruto.plot(np.arange(len(centrado)) / TAXA, centrado, color=cor, lw=0.6)
            bruto.axvspan(inicio / TAXA, (inicio + len(util)) / TAXA, color="green", alpha=0.12)
            cortado.plot(np.arange(len(util)) / TAXA, util, color=cor, lw=0.6)
            for eixo in (bruto, cortado):
                eixo.set_xlabel("tempo (s)")
                eixo.set_ylabel("amplitude")
        self.aba_ondas.canvas.draw_idle()

    def desenhar_custo(self):
        r = self.resultado
        fig = self.aba_custo.fig
        fig.clear()
        eixos = fig.subplot_mosaic([["a", "c"], ["b", "c"]], width_ratios=[1, 1.4])
        for chave, dados, k in (("a", r.mfcc_a, 1), ("b", r.mfcc_b, 2)):
            eixos[chave].imshow(dados.T, aspect="auto", origin="lower", cmap="coolwarm",
                                extent=[0, len(dados), 0.5, dtw_core.N_MFCC + 0.5])
            eixos[chave].set(title=f"MFCC da gravação {k}", xlabel="quadro (10 ms)",
                             ylabel="coeficiente")
        c = eixos["c"]
        imagem = c.imshow(r.custo, origin="lower", aspect="auto", cmap="viridis")
        c.plot(r.caminho[:, 1], r.caminho[:, 0], color="red", lw=2, label="caminho ótimo")
        c.set(title="Matriz de custo local  C[i,j] = ‖mfcc₁[i] − mfcc₂[j]‖",
              xlabel="quadro j (gravação 2)", ylabel="quadro i (gravação 1)")
        c.legend(loc="upper left")
        fig.colorbar(imagem, ax=c, label="custo (claro = muito diferentes)")
        self.aba_custo.canvas.draw_idle()

    # ---------------------------------------------------------------- animação da PD
    def preparar_pd(self):
        r = self.resultado
        n, m = r.custo.shape
        fig = self.aba_pd.fig
        fig.clear()
        grade = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[3.2, 1])
        self.ax_d = fig.add_subplot(grade[:, 0])
        self.ax_zoom = fig.add_subplot(grade[0, 1])
        self.ax_conta = fig.add_subplot(grade[1, 1])
        self.ax_conta.axis("off")

        self.parcial = np.full((n, m), np.nan)
        self.im_d = self.ax_d.imshow(self.parcial, origin="lower", aspect="auto", cmap="magma",
                                     vmin=0, vmax=r.acumulado.max())
        self.linha_volta, = self.ax_d.plot([], [], color="cyan", lw=2.5)
        self.marca = Rectangle((0, 0), 2 * RAIO + 1, 2 * RAIO + 1, fill=False, ec="lime", lw=1.5)
        self.ax_d.add_patch(self.marca)
        self.ax_d.set(title="Custo acumulado D (programação dinâmica)",
                      xlabel="quadro j (gravação 2)", ylabel="quadro i (gravação 1)")
        fig.colorbar(self.im_d, ax=self.ax_d, label="custo acumulado")
        self.celula = 0
        self.passo_volta = 0

    def _atualizar_pd(self):
        """Redesenha a aba de programação dinâmica conforme o progresso atual."""
        r = self.resultado
        n, m = r.custo.shape
        self.parcial.ravel()[:self.celula] = r.acumulado.ravel()[:self.celula]
        self.parcial.ravel()[self.celula:] = np.nan
        self.im_d.set_data(self.parcial)

        voltando = self.passo_volta > 0
        if voltando:
            trecho = r.caminho[-self.passo_volta:]
            self.linha_volta.set_data(trecho[:, 1], trecho[:, 0])
            i, j = trecho[0]
        else:
            self.linha_volta.set_data([], [])
            i, j = divmod(max(self.celula - 1, 0), m)
        self.marca.set_xy((j - RAIO - 0.5, i - RAIO - 0.5))
        self._desenhar_zoom(int(i), int(j))
        self._escrever_conta(int(i), int(j), voltando)
        self.aba_pd.canvas.draw_idle()

    def _desenhar_zoom(self, i, j):
        r = self.resultado
        n, m = r.custo.shape
        lado = 2 * RAIO + 1
        i0 = int(np.clip(i - RAIO, 0, max(n - lado, 0)))
        j0 = int(np.clip(j - RAIO, 0, max(m - lado, 0)))
        ax = self.ax_zoom
        ax.clear()
        ax.set_title("Zoom: D grande, C (custo local) pequeno", fontsize=10)
        no_caminho = {(int(a), int(b)) for a, b in
                      (r.caminho[-self.passo_volta:] if self.passo_volta else [])}
        anterior = None
        if i or j:
            di, dj = {0: (1, 1), 1: (1, 0), 2: (0, 1)}[int(r.escolha[i, j])]
            anterior = (i - di, j - dj)
        for a in range(i0, min(i0 + lado, n)):
            for b in range(j0, min(j0 + lado, m)):
                calculada = a * m + b < self.celula
                cor = "#eeeeee" if calculada else "white"
                if (a, b) in no_caminho:
                    cor = "#b2ebf2"
                if (a, b) == anterior:
                    cor = "#ffe082"
                if (a, b) == (i, j):
                    cor = "#a5d6a7"
                ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fc=cor, ec="gray", lw=0.6))
                if calculada:
                    ax.text(b, a + 0.1, f"{r.acumulado[a, b]:.1f}", ha="center", va="center",
                            fontsize=9, weight="bold")
                    ax.text(b, a - 0.27, f"{r.custo[a, b]:.1f}", ha="center", va="center",
                            fontsize=7, color="#555555")
        if anterior:
            ax.annotate("", xy=(j - 0.28 * (j - anterior[1]), i - 0.28 * (i - anterior[0])),
                        xytext=(anterior[1] + 0.28 * (j - anterior[1]),
                                anterior[0] + 0.28 * (i - anterior[0])),
                        arrowprops=dict(arrowstyle="->", color="red", lw=2))
        ax.set_xlim(j0 - 0.5, j0 + lado - 0.5)
        ax.set_ylim(i0 - 0.5, i0 + lado - 0.5)
        ax.set_xlabel("j")
        ax.set_ylabel("i")

    def _escrever_conta(self, i, j, voltando):
        r = self.resultado
        D = r.acumulado
        self.ax_conta.clear()
        self.ax_conta.axis("off")

        def valor(a, b):
            return f"{D[a, b]:.2f}" if a >= 0 and b >= 0 else "∞"

        if self.celula == 0:
            texto = "Clique em “Animar” ou “Próxima célula”\npara preencher a matriz."
        elif voltando:
            texto = (f"BACKTRACKING: célula ({i}, {j})\n"
                     + (f"veio do movimento {NOMES_MOVIMENTO[int(r.escolha[i, j])]} \n(seta vermelha)"
                        if i or j else
                        f"Chegou ao início.\nCaminho ótimo com {len(r.caminho)} passos."))
        elif i == 0 and j == 0:
            texto = f"D(0,0) = C(0,0) = {D[0, 0]:.2f}   (ponto de partida)"
        else:
            menor = D[i, j] - r.custo[i, j]
            texto = (f"D({i},{j}) = C + min(diag, vert, horiz)\n"
                     f"D({i},{j}) = {r.custo[i, j]:.2f} + min( {valor(i - 1, j - 1)}, "
                     f"{valor(i - 1, j)}, {valor(i, j - 1)} )\n"
                     f"D({i},{j}) = {r.custo[i, j]:.2f} + {menor:.2f} = {D[i, j]:.2f}"
                     f"\nescolhido: {NOMES_MOVIMENTO[int(r.escolha[i, j])]}")
        self.ax_conta.text(0, 0.95, texto, va="top", fontsize=9.5, family="monospace")

    def animar(self):
        if self.resultado is None:
            return
        self.pausar()
        if self.passo_volta >= len(self.resultado.caminho):
            self.celula = self.passo_volta = 0
        self._tique()

    def _tique(self):
        r = self.resultado
        total = r.custo.size
        v = self.velocidade.get() / 100
        if self.celula < total:
            # escala exponencial: de 1 célula até ~3 linhas por atualização
            lote = max(1, int(round((3 * r.custo.shape[1]) ** v)))
            self.celula = min(self.celula + lote, total)
            espera = int(500 * (1 - v) ** 3) + 15
        elif self.passo_volta < len(r.caminho):
            self.passo_volta = min(self.passo_volta + max(1, int(8 * v)), len(r.caminho))
            espera = int(300 * (1 - v) ** 2) + 20
        else:
            self.timer_anim = None
            return
        self._atualizar_pd()
        self.timer_anim = self.after(espera, self._tique)

    def pausar(self):
        if self.timer_anim is not None:
            self.after_cancel(self.timer_anim)
            self.timer_anim = None

    def um_passo(self):
        if self.resultado is None:
            return
        self.pausar()
        if self.celula < self.resultado.custo.size:
            self.celula += 1
        else:
            self.passo_volta = min(self.passo_volta + 1, len(self.resultado.caminho))
        self._atualizar_pd()

    def reiniciar_anim(self):
        if self.resultado is None:
            return
        self.pausar()
        self.celula = self.passo_volta = 0
        self._atualizar_pd()

    def ir_ao_fim(self):
        if self.resultado is None:
            return
        self.pausar()
        self.celula = self.resultado.custo.size
        self.passo_volta = len(self.resultado.caminho)
        self._atualizar_pd()

    # ---------------------------------------------------------------- alinhamento
    def desenhar_alinhamento(self):
        r = self.resultado
        a, b = r.sinal_a, r.sinal_b
        fig = self.aba_alinha.fig
        fig.clear()
        ligacoes, sobrepostas = fig.subplots(2, 1, height_ratios=[1.6, 1])

        escala = max(np.abs(a).max(), np.abs(b).max())
        ta, tb = np.arange(len(a)) / TAXA, np.arange(len(b)) / TAXA
        ligacoes.plot(ta, a / escala + 2.6, color=COR_A, lw=0.6)
        ligacoes.plot(tb, b / escala, color=COR_B, lw=0.6)
        i, j = r.caminho[:, 0], r.caminho[:, 1]
        salto = max(1, len(i) // 120)        # mostra no máximo ~120 ligações
        segmentos = [[(x, 1.8), (y, 0.8)] for x, y in
                     zip(tempo_quadros(len(r.mfcc_a))[i[::salto]],
                         tempo_quadros(len(r.mfcc_b))[j[::salto]])]
        custos = r.custo_no_caminho
        linhas = LineCollection(segmentos, cmap="RdYlGn_r", norm=Normalize(0, custos.max()), lw=1.2)
        linhas.set_array(custos[::salto])
        ligacoes.add_collection(linhas)
        fig.colorbar(linhas, ax=ligacoes, label="custo do par")
        ligacoes.set_yticks([0, 2.6], ["gravação 2", "gravação 1"])
        ligacoes.set(title="Cada linha liga os quadros que o DTW emparelhou (caminho de menor custo)",
                     xlabel="tempo (s)")

        # "entorta" a gravação 2 para a escala de tempo da gravação 1
        entortada = np.zeros_like(a)
        centros_b = amostrar_quadros(b, len(r.mfcc_b))
        for quadro in range(len(r.mfcc_a)):
            par = j[i == quadro]
            origem = int(centros_b[par].mean()) - PASSO // 2
            destino = quadro * PASSO
            fim_d = len(a) if quadro == len(r.mfcc_a) - 1 else destino + PASSO
            indices = np.clip(origem + np.arange(fim_d - destino), 0, len(b) - 1)
            entortada[destino:fim_d] = b[indices]
        sobrepostas.plot(ta, a, color=COR_A, lw=0.7, label="gravação 1")
        sobrepostas.plot(ta, entortada, color=COR_B, lw=0.7, alpha=0.7,
                         label="gravação 2 alinhada pelo DTW")
        sobrepostas.set(title="Ondas sobrepostas depois do alinhamento temporal", xlabel="tempo (s)")
        sobrepostas.legend(loc="upper right")
        self.aba_alinha.canvas.draw_idle()

    def desenhar_pontos(self):
        r = self.resultado
        a = r.sinal_a
        fig = self.aba_pontos.fig
        fig.clear()
        onda, curva = fig.subplots(2, 1, sharex=True)

        n = len(r.mfcc_a)
        i = r.caminho[:, 0]
        custos = r.custo_no_caminho
        no_caminho = np.array([custos[i == q].min() for q in range(n)])
        t = tempo_quadros(n)

        # forma de onda colorida pelo menor custo de cada ponto
        ta = np.arange(len(a)) / TAXA
        pontos = np.column_stack([ta, a])
        bloco = 40
        segmentos = [pontos[k:k + bloco + 1] for k in range(0, len(a) - 1, bloco)]
        valores = np.interp([s[0, 0] for s in segmentos], t, no_caminho)
        linhas = LineCollection(segmentos, cmap="RdYlGn_r", norm=Normalize(0, custos.max()), lw=0.8)
        linhas.set_array(valores)
        onda.add_collection(linhas)
        onda.set_xlim(0, ta[-1])
        onda.set_ylim(a.min() * 1.1, a.max() * 1.1)
        onda.set(title="Forma de onda da gravação 1 colorida pelo menor custo de cada ponto "
                       "(verde = parecido, vermelho = diferente)", ylabel="amplitude")
        fig.colorbar(linhas, ax=[onda, curva], label="custo")

        curva.fill_between(t, no_caminho, alpha=0.2, color="purple")
        curva.plot(t, no_caminho, color="purple", label="menor custo no caminho do DTW")
        curva.plot(t, r.custo.min(axis=1), color="gray", ls="--", lw=1,
                   label="menor custo da linha inteira (ignora a ordem do tempo)")
        curva.axhline(r.distancia_normalizada, color="black", lw=0.8, ls=":",
                      label=f"média do caminho = {r.distancia_normalizada:.2f}")
        curva.set(xlabel="tempo na gravação 1 (s)", ylabel="custo")
        curva.legend(loc="upper right", fontsize=9)
        self.aba_pontos.canvas.draw_idle()

    def _fechar(self):
        self.pausar()
        if self.gravando is not None:
            self.gravador.parar()
        self.destroy()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # texto nítido em telas com zoom
    except (AttributeError, OSError):
        pass
    Aplicativo().mainloop()
