# Reconhecimento de fala com DTW

Programa **didático** em Python que compara duas gravações de voz com **Dynamic Time Warping (DTW)**
e mostra, passo a passo, como o algoritmo chega ao resultado.

![Interface do programa](docs/img/interface.png)

## Proposta

Este é um projeto para **estudo**. A ideia não é competir com assistentes de voz, e sim tornar visível
o que normalmente fica escondido: a matriz de custo, a programação dinâmica, o caminho ótimo e o
alinhamento entre as formas de onda.

Você grava a mesma palavra ou frase duas vezes (ou duas diferentes) e o programa responde se elas
são parecidas, mostrando todas as etapas da conta.

## O que é DTW

Ninguém fala a mesma palavra duas vezes com exatamente o mesmo ritmo. Se compararmos os áudios
instante a instante, "caaasa" e "casa" parecem muito diferentes só porque uma sílaba durou mais.

O **Dynamic Time Warping** (alinhamento temporal dinâmico) resolve isso: ele pode esticar ou comprimir
o eixo do tempo para encontrar o melhor emparelhamento entre duas sequências, mantendo a ordem.

Dadas as sequências `A` (n elementos) e `B` (m elementos):

1. **Custo local:** `C[i,j] = distância(A[i], B[j])`
2. **Custo acumulado**, por programação dinâmica:

   `D[i,j] = C[i,j] + min(D[i-1,j-1], D[i-1,j], D[i,j-1])`

3. **Backtracking:** partindo de `D[n-1,m-1]`, volta-se pelas escolhas até `D[0,0]`.
   Esse é o **caminho ótimo**.

### Exemplo

Com `A = [1, 3, 4]`, `B = [1, 4]` e custo `|a − b|`:

| C | 1 | 4 |
|---|---|---|
| **1** | 0 | 3 |
| **3** | 2 | 1 |
| **4** | 3 | 0 |

| D | 1 | 4 |
|---|---|---|
| **1** | **0** | 3 |
| **3** | 2 | **1** |
| **4** | 5 | **1** |

A distância total é `1`, o caminho (em negrito) tem 3 passos e a distância normalizada é `1 / 3 = 0,33`.

## Como o programa funciona

```
gravação → corte de silêncio → MFCC → matriz de custo → programação dinâmica → backtracking → decisão
```

1. **Gravação:** áudio mono a 16 kHz, pelo microfone ou por um arquivo WAV.
2. **Corte de silêncio:** um detector por energia mantém apenas o trecho com fala.
3. **MFCC:** o áudio é dividido em janelas de 25 ms (a cada 10 ms). Cada janela vira 12 coeficientes
   Mel-cepstrais, que descrevem o "formato" do som, normalizados em média e variância.
4. **Matriz de custo:** distância euclidiana entre cada par de janelas das duas gravações.
5. **DTW:** programação dinâmica e backtracking.
6. **Decisão:** se `distância total / passos do caminho <= limiar`, é a mesma palavra ou frase.

### Matriz de custo e caminho ótimo

![Matriz de custo](docs/img/matriz-custo.png)

### Programação dinâmica, célula a célula

![Programação dinâmica](docs/img/programacao-dinamica.png)

### Alinhamento das formas de onda

![Alinhamento](docs/img/alinhamento.png)

### Menor custo em cada ponto

![Custo por ponto](docs/img/custo-por-ponto.png)

> As imagens foram geradas com voz sintetizada do Windows.

## Como executar

Requisitos: **Windows** e **Python 3.10+** (a gravação usa a API de áudio do Windows).

```powershell
pip install -r requirements.txt
```

```powershell
python -m dtw_fala
```

Também é possível dar dois cliques em `executar.bat`.

### Como usar

1. Clique em **Gravar**, fale e clique em **Parar** (até 15 s).
2. Repita na segunda gravação.
3. Clique em **Reconhecer (DTW)** e explore as cinco abas.
4. Na aba de programação dinâmica, use **Reiniciar** e depois **Animar** ou **Próxima célula**.

## Sobre o limiar

O limiar é a distância máxima para considerar as gravações iguais. O padrão, `3,0`, foi escolhido
com base em testes com voz sintetizada, com uma folga estimada para a variação da voz humana:

| Pares comparados (voz sintetizada) | Distância normalizada |
|---|---|
| mesma palavra (72 pares) | 0,96 a 1,93 |
| palavras diferentes (756 pares) | 2,20 a 4,90 |

Com `3,0`, cerca de 9% dos pares diferentes desse teste ainda foram aceitos. Ajuste o valor na
própria tela conforme a sua voz e o seu microfone.

## Limitações

- Compara apenas duas gravações; não transcreve fala nem tem vocabulário.
- Funciona melhor com a mesma pessoa, no mesmo microfone e em ambiente silencioso.
- O limiar ainda não foi calibrado com um conjunto de vozes humanas.

## Estrutura

```
├── dtw_fala/
│   ├── dtw_core.py   # silêncio, MFCC, matriz de custo, DTW
│   ├── audio_io.py   # gravação, reprodução e arquivos WAV
│   └── app.py        # interface gráfica (Tkinter + Matplotlib)
├── tests/            # testes do algoritmo
├── docs/img/         # imagens deste README
└── executar.bat
```

## Testes

```powershell
python -m unittest -v
```
