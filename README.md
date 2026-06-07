# 🧠 Redes Neurais Artificiais — Classificação e Reconhecimento Facial

---

## 📋 Descrição

Este repositório implementa e compara quatro arquiteturas de Redes Neurais Artificiais aplicadas a duas tarefas de classificação, desenvolvidas  **com NumPy, Matplotlib, Seaborn e OpenCV** , sem uso de frameworks de alto nível (TensorFlow, PyTorch, scikit-learn, etc.).

| Etapa | Tarefa                                                                              | Dataset               |
| ----- | ----------------------------------------------------------------------------------- | --------------------- |
| 1     | **Classificação Binária**— Separação de classes em dataset espiral 2D   | `data/spiral_d.csv` |
| 2     | **Reconhecimento Facial**— Identificação de 20 pessoas a partir de imagens | `data/RecFac/`      |

---

## 📁 Estrutura do Repositório

```
.
├── README.md
├── src/
│   ├── ETAPA1.py             # Classificação binária — dataset espiral
│   └── ETAPA2.py             # Reconhecimento facial multiclasse
├── data/
│   ├── spiral_d.csv          # Dataset espiral 2D (N=1500, 2 classes)
│   └── RecFac/               # Dataset facial (640 imagens, 20 classes)
└── report/
    └── AV2_RELATORIO.pdf     # Relatório completo com resultados e discussões
```

---

## ⚙️ Requisitos

```bash
pip install numpy matplotlib seaborn opencv-python
```

Versões utilizadas: Python 3.x · NumPy · Matplotlib · Seaborn · OpenCV

---

## 🌀 Etapa 1 — Classificação Binária (`src/ETAPA1.py`)

### Objetivo

Classificar duas classes dispostas em **estrutura espiral entrelacada** — um problema estritamente não-linear no espaço 2D.

### Dataset

* **Arquivo:** `data/spiral_d.csv`
* **Amostras:** N = 1.500
* **Features:** 2 atributos contínuos
* **Classes:** 2 (codificadas bipolamente: +1 e −1)
* **Pré-processamento:** normalização z-score

### Modelos Implementados

| Modelo                       | Tipo de Fronteira       | Hiperparâmetros                                        |
| ---------------------------- | ----------------------- | ------------------------------------------------------- |
| **Perceptron Simples** | Linear                  | η = 0,01 · max_epochs = 300                           |
| **ADALINE**            | Linear                  | η = 0,005 · max_epochs = 500 · ε = 10⁻⁴           |
| **MLP**                | Não-linear             | hidden=(10,10) · η = 0,05 · max_epochs = 800 · tanh |
| **RBF**                | Não-linear (gaussiana) | K = 20 centros (K-Means) · σ = d_max/√(2K)           |

### Underfitting / Overfitting (MLP e RBF)

| Topologia              | Acc Treino | Acc Teste | Sensibilidade | Especificidade |
| ---------------------- | ---------- | --------- | ------------- | -------------- |
| MLP Under (2)          | 0,7420     | 0,7571    | 0,7083        | 0,7740         |
| MLP Adequado (10,10)   | 0,9098     | 0,9321    | 0,7639        | 0,9904         |
| MLP Over (100,100,100) | 0,9661     | 0,9893    | 0,9722        | 0,9952         |
| RBF Under (K=3)        | 0,8861     | 0,9071    | 0,7083        | 0,9760         |
| RBF Adequado (K=20)    | 0,9920     | 0,9964    | 1,0000        | 0,9952         |
| RBF Over (K=100)       | 1,0000     | 0,9964    | 1,0000        | 0,9952         |

### Validação — Amostragem Aleatória (R=500)

Split 80% treino / 20% teste · Métricas: acurácia, sensibilidade, especificidade, precisão e F1-score.

**Acurácia**

| Modelo        | Média           | Desvio-Padrão   | Maior            | Menor            |
| ------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| Perceptron    | 0,6738           | 0,0286           | 0,7524           | 0,5902           |
| ADALINE       | 0,7832           | 0,0232           | 0,8536           | 0,7036           |
| MLP           | 0,9207           | 0,0215           | 0,9750           | 0,8393           |
| **RBF** | **0,9894** | **0,0061** | **1,0000** | **0,9643** |

> **Conclusão:** A RBF obteve o melhor desempenho (média ≈ 98,9%), graças às fronteiras gaussianas localizadas e à solução analítica dos pesos. O MLP ficou em segundo (≈ 92,1%). Perceptron e ADALINE, por serem lineares, mostraram-se estruturalmente insuficientes para a geometria espiral.

---

## 🖼️ Etapa 2 — Reconhecimento Facial (`src/ETAPA2.py`)

### Objetivo

Identificar **20 pessoas distintas** a partir de imagens faciais em escala de cinza — problema multiclasse de alta dimensionalidade.

### Dataset

* **Diretório:** `data/RecFac/`
* **Imagens:** 640 (32 por pessoa)
* **Resolução original:** 120×128 pixels → redimensionadas para **40×40**
* **Atributos:** p = 1.600 · com bias: p+1 = 1.601
* **Codificação:** One-Hot Encoding bipolar (+1 / −1) · Y ∈ ℝ²⁰ˣ⁶⁴⁰

### Modelos Implementados

| Modelo                       | Descrição                                                                     |
| ---------------------------- | ------------------------------------------------------------------------------- |
| **Perceptron Simples** | Regra do Perceptron · degrau bipolar · η = 0,01 · max_epochs = 200          |
| **ADALINE**            | Regra delta (LMS) · η = 10⁻⁴ · max_epochs = 200 · parada por EQM < 10⁻⁶ |
| **MLP**                | 1 camada oculta · 128 neurônios · tanh · η = 0,001 · max_epochs = 200     |
| **RBF**                | K = 100 centros (seleção aleatória) · σ = 1,0 · pesos via pseudoinversa   |

### Validação — Monte Carlo (R=100)

Split 80% treino / 20% teste · Métrica: acurácia.

| Modelo        | Média           | Desvio-Padrão   | Maior            | Menor            |
| ------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| Perceptron    | 0,9538           | 0,0191           | 0,9922           | 0,9062           |
| ADALINE       | 0,9705           | 0,0147           | 1,0000           | 0,9375           |
| **MLP** | **0,9812** | **0,0112** | **1,0000** | **0,9531** |
| RBF           | 0,1687           | 0,0343           | 0,2500           | 0,0859           |

> **Conclusão:** MLP foi o modelo mais eficaz (média ≈ 98,1%), com alta estabilidade. ADALINE superou o Perceptron apesar de ambos serem lineares. A RBF sofreu colapso de predição (média ≈ 16,9%) devido à maldição da dimensionalidade com σ fixo em p = 1.600 dimensões.

---

## 📊 Como Executar

### Etapa 1 — Classificação Espiral

```bash
python src/ETAPA1.py
```

**Saídas geradas:**

* Gráfico de dispersão do dataset espiral
* Curvas de aprendizado (under / adequado / over) para MLP e RBF
* Matrizes de confusão por topologia
* Fronteiras de decisão dos 4 modelos
* Matrizes de confusão e curvas das melhores/piores rodadas (R=500)
* Tabelas de métricas no terminal

### Etapa 2 — Reconhecimento Facial

```bash
python src/ETAPA2.py
```

**Saídas geradas:**

* Matrizes de confusão 20×20 (maior e menor acurácia por modelo)
* Curvas de aprendizado por referência de modelo
* Tabela de acurácias no terminal (R=100)

> **Atenção:** Ajuste os caminhos dos datasets nas primeiras linhas de cada script (`caminho` e `DATASET_PATH`) caso execute de outro diretório.

---

## 📄 Relatório

O arquivo [`report/AV2_RELATORIO.pdf`]() contém o relatório completo no formato de artigo científico, incluindo:

* **Resumo** — síntese dos métodos e principais resultados
* **Metodologia** — decisões de hiperparâmetros, topologias e protocolos de validação
* **Resultados** — tabelas, matrizes de confusão, curvas de aprendizado e fronteiras de decisão
* **Conclusões** — análise crítica do desempenho de cada arquitetura

---

## 📐 Fundamentos Matemáticos

### Regra do Perceptron

$$
w \leftarrow w + \eta \cdot (y - \hat{y}) \cdot x
$$

### Regra Delta (ADALINE / LMS)

$$
w \leftarrow w + \eta \cdot (y - u) \cdot x, \quad u = w^Tx
$$

### Backpropagation (MLP)

$$
\delta^{(L)} = (y - a^{(L)}) \odot \phi'(z^{(L)}), \quad W^{(l)} \leftarrow W^{(l)} + \eta \cdot \delta^{(l)} \cdot (a^{(l-1)})^T
$$

### Função de Ativação (tanh)

$$
\phi(x) = \tanh(x), \quad \phi'(x) = 1 - \tanh^2(x)
$$

### Camada Oculta RBF (Gaussiana)

$$
\phi_k(x) = \exp!\left(-\frac{|x - c_k|^2}{2\sigma^2}\right)
$$

### Pesos de Saída RBF (Pseudoinversa)

$$
W_{out} = Y \cdot H^T \cdot (H \cdot H^T)^{-1}
$$

### One-Hot Encoding Bipolar

$$
y_c = \begin{cases} +1 & \text{se } c = \text{classe correta} \ -1 & \text{caso contrário} \end{cases}
$$

---

## 🔬 Observações Técnicas

* Todos os modelos foram implementados **manualmente com NumPy** (sem frameworks de ML).
* O Perceptron foi adaptado com critério de parada por número máximo de épocas, pois não converge naturalmente em dados não linearmente separáveis.
* O MLP usa **inicialização Xavier** para evitar saturação inicial da tanh.
* A RBF da Etapa 1 usa **K-Means** para posicionamento dos centros; na Etapa 2, centros são selecionados aleatoriamente.
* A largura gaussiana da RBF na Etapa 1 é calculada pela heurística σ = d_max / √(2K).
* Matrizes de confusão foram implementadas manualmente; apenas o plot usa Seaborn.
