import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = r"C:\Users\kayow\Downloads\RecFac"
IMG_SIZE = (40, 40)
R_MONTE_CARLO = 10
R_FINAL = 100
TRAIN_RATIO = 0.8
np.random.seed(42)


# 1/2 CARREGAMENTO DOS DADOS
def carregar_dataset(path, img_size):
    X_list = []
    labels = []
    classes = sorted(os.listdir(path))
    classes = [c for c in classes if os.path.isdir(os.path.join(path, c))]

    print(f"Classes encontradas ({len(classes)}): {classes}")

    for idx, classe in enumerate(classes):
        class_path = os.path.join(path, classe)
        imagens = [f for f in os.listdir(class_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.pgm', '.bmp'))]
        for img_file in imagens:
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img_resized = cv2.resize(img, img_size)
            img_norm = img_resized.flatten().astype(np.float64) / 255.0
            X_list.append(img_norm)
            labels.append(idx)

    X_raw = np.array(X_list).T
    N = X_raw.shape[1]
    C = len(classes)

    # 2 BIAS (1)
    bias = np.ones((1, N))
    X = np.vstack([bias, X_raw])

    # 3 ONE HOT ENCODING
    Y = -np.ones((C, N))
    for i, lbl in enumerate(labels):
        Y[lbl, i] = 1.0

    print(f"X shape: {X.shape}  (p+1={X.shape[0]}, N={N})")
    print(f"Y shape: {Y.shape}  (C={C}, N={N})")
    return X, Y, classes, np.array(labels)

def train_test_split(X, Y, labels, train_ratio=0.8, seed=None):
    rng = np.random.RandomState(seed)
    N = X.shape[1]
    idx = rng.permutation(N)
    n_train = int(N * train_ratio)
    train_idx = idx[:n_train]
    test_idx  = idx[n_train:]
    return (X[:, train_idx], Y[:, train_idx], labels[train_idx],
            X[:, test_idx],  Y[:, test_idx],  labels[test_idx])

def acuracia(y_pred_labels, y_true_labels):
    return np.mean(y_pred_labels == y_true_labels)

def predizer_labels(saida):
    return np.argmax(saida, axis=0)


# 4.1 PERCEPTRON SIMPLES
class PerceptronSimples:
    def __init__(self, eta=0.01, max_epochs=200):
        self.eta = eta
        self.max_epochs = max_epochs
        self.W = None
        self.historico_acuracia = []

    def _ativacao(self, u):
        return np.where(u >= 0, 1.0, -1.0)

    def fit(self, X_train, Y_train, X_val=None, Y_val=None, labels_val=None):
        p1, N = X_train.shape
        C = Y_train.shape[0]
        self.W = np.random.randn(C, p1) * 0.01
        self.historico_acuracia = []

        for epoch in range(self.max_epochs):
            idx = np.random.permutation(N)
            for i in idx:
                x = X_train[:, i:i+1]
                y = Y_train[:, i:i+1]
                u = self.W @ x
                y_hat = self._ativacao(u)
                erro = y - y_hat
                self.W += self.eta * (erro @ x.T)

            if X_val is not None:
                pred = predizer_labels(self._ativacao(self.W @ X_val))
                self.historico_acuracia.append(acuracia(pred, labels_val))

        return self

    def predict(self, X):
        u = self.W @ X
        return self._ativacao(u)


# 4.2 ADALINE
class ADALINE:
    def __init__(self, eta=0.0001, max_epochs=200, precisao=1e-6):
        self.eta = eta
        self.max_epochs = max_epochs
        self.precisao = precisao
        self.W = None
        self.historico_acuracia = []

    def _ativacao_saida(self, u):
        return np.where(u >= 0, 1.0, -1.0)

    def fit(self, X_train, Y_train, X_val=None, Y_val=None, labels_val=None):
        p1, N = X_train.shape
        C = Y_train.shape[0]
        self.W = np.random.randn(C, p1) * 0.01
        self.historico_acuracia = []
        eqm_ant = np.inf

        for epoch in range(self.max_epochs):
            idx = np.random.permutation(N)
            for i in idx:
                x = X_train[:, i:i+1]
                y = Y_train[:, i:i+1]
                u = self.W @ x
                erro = y - u
                self.W += self.eta * (erro @ x.T)

            u_all = self.W @ X_train
            eqm = np.mean((Y_train - u_all) ** 2)
            if abs(eqm_ant - eqm) < self.precisao:
                break
            eqm_ant = eqm

            if X_val is not None:
                pred = predizer_labels(self._ativacao_saida(self.W @ X_val))
                self.historico_acuracia.append(acuracia(pred, labels_val))

        return self

    def predict(self, X):
        u = self.W @ X
        return np.where(u >= 0, 1.0, -1.0)


# 4.3  MLP
class MLP:
    def __init__(self, camadas=[128], eta=0.001, max_epochs=200, precisao=1e-5):
        self.camadas = camadas
        self.eta = eta
        self.max_epochs = max_epochs
        self.precisao = precisao
        self.Ws = []
        self.historico_acuracia = []

    def _tanh(self, x):
        return np.tanh(x)

    def _tanh_deriv(self, x):
        return 1.0 - np.tanh(x) ** 2

    def _forward(self, X):
        self.a = [X]
        self.z = []
        entrada = X
        for W in self.Ws:
            z = W @ entrada
            self.z.append(z)
            a = self._tanh(z)
            self.a.append(a)
            entrada = a
        return entrada

    def fit(self, X_train, Y_train, X_val=None, Y_val=None, labels_val=None):
        p1, N = X_train.shape
        C = Y_train.shape[0]
        tamanhos = [p1] + self.camadas + [C]
        self.Ws = [np.random.randn(tamanhos[i+1], tamanhos[i]) * 0.1
                   for i in range(len(tamanhos)-1)]
        self.historico_acuracia = []
        eqm_ant = np.inf

        for epoch in range(self.max_epochs):
            idx = np.random.permutation(N)
            for i in idx:
                x = X_train[:, i:i+1]
                y = Y_train[:, i:i+1]
                saida = self._forward(x)
                erro = y - saida

                deltas = [erro * self._tanh_deriv(self.z[-1])]
                for l in range(len(self.Ws)-2, -1, -1):
                    d = (self.Ws[l+1].T @ deltas[0]) * self._tanh_deriv(self.z[l])
                    deltas.insert(0, d)

                for l in range(len(self.Ws)):
                    self.Ws[l] += self.eta * (deltas[l] @ self.a[l].T)

            saida_all = self._forward(X_train)
            eqm = np.mean((Y_train - saida_all) ** 2)
            if abs(eqm_ant - eqm) < self.precisao:
                break
            eqm_ant = eqm

            if X_val is not None:
                pred = predizer_labels(self._forward(X_val))
                self.historico_acuracia.append(acuracia(pred, labels_val))

        return self

    def predict(self, X):
        return self._forward(X)
    
# 4.4 RBF
class RedeRBF:

    def __init__(self, n_centros=100, sigma=1.0):
        self.n_centros = n_centros
        self.sigma = sigma
        self.centros = None
        self.W = None
        self.historico_acuracia = []

    def _gaussiana(self, X, centros):
        diffs = X[:, :, np.newaxis] - centros[:, np.newaxis, :]
        dist2 = np.sum(diffs ** 2, axis=0)
        return np.exp(-dist2 / (2 * self.sigma ** 2)).T

    def fit(self, X_train, Y_train, X_val=None, Y_val=None, labels_val=None):
        p1, N = X_train.shape
        X_sem_bias = X_train[1:, :]

        idx_centros = np.random.choice(N, min(self.n_centros, N), replace=False)
        self.centros = X_sem_bias[:, idx_centros]

        H = self._gaussiana(X_sem_bias, self.centros)
        H_bias = np.vstack([np.ones((1, N)), H])

        self.W = Y_train @ H_bias.T @ np.linalg.pinv(H_bias @ H_bias.T)

        if X_val is not None:
            pred = predizer_labels(self.predict(X_val))
            self.historico_acuracia = [acuracia(pred, labels_val)]

        return self

    def predict(self, X):
        X_sem_bias = X[1:, :]
        H = self._gaussiana(X_sem_bias, self.centros)
        N = X.shape[1]
        H_bias = np.vstack([np.ones((1, N)), H])
        return self.W @ H_bias


# 5/6 MONTE CARLO/MATRIZ DE CONFUSAO

def monte_carlo(X, Y, labels, R=10, seed_base=0):
    resultados = {
        'Perceptron': [],
        'ADALINE':    [],
        'MLP':        [],
        'RBF':        []
    }
    modelos_por_rodada = []

    for r in range(R):
        seed = seed_base + r
        Xtr, Ytr, ltr, Xts, Yts, lts = train_test_split(X, Y, labels, TRAIN_RATIO, seed)

        modelos_rodada = {}

        # PERCEPTRON
        perc = PerceptronSimples(eta=0.01, max_epochs=200)
        perc.fit(Xtr, Ytr, Xts, Yts, lts)
        pred_p = predizer_labels(perc.predict(Xts))
        acc_p = acuracia(pred_p, lts)
        resultados['Perceptron'].append(acc_p)
        modelos_rodada['Perceptron'] = (perc, pred_p, lts, acc_p)

        # ADALINE
        adal = ADALINE(eta=0.0001, max_epochs=200)
        adal.fit(Xtr, Ytr, Xts, Yts, lts)
        pred_a = predizer_labels(adal.predict(Xts))
        acc_a = acuracia(pred_a, lts)
        resultados['ADALINE'].append(acc_a)
        modelos_rodada['ADALINE'] = (adal, pred_a, lts, acc_a)

        # MLP
        mlp = MLP(camadas=[128], eta=0.001, max_epochs=200)
        mlp.fit(Xtr, Ytr, Xts, Yts, lts)
        pred_m = predizer_labels(mlp.predict(Xts))
        acc_m = acuracia(pred_m, lts)
        resultados['MLP'].append(acc_m)
        modelos_rodada['MLP'] = (mlp, pred_m, lts, acc_m)

        # RBF
        rbf = RedeRBF(n_centros=100, sigma=1.0)
        rbf.fit(Xtr, Ytr, Xts, Yts, lts)
        pred_r = predizer_labels(rbf.predict(Xts))
        acc_r = acuracia(pred_r, lts)
        resultados['RBF'].append(acc_r)
        modelos_rodada['RBF'] = (rbf, pred_r, lts, acc_r)

        modelos_por_rodada.append(modelos_rodada)

        print(f"  Rodada {r+1:3d}/{R} | Perc: {acc_p:.4f} | ADAL: {acc_a:.4f} "
              f"| MLP: {acc_m:.4f} | RBF: {acc_r:.4f}")

    return resultados, modelos_por_rodada


def construir_matriz_confusao(y_pred, y_true, n_classes):
    M = np.zeros((n_classes, n_classes), dtype=int)
    for pred, real in zip(y_pred, y_true):
        M[real, pred] += 1
    return M


def plotar_matrizes_confusao(resultados, modelos_por_rodada, classes):
    C = len(classes)
    nomes_modelos = list(resultados.keys())

    fig, axes = plt.subplots(len(nomes_modelos), 2, figsize=(20, 6 * len(nomes_modelos)))
    fig.suptitle("Matrizes de Confusão — Maior e Menor Acurácia por Modelo", fontsize=15, y=1.002)

    for i, nome in enumerate(nomes_modelos):
        accs = resultados[nome]
        idx_maior = int(np.argmax(accs))
        idx_menor = int(np.argmin(accs))

        for j, (idx_rodada, titulo) in enumerate([(idx_maior, 'Maior Acurácia'),
                                                   (idx_menor, 'Menor Acurácia')]):
            _, y_pred, y_true, acc = modelos_por_rodada[idx_rodada][nome]
            M = construir_matriz_confusao(y_pred, y_true, C)
            ax = axes[i, j]
            sns.heatmap(M, annot=True, fmt='d', cmap='Blues',
                        xticklabels=classes, yticklabels=classes, ax=ax,
                        linewidths=0.3, cbar=False)
            ax.set_title(
                f"{nome} — {titulo}  |  Acurácia: {acc:.4f}  (Rodada {idx_rodada+1})",
                fontsize=10, pad=8
            )
            ax.set_xlabel("Predito")
            ax.set_ylabel("Real")
            ax.tick_params(axis='x', rotation=45, labelsize=7)
            ax.tick_params(axis='y', rotation=0,  labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.998])
    plt.savefig("matrizes_confusao.png", dpi=120, bbox_inches='tight')
    print("\n[Salvo] matrizes_confusao.png")


def plotar_curvas_aprendizagem(modelos_por_rodada, resultados):
    nomes_modelos = list(resultados.keys())

    for nome in nomes_modelos:
        accs = resultados[nome]
        idx_maior = int(np.argmax(accs))
        idx_menor = int(np.argmin(accs))

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        fig.suptitle(f"Curvas de Aprendizagem — Referência: Modelo {nome}", fontsize=12)

        for ax, (idx_rodada, titulo) in zip(axes, [(idx_maior, 'Maior Acurácia'),
                                                    (idx_menor, 'Menor Acurácia')]):
            for nm in nomes_modelos:
                hist = modelos_por_rodada[idx_rodada][nm][0].historico_acuracia
                if len(hist) > 1:
                    ax.plot(hist, label=nm)
                elif len(hist) == 1:
                    ax.axhline(hist[0], linestyle='--', label=f"{nm} (1 passo)")
            ax.set_title(f"Rodada {idx_rodada+1} — {titulo}")
            ax.set_xlabel("Época")
            ax.set_ylabel("Acurácia (validação)")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"curva_aprendizagem_{nome}.png", dpi=120, bbox_inches='tight')
    print("\n[Salvo] curvas_aprendizagem_*.png")


# 7 RESULTADOS FINAIS (R=100)
def imprimir_estatisticas(resultados):
    print("\n" + "="*65)
    print("QUESTÃO 7 — ESTATÍSTICAS FINAIS (R=100 RODADAS)")
    print("="*65)
    header = f"{'Modelo':<20} {'Média':>8} {'DesvPad':>8} {'Maior':>8} {'Menor':>8}"
    print(header)
    print("-"*65)
    for nome, accs in resultados.items():
        arr = np.array(accs)
        print(f"{nome:<20} {arr.mean():>8.4f} {arr.std():>8.4f} "
              f"{arr.max():>8.4f} {arr.min():>8.4f}")
    print("="*65)

if __name__ == "__main__":
    X, Y, classes, labels = carregar_dataset(DATASET_PATH, IMG_SIZE)
    C = len(classes)

    res_mc, modelos_mc = monte_carlo(X, Y, labels, R=R_MONTE_CARLO)
    plotar_matrizes_confusao(res_mc, modelos_mc, classes)
    plotar_curvas_aprendizagem(modelos_mc, res_mc)

    res_final, _ = monte_carlo(X, Y, labels, R=R_FINAL)
    imprimir_estatisticas(res_final)

    plt.show()