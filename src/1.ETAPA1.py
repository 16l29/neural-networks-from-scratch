import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# 1 CARREGAMENTO/ORGANIZAÇÃO DADOS
caminho = r'C:\Users\kayow\Downloads\spiral_d.csv'
dados = np.genfromtxt(caminho, delimiter=',')
X_raw = dados[:, :2]
Y_raw = dados[:, 2]

classes_unicas = np.unique(Y_raw)
Y_bipolar = np.where(Y_raw == classes_unicas[0], +1.0, -1.0)

mu = X_raw.mean(0); sigma = X_raw.std(0)
X_norm = (X_raw - mu) / sigma

# UTILITÁRIOS
def split(X, Y, frac=0.2):
    idx = np.random.permutation(len(Y))
    n = int(len(Y) * frac)
    return X[idx[n:]], Y[idx[n:]], X[idx[:n]], Y[idx[:n]]

def confusion_manual(yt, yp):
    TP = ((yt == 1)  & (yp == 1)).sum()
    TN = ((yt == -1) & (yp == -1)).sum()
    FP = ((yt == -1) & (yp == 1)).sum()
    FN = ((yt == 1)  & (yp == -1)).sum()
    return np.array([[TP, FN], [FP, TN]], dtype=float)

def metricas(cm):
    TP, FN, FP, TN = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    acc  = (TP+TN) / (TP+TN+FP+FN + 1e-12)
    sens = TP / (TP+FN + 1e-12)
    spec = TN / (TN+FP + 1e-12)
    prec = TP / (TP+FP + 1e-12)
    f1   = 2*prec*sens / (prec+sens + 1e-12)
    return acc, sens, spec, prec, f1


# MODELOS
class Perceptron:
    def __init__(self, lr=0.01, max_epochs=300):
        self.lr = lr; self.max_epochs = max_epochs; self.hist = []
    def fit(self, X, y):
        N, p = X.shape
        Xb = np.hstack([np.ones((N,1)), X])
        self.w = np.zeros(p+1)
        for _ in range(self.max_epochs):
            u = Xb @ self.w
            yh = np.where(u >= 0, 1., -1.)
            e = y - yh
            self.w += self.lr * (Xb.T @ e) / N
            self.hist.append((e != 0).sum())
            if (e == 0).all(): break
        return self
    def predict(self, X):
        Xb = np.hstack([np.ones((X.shape[0],1)), X])
        return np.where(Xb @ self.w >= 0, 1., -1.)


class ADALINE:
    def __init__(self, lr=0.005, max_epochs=500, tol=1e-4):
        self.lr = lr; self.max_epochs = max_epochs; self.tol = tol; self.hist = []
    def fit(self, X, y):
        N, p = X.shape
        Xb = np.hstack([np.ones((N,1)), X])
        self.w = np.zeros(p+1)
        for _ in range(self.max_epochs):
            e = y - Xb @ self.w
            self.w += self.lr * Xb.T @ e / N
            eqm = np.mean(e**2)
            self.hist.append(eqm)
            if eqm < self.tol: break
        return self
    def predict(self, X):
        Xb = np.hstack([np.ones((X.shape[0],1)), X])
        return np.where(Xb @ self.w >= 0, 1., -1.)


class MLP:
    def __init__(self, hidden_sizes=(10,10), lr=0.05, max_epochs=800, tol=1e-4):
        self.hs = hidden_sizes; self.lr = lr; self.me = max_epochs
        self.tol = tol; self.hist = []
    def _act(self, x): return np.tanh(x)
    def _dad(self, a): return 1 - a**2
    def _init(self, sizes):
        self.W = []
        for i in range(len(sizes)-1):
            lim = np.sqrt(6 / (sizes[i]+1 + sizes[i+1]))
            self.W.append(np.random.uniform(-lim, lim, (sizes[i+1], sizes[i]+1)))
    def fit(self, X, y):
        N, p = X.shape
        yr = y.reshape(-1, 1)
        self._init([p] + list(self.hs) + [1])
        for ep in range(self.me):
            acts = [X]
            for W in self.W:
                ab = np.hstack([acts[-1], np.ones((len(acts[-1]),1))])
                acts.append(self._act(ab @ W.T))
            loss = np.mean((yr - acts[-1])**2)
            self.hist.append(loss)
            if loss < self.tol: break
            d = (yr - acts[-1]) * self._dad(acts[-1])
            ds = [d]
            for i in range(len(self.W)-2, -1, -1):
                prop = ds[-1] @ self.W[i+1][:, :-1]
                ds.append(prop * self._dad(acts[i+1]))
            ds.reverse()
            for i, W in enumerate(self.W):
                ab = np.hstack([acts[i], np.ones((len(acts[i]),1))])
                self.W[i] += self.lr * (ds[i].T @ ab) / N
        return self
    def predict(self, X):
        a = X
        for W in self.W:
            ab = np.hstack([a, np.ones((len(a),1))])
            a = self._act(ab @ W.T)
        return np.where(a.ravel() >= 0, 1., -1.)


class RBF:
    def __init__(self, n_centers=20):
        self.K = n_centers; self.hist = []
    def _kmeans(self, X, iters=100):
        c = X[np.random.choice(len(X), self.K, replace=False)].copy()
        for _ in range(iters):
            D = np.linalg.norm(X[:,None] - c[None], axis=2)
            lbl = D.argmin(1)
            nc = np.array([X[lbl==k].mean(0) if (lbl==k).any() else c[k] for k in range(self.K)])
            if np.allclose(c, nc, atol=1e-6): break
            c = nc
        return c
    def _phi(self, X):
        D = np.linalg.norm(X[:,None] - self.centers[None], axis=2)
        return np.exp(-D**2 / (2 * self.sigma**2))
    def fit(self, X, y):
        self.centers = self._kmeans(X)
        D = np.linalg.norm(self.centers[:,None] - self.centers[None], axis=2)
        dmax = D.max() if D.max() > 0 else 1.
        self.sigma = dmax / np.sqrt(2 * self.K)
        Phi = np.hstack([self._phi(X), np.ones((len(X),1))])
        self.Wout = np.linalg.pinv(Phi) @ y
        preds = Phi @ self.Wout
        for frac in np.linspace(0.05, 1, 40):
            n = max(1, int(frac * len(y)))
            self.hist.append(np.mean((y[:n] - preds[:n])**2))
        return self
    def predict(self, X):
        Phi = np.hstack([self._phi(X), np.ones((len(X),1))])
        return np.where(Phi @ self.Wout >= 0, 1., -1.)

#2 GRAFICO DISPERSAO
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(X_raw[:,0], X_raw[:,1], c=Y_raw, cmap='brg',
                edgecolors='black', linewidths=0.3, alpha=0.8)
plt.colorbar(sc, ax=ax, label='Classe')
ax.set_title('Q2 – Gráfico de Dispersão: Dataset Spiral', fontsize=14)
ax.set_xlabel('Feature 1'); ax.set_ylabel('Feature 2')
plt.tight_layout()


#4 UNDERFITTING/OVERFITTING
Xtr, Ytr, Xte, Yte = split(X_norm, Y_bipolar, 0.2)

configs = {
    'MLP Under\n(2)':            MLP(hidden_sizes=(2,),          lr=0.05, max_epochs=200),
    'MLP Adequado\n(10,10)':     MLP(hidden_sizes=(10,10),       lr=0.05, max_epochs=800),
    'MLP Over\n(100,100,100)':   MLP(hidden_sizes=(100,100,100), lr=0.05, max_epochs=800),
    'RBF Under\n(3)':            RBF(n_centers=3),
    'RBF Adequado\n(20)':        RBF(n_centers=20),
    'RBF Over\n(100)':           RBF(n_centers=100),
}

res_uf = {}
for nome, m in configs.items():
    m.fit(Xtr, Ytr)
    at, *_ = metricas(confusion_manual(Ytr, m.predict(Xtr)))
    ae, *_ = metricas(confusion_manual(Yte, m.predict(Xte)))
    res_uf[nome] = {'at': at, 'ae': ae, 'm': m, 'cm': confusion_manual(Yte, m.predict(Xte))}

print(f"{'Topologia':<28} {'Acc Tr':>7} {'Acc Te':>7} {'Sens Te':>8} {'Spec Te':>8}")
print("-" * 58)
for nome, r in res_uf.items():
    _, sens, spec, _, _ = metricas(r['cm'])
    print(f"{nome.replace(chr(10),' '):<28} {r['at']:>7.4f} {r['ae']:>7.4f} {sens:>8.4f} {spec:>8.4f}")

# CURVAS DE APRENDIZADO
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('Q4 – Curvas de Aprendizado: Under / Adequado / Over', fontsize=13)
for ax, (nome, r) in zip(axes.ravel(), res_uf.items()):
    ax.plot(r['m'].hist, color='steelblue', lw=1.5)
    ax.set_title(f"{nome}\nTr={r['at']:.3f} | Te={r['ae']:.3f}", fontsize=9)
    ax.set_xlabel('Época'); ax.set_ylabel('Erro'); ax.grid(True, alpha=0.3)
plt.tight_layout()

# MATRIZ DE CONFUSAO
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
fig.suptitle('Q4 – Matrizes de Confusão: Under / Adequado / Over', fontsize=13)
for ax, (nome, r) in zip(axes.ravel(), res_uf.items()):
    sns.heatmap(r['cm'], annot=True, fmt='.0f', cmap='Blues', ax=ax,
                xticklabels=['Pred +1','Pred -1'], yticklabels=['Real +1','Real -1'])
    ax.set_title(nome.replace('\n', ' '), fontsize=9)
plt.tight_layout()


# 5/6/7
print("5 – R=500 (80% treino / 20% teste)")


R = 500
NOMES = ['Perceptron', 'ADALINE', 'MLP', 'RBF']
res_R = {n: np.zeros((R, 5)) for n in NOMES}


MET_IDX = {'acc': 0, 'sens': 1, 'spec': 2, 'prec': 3, 'f1': 4}
best  = {n: {k: {'val': 0.0, 'hist': [], 'cm': None} for k in MET_IDX} for n in NOMES}
worst = {n: {k: {'val': 1.0, 'hist': [], 'cm': None} for k in MET_IDX} for n in NOMES}

for r in range(R):
    Xtr, Ytr, Xte, Yte = split(X_norm, Y_bipolar, 0.2)
    ms = {
        'Perceptron': Perceptron(lr=0.01,  max_epochs=300),
        'ADALINE':    ADALINE(lr=0.005,    max_epochs=500),
        'MLP':        MLP(hidden_sizes=(10,10), lr=0.05, max_epochs=800),
        'RBF':        RBF(n_centers=20),
    }
    for n, m in ms.items():
        m.fit(Xtr, Ytr)
        cm  = confusion_manual(Yte, m.predict(Xte))
        met = metricas(cm)
        res_R[n][r] = met
        h = m.hist[:]
        for k, idx in MET_IDX.items():
            if met[idx] > best[n][k]['val']:
                best[n][k] = {'val': met[idx], 'hist': h, 'cm': cm}
            if met[idx] < worst[n][k]['val']:
                worst[n][k] = {'val': met[idx], 'hist': h, 'cm': cm}

# 6
MET_LABELS = {'acc':'Acurácia','sens':'Sensibilidade','spec':'Especificidade',
              'prec':'Precisão','f1':'F1-Score'}

for k, klabel in MET_LABELS.items():
    # MC
    fig, axes = plt.subplots(4, 2, figsize=(10, 18))
    fig.suptitle(f'Q6 – Matrizes de Confusão por {klabel}: Melhor e Pior Rodada',
                 fontsize=12, y=0.99)
    for i, n in enumerate(NOMES):
        for j, (caso, dic) in enumerate([('BEST', best[n][k]), ('WORST', worst[n][k])]):
            acc, sens, spec, _, _ = metricas(dic['cm'])
            ax = axes[i, j]
            sns.heatmap(dic['cm'], annot=True, fmt='.0f', cmap='Blues', ax=ax,
                        xticklabels=['Pred +1','Pred -1'], yticklabels=['Real +1','Real -1'])
            ax.set_title(f"{n} – {caso}\nAcc={acc:.3f} Sens={sens:.3f} Spec={spec:.3f}",
                         fontsize=9, pad=10)
    plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=4.0)

    # CA
    fig, axes = plt.subplots(4, 2, figsize=(12, 18))
    fig.suptitle(f'Q6 – Curvas de Aprendizado por {klabel}: Melhor e Pior Rodada',
                 fontsize=12, y=0.99)
    for i, n in enumerate(NOMES):
        for j, (caso, dic) in enumerate([('BEST', best[n][k]), ('WORST', worst[n][k])]):
            ax = axes[i, j]
            ax.plot(dic['hist'], color='steelblue', lw=1.5)
            ax.set_title(f"{n} – {caso}  {klabel}={dic['val']:.3f}", fontsize=9, pad=6)
            ax.set_ylabel('Erro/MSE'); ax.grid(True, alpha=0.3)
            if i == len(NOMES) - 1:
                ax.set_xlabel('Época')
            else:
                ax.set_xlabel('')
                ax.tick_params(labelbottom=True)
    plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=5.0)


#7
MET_NAMES = ['Acurácia', 'Sensibilidade', 'Especificidade', 'Precisão', 'F1-Score']
print("7 - Resultados das 500 rodadas")
tabelas = {}
for mi, mn in enumerate(MET_NAMES):
    print(f"{'Modelo':<16} {'Média':>8} {'DesvPad':>8} {'Maior':>8} {'Menor':>8}")
    print("-" * 50)
    tabelas[mn] = {}
    for n in NOMES:
        v = res_R[n][:, mi] 
        tabelas[mn][n] = (v.mean(), v.std(), v.max(), v.min())
        print(f"{n:<16} {v.mean():>8.4f} {v.std():>8.4f} {v.max():>8.4f} {v.min():>8.4f}")

# FRONTEIRAS DE DECISAO
Xtr, Ytr, Xte, Yte = split(X_norm, Y_bipolar, 0.2)
h = 0.07
x1r = np.arange(X_norm[:,0].min()-.4, X_norm[:,0].max()+.4, h)
x2r = np.arange(X_norm[:,1].min()-.4, X_norm[:,1].max()+.4, h)
xx1, xx2 = np.meshgrid(x1r, x2r)
grid = np.c_[xx1.ravel(), xx2.ravel()]

mods_fin = {
    'Perceptron': Perceptron(lr=0.01, max_epochs=300),
    'ADALINE':    ADALINE(lr=0.005,   max_epochs=500),
    'MLP':        MLP(hidden_sizes=(10,10), lr=0.05, max_epochs=800),
    'RBF':        RBF(n_centers=20),
}
fig, axes = plt.subplots(2, 2, figsize=(13, 11))
fig.suptitle('Fronteiras de Decisão – Topologias Escolhidas', fontsize=13)
for ax, (nome, m) in zip(axes.ravel(), mods_fin.items()):
    m.fit(Xtr, Ytr)
    acc, *_ = metricas(confusion_manual(Yte, m.predict(Xte)))
    zz = m.predict(grid).reshape(xx1.shape)
    ax.contourf(xx1, xx2, zz, alpha=0.25, cmap='brg')
    ax.scatter(X_norm[:,0], X_norm[:,1], c=Y_bipolar, cmap='brg',
               edgecolors='black', linewidths=0.2, s=18, alpha=0.8)
    ax.set_title(f'{nome} (Acc Teste = {acc:.3f})', fontsize=11)
    ax.set_xlabel('x1 (norm)'); ax.set_ylabel('x2 (norm)')
plt.tight_layout()

plt.show()
