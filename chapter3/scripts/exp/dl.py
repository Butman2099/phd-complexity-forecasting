"""Глибинні архітектури sktime 1.2.0 (PyTorch) і спільні частини циклів навчання мереж (підрозділ 3.1, табл. 3.4, 3.6).

build_net — мережа заданої архітектури для входу (p ознак, L днів); бюджет навчання (пакет 64, до 100 епох, терпіння 10,
частка внутрішньої перевірки 15 %), пакети, логіти, ROC-AUC. Використовують uni/dlu.py (напрям) і vol/dlv.py
(волатильність).
"""

import numpy as np, torch, warnings

warnings.filterwarnings("ignore")
from sktime.registry import all_estimators

_E = None
ARCH = {  # клас sktime і параметри архітектури (типові, крім зазначених)
    "LSTMFCN": ("LSTMFCNClassifierTorch", dict(lstm_size=8)),
    "GRUFCN": ("GRUFCNNClassifier", dict(hidden_dim=8, gru_layers=1, batch_first=True)),  # вхід (n, L, p)
    "MACNN": ("MACNNClassifierTorch", dict(filter_sizes=(32, 64, 128))),  # ширина ×0,5
    "TapNet": ("TapNetClassifierTorch", dict(filter_sizes=(128, 128, 64), layers=(250, 150))),  # ширина ×0,5
    "FCN": ("FCNClassifierTorch", {}),
    "ResNet": ("ResNetClassifierTorch", {}),
    "InceptionTime": ("InceptionTimeClassifierTorch", {}),
    "RNN": ("SimpleRNNClassifierTorch", dict(hidden_dim=64)),
    "GRU": (
        "GRUClassifier",
        dict(hidden_dim=64, n_layers=1, batch_first=True),
    ),  # типове batch_first=False у sktime 1.2.0
}
MAX_EPOCHS, PATIENCE, BATCH, INNER = 100, 10, 64, 0.15


def build_net(arch, p, L, seed):
    """Мережа sktime заданої архітектури для входу (p ознак, L днів) з двома виходами; зерно seed."""
    global _E
    if _E is None:
        _E = dict(all_estimators("classifier", as_dataframe=False))
    cls, kw = ARCH[arch]
    clf = _E[cls](num_epochs=1, batch_size=BATCH, random_state=seed, **kw)
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xd = np.zeros((2, p, L), np.float32)
    yd = np.array([0, 1])
    yd = clf._encode_y(yd) if hasattr(clf, "_encode_y") else yd
    return clf._build_network(Xd, yd)


def _auc(y, p):
    """ROC-AUC (0,5, якщо в y лише один клас)."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5


def _loader(X, y, w, shuffle, gen):
    """Завантажувач пакетів (X, y, ваги); пакет з одного прикладу наприкінці відкидається."""
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(w))
    # останній пакет з одного прикладу відкидається (нестабільне оновлення статистик пакетної нормалізації)
    return torch.utils.data.DataLoader(
        ds, batch_size=BATCH, shuffle=shuffle, generator=gen, drop_last=(len(ds) % BATCH == 1)
    )


def _logits(net, X, device):
    """Прогноз частинами по 512; частина з одного прикладу дублюється (TapNet пропускає пакетну нормалізацію для пакета
    з 1)."""
    out = []
    for i in range(0, len(X), 512):
        xb = X[i : i + 512]
        xb = torch.from_numpy(xb) if isinstance(xb, np.ndarray) else xb
        xb = xb.to(device)
        o = net(X=torch.cat([xb, xb]) if len(xb) == 1 else xb)[: len(xb)]
        out.append(o)
    return torch.cat(out) if out else torch.zeros((0, 2), device=device)
