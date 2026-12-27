"""Глибинні моделі з регресійним виходом для прогнозу y = ln RV^(h) (підрозділ 3.1, формули (3.17)–(3.20), табл. 3.6).

Мережі — реалізації sktime 1.2.0 (dl.build_net; MACNN — із сигмоїдою на виході воріт, exp/run_dl_macnn_sigmoid.py):
гібридні LSTM-FCN, GRU-FCN, MACNN, TapNet і еталонні FCN, ResNet, InceptionTime, RNN, GRU (лише T + E + C). Останній
повнозв'язний шар (fc / out, без softmax усередині мережі) замінюється на Dropout(p) → Linear(·, 1).
Цикл навчання: втрата — MSE на стандартизованому ln RV (середнє і стандартне відхилення — за внутрішньою навчальною
частиною); рання зупинка і зменшення кроку на плато — за QLIKE внутрішньої перевірки (останні 15 % навчальних
послідовностей, проміжок 51 приклад = 21 + L); σ̂² = exp(ŷ + s²/2), s² — дисперсія позавибіркових залишків на внутрішній
перевірці в тій самій епосі; для прогнозу — ваги і s² найкращої епохи. AdamW, пакет 64, до 100 епох, терпіння 10,
обрізання норми градієнта 5. Епоха з нечисловими прогнозами внутрішньої перевірки не вважається покращенням; навчання
без жодної скінченної епохи — помилка.
Регуляризація однакова для всіх мереж: загасання ваг AdamW, dropout перед вихідним шаром і гауссівський шум на вході під
час навчання (σ у z-одиницях ознак). Сітка 2 × 2: крок {10⁻³; 3·10⁻⁴} × рівень {помірний: загасання 10⁻², dropout 0,3,
шум 0,1; сильний: 10⁻¹, 0,5, 0,3}.
"""

import time, copy, numpy as np, torch, warnings

warnings.filterwarnings("ignore")
import dl
from dl import BATCH, MAX_EPOCHS, PATIENCE
from targets import inner_split
from volm import qlike
from sktime.networks.macnn import _macnn_torch as _M
from run_dl_macnn_sigmoid import _forward_sigmoid

_M.MACNNBlock.forward = _forward_sigmoid  # MACNN — із сигмоїдою на виході воріт
HYB4 = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
REF5 = ["FCN", "ResNet", "InceptionTime", "RNN", "GRU"]  # еталонні мережі — лише T + E + C
HEAD = {
    "LSTMFCN": "fc",
    "GRUFCN": "fc",
    "MACNN": "fc",
    "TapNet": "out",
    "FCN": "fc",
    "ResNet": "out",
    "InceptionTime": "fc",
    "RNN": "fc",
    "GRU": "fc",
}  # останній Linear без активації після нього (перевірено)
REG = {"moderate": dict(wd=1e-2, drop=0.3, noise=0.1), "strong": dict(wd=1e-1, drop=0.5, noise=0.3)}
GRID = [
    dict(lr=1e-3, level="moderate", **REG["moderate"]),
    dict(lr=3e-4, level="moderate", **REG["moderate"]),
    dict(lr=1e-3, level="strong", **REG["strong"]),
    dict(lr=3e-4, level="strong", **REG["strong"]),
]
INNER_SHARE, INNER_GAP = 0.15, 51


def build_net_reg(arch, p, L, seed, drop=0.0):
    """Мережа dl.build_net з регресійним виходом: Dropout(drop) → Linear(·, 1) замість Linear(·, 2)."""
    net = dl.build_net(arch, p, L, seed)  # torch.manual_seed(seed) усередині; нова голова — далі в тому ж потоці ВЧ
    old = getattr(net, HEAD[arch])
    assert isinstance(old, torch.nn.Linear) and old.out_features == 2
    head = torch.nn.Linear(old.in_features, 1)
    setattr(net, HEAD[arch], torch.nn.Sequential(torch.nn.Dropout(drop), head) if drop > 0 else head)
    return net


def _pred(net, X, device):
    """Прогнози мережі одним вектором (numpy)."""
    o = dl._logits(net, X, device)
    return o.reshape(-1).float().cpu().numpy() if len(o) else np.zeros(0)


def train_predict_reg(
    arch, hp, Xtr, ytr, rvtr, Xpred_list, seed=0, device="cpu", gap=INNER_GAP, max_epochs=MAX_EPOCHS, patience=PATIENCE
):
    """Xtr: (n, L, p) у хронологічному порядку; ytr = ln RV, rvtr = RV тих самих рядків.
    Повертає ([ŷ для кожного масиву], s², журнал навчання)."""
    t0 = time.time()
    n, L, p = Xtr.shape
    tr_idx, va_idx = inner_split(n, gap, INNER_SHARE)
    my, sy = float(np.mean(ytr[tr_idx])), float(np.std(ytr[tr_idx]))
    sy = sy if sy > 0 else 1.0
    ys = ((ytr - my) / sy).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = build_net_reg(arch, p, L, seed, hp.get("drop", 0.0)).to(device)
    noise = float(hp.get("noise", 0.0))
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, threshold=1e-4, threshold_mode="abs")
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(np.ascontiguousarray(Xtr[tr_idx])), torch.from_numpy(ys[tr_idx])
    )
    dl_tr = torch.utils.data.DataLoader(
        ds, batch_size=BATCH, shuffle=True, generator=gen, drop_last=(len(ds) % BATCH == 1)
    )
    Xva = torch.from_numpy(np.ascontiguousarray(Xtr[va_idx])).to(device)
    yva, rvva = ytr[va_idx], rvtr[va_idx]
    lossf = torch.nn.MSELoss()
    best, best_state, best_ep, best_s2, bad, hist, n_nonfin_ep = np.inf, None, 0, np.nan, 0, [], 0
    for ep in range(max_epochs):
        net.train()
        tl = []
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            if noise > 0:
                xb = xb + noise * torch.randn(xb.shape, generator=gen).to(device)  # шум на вході (лише навчання)
            opt.zero_grad()
            out = net(X=xb).reshape(-1)
            loss = lossf(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tl.append(loss.item())
        net.eval()
        with torch.no_grad():
            yh = _pred(net, Xva, device).astype(np.float64) * sy + my
        ok = np.isfinite(yh).all()
        if ok:
            e = yva - yh
            s2 = float(np.var(e, ddof=1))
            q = qlike(rvva, np.exp(yh + 0.5 * s2))
            vm = float(np.mean(e**2))
            ok = np.isfinite(q)
        if not ok:
            s2, q, vm = np.nan, np.nan, np.nan
            n_nonfin_ep += 1
        crit = q if ok else np.inf
        sch.step(crit if np.isfinite(crit) else 1e9)
        hist.append(
            (ep + 1, float(np.mean(tl)), vm, q, s2, float(np.std(yh)) if ok else np.nan, opt.param_groups[0]["lr"])
        )
        if crit < best - 1e-4:
            best, best_state, best_ep, best_s2, bad = crit, copy.deepcopy(net.state_dict()), ep + 1, s2, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError("жодної епохи зі скінченними прогнозами внутрішньої перевірки — навчання не вдалося")
    net.load_state_dict(best_state)
    net.eval()
    out = []
    n_bad = 0
    with torch.no_grad():
        for Xp in Xpred_list:
            yh = _pred(net, Xp, device).astype(np.float64) * sy + my if len(Xp) else np.zeros(0)
            n_bad += int((~np.isfinite(yh)).sum())
            out.append(np.where(np.isfinite(yh), yh, my))
    bi = best_ep - 1
    info = dict(
        epochs=len(hist),
        best_epoch=best_ep,
        best_inner_qlike=float(hist[bi][3]) if best_ep else np.nan,
        best_inner_mse_log=float(hist[bi][2]) if best_ep else np.nan,
        s2=float(best_s2),
        inner_pred_sd=float(hist[bi][5]) if best_ep else np.nan,
        inner_y_sd=float(np.std(yva)),
        seconds=round(time.time() - t0, 1),
        n_train=len(tr_idx),
        n_inner=len(va_idx),
        n_nonfinite=n_bad,
        n_nonfinite_epochs=n_nonfin_ep,
        hist=hist,
    )
    return out, float(best_s2), info
