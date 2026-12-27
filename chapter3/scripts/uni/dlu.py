"""Протокол v3.0: цикл навчання мереж для прогнозу напряму за єдиною схемою (підрозділ 3.1, формули (3.17)–(3.20)).

Мережі — реалізації sktime 1.2.0 (dl.build_net; MACNN — із сигмоїдою на виході воріт; GRU-FCN і GRU — batch_first =
True): 4 гібридні (LSTM-FCN, GRU-FCN, MACNN, TapNet) і 5 еталонних (FCN, ResNet, InceptionTime, RNN, GRU).
Вихід — штатний Linear(·, 2) з softmax, перед ним — Dropout(p).
Регуляризація і сітка 2 × 2 — ті самі, що для волатильності (dlv.GRID: крок {10⁻³; 3·10⁻⁴} × рівень {помірний:
загасання ваг 10⁻², dropout 0,3, шум 0,1; сильний: 10⁻¹, 0,5, 0,3}); гауссівський шум на вході — лише під час навчання.
Цикл: AdamW, пакет 64, до 100 епох, терпіння 10, обрізання норми градієнта 5, ваги класів за навчальною частиною,
перехресна ентропія; рання зупинка і зменшення кроку на плато — за ROC-AUC внутрішньої перевірки (останні 15 %
навчальних прикладів, проміжок max(21, h) + L прикладів, uni.inner_gap_dl); для прогнозу — найкращі ваги; нечислові
прогнози замінюються на 0,5 (зі звітом n_nonfinite).
"""

import time, copy, numpy as np, torch, warnings

warnings.filterwarnings("ignore")
import dl, dlv  # dlv: MACNN із сигмоїдою (заміна MACNNBlock.forward під час імпорту)
from dl import BATCH, MAX_EPOCHS, PATIENCE, INNER, _auc, _logits
from dlv import GRID, HEAD, HYB4, REF5


def build_net_cls(arch, p, L, seed, drop=0.0):
    """Мережа dl.build_net з Dropout(drop) перед вихідним шаром Linear(·, 2)."""
    net = dl.build_net(arch, p, L, seed)
    old = getattr(net, HEAD[arch])
    assert isinstance(old, torch.nn.Linear) and old.out_features == 2
    if drop > 0:
        setattr(net, HEAD[arch], torch.nn.Sequential(torch.nn.Dropout(drop), old))
    return net


def train_predict_cls(
    arch, hp, Xtr, ytr, Xpred_list, seed=0, device="cpu", gap=51, max_epochs=MAX_EPOCHS, patience=PATIENCE
):
    """Xtr: (n, L, p) у хронологічному порядку (лише приклади з мітками ±1); ytr ∈ {−1, +1}.
    Повертає ([P(+1) для кожного масиву], журнал навчання)."""
    t0 = time.time()
    n, L, p = Xtr.shape
    yb = (ytr == 1).astype(np.int64)
    n_in = int(round(n * (1 - INNER)))
    tr_idx = np.arange(0, max(n_in - gap, 10))
    va_idx = np.arange(n_in, n)
    cw = np.array([n / (2 * max((yb == 0).sum(), 1)), n / (2 * max((yb == 1).sum(), 1))], np.float32)
    w = cw[yb]
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = build_net_cls(arch, p, L, seed, hp.get("drop", 0.0)).to(device)
    noise = float(hp.get("noise", 0.0))
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, threshold=1e-4, threshold_mode="abs")
    lossf = torch.nn.CrossEntropyLoss(reduction="none")
    dl_tr = dl._loader(np.ascontiguousarray(Xtr[tr_idx]), yb[tr_idx], w[tr_idx], True, gen)
    Xva = torch.from_numpy(np.ascontiguousarray(Xtr[va_idx])).to(device)
    yva = torch.from_numpy(yb[va_idx]).to(device)
    wva = torch.from_numpy(w[va_idx]).to(device)
    best, best_state, best_ep, bad, hist = np.inf, None, 0, 0, []
    for ep in range(max_epochs):
        net.train()
        tl = []
        for xb, yb_, wb in dl_tr:
            xb, yb_, wb = xb.to(device), yb_.to(device), wb.to(device)
            if noise > 0:
                xb = xb + noise * torch.randn(xb.shape, generator=gen).to(device)
            opt.zero_grad()
            out = net(X=xb)
            loss = (lossf(out, yb_) * wb).sum() / wb.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tl.append(loss.item())
        net.eval()
        with torch.no_grad():
            o = _logits(net, Xva, device)
            vl = float(((lossf(o, yva) * wva).sum() / wva.sum()).item())
            pv = torch.softmax(o, 1)[:, 1].cpu().numpy()
        ok = np.isfinite(pv).all() and np.isfinite(vl)
        vauc = _auc(yb[va_idx], pv) if ok else np.nan
        crit = -vauc if ok else np.inf
        sch.step(crit if np.isfinite(crit) else 1e9)
        hist.append(
            (ep + 1, float(np.mean(tl)), vl, vauc, float(np.std(pv)) if ok else np.nan, opt.param_groups[0]["lr"])
        )
        if crit < best - 1e-4:
            best, best_state, best_ep, bad = crit, copy.deepcopy(net.state_dict()), ep + 1, 0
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
            pp = torch.softmax(_logits(net, Xp, device), 1)[:, 1].cpu().numpy() if len(Xp) else np.zeros(0)
            n_bad += int((~np.isfinite(pp)).sum())
            out.append(np.where(np.isfinite(pp), pp, 0.5))
    bi = best_ep - 1
    return out, dict(
        epochs=len(hist),
        best_epoch=best_ep,
        best_inner_loss=float(hist[bi][2]),
        best_inner_auc=float(hist[bi][3]),
        inner_pred_sd=float(hist[bi][4]),
        seconds=round(time.time() - t0, 1),
        n_train=len(tr_idx),
        n_inner=len(va_idx),
        inner_pos_share=float(yb[va_idx].mean()),
        n_nonfinite=n_bad,
        hist=hist,
    )
