"""ЛР4. Нелинейная регрессия суточных данных нейтронного монитора SOPO за 2015 год (вариант 1)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "SOPO_2015_daily.csv"
FIG = ROOT
TRAIN_DAYS = 292  # первые 80 % года — обучение, последние 73 дня — проверка прогноза


def sine(t, A, B, T, phi):
    """Модель из задания: A + B*sin(2*pi*t/T + phi)."""
    return A + B * np.sin(2 * np.pi * t / T + phi)


def trend_sine(t, A, C, B, T, phi):
    """Линейный тренд + синусоида: A + C*t + B*sin(2*pi*t/T + phi)."""
    return A + C * t + B * np.sin(2 * np.pi * t / T + phi)


def trend_2sine(t, A, C, B1, T1, p1, B2, T2, p2):
    """Тренд + две синусоиды: A + C*t + B1*sin(2*pi*t/T1 + p1) + B2*sin(2*pi*t/T2 + p2)."""
    return A + C * t + B1 * np.sin(2 * np.pi * t / T1 + p1) + B2 * np.sin(2 * np.pi * t / T2 + p2)


def load() -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Матрицы X (номер дня 1..365) и Y (скорость счёта, имп./мин); пропуски заполняются медианой."""
    df = pd.read_csv(DATA, sep=";", parse_dates=["date"])
    full = pd.date_range("2015-01-01", "2015-12-31", freq="D")
    y = df.set_index("date")["count_per_min"].reindex(full).astype(float)
    y[y <= 0] = np.nan
    print(f"Суток: {len(y)}, пропусков: {int(y.isna().sum())}")
    y = y.fillna(y.median())
    X = np.arange(1, len(y) + 1, dtype=float)
    return X, y.to_numpy(), y


def metrics(y: np.ndarray, f: np.ndarray, k: int) -> dict:
    """R², RMSE, MAE, MAPE и AIC (k — число параметров модели)."""
    r = y - f
    n = len(y)
    sse = float((r**2).sum())
    return {
        "R2": 1 - sse / float(((y - y.mean()) ** 2).sum()),
        "RMSE": np.sqrt(sse / n),
        "MAE": float(np.abs(r).mean()),
        "MAPE, %": float(np.abs(r / y).mean() * 100),
        "AIC": n * np.log(sse / n) + 2 * k,
    }


def fit(model, X, Y, beta0, bounds=(-np.inf, np.inf)):
    """Аналог nlinfit: нелинейный МНК (Левенберг–Марквардт / доверительные области) + 95 % интервалы как nlparci."""
    method = "lm" if bounds == (-np.inf, np.inf) else "trf"
    beta, cov = curve_fit(model, X, Y, p0=beta0, bounds=bounds, method=method, maxfev=20000, ftol=1e-10, xtol=1e-10)
    dof = max(len(Y) - len(beta), 1)
    ci = student.ppf(0.975, dof) * np.sqrt(np.diag(cov))
    return beta, ci


def show(name, names, beta, ci, m):
    print(f"\n{name}")
    for n_, b, c in zip(names, beta, ci):
        print(f"  {n_:>4} = {b:12.4f}  ± {c:.4f}")
    print("  " + ", ".join(f"{k} = {v:.3f}" for k, v in m.items()))


def main():
    X, Y, ys = load()
    print(f"Среднее {Y.mean():.1f}, СКО {Y.std(ddof=1):.1f}, min {Y.min():.0f} ({ys.idxmin():%d.%m}), max {Y.max():.0f}")
    A0, B0 = Y.mean(), (Y.max() - Y.min()) / 2

    # 1. Синусоида из задания с разными начальными приближениями beta0
    starts = {"T0 = 365 сут": [A0, B0, 365, 0], "T0 = 180 сут": [A0, B0, 180, 0], "T0 = 27 сут": [A0, 100, 27, 0]}
    runs = {}
    for label, b0 in starts.items():
        beta, ci = fit(sine, X, Y, b0)
        f = sine(X, *beta)
        runs[label] = (beta, f, metrics(Y, f, 4))
        show(f"Синусоида, {label}, beta0 = {np.round(b0, 1).tolist()}", ["A", "B", "T", "phi"], beta, ci, runs[label][2])

    # 2. Линейный тренд + синусоида с периодом около 27 суток (оборот Солнца)
    b_ts, ci_ts = fit(trend_sine, X, Y, [A0, 2.0, 50, 27, 0])
    f_ts = trend_sine(X, *b_ts)
    m_ts = metrics(Y, f_ts, 5)
    show("Линейный тренд + синусоида (T0 = 27 сут)", ["A", "C", "B", "T", "phi"], b_ts, ci_ts, m_ts)

    # 3. Та же модель, но с робастной функцией потерь (аналог опции RobustWgtFun в nlinfit)
    rob = least_squares(lambda b: trend_sine(X, *b) - Y, b_ts, loss="soft_l1", f_scale=100)
    b_rb = rob.x
    f_rb = trend_sine(X, *b_rb)
    m_rb = metrics(Y, f_rb, 5)
    show("Тренд + синусоида, робастная подгонка (soft_l1)", ["A", "C", "B", "T", "phi"], b_rb, np.full(5, np.nan), m_rb)

    # 4. Тренд + две синусоиды; результат зависит от начального T1
    two = {}
    for T1 in (60, 200):
        b, ci = fit(trend_2sine, X, Y, [b_ts[0], b_ts[1], 80, T1, 0, b_ts[2], b_ts[3], b_ts[4]])
        two[T1] = (b, ci, metrics(Y, trend_2sine(X, *b), 8))
        show(f"Тренд + две синусоиды, T1_0 = {T1} сут", ["A", "C", "B1", "T1", "p1", "B2", "T2", "p2"], b, ci, two[T1][2])
    b_2s = two[200][0]
    f_2s = trend_2sine(X, *b_2s)
    m_2s = two[200][2]

    table = pd.DataFrame({**{f"Синусоида, {k}": v[2] for k, v in runs.items()},
                          "Тренд + синусоида": m_ts, "Тренд + синусоида, робастная": m_rb,
                          "Тренд + 2 синусоиды, T1_0 = 60": two[60][2], "Тренд + 2 синусоиды, T1_0 = 200": m_2s}).T
    print("\nСводная таблица:\n" + table.to_string(float_format=lambda v: f"{v:.3f}"))

    # 5. Проверка прогноза: обучение на первых 292 сутках, прогноз на оставшиеся 73
    tr, te = slice(0, TRAIN_DAYS), slice(TRAIN_DAYS, None)
    print(f"\nПрогноз: обучение на сутках 1–{TRAIN_DAYS}, проверка на {TRAIN_DAYS + 1}–365")
    hold = {}
    for name, model, b0, kw in [
        ("Синусоида, T0 = 365 сут", sine, starts["T0 = 365 сут"], {}),
        ("Тренд + синусоида", trend_sine, list(b_ts), {}),
        ("Тренд + две синусоиды", trend_2sine, list(b_2s), {}),
    ]:
        b, _ = fit(model, X[tr], Y[tr], b0, **kw)
        pred = model(X[te], *b)
        base = np.full_like(Y[te], Y[tr][-30:].mean())
        r_te = np.sqrt(((Y[te] - pred) ** 2).mean())
        r_base = np.sqrt(((Y[te] - base) ** 2).mean())
        hold[name] = (b, pred)
        print(f"  {name:28s} RMSE обучение {np.sqrt(((Y[tr] - model(X[tr], *b)) ** 2).mean()):6.1f}, "
              f"RMSE прогноз {r_te:6.1f} (наивный прогноз «среднее за последние 30 сут»: {r_base:.1f})")

    resid = Y - f_2s
    big = np.argsort(resid)[:6]
    print("\nНаибольшие отрицательные остатки лучшей модели:")
    for i in sorted(big):
        print(f"  {ys.index[i]:%d.%m.%Y} (день {i + 1}): {resid[i]:.0f} имп./мин ({resid[i] / f_2s[i] * 100:.1f} %)")
    dw = float((np.diff(resid) ** 2).sum() / (resid**2).sum())
    print(f"Статистика Дарбина–Уотсона остатков: {dw:.3f}")

    plots(X, Y, ys, runs, f_ts, f_2s, resid, hold, tr, te)


def plots(X, Y, ys, runs, f_ts, f_2s, resid, hold, tr, te):
    d = ys.index
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(d, Y, color="0.55", lw=1, label="Данные SOPO")
    for (label, (_, f, m)), c in zip(runs.items(), ["tab:blue", "tab:orange", "tab:green"]):
        ax.plot(d, f, color=c, lw=1.8, label=f"Синусоида, {label}: R² = {m['R2']:.3f}")
    ax.set_ylabel("Скорость счёта, имп./мин")
    ax.set_title("Модель A + B·sin(2πt/T + φ) при разных начальных приближениях")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_sine_starts.png", dpi=200)

    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(d, Y, color="0.55", lw=1, label="Данные SOPO")
    ax.plot(d, f_ts, color="tab:purple", lw=1.8, label=f"Тренд + синусоида: R² = {1 - ((Y - f_ts) ** 2).sum() / ((Y - Y.mean()) ** 2).sum():.3f}")
    ax.plot(d, f_2s, color="tab:red", lw=1.8, label=f"Тренд + две синусоиды: R² = {1 - ((Y - f_2s) ** 2).sum() / ((Y - Y.mean()) ** 2).sum():.3f}")
    for day, txt in [(pd.Timestamp("2015-03-18"), "17–18.03"), (pd.Timestamp("2015-06-25"), "22–28.06")]:
        ax.annotate(f"форбуш-\nпонижение\n{txt}", xy=(day, ys[day]), xytext=(day + pd.Timedelta(days=12), ys[day] - 30),
                    fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_ylabel("Скорость счёта, имп./мин")
    ax.set_title("Модели с трендом")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_trend_models.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].bar(d, resid, width=1.0, color=np.where(resid < 0, "tab:red", "tab:blue"))
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Остатки модели «тренд + две синусоиды»")
    axes[0].set_ylabel("Y − Ŷ, имп./мин")
    axes[0].grid(alpha=0.3)
    axes[1].hist(resid, bins=30, color="tab:gray", edgecolor="white")
    axes[1].set_title("Гистограмма остатков")
    axes[1].set_xlabel("Y − Ŷ, имп./мин")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_residuals.png", dpi=200)

    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(d, Y, color="0.55", lw=1, label="Данные SOPO")
    ax.axvspan(d[te][0], d[-1], color="0.9", label="Проверочный участок")
    for (name, (_, pred)), c in zip(hold.items(), ["tab:blue", "tab:purple", "tab:red"]):
        ax.plot(d[te], pred, color=c, lw=2, label=f"Прогноз: {name}")
    ax.set_ylabel("Скорость счёта, имп./мин")
    ax.set_title("Прогноз на последние 73 дня по модели, обученной на первых 292 сутках")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_forecast.png", dpi=200)


if __name__ == "__main__":
    main()
