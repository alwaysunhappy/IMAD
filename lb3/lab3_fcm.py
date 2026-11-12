"""Нечёткая кластеризация c-средних суточных рядов нейтронного монитора SOPO (вариант 1)."""
import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATION = "SOPO"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "izmiran"
DAILY_FILE = DATA_DIR / "SOPO_daily.csv"
ROW = re.compile(r"^(\d{4})\.(\d\d)\.(\d\d) (\d\d):(\d\d)\s+(-?\d+)")

CALM = """2018-06-11 2018-06-12 2018-06-15 2018-06-16 2018-06-29 2018-07-01 2018-07-02 2018-09-20
2018-10-17 2018-10-18 2018-10-19 2018-10-24 2018-10-27 2018-10-28 2018-10-29 2018-10-30 2018-11-22
2018-11-23 2018-12-12 2018-12-13 2018-12-14 2018-12-15 2018-12-24 2018-01-03 2018-01-05 2018-01-06
2018-01-07 2018-01-10 2018-01-11 2018-01-16 2018-01-17 2018-02-03 2018-02-11 2018-02-13 2018-03-12
2018-03-13 2018-04-03 2018-04-06 2018-04-16 2018-04-17 2018-05-01 2018-05-25 2018-05-25 2018-06-09
2018-06-10""".split()
STORM = """2018-12-28 2018-01-01 2018-01-13 2018-04-12 2018-03-18 2018-04-20 2018-05-05 2018-05-06
2018-05-07 2018-06-01 2018-06-18 2018-06-26 2018-07-05 2018-08-20 2018-09-10 2018-09-11 2018-09-14
2018-09-22 2018-10-08 2018-10-10 2018-10-19 2018-11-05 2018-12-08 2018-12-26 2018-12-29 2019-01-05
2019-01-25 2019-02-01 2019-02-28 2019-03-01 2019-03-17 2019-05-14 2019-08-05 2019-08-31 2019-09-01
2019-10-25 2020-03-04 2020-03-05 2020-06-08 2020-09-28 2020-10-25 2021-03-01 2021-05-12 2021-10-12
2021-11-04""".split()

FEATURES = ["СКО, %", "Амплитуда, %", "Размах часовых средних, %", "Изменение за сутки, %"]
FINAL = [2, 3]
OUTLIER = "2021-11-04"
NC, M_EXP, MAX_ITER, MIN_IMPROVE, N_STARTS, SEED = 2, 2.0, 100, 1e-5, 20, 42


def izmiran_url(day: pd.Timestamp) -> str:
    """Запрос минутных данных SOPO (канал с поправкой на давление) из базы ИЗМИРАН за одни сутки."""
    return (
        f"http://cr0.izmiran.ru/scripts/nm64queryD.dll/{STATION.lower()}?PD=0&dt=0&Res=1_min"
        f"&y1={day.year}&y2={day.year}&m1={day.month}&m2={day.month}&d1={day.day}&d2={day.day}"
        "&h1=0&h2=23&mn1=0&mn2=59"
    )


def load_day(day: pd.Timestamp) -> tuple[np.ndarray, int]:
    """Минутный ряд суток на сетке 1440 отсчётов; пропуски и нули заменяются медианой суток."""
    path = DATA_DIR / f"{STATION}_{day:%Y-%m-%d}.txt"
    if not path.exists():
        path.write_text(urlopen(izmiran_url(day), timeout=120).read().decode("latin-1"), encoding="utf-8")
    x = np.full(1440, np.nan)
    for line in path.read_text(encoding="utf-8").splitlines():
        if (m := ROW.match(line)) and f"{m[1]}-{m[2]}-{m[3]}" == f"{day:%Y-%m-%d}":
            x[int(m[4]) * 60 + int(m[5])] = float(m[6])
    x[x <= 0] = np.nan
    n_miss = int(np.isnan(x).sum())
    if n_miss < 1440:
        x[np.isnan(x)] = np.nanmedian(x)
    return x, n_miss


def day_stats(x: np.ndarray, n_miss: int) -> dict:
    """Сводка суток, из которой считаются признаки: среднее, СКО, min, max и 24 среднечасовых значения."""
    if n_miss == 1440:
        return {"n_miss": n_miss}
    stats = {"n_miss": n_miss, "mean": x.mean(), "std": x.std(ddof=1), "min": x.min(), "max": x.max()}
    stats.update({f"h{h}": v for h, v in enumerate(x.reshape(24, 60).mean(axis=1))})
    return stats


def daily_table(days: list[str]) -> pd.DataFrame:
    """Сводки по всем датам: из минутных файлов, если они есть, иначе из ранее сохранённого SOPO_daily.csv."""
    cache = pd.read_csv(DAILY_FILE, sep=";", index_col="date") if DAILY_FILE.exists() else pd.DataFrame()
    rows = {}
    for d in days:
        if (DATA_DIR / f"{STATION}_{d}.txt").exists() or d not in cache.index:
            rows[d] = day_stats(*load_day(pd.Timestamp(d)))
        else:
            rows[d] = cache.loc[d].dropna().to_dict()
    return pd.DataFrame.from_dict(rows, orient="index")


def features(s: pd.Series) -> list[float]:
    """Признаки в процентах от среднего за сутки: так они не зависят от уровня счёта прибора."""
    h = s[[f"h{i}" for i in range(24)]].to_numpy(dtype=float)
    return [
        s["std"] / s["mean"] * 100,
        (s["max"] - s["min"]) / s["mean"] * 100,
        (h.max() - h.min()) / s["mean"] * 100,
        (h[-3:].mean() - h[:3].mean()) / s["mean"] * 100,
    ]


def fcm(data: np.ndarray, nc: int, m: float, max_iter: int, min_improve: float, rng) -> tuple:
    """Нечёткие c-средние, аналог fcm из MatLab: строки data - наблюдения, U размера nc x N."""
    u = rng.random((nc, len(data)))
    u /= u.sum(axis=0)
    history = []
    for _ in range(max_iter):
        um = u**m
        centers = um @ data / um.sum(axis=1, keepdims=True)
        dist = np.fmax(np.linalg.norm(data[None, :, :] - centers[:, None, :], axis=2), 1e-12)
        history.append(float((um * dist**2).sum()))
        u_new = dist ** (-2 / (m - 1))
        u_new /= u_new.sum(axis=0)
        change = np.abs(u_new - u).max()
        u = u_new
        if change < min_improve:
            break
    return centers, u, np.array(history)


def best_fcm(data: np.ndarray, seed: int, m: float = M_EXP) -> tuple:
    """Несколько запусков из случайных начальных U, выбирается разбиение с минимальной J."""
    rng = np.random.default_rng(seed)
    runs = [fcm(data, NC, m, MAX_ITER, MIN_IMPROVE, rng) for _ in range(N_STARTS)]
    return min(runs, key=lambda r: r[2][-1])


def match(y: np.ndarray, cl: np.ndarray) -> np.ndarray:
    """Номера кластеров произвольны: выбирается соответствие кластер -> класс с большей долей совпадений."""
    return cl if np.mean(cl == y) >= np.mean((1 - cl) == y) else 1 - cl


def fpc(u: np.ndarray) -> float:
    """Коэффициент разбиения: 1 - чёткое разбиение, 1/Nc - полностью размытое."""
    return float((u**2).sum() / u.shape[1])


def synthetic_check() -> None:
    """Проверка реализации на двух заведомо разделимых группах точек."""
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 1, (60, 2)), rng.normal(5, 1, (60, 2))])
    y = np.repeat([0, 1], 60)
    _, u, hist = best_fcm(x, 1)
    pred = match(y, u.argmax(axis=0))
    print(f"Синтетика: точность {np.mean(pred == y):.3f}, FPC {fpc(u):.3f}, итераций {len(hist)}")


def main() -> None:
    calm, storm = set(CALM), set(STORM)
    both = calm & storm
    print(f"Спокойных в таблице: {len(CALM)}, без повторов: {len(calm)}; бурь: {len(storm)}; "
          f"в обоих классах: {sorted(both)}")
    stats = daily_table(sorted(calm | storm))
    empty = sorted(stats.index[stats["n_miss"] == 1440])
    print(f"Нет данных за сутки: {empty}")
    table = pd.DataFrame([(d, 1) for d in sorted(calm - both)] + [(d, 2) for d in sorted(storm - both)],
                         columns=["date", "class"])
    table = table[~table["date"].isin(empty)].reset_index(drop=True)
    stats = stats.loc[table["date"]]
    n_miss = stats["n_miss"].astype(int).to_numpy()
    print(f"Суток: {len(table)} (спокойных {sum(table['class'] == 1)}, бурь {sum(table['class'] == 2)}); "
          f"пропущено минут: {n_miss.sum()} ({n_miss.sum() / (1440 * len(table)):.3%}), "
          f"суток с пропусками: {np.sum(n_miss > 0)}")
    print(stats.assign(year=pd.to_datetime(stats.index).year).groupby("year")["mean"]
          .agg(["count", "mean"]).to_string(float_format=lambda v: f"{v:.0f}"))

    data = np.array([features(s) for _, s in stats.iterrows()])
    feat = pd.DataFrame(data, columns=FEATURES)
    feat.insert(0, "date", table["date"])
    feat.insert(1, "class", table["class"])
    print("\nПервые строки матрицы data:")
    print(feat.head().to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nСредние признаков по классам:")
    print(feat.groupby("class")[FEATURES].mean().to_string(float_format=lambda v: f"{v:.3f}"))

    y = table["class"].to_numpy() - 1
    synthetic_check()

    print("\n=== Прогон 1: все сутки, четыре признака ===")
    run(data, y, list(range(4)))
    keep = (table["date"] != OUTLIER).to_numpy()
    print(f"\n=== Прогон 2: без {OUTLIER}, четыре признака ===")
    run(data[keep], y[keep], list(range(4)))
    print(f"\nДоля совпадений для наборов признаков (без {OUTLIER}):")
    for cols in ([0], [1], [2], [3], [0, 1], [0, 1, 2], [2, 3], [0, 1, 2, 3]):
        acc = run(data[keep], y[keep], cols, verbose=False)[0]
        print(f"  {', '.join(FEATURES[c] for c in cols):70s} {acc:.3f}")
    print(f"\n=== Прогон 3 (итоговый): без {OUTLIER}, признаки по часовым средним ===")
    acc, pred, u, hist, centers = run(data[keep], y[keep], FINAL)
    print("Устойчивость к m:")
    for m in (1.5, 2.0, 2.5, 3.0):
        print(f"  m = {m}: {run(data[keep], y[keep], FINAL, m=m, verbose=False)[0]:.3f}")

    feat[keep].assign(кластер=pred + 1, u1=u[0], u2=u[1]).to_csv(ROOT / "clusters.csv", sep=";", index=False,
                                                               float_format="%.4f")
    plots(table, data, y, keep, pred, u, hist, centers)


def run(data: np.ndarray, y: np.ndarray, cols: list[int], m: float = M_EXP, verbose: bool = True) -> tuple:
    """Стандартизация выбранных признаков, FCM, сопоставление кластеров с классами."""
    x = data[:, cols]
    mu, sd = x.mean(axis=0), x.std(axis=0)
    centers, u, hist = best_fcm((x - mu) / sd, SEED, m)
    pred = match(y, u.argmax(axis=0))
    if not np.array_equal(pred, u.argmax(axis=0)):
        u, centers = u[::-1], centers[::-1]
    acc = float(np.mean(pred == y))
    if verbose:
        print(f"Суток: {len(y)}, Nc = {NC}, m = {m}, итераций {len(hist)}, J = {hist[-1]:.3f}, FPC = {fpc(u):.3f}")
        print("Центры кластеров в исходных единицах:")
        print(pd.DataFrame(centers * sd + mu, columns=[FEATURES[c] for c in cols],
                           index=["кластер 1", "кластер 2"]).to_string(float_format=lambda v: f"{v:.3f}"))
        print(pd.crosstab(pd.Series(y + 1, name="класс"), pd.Series(pred + 1, name="кластер")).to_string())
        tp, fp = np.sum((pred == 1) & (y == 1)), np.sum((pred == 1) & (y == 0))
        print(f"Доля совпадений: {acc:.3f}; чувствительность (бури): {tp / np.sum(y == 1):.3f}; "
              f"специфичность: {1 - fp / np.sum(y == 0):.3f}; "
              f"суток с принадлежностью 0.35-0.65: {int(np.sum(np.abs(u[0] - 0.5) < 0.15))}")
    return acc, pred, u, hist, centers * sd + mu


def plots(table, data, y, keep, pred, u, hist, centers) -> None:
    colors = np.array(["tab:blue", "tab:red"])
    t = np.arange(1440) / 60
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, d, title in zip(axes, ("2018-06-11", "2018-04-20", "2021-11-04"),
                            ("спокойные сутки", "магнитная буря", "магнитная буря")):
        raw = np.full(1440, np.nan)
        for line in (DATA_DIR / f"{STATION}_{d}.txt").read_text().splitlines():
            if m := ROW.match(line):
                raw[int(m[4]) * 60 + int(m[5])] = float(m[6])
        filled, n_miss = load_day(pd.Timestamp(d))
        gap = ~(raw > 0)
        ax.plot(t, filled, lw=0.4, color="0.55", label="минутные значения")
        ax.plot(t[gap], filled[gap], ".", ms=2, color="tab:orange", label=f"заполнено медианой ({n_miss})")
        ax.plot(np.arange(24) + 0.5, filled.reshape(24, 60).mean(axis=1), color="black", lw=1.6,
                label="среднечасовые")
        ax.set_title(f"{pd.Timestamp(d):%d.%m.%Y}, {title}")
        ax.set_xlabel("Время, ч UTC")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("Скорость счёта, имп./мин")
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_days.png", dpi=200)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for k, ax in enumerate(axes):
        d, yy = data[keep], y[keep]
        ax.boxplot([d[yy == 0, k], d[yy == 1, k]], tick_labels=["спокойные", "буря"])
        ax.set_title(FEATURES[k], fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_features.png", dpi=200)

    xs, yk = data[keep][:, FINAL], y[keep]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    for ax, lab, title in zip(axes, (yk, pred), ("Исходные классы", "Кластеры FCM (по максимуму u)")):
        ax.scatter(xs[:, 0], xs[:, 1], c=colors[lab], s=24, edgecolors="k", linewidths=0.3)
        ax.set_title(title)
        ax.set_xlabel(FEATURES[FINAL[0]])
        ax.grid(alpha=0.3)
    axes[1].scatter(centers[:, 0], centers[:, 1], marker="X", s=160, c=colors, edgecolors="k", label="центры")
    axes[1].legend(fontsize=9)
    axes[0].set_ylabel(FEATURES[FINAL[1]])
    axes[0].scatter([], [], c="tab:blue", label="спокойные / кластер 1")
    axes[0].scatter([], [], c="tab:red", label="буря / кластер 2")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_clusters.png", dpi=200)

    y = yk
    order = np.argsort(y, kind="stable")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [3, 1]})
    axes[0].bar(np.arange(len(y)), u[1, order], color=colors[y[order]], width=0.9)
    axes[0].axhline(0.5, color="black", ls="--", lw=0.8)
    axes[0].axvline(np.sum(y == 0) - 0.5, color="black", lw=1)
    axes[0].set_title("Принадлежность к кластеру 2 (слева спокойные сутки, справа сутки бурь)")
    axes[0].set_xlabel("Номер суток")
    axes[0].set_ylabel("w₂")
    axes[0].grid(alpha=0.3)
    axes[1].plot(np.arange(1, len(hist) + 1), hist, marker="o", ms=3)
    axes[1].set_title("Функция потерь F")
    axes[1].set_xlabel("Итерация")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "fig4_membership.png", dpi=200)


if __name__ == "__main__":
    main()
