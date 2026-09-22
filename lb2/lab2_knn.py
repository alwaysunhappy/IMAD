"""Прогноз минутного ряда нейтронного монитора MOSC методом k ближайших соседей по векторам-историям (вариант 1)."""

import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATION = "MOSC"
START = pd.Timestamp("2017-11-19 00:00")
END = pd.Timestamp("2017-11-29 23:59")
TRUTH_START = pd.Timestamp("2017-11-30 00:00")
TRUTH_END = pd.Timestamp("2017-11-30 23:59")
M = 180
H = 180
KS = (2, 3, 4)
BACKTEST_FROM = 30
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "MOSC_2017-11-19_29.txt"
TRUTH_FILE = ROOT / "MOSC_2017-11-30.txt"
ROW = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d);\s*(\S+)\s*$")


def nest_url(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Собирает адрес ASCII-выгрузки NEST для станции и интервала."""
    return (
        "https://www.nmdb.eu/nest/draw_graph.php?formchk=1"
        f"&stations[]={STATION}&tabchoice=revori&dtype=corr_for_efficiency"
        "&tresolution=0&yunits=0&date_choice=bydate"
        f"&start_day={start.day}&start_month={start.month}&start_year={start.year}"
        f"&start_hour={start.hour}&start_min={start.minute}"
        f"&end_day={end.day}&end_month={end.month}&end_year={end.year}"
        f"&end_hour={end.hour}&end_min={end.minute}&output=ascii"
    )


def download(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Скачивает выгрузку NEST и сохраняет блок данных в текстовый файл."""
    html = urlopen(nest_url(start, end), timeout=120).read().decode("utf-8")
    body = html[html.find("<code>") + len("<code>") : html.find("</code>")]
    path.write_text(body.strip() + "\n", encoding="utf-8")


def load(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Читает строки «время;значение» и возвращает ряд на полной минутной сетке (пропуски = NaN)."""
    if not path.exists():
        download(path, start, end)
    records = [m.groups() for line in path.read_text(encoding="utf-8").splitlines() if (m := ROW.match(line))]
    df = pd.DataFrame(records, columns=["time", "value"])
    df["time"] = pd.to_datetime(df["time"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    series = df.drop_duplicates("time").set_index("time")["value"].sort_index()
    return series.reindex(pd.date_range(start, end, freq="min"))


def euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Евклидово расстояние от вектора b до каждой строки матрицы a."""
    return np.sqrt(((a - b) ** 2).sum(axis=1))


def manhattan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Манхэттенское расстояние от вектора b до каждой строки матрицы a."""
    return np.abs(a - b).sum(axis=1)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Косинусное расстояние 1 - cos(угла) от вектора b до каждой строки матрицы a."""
    return 1 - (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b))


METRICS = {"Евклидова": euclidean, "Манхэттенская": manhattan, "Косинусная": cosine}


def knn_forecast(blocks: np.ndarray, test_idx: int, metric, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ищет k соседей блока test_idx среди предшествующих блоков и усредняет следующие за ними блоки."""
    history = blocks[:test_idx]
    followers = blocks[1 : test_idx + 1]
    dist = metric(history, blocks[test_idx])
    order = np.argsort(dist, kind="stable")[:k]
    return followers[order].mean(axis=0), order, dist[order]


def errors(forecast: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Возвращает RMSE и MAE прогноза по доступным значениям истины."""
    ok = ~np.isnan(truth)
    diff = forecast[ok] - truth[ok]
    return float(np.sqrt((diff**2).mean())), float(np.abs(diff).mean())


def baselines(blocks: np.ndarray, test_idx: int, median_value: float) -> dict[str, np.ndarray]:
    """Простые прогнозы для сравнения: среднее тестового блока, последнее значение, медиана ряда."""
    test = blocks[test_idx]
    return {
        "Среднее тестового вектора": np.full(H, test.mean()),
        "Последнее значение": np.full(H, test[-1]),
        "Медиана ряда": np.full(H, median_value),
    }


def main() -> None:
    series = load(DATA_FILE, START, END)
    missing = series.isna()
    median_value = series.median()
    filled = series.fillna(median_value)
    print(f"Отсчётов: {len(series)}, пропусков: {int(missing.sum())}, медиана: {median_value:.3f}")

    n_blocks = len(filled) // M
    blocks = filled.values[len(filled) - n_blocks * M :].reshape(n_blocks, M)
    block_start = filled.index[len(filled) - n_blocks * M :: M]
    test_idx = n_blocks - 1
    print(f"Блоков по {M}: {n_blocks}, тестовый: №{test_idx + 1} ({block_start[test_idx]}), историй с продолжением: {test_idx}")

    truth = load(TRUTH_FILE, TRUTH_START, TRUTH_END).values[:H]
    print(f"Истинные значения 30.11 00:00-02:59: {int(np.sum(~np.isnan(truth)))} из {H}, "
          f"среднее {np.nanmean(truth):.3f}, СКО {np.nanstd(truth, ddof=1):.3f}")

    rows, neighbours, forecasts = [], [], {}
    for name, metric in METRICS.items():
        for k in KS:
            fc, order, dist = knn_forecast(blocks, test_idx, metric, k)
            forecasts[(name, k)] = fc
            rmse, mae = errors(fc, truth)
            rows.append({"Метод": f"kNN, {name.lower()}", "k": k, "RMSE": rmse, "MAE": mae,
                         "Среднее прогноза": fc.mean()})
            if k == max(KS):
                for rank, (j, d) in enumerate(zip(order, dist), 1):
                    neighbours.append({"Метрика": name, "Ранг": rank, "Блок": j + 1,
                                       "Начало блока": block_start[j], "Расстояние": d,
                                       "Среднее блока": blocks[j].mean(), "Среднее продолжения": blocks[j + 1].mean()})
    for name, fc in baselines(blocks, test_idx, median_value).items():
        rmse, mae = errors(fc, truth)
        rows.append({"Метод": name, "k": "-", "RMSE": rmse, "MAE": mae, "Среднее прогноза": fc.mean()})

    pd.set_option("display.width", 200)
    print("\nБлижайшие соседи (k = 4):")
    print(pd.DataFrame(neighbours).to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nОшибки прогноза на 30.11 00:00-02:59:")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    bt = []
    for t in range(BACKTEST_FROM, n_blocks):
        target = blocks[t]
        for name, metric in METRICS.items():
            for k in KS:
                fc, _, _ = knn_forecast(blocks, t - 1, metric, k)
                bt.append({"Метод": f"kNN, {name.lower()}", "k": k, "t": t, "RMSE": errors(fc, target)[0]})
        for name, fc in baselines(blocks, t - 1, np.median(blocks[: t].ravel())).items():
            bt.append({"Метод": name, "k": "-", "t": t, "RMSE": errors(fc, target)[0]})
    bt = pd.DataFrame(bt)
    summary = bt.groupby(["Метод", "k"], sort=False)["RMSE"].agg(["mean", "median"]).reset_index()
    print(f"\nБэктест: прогноз блоков №{BACKTEST_FROM + 1}-{n_blocks} ({n_blocks - BACKTEST_FROM} прогнозов), средний RMSE:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fmt = mdates.DateFormatter("%d.%m")
    euclid_order = knn_forecast(blocks, test_idx, euclidean, max(KS))[1]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(filled.index, filled, lw=0.4, color="0.6", label="ряд (пропуски заполнены медианой)")
    for rank, j in enumerate(euclid_order, 1):
        s, e = block_start[j], block_start[j] + pd.Timedelta(minutes=M)
        ax.axvspan(s, e, color="tab:blue", alpha=0.25, lw=0, label="соседи (евклидова, k = 4)" if rank == 1 else None)
        ax.axvspan(e, e + pd.Timedelta(minutes=M), color="tab:green", alpha=0.2, lw=0,
                   label="следующие за соседями блоки" if rank == 1 else None)
        ax.text(s, 271, str(rank), fontsize=9, color="tab:blue")
    ax.axvspan(block_start[test_idx], block_start[test_idx] + pd.Timedelta(minutes=M), color="red", alpha=0.3, lw=0,
               label="тестовый вектор")
    ax.set_ylim(240, 275)
    ax.set_title("MOSC, 19–29.11.2017: разбиение на блоки по 180 минут, тестовый вектор и его соседи")
    ax.set_xlabel("Дата, UTC")
    ax.set_ylabel("Скорость счёта, имп./с")
    ax.xaxis.set_major_formatter(fmt)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_blocks.png", dpi=200)

    minutes = np.arange(M)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)
    for ax, (name, metric) in zip(axes, METRICS.items()):
        _, order, dist = knn_forecast(blocks, test_idx, metric, max(KS))
        ax.plot(minutes, blocks[test_idx], color="red", lw=1.4, label="тестовый вектор")
        for j, d in zip(order, dist):
            ax.plot(minutes, blocks[j], lw=0.7, alpha=0.8, label=f"блок №{j + 1}, ρ = {d:.4g}")
        ax.set_title(f"Метрика: {name.lower()}")
        ax.set_ylabel("имп./с")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right", ncol=3)
    axes[-1].set_xlabel("Минута внутри блока")
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_neighbours.png", dpi=200)

    truth_time = pd.date_range(TRUTH_START, periods=H, freq="min")
    k_show = 3
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(truth_time, truth, color="0.4", lw=0.8, label="фактические значения 30.11")
    for (name, color) in zip(METRICS, ("tab:blue", "tab:orange", "tab:green")):
        ax.plot(truth_time, forecasts[(name, k_show)], color=color, lw=1.1, label=f"kNN, {name.lower()}, k = {k_show}")
    ax.axhline(blocks[test_idx].mean(), color="black", ls="--", lw=1, label="среднее тестового вектора")
    ax.set_title("Прогноз на 180 минут вперёд (30.11.2017 00:00–02:59 UTC) и фактические значения")
    ax.set_xlabel("Время, UTC")
    ax.set_ylabel("Скорость счёта, имп./с")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_forecast.png", dpi=200)


if __name__ == "__main__":
    main()
