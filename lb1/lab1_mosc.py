"""Первичный анализ и предобработка минутного ряда нейтронного монитора MOSC (вариант 1)."""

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
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "MOSC_2017-11-19_29.txt"
URL = (
    "https://www.nmdb.eu/nest/draw_graph.php?formchk=1"
    f"&stations[]={STATION}&tabchoice=revori&dtype=corr_for_efficiency"
    "&tresolution=0&yunits=0&date_choice=bydate"
    f"&start_day={START.day}&start_month={START.month}&start_year={START.year}"
    f"&start_hour={START.hour}&start_min={START.minute}"
    f"&end_day={END.day}&end_month={END.month}&end_year={END.year}"
    f"&end_hour={END.hour}&end_min={END.minute}&output=ascii"
)
ROW = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d);\s*(\S+)\s*$")


def download(path: Path) -> None:
    """Скачивает ASCII-выгрузку NEST и сохраняет блок данных в текстовый файл."""
    html = urlopen(URL, timeout=120).read().decode("utf-8")
    body = html[html.find("<code>") + len("<code>") : html.find("</code>")]
    path.write_text(body.strip() + "\n", encoding="utf-8")


def load(path: Path) -> pd.Series:
    """Читает строки «время;значение» и возвращает ряд RCORR_E, индексированный временем."""
    records = [m.groups() for line in path.read_text(encoding="utf-8").splitlines() if (m := ROW.match(line))]
    df = pd.DataFrame(records, columns=["time", "value"])
    df["time"] = pd.to_datetime(df["time"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.drop_duplicates("time").set_index("time")["value"].sort_index()


def gap_intervals(missing: pd.Series) -> pd.DataFrame:
    """Собирает подряд идущие пропущенные минуты в интервалы."""
    block = (missing != missing.shift()).cumsum()
    runs = missing[missing].groupby(block[missing])
    return pd.DataFrame(
        {
            "начало": runs.apply(lambda s: s.index[0]),
            "конец": runs.apply(lambda s: s.index[-1]),
            "минут": runs.size(),
        }
    ).reset_index(drop=True)


def main() -> None:
    if not DATA_FILE.exists():
        download(DATA_FILE)
    raw = load(DATA_FILE)

    grid = pd.date_range(START, END, freq="min")
    series = raw.reindex(grid)
    total = len(grid)

    missing = series.isna()
    available = series.dropna()
    mu = available.mean()
    sigma = available.std(ddof=1)
    low, high = mu - 3 * sigma, mu + 3 * sigma
    outliers = series.notna() & ((series < low) | (series > high))

    median_value = series[~missing & ~outliers].median()
    replace = missing | outliers
    cleaned = series.where(~replace, median_value)

    n_miss, n_out, n_rep = int(missing.sum()), int(outliers.sum()), int(replace.sum())
    print(f"Ожидаемых минут: {total}")
    print(f"Получено наблюдений: {len(available)}")
    print(f"Пропусков: {n_miss} ({n_miss / total:.3%})")
    print(f"Среднее: {mu:.3f}, СКО: {sigma:.3f}, границы 3σ: [{low:.3f}; {high:.3f}]")
    print(f"Выбросов: {n_out} ({n_out / total:.3%}), выше верхней: {int((series > high).sum())}, "
          f"ниже нижней: {int((series < low).sum())}")
    print(f"Медиана без пропусков и выбросов: {median_value:.3f}")
    print(f"Всего заменено: {n_rep} ({n_rep / total:.3%}), пропусков после обработки: {int(cleaned.isna().sum())}")
    print(f"Исходный ряд: min {available.min():.3f}, max {available.max():.3f}")
    print(f"Очищенный ряд: среднее {cleaned.mean():.3f}, СКО {cleaned.std(ddof=1):.3f}, "
          f"min {cleaned.min():.3f}, max {cleaned.max():.3f}")
    print("\nИнтервалы пропусков:")
    print(gap_intervals(missing).to_string(index=False))
    print("\nВыбросы:")
    print(series[outliers].to_string())

    fmt = mdates.DateFormatter("%d.%m")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series.index, series, lw=0.5, color="tab:blue", label="RCORR_E, исходные данные")
    ax.scatter(series.index[outliers], series[outliers], s=18, color="red", zorder=3, label=f"выбросы ({n_out})")
    for y in (low, high):
        ax.axhline(y, color="red", ls="--", lw=0.9)
    ax.axhline(mu, color="black", ls=":", lw=0.9, label=f"среднее μ = {mu:.2f}")
    for _, g in gap_intervals(missing).iterrows():
        ax.axvspan(g["начало"], g["конец"] + pd.Timedelta(minutes=1), color="orange", alpha=0.35, lw=0)
    ax.plot([], [], color="red", ls="--", lw=0.9, label="границы μ ± 3σ")
    ax.fill_between([], [], color="orange", alpha=0.35, label=f"пропуски ({n_miss} мин)")
    ax.set_title("Москва (MOSC), 19–29 ноября 2017 г.: исходный минутный ряд")
    ax.set_xlabel("Дата, UTC")
    ax.set_ylabel("Скорость счёта, имп./с")
    ax.xaxis.set_major_formatter(fmt)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_raw.png", dpi=200)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(cleaned.index, cleaned, lw=0.5, color="tab:green", label="ряд после замены")
    ax.scatter(cleaned.index[replace], cleaned[replace], s=4, color="black", zorder=3,
               label=f"заменённые значения ({n_rep})")
    ax.set_title(f"Москва (MOSC), 19–29 ноября 2017 г.: ряд после замены пропусков и выбросов медианой ({median_value:.2f})")
    ax.set_xlabel("Дата, UTC")
    ax.set_ylabel("Скорость счёта, имп./с")
    ax.xaxis.set_major_formatter(fmt)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_clean.png", dpi=200)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(available, bins=120, color="tab:blue", alpha=0.8)
    for y in (low, high):
        ax.axvline(y, color="red", ls="--", lw=1)
    ax.axvline(median_value, color="black", lw=1, label=f"медиана {median_value:.2f}")
    ax.plot([], [], color="red", ls="--", label="μ ± 3σ")
    ax.set_title("Распределение значений исходного ряда")
    ax.set_xlabel("Скорость счёта, имп./с")
    ax.set_ylabel("Число минут")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_hist.png", dpi=200)


if __name__ == "__main__":
    main()
