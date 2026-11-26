"""ЛР5. Непрерывное вейвлет-преобразование минутных данных SOPO за 9–14 мая 2024 (вариант 1)."""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "SOPO_2024-05-09_14_1min.csv"
FIG = ROOT
PAD = 5760  # 4 суток симметричного продолжения с каждой стороны
FS = 0.016  # «частота дискретизации» из кода задания (1/60 Гц ≈ 0.0167)
FREQRANGE = np.array([0.000005, 0.016])

# Низкочастотный фильтр Добеши-Койфлета coif1 (как wfilters('coif1') в MatLab)
COIF1_LO = np.array([-0.0156557281354645, -0.0727326195128561, 0.3848648468642029,
                     0.8525720202122554, 0.3378976624578092, -0.0727326195128561])


def load() -> pd.Series:
    """Минутный ряд на полной сетке; отсутствующие и нулевые значения заменяются медианой."""
    df = pd.read_csv(DATA, sep=";", parse_dates=["datetime"]).set_index("datetime")["count_per_min"].astype(float)
    grid = pd.date_range("2024-05-09 00:00", "2024-05-14 23:59", freq="min")
    s = df.reindex(grid)
    s[s <= 0] = np.nan
    print(f"Отсчётов: {len(s)}, пропусков: {int(s.isna().sum())}")
    return s.fillna(s.median())


def coif1_psi(level: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Вейвлет-функция coif1 каскадным алгоритмом (аналог wavefun('coif1', 10)). Носитель [0, 5]."""
    h = COIF1_LO * np.sqrt(2) / COIF1_LO.sum()  # нормировка sum(h) = sqrt(2)
    g = np.array([(-1) ** k * h[len(h) - 1 - k] for k in range(len(h))])
    phi = np.array([1.0])
    for _ in range(level):  # phi(x) = sqrt2 * sum h_k phi(2x - k)
        up = np.zeros(2 * len(phi) - 1)
        up[::2] = phi
        phi = np.sqrt(2) * np.convolve(up, h)
    step = 1 / 2**level  # phi задана на сетке x = n * step, носитель [0, 5]
    n_pts = int(5 / step) + 1
    phi = np.pad(phi, (0, max(0, 2 * n_pts - len(phi))))
    psi = np.zeros(n_pts)
    for k, gk in enumerate(g):  # psi(x) = sqrt2 * sum g_k phi(2x - k)
        idx = 2 * np.arange(n_pts) - k * 2**level
        ok = (idx >= 0) & (idx < len(phi))
        psi[ok] += np.sqrt(2) * gk * phi[idx[ok]]
    x = np.arange(len(psi)) * step
    psi /= np.sqrt((psi**2).sum() * step)  # единичная L2-норма
    return x, psi


def centfrq(x: np.ndarray, psi: np.ndarray) -> float:
    """Центральная частота, как centfrq в MatLab: максимум |БПФ| вейвлета без дополнения нулями,
    частота = (индекс максимума) / (длина носителя). Для coif1 получается 0.8."""
    sp = np.abs(np.fft.fft(psi - psi.mean()))
    half = len(sp) // 2
    ind = int(np.argmax(sp[:half]))
    return ind / (x[-1] - x[0])


def cwt_matlab(sig: np.ndarray, scales: np.ndarray, x: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """НВП по алгоритму cwt(...) из MatLab: свёртка с интегралом вейвлета и разностная производная."""
    step = x[1] - x[0]
    psi_int = np.cumsum(psi) * step
    xmax = x[-1]
    n = len(sig)
    out = np.empty((len(scales), n), dtype=np.float32)
    for i, a in enumerate(scales):
        j = (np.arange(0, a * xmax + 1e-9) / (a * step)).astype(int)
        j = j[j < len(psi_int)]
        f = psi_int[j][::-1]
        conv = np.diff(fftconvolve(sig, f))
        start = (len(conv) - n) // 2
        out[i] = -np.sqrt(a) * conv[start: start + n]
    return out


def morlet_cwt(sig: np.ndarray, periods_min: np.ndarray, w0: float = 6.0) -> np.ndarray:
    """Комплексный вейвлет Морле через БПФ (для оценки мощности по периодам)."""
    n = len(sig)
    f = np.fft.fft(sig - sig.mean())
    omega = 2 * np.pi * np.fft.fftfreq(n)  # рад/отсчёт, dt = 1 мин
    scales = periods_min * (w0 + np.sqrt(2 + w0**2)) / (4 * np.pi)
    out = np.empty((len(scales), n), dtype=np.complex64)
    for i, s in enumerate(scales):
        daughter = np.pi ** -0.25 * np.sqrt(2 * np.pi * s) * np.exp(-((s * omega - w0) ** 2) / 2) * (omega > 0)
        out[i] = np.fft.ifft(f * daughter)
    return out


def main():
    s = load()
    signal = s.to_numpy()
    t = s.index
    daily = s.resample("D").mean()
    print("Среднесуточный счёт, имп./мин:\n" + daily.round(0).to_string())

    x, psi = coif1_psi()
    fc = centfrq(x, psi)
    scalerange = fc / (FREQRANGE * (1 / FS))
    scales = np.arange(scalerange[-1], scalerange[0] + 1e-9, 1.0)
    print(f"\ncentfrq(coif1) = {fc:.4f}; масштабы от {scales[0]:.2f} до {scales[-1]:.2f}, всего {len(scales)}")
    print(f"Периоды: от {scales[0] / fc:.1f} мин до {scales[-1] / fc / 60:.1f} ч (при шаге 1 мин)")

    signal2 = np.pad(signal, PAD, mode="symmetric")
    coeffs = cwt_matlab(signal2, scales, x, psi)
    image = coeffs[:, PAD:-PAD]
    print(f"Матрица коэффициентов: {image.shape}")

    # Локальные особенности: где модуль коэффициентов максимален на мелких и крупных масштабах
    small = np.abs(image[scales < 10]).mean(axis=0)
    mid = np.abs(image[(scales > 50) & (scales < 200)]).mean(axis=0)
    large = np.abs(image[(scales > 400) & (scales < 1500)]).mean(axis=0)
    for name, e in [("мелкие масштабы (< 10)", small), ("средние (50–200)", mid), ("крупные (400–1500)", large)]:
        top = np.argsort(e)[::-1]
        picked = []
        for k in top:
            if all(abs(k - p) > 180 for p in picked):
                picked.append(k)
            if len(picked) == 3:
                break
        print(f"Максимумы |W|, {name}: " + ", ".join(f"{t[k]:%d.%m %H:%M}" for k in picked))

    # Морле: мощность по периодам от 10 мин до 48 ч
    periods = np.geomspace(10, 48 * 60, 120)
    W = morlet_cwt(np.pad(signal, PAD, mode="symmetric"), periods)[:, PAD:-PAD]
    power = np.abs(W) ** 2
    coi = np.minimum(np.arange(len(signal)) + 1, len(signal) - np.arange(len(signal))) * np.sqrt(2) * 4 * np.pi / (6 + np.sqrt(38))
    gws = power.mean(axis=1)
    i_max = np.argmax(gws[periods < 30 * 60])
    print(f"Глобальный спектр Морле: максимум среди периодов < 30 ч при {periods[i_max] / 60:.1f} ч")
    for p in (60, 6 * 60, 12 * 60, 24 * 60):
        k = np.argmin(np.abs(periods - p))
        print(f"  мощность на периоде {p / 60:4.0f} ч: {gws[k]:.3e}")

    # Ключевые события
    for lab, a, b in [("GLE 11.05", "2024-05-11 01:00", "2024-05-11 05:00"), ("сбой 13.05", "2024-05-13 20:40", "2024-05-13 20:55")]:
        seg = s[a:b]
        print(f"{lab}: max {seg.max():.0f} в {seg.idxmax():%H:%M}, min {seg.min():.0f} в {seg.idxmin():%H:%M}")
    pre = s["2024-05-10 12:00":"2024-05-10 16:30"].mean()
    low = s["2024-05-11 00:00":"2024-05-12 23:59"].resample("h").mean().min()
    print(f"Форбуш-понижение: до {pre:.0f}, минимум часовых средних {low:.0f}, амплитуда {(pre - low) / pre * 100:.1f} %")

    plots(t, signal, image, scales, fc, periods, power, coi, gws, s)


def plots(t, signal, image, scales, fc, periods, power, coi, gws, s):
    loc = mdates.HourLocator(byhour=[0, 8, 16])
    fmt = mdates.DateFormatter("%d.%m\n%H:%M")

    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.plot(t, signal, lw=0.5, color="0.5", label="Минутные значения")
    ax.plot(s.resample("h").mean(), lw=1.8, color="black", label="Среднечасовые")
    ax.set_ylabel("Скорость счёта, имп./мин")
    ax.set_title("SOPO, 9–14 мая 2024, данные с поправкой на давление")
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlim(t[0], t[-1])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    for when, txt, dx, y in [("2024-05-10 17:00", "начало форбуш-\nпонижения", -20, 12600),
                             ("2024-05-11 02:30", "GLE 74", 8, 16500), ("2024-05-13 20:48", "сбой\n(2 мин)", 5, 10500)]:
        w = pd.Timestamp(when)
        ax.annotate(txt, xy=(w, s[w]), xytext=(w + pd.Timedelta(hours=dx), y),
                    fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.tight_layout()
    fig.savefig(FIG / "fig1_signal.png", dpi=200)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    axes[0].plot(t, signal, lw=0.5, color="0.4")
    axes[0].set_ylabel("имп./мин")
    axes[0].set_title("Исходный ряд и коэффициенты НВП (вейвлет coif1, код из задания)")
    axes[0].grid(alpha=0.3)
    lim = np.percentile(np.abs(image), 99.5)
    im = axes[1].imshow(image, aspect="auto", cmap="jet", vmin=-lim, vmax=lim, origin="upper",
                        extent=[mdates.date2num(t[0]), mdates.date2num(t[-1]), scales[-1], scales[0]])
    axes[1].set_ylabel("Масштаб a")
    axes[1].xaxis.set_major_locator(loc)
    axes[1].xaxis.set_major_formatter(fmt)
    sec = axes[1].secondary_yaxis("right", functions=(lambda a: a / fc / 60, lambda h: h * fc * 60))
    sec.set_ylabel("Период, ч")
    fig.colorbar(im, ax=list(axes), pad=0.07, label="W(a, b)")
    axes[0].tick_params(labelbottom=True)
    fig.savefig(FIG / "fig2_cwt_coif1.png", dpi=200, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [4, 1]}, sharey=True)
    ph = periods / 60
    pw = np.log10(power + 1)
    m = axes[0].pcolormesh(mdates.date2num(t), ph, pw, shading="auto", cmap="viridis",
                           vmin=np.percentile(pw, 5), vmax=np.percentile(pw, 99.8))
    axes[0].plot(mdates.date2num(t), np.clip(coi / 60, ph[0], ph[-1]), color="white", ls="--", lw=1)
    axes[0].set_yscale("log")
    axes[0].set_ylim(ph[-1], ph[0])
    axes[0].set_ylabel("Период, ч")
    axes[0].set_yticks([0.25, 0.5, 1, 2, 4, 8, 16, 32])
    axes[0].set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32"])
    axes[0].set_title("Скалограмма Морле: log10 |W|²; пунктир — конус влияния краёв")
    axes[0].xaxis.set_major_locator(loc)
    axes[0].xaxis.set_major_formatter(fmt)
    fig.colorbar(m, ax=axes[0], pad=0.01)
    axes[1].plot(gws, ph, color="black")
    axes[1].set_xscale("log")
    axes[1].set_title("Глобальный спектр")
    axes[1].set_xlabel("средняя |W|²")
    axes[1].grid(alpha=0.3, which="both")
    for p in (1, 6, 12, 24):
        axes[1].axhline(p, color="tab:red", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_morlet.png", dpi=200)

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), gridspec_kw={"height_ratios": [1, 1.4]})
    for col, (a, b, title) in enumerate([("2024-05-11 00:00", "2024-05-11 06:00", "GLE 74, 11 мая 00–06 UT"),
                                         ("2024-05-13 19:00", "2024-05-13 22:30", "Сбой 13 мая 20:48–20:49 UT")]):
        sl = (t >= pd.Timestamp(a)) & (t <= pd.Timestamp(b))
        axes[0, col].plot(t[sl], signal[sl], lw=0.8, color="0.3")
        axes[0, col].set_title(title)
        axes[0, col].grid(alpha=0.3)
        axes[0, col].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        keep = scales <= 300
        sub = image[keep][:, sl]
        lim = np.percentile(np.abs(sub), 99.5)
        axes[1, col].imshow(sub, aspect="auto", cmap="jet", vmin=-lim, vmax=lim,
                            extent=[mdates.date2num(t[sl][0]), mdates.date2num(t[sl][-1]), scales[keep][-1], scales[0]])
        axes[1, col].set_ylabel("Масштаб a")
        axes[1, col].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(FIG / "fig4_local_events.png", dpi=200)


if __name__ == "__main__":
    main()
