import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    from collections.abc import Callable

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    from numpy.typing import NDArray
    from scipy import signal

    type RealArray = NDArray[np.float64]
    type BoolArray = NDArray[np.bool_]
    type ComplexArray = NDArray[np.complex128]
    type Metrics = tuple[float, float]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Министерство науки и высшего образования Российской Федерации**

    Федеральное государственное бюджетное образовательное учреждение высшего образования
    «Ижевский государственный технический университет имени М.Т. Калашникова»<br>
    Факультет «Математика и естественные науки»<br>
    Кафедра «Прикладная математика и информационные технологии»

    # Лабораторная работа № 3

    **Основы цифровой обработки сигналов**<br>
    Сравнение линейной (Винер) и нелинейной (медианной) фильтрации
    для подавления шума в сигналах

    **Вариант 7, группа заданий Б**<br>
    Выполнил М. А. Панин, студент группы Б23-183-1<br>
    Проверил К. И. Дизендорф, канд. физ.-мат. наук, доцент

    Ижевск, 2026

    ## Цель работы

    На практическом примере сравнить эффективность разных подходов к фильтрации
    в зависимости от типа шума.

    ## Постановка задачи

    Сформируем эталон и два зашумлённых сигнала, применим фильтр Винера,
    скользящую медиану и КИХ-ФНЧ. Сравним MSE, SNR, форму фронтов и спектры.
    Проверим влияние длины медианного окна и неточности оценки СПМ шума,
    повторим эксперимент на десяти независимых реализациях и сравним среднюю MSE
    линейных фильтров с теорией. Обсудим ограничения методов.

    Для $e[n]=\hat s[n]-s[n]$ используем определения из общих сведений задания

    $$\mathrm{MSE}=\frac{1}{N_s}\sum_{n=0}^{N_s-1}e[n]^2,\qquad
      \mathrm{SNR}=10\log_{10}\frac{\operatorname{Var}(s)}{\operatorname{Var}(e)}\;\mathrm{дБ}.$$

    Дисперсии считаются с делителем $N_s$. MSE также включает квадрат среднего ошибки.

    ## Параметры варианта

    Кусочно-постоянный эталон с параметрами `"K"="5"`,
    `"A_k"="[1.0, -0.5, 0.5, -1.0, 0.0]"`. Частота дискретизации 1000 Гц,
    длительность 1 с. СКО белого гауссовского шума составляет 0,1 пиковой амплитуды
    эталона. Импульсные замены имеют вероятность 0,05 и диапазон $[-5,5]$.
    Длина медианного окна $L=5$. КИХ-ФНЧ имеет порядок $N=31$ и прямоугольное окно.
    Порядок винеровского приближения $M=8$, исходная поправка СПМ шума 0%.
    """)
    return


@app.cell(hide_code=True)
def _(
    duration: float,
    fir_cutoff: float,
    fir_order: int,
    impulse_amplitude: float,
    impulse_probability: float,
    levels: RealArray,
    median_window: int,
    psd_error: float,
    sample_count: int,
    sampling_rate: int,
    seed: int,
    sigma_relative: float,
    wiener_order: int,
):
    _parameters: dict[str, str] = {
        "Длительность и частота дискретизации": f"{duration:g} с, {sampling_rate} Гц",
        "Число отсчётов": str(sample_count),
        "Число ступеней и уровни": f"{levels.size}, {levels.tolist()}",
        "Белый гауссовский шум": f"СКО {sigma_relative:g} пиковой амплитуды",
        "Импульсные замены": f"p = {impulse_probability:g}, ±{impulse_amplitude:g}",
        "Медиана": f"L = {median_window}",
        "Прямоугольный КИХ-ФНЧ": f"N = {fir_order}, срез {fir_cutoff:g} Гц",
        "Винер": f"M = {wiener_order}, поправка СПМ {psd_error:.0%}",
        "Начальное состояние генератора": str(seed),
    }
    pd.Series(_parameters, name="Значение").rename_axis("Параметр").to_frame()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 1

    Сформировать кусочно-постоянный эталон и две зашумлённые реализации.
    Показать первые 200 отсчётов и односторонние амплитудные спектры полных записей в дБ.
    """)
    return


@app.cell
def _():
    sampling_rate: int = 1000
    duration: float = 1.0
    levels: RealArray = np.array([1.0, -0.5, 0.5, -1.0, 0.0])
    sigma_relative: float = 0.1
    impulse_probability: float = 0.05
    impulse_amplitude: float = 5.0
    seed: int = 2026
    first_samples: slice = slice(0, 200)
    noise_types: tuple[str, str] = ("Гауссовский", "Импульсный")
    return (
        duration,
        first_samples,
        impulse_amplitude,
        impulse_probability,
        levels,
        noise_types,
        sampling_rate,
        seed,
        sigma_relative,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1.1. Эталонный сигнал

    По п. 1.1 границы ступеней имеют индексы $n_k=kN_s/K$. На интервале
    $n_k\le n<n_{k+1}$ устанавливаем $s[n]=A_k$.
    Для графика по п. 1.4 нормируем амплитуду БПФ на $N_s$ и удваиваем её
    на положительных частотах с парной отрицательной частотой.
    Постоянная составляющая и частота Найквиста входят с единичным весом.
    На графиках амплитуды ниже $10^{-5}$ отображаются на уровне −100 дБ.
    """)
    return


@app.cell
def _(
    duration: float,
    first_samples: slice,
    levels: RealArray,
    sampling_rate: int,
):
    def amplitude_db(samples: RealArray) -> RealArray:
        """Вычислить односторонний амплитудный спектр для графиков п. 1.4.

        Args:
            samples: Равномерно дискретизированная вещественная запись.

        Returns:
            Амплитуды от нуля до последнего бина rFFT в децибелах.
        """
        amplitude: RealArray = np.abs(np.fft.rfft(samples)) / samples.size
        paired_bins: slice = slice(1, -1 if samples.size % 2 == 0 else None)
        amplitude[paired_bins] *= 2
        result: RealArray = 20 * np.log10(np.maximum(amplitude, 1e-5))
        return result

    def quality(estimate: RealArray, target: RealArray) -> Metrics:
        """Рассчитать MSE и SNR по определениям из общих сведений задания.

        Args:
            estimate: Исследуемая запись, совпадающая с эталоном по длине.
            target: Эталонная запись.

        Returns:
            MSE и SNR в дБ. При нулевой дисперсии ошибки SNR равна +∞.
        """
        error: RealArray = estimate - target
        mse: float = float(np.mean(error**2))
        error_variance: float = float(np.var(error))
        snr: float = (
            float(10 * np.log10(np.var(target) / error_variance))
            if error_variance > 0
            else float("inf")
        )
        return mse, snr

    sample_count: int = int(sampling_rate * duration)
    plateau_length: int = sample_count // levels.size
    time: RealArray = np.arange(sample_count) / sampling_rate
    reference: RealArray = np.repeat(levels, plateau_length)
    frequency: RealArray = np.fft.rfftfreq(sample_count, d=1 / sampling_rate)

    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(1, 2, figsize=(11, 3.1), layout="constrained")
    _axes[0].step(time, reference, where="post", color="black", label="Вся запись")
    _axes[0].plot(time[first_samples], reference[first_samples], label="Первые 200")
    _axes[0].set(xlabel="Время, с", ylabel="Амплитуда", title="Эталон")
    _axes[0].legend()
    _axes[1].plot(frequency, amplitude_db(reference))
    _axes[1].set(xlabel="Частота, Гц", ylabel="Амплитуда, дБ", title="Спектр эталона")
    plt.close(_figure)
    mo.as_html(_figure)
    return (
        amplitude_db,
        frequency,
        plateau_length,
        quality,
        reference,
        sample_count,
        time,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Каждый уровень занимает 200 отсчётов. Фронты расположены на 0,2, 0,4, 0,6
    и 0,8 с. Среднее по пяти уровням равно нулю. Высокочастотные составляющие
    возникают из-за скачков между ступенями.

    ## 1.2. Белый гауссовский шум

    По п. 1.2 складываем эталон и независимые $v[n]\sim\mathcal N(0,\sigma^2)$.
    Абсолютное СКО равно $\sigma=0{,}1\max_n|s[n]|$.
    """)
    return


@app.cell
def _(
    first_samples: slice,
    quality,
    reference: RealArray,
    sample_count: int,
    seed: int,
    sigma_relative: float,
    time: RealArray,
):
    _primary_seed: np.random.SeedSequence = np.random.SeedSequence(seed, spawn_key=(0,))
    _gaussian_seed: np.random.SeedSequence
    impulse_seed: np.random.SeedSequence
    _gaussian_seed, impulse_seed = _primary_seed.spawn(2)
    _rng: np.random.Generator = np.random.default_rng(_gaussian_seed)
    sigma_absolute: float = sigma_relative * float(np.max(np.abs(reference)))
    _noise: RealArray = _rng.normal(0.0, sigma_absolute, sample_count)
    gaussian_input: RealArray = reference + _noise

    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 2.8), layout="constrained")
    _axis.plot(time[first_samples], gaussian_input[first_samples], label="С шумом")
    _axis.plot(
        time[first_samples], reference[first_samples], color="black", label="Эталон"
    )
    _axis.set(xlabel="Время, с", ylabel="Амплитуда", title="Белый гауссовский шум")
    _axis.legend()
    plt.close(_figure)
    mo.vstack(
        [
            _figure,
            mo.md(
                f"Выборочное СКО шума **{np.std(_noise):.4f}**. "
                f"Входное SNR **{quality(gaussian_input, reference)[1]:.2f} дБ**."
            ),
        ]
    )
    return gaussian_input, impulse_seed, sigma_absolute


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Гауссовский шум создаёт колебания вокруг уровня плато по всей записи.

    ## 1.3. Импульсные замены

    По п. 1.3 каждый отсчёт с вероятностью $p$ заменяем независимым значением
    из равномерного распределения на $[-5,5]$.
    """)
    return


@app.cell
def _(
    first_samples: slice,
    impulse_amplitude: float,
    impulse_probability: float,
    impulse_seed: np.random.SeedSequence,
    quality,
    reference: RealArray,
    sample_count: int,
    time: RealArray,
):
    _rng: np.random.Generator = np.random.default_rng(impulse_seed)
    _mask: BoolArray = _rng.random(sample_count) < impulse_probability
    _replacement_count: int = int(np.count_nonzero(_mask))
    impulse_input: RealArray = reference.copy()
    impulse_input[_mask] = _rng.uniform(
        -impulse_amplitude, impulse_amplitude, _replacement_count
    )

    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 2.8), layout="constrained")
    _axis.plot(time[first_samples], impulse_input[first_samples], label="С заменами")
    _axis.plot(
        time[first_samples], reference[first_samples], color="black", label="Эталон"
    )
    _axis.set(xlabel="Время, с", ylabel="Амплитуда", title="Импульсный шум")
    _axis.legend()
    plt.close(_figure)
    mo.vstack(
        [
            _figure,
            mo.md(
                f"Заменено **{_replacement_count}** отсчёта. "
                f"Ожидаемое число замен **{sample_count * impulse_probability:.0f}**. "
                f"Входное SNR **{quality(impulse_input, reference)[1]:.2f} дБ**."
            ),
        ]
    )
    return (impulse_input,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    Образовались отдельные выбросы, по амплитуде превосходящие ступени эталона.

    ## 1.4. Сравнение входных сигналов

    Слева показаны первые 200 отсчётов, справа — спектры полных записей.
    """)
    return


@app.cell
def _(
    amplitude_db,
    first_samples: slice,
    frequency: RealArray,
    gaussian_input: RealArray,
    impulse_input: RealArray,
    noise_types: tuple[str, str],
    reference: RealArray,
    time: RealArray,
):
    inputs: dict[str, RealArray] = dict(
        zip(noise_types, (gaussian_input, impulse_input), strict=True)
    )
    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(
        3, 2, figsize=(11, 7), sharex="col", sharey="col", layout="constrained"
    )
    _label: str
    _samples: RealArray
    _time_axis: Axes
    _spectrum_axis: Axes
    for (_label, _samples), (_time_axis, _spectrum_axis) in zip(
        {"Эталон": reference, **inputs}.items(), _axes, strict=True
    ):
        _time_axis.plot(time[first_samples], _samples[first_samples])
        _time_axis.set(ylabel="Амплитуда", title=_label)
        _spectrum_axis.plot(frequency, amplitude_db(_samples))
        _spectrum_axis.set(ylabel="Амплитуда, дБ", title=f"{_label} · спектр")
    _axes[-1, 0].set_xlabel("Время, с")
    _axes[-1, 1].set_xlabel("Частота, Гц")
    plt.close(_figure)
    mo.as_html(_figure)
    return (inputs,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    Оба шума заполняют спектральные провалы эталона. У импульсной реализации
    спектральный фон выше, хотя во времени помехи сосредоточены в отдельных отсчётах.

    # Задание 2

    Реализовать частотный фильтр Винера, скользящую медиану и оконный КИХ-ФНЧ.
    Сравнить выходы и частотные характеристики в дБ.
    """)
    return


@app.cell
def _():
    median_window: int = 5
    fir_order: int = 31
    fir_window: str = "boxcar"
    fir_cutoff: float = 30.0
    wiener_order: int = 8
    psd_error: float = 0.0
    welch_length: int = 200
    welch_overlap: int = 100
    front_view: slice = slice(170, 435)
    probe_step_hz: int = 2
    probe_phase_count: int = 4
    return (
        fir_cutoff,
        fir_order,
        fir_window,
        front_view,
        median_window,
        probe_phase_count,
        probe_step_hz,
        psd_error,
        welch_length,
        welch_overlap,
        wiener_order,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2.1. Фильтр Винера

    По п. 2.1 оценим односторонние СПМ методом Уэлча с окном Ханна из 200 отсчётов
    и перекрытием 100 отсчётов. Используем сетку БПФ полной записи и сохраняем
    средние сегментов, поскольку они содержат информацию об уровнях ступеней.
    Шум в эксперименте доступен как остаток $v=x-s$.

    $$H[k]=\frac{S_{ss}[k]}{S_{ss}[k]+(1+\delta)S_{vv}[k]},\qquad
      \hat s=\operatorname{irfft}(H\cdot\operatorname{rfft}(x)).$$

    Для заданного $M=8$ дополнительно проверим приближение из девяти коэффициентов,
    оставив лаги $-4,\ldots,4$ импульсной характеристики. Основные сравнения
    используют частотные веса на всей сетке по п. 2.1.
    """)
    return


@app.cell
def _(
    frequency: RealArray,
    front_view: slice,
    inputs: dict[str, RealArray],
    psd_error: float,
    quality,
    reference: RealArray,
    sample_count: int,
    sampling_rate: int,
    time: RealArray,
    welch_length: int,
    welch_overlap: int,
    wiener_order: int,
):
    def wiener_gain(
        clean_psd: RealArray, noise_psd: RealArray, delta: float
    ) -> RealArray:
        """Вычислить спектральные веса Винера по п. 2.1.

        Args:
            clean_psd: Односторонняя СПМ эталона.
            noise_psd: Односторонняя СПМ шума на той же сетке.
            delta: Относительное изменение оценки СПМ шума.

        Returns:
            Вещественные веса частотных бинов.
        """
        gain: RealArray = clean_psd / (clean_psd + (1 + delta) * noise_psd)
        return gain

    def apply_wiener(samples: RealArray, gain: RealArray) -> RealArray:
        """Умножить БПФ записи на веса и выполнить ОБПФ по п. 2.1.

        Args:
            samples: Зашумлённая запись или её математическое ожидание.
            gain: Вещественные веса односторонних частотных бинов.

        Returns:
            Вещественный выход исходной длины.
        """
        result: RealArray = np.fft.irfft(gain * np.fft.rfft(samples), n=samples.size)
        return result

    _psd_inputs: RealArray = np.stack(
        [reference, *(x - reference for x in inputs.values())]
    )
    _densities: RealArray = signal.welch(
        _psd_inputs,
        fs=sampling_rate,
        window="hann",
        nperseg=welch_length,
        noverlap=welch_overlap,
        nfft=sample_count,
        detrend=False,
        scaling="density",
    )[1]
    reference_psd: RealArray = _densities[0]
    noise_psds: dict[str, RealArray] = dict(zip(inputs, _densities[1:], strict=True))
    wiener_gains: dict[str, RealArray] = {
        noise: wiener_gain(reference_psd, density, psd_error)
        for noise, density in noise_psds.items()
    }
    wiener_outputs: dict[str, RealArray] = {
        noise: apply_wiener(samples, wiener_gains[noise])
        for noise, samples in inputs.items()
    }
    _indices: NDArray[np.intp] = np.arange(sample_count, dtype=np.intp)
    _retained_lags: BoolArray = (
        np.minimum(_indices, sample_count - _indices) <= wiener_order // 2
    )
    _finite_gains: dict[str, RealArray] = {
        noise: np.fft.rfft(np.fft.irfft(gain, n=sample_count) * _retained_lags).real
        for noise, gain in wiener_gains.items()
    }
    _comparison: pd.DataFrame = pd.DataFrame(
        [
            {
                "Шум": noise,
                "MSE · частотный Винер": quality(wiener_outputs[noise], reference)[0],
                f"MSE · приближение M={wiener_order}": quality(
                    apply_wiener(samples, _finite_gains[noise]), reference
                )[0],
            }
            for noise, samples in inputs.items()
        ]
    ).round(6)

    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    _noise: str
    _gain: RealArray
    for _noise, _gain in wiener_gains.items():
        _axes[0].plot(frequency, 20 * np.log10(np.maximum(_gain, 1e-5)), label=_noise)
    _axes[0].set(xlabel="Частота, Гц", ylabel="Усиление, дБ", title="АЧХ Винера")
    _axes[0].legend()
    _axes[1].step(
        time[front_view],
        reference[front_view],
        where="post",
        color="black",
        label="Эталон",
    )
    _samples: RealArray
    for _noise, _samples in wiener_outputs.items():
        _axes[1].plot(time[front_view], _samples[front_view], label=_noise)
    _axes[1].set(xlabel="Время, с", ylabel="Амплитуда", title="Выходы Винера у фронтов")
    _axes[1].legend()
    plt.close(_figure)
    mo.vstack([_figure, _comparison])
    return (
        apply_wiener,
        noise_psds,
        reference_psd,
        wiener_gain,
        wiener_gains,
        wiener_outputs,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Веса близки к единице там, где СПМ эталона преобладает. Для импульсного
    шума подавление заметно сильнее. Ограничение девятью коэффициентами повышает
    ошибку. Применение БПФ соответствует круговой свёртке, поэтому граница
    между последним и первым отсчётами может создавать переходный процесс.

    ## 2.2. Скользящая медиана

    По п. 2.2 берём медиану $L$ отсчётов в симметричном окне. За границами
    записи повторяем крайние значения. При $L=1$ метод возвращает вход.
    """)
    return


@app.cell
def _(
    front_view: slice,
    inputs: dict[str, RealArray],
    median_window: int,
    reference: RealArray,
    time: RealArray,
):
    def median_filter(samples: RealArray, width: int) -> RealArray:
        """Выполнить скользящую медианную фильтрацию по п. 2.2.

        Args:
            samples: Вещественная запись.
            width: Положительная нечётная длина окна.

        Returns:
            Медианы окон после продолжения записи крайними значениями.
        """
        radius: int = width // 2
        padded: RealArray = np.pad(samples, radius, mode="edge")
        windows: RealArray = np.lib.stride_tricks.sliding_window_view(padded, width)
        medians: RealArray = np.median(windows, axis=-1)
        return medians

    median_outputs: dict[str, RealArray] = {
        noise: median_filter(samples, median_window)
        for noise, samples in inputs.items()
    }
    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 2.8), layout="constrained")
    _axis.step(
        time[front_view],
        reference[front_view],
        where="post",
        color="black",
        label="Эталон",
    )
    _noise: str
    _samples: RealArray
    for _noise, _samples in median_outputs.items():
        _axis.plot(time[front_view], _samples[front_view], label=_noise)
    _axis.set(
        xlabel="Время, с",
        ylabel="Амплитуда",
        title=f"Скользящая медиана, L={median_window}",
    )
    _axis.legend()
    plt.close(_figure)
    mo.as_html(_figure)
    return median_filter, median_outputs


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    На плато медиана возвращает уровень эталона, если чистых значений в окне
    большинство. У фронта даже один выброс может сместить момент перехода.

    ## 2.3. КИХ-ФНЧ

    По п. 2.3 используем $N+1=32$ коэффициента и прямоугольное окно. Частота
    среза 30 Гц выбрана для ступенчатого сигнала, основная энергия которого
    сосредоточена на низких частотах. Причинная свёртка начинается из нулевого
    состояния. Линейная фаза даёт задержку $N/2=15{,}5$ отсчёта.
    """)
    return


@app.cell
def _(
    fir_cutoff: float,
    fir_order: int,
    fir_window: str,
    frequency: RealArray,
    front_view: slice,
    inputs: dict[str, RealArray],
    reference: RealArray,
    sampling_rate: int,
    time: RealArray,
):
    fir_taps: RealArray = signal.firwin(
        fir_order + 1, fir_cutoff, window=fir_window, fs=sampling_rate
    )
    fir_outputs: dict[str, RealArray] = {
        noise: signal.lfilter(fir_taps, [1.0], samples)
        for noise, samples in inputs.items()
    }
    fir_response: ComplexArray = signal.freqz(
        fir_taps, worN=frequency, fs=sampling_rate
    )[1]
    fir_delay: float = fir_order / 2

    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    _axes[0].plot(frequency, 20 * np.log10(np.maximum(np.abs(fir_response), 1e-5)))
    _axes[0].set(xlabel="Частота, Гц", ylabel="Усиление, дБ", title="АЧХ КИХ-ФНЧ")
    _axes[1].step(
        time[front_view],
        reference[front_view],
        where="post",
        color="black",
        label="Эталон",
    )
    _noise: str
    _samples: RealArray
    for _noise, _samples in fir_outputs.items():
        _axes[1].plot(time[front_view], _samples[front_view], label=_noise)
    _axes[1].set(xlabel="Время, с", ylabel="Амплитуда", title="Причинный выход КИХ-ФНЧ")
    _axes[1].legend()
    plt.close(_figure)
    mo.as_html(_figure)
    return fir_delay, fir_outputs, fir_response, fir_taps


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    КИХ-ФНЧ сглаживает колебания и фронты. Прямоугольное окно даёт боковые
    лепестки в полосе подавления, а задержка сдвигает фронты относительно эталона.

    ## 2.4. Частотные характеристики

    Для линейных фильтров строим $20\log_{10}|H|$. Скользящая медиана
    нелинейна. Для неё измерим амплитуду основной гармоники на выходе при
    единичной синусоиде на входе и усредним результат по четырём начальным фазам.
    Синусоиды содержат целое число периодов, границы продолжаем периодически.
    """)
    return


@app.cell
def _(
    fir_response: ComplexArray,
    frequency: RealArray,
    median_window: int,
    probe_phase_count: int,
    probe_step_hz: int,
    sample_count: int,
    sampling_rate: int,
    time: RealArray,
    wiener_gains: dict[str, RealArray],
):
    _probe_bins: NDArray[np.intp] = np.arange(
        1, frequency.size - 1, probe_step_hz, dtype=np.intp
    )
    _probe_hz: RealArray = frequency[_probe_bins]
    _phases: RealArray = np.arange(probe_phase_count) * np.pi / probe_phase_count
    _radius: int = median_window // 2
    _probe_gain: RealArray = np.empty(_probe_hz.size)
    for _index in range(_probe_bins.size):
        _bin: int = int(_probe_bins[_index])
        _waves: RealArray = np.sin(
            2 * np.pi * frequency[_bin] * time + _phases[:, None]
        )
        _padded: RealArray = np.pad(_waves, ((0, 0), (_radius, _radius)), mode="wrap")
        _windows: RealArray = np.lib.stride_tricks.sliding_window_view(
            _padded, median_window, axis=-1
        )
        _filtered: RealArray = np.median(_windows, axis=-1)
        _spectrum: ComplexArray = np.fft.rfft(_filtered, axis=-1)
        _probe_gain[_index] = 2 * np.abs(_spectrum[:, _bin]).mean() / sample_count

    response_figure: Figure
    _axis: Axes
    response_figure, _axis = plt.subplots(figsize=(10, 3.5), layout="constrained")
    _noise: str
    _gain: RealArray
    for _noise, _gain in wiener_gains.items():
        _axis.plot(
            frequency,
            20 * np.log10(np.maximum(_gain, 1e-5)),
            label=f"Винер · {_noise.lower()}",
        )
    _axis.plot(
        frequency,
        20 * np.log10(np.maximum(np.abs(fir_response), 1e-5)),
        label="КИХ-ФНЧ",
    )
    _axis.plot(
        _probe_hz,
        20 * np.log10(np.maximum(_probe_gain, 1e-5)),
        "--",
        label="Медиана · основная гармоника",
    )
    _axis.set(
        xlabel="Частота, Гц",
        ylabel="Усиление, дБ",
        title="Частотные характеристики",
        xlim=(0, sampling_rate / 2),
        ylim=(-100, 5),
    )
    _axis.legend()
    _axis.grid(alpha=0.25)
    plt.close(response_figure)
    mo.as_html(response_figure)
    return (response_figure,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    Винер и КИХ-ФНЧ пропускают преимущественно низкочастотные составляющие.
    На частотах спектральных провалов эталона веса Винера малы. Кривая
    медианного теста немонотонна: отдельная высокочастотная гармоника может
    пройти медиану даже при хорошем подавлении одиночных выбросов.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 3

    Вычислить MSE и SNR для трёх фильтров при обоих шумах. Сравнить формы
    сигналов при импульсном шуме, построить спектры до и после фильтрации
    и свести метрики в таблицу.

    ### 3.1. Метрики

    Для ошибки $e[n]=\hat{s}[n]-s[n]$ используем определения из задания:

    $$\operatorname{MSE}=\frac{1}{N_s}\sum_{n=0}^{N_s-1}e^2[n],\qquad
    \operatorname{SNR}=10\log_{10}
    \frac{\operatorname{Var}(s)}{\operatorname{Var}(e)}\quad\text{дБ}.$$

    Дисперсии вычисляем с делителем $N_s$. Метрики рассчитаны по всем
    отсчётам, в том числе по начальному переходному процессу КИХ-ФНЧ.
    """)
    return


@app.cell
def _(
    fir_outputs: dict[str, RealArray],
    inputs: dict[str, RealArray],
    median_outputs: dict[str, RealArray],
    noise_types: tuple[str, str],
    quality,
    reference: RealArray,
    wiener_outputs: dict[str, RealArray],
):
    filter_outputs: dict[str, dict[str, RealArray]] = {
        "Винер": wiener_outputs,
        "Медиана": median_outputs,
        "КИХ-ФНЧ": fir_outputs,
    }
    _all_outputs: dict[str, dict[str, RealArray]] = {
        "Без фильтра": inputs,
        **filter_outputs,
    }
    primary_metrics: dict[tuple[str, str], Metrics] = {
        (noise_type, filter_name): quality(outputs[noise_type], reference)
        for noise_type in noise_types
        for filter_name, outputs in _all_outputs.items()
    }
    return filter_outputs, primary_metrics


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.2. Импульсный шум и восстановление фронтов

    Сравним эталон, вход и три выхода на интервале с двумя фронтами.
    Для медианы отдельно подсчитаем ошибочные отсчёты у фронтов и на
    плато. Окрестность фронта включает по $\lfloor L/2\rfloor$ отсчётов
    с каждой стороны.
    """)
    return


@app.cell
def _(
    filter_outputs: dict[str, dict[str, RealArray]],
    front_view: slice,
    inputs: dict[str, RealArray],
    median_outputs: dict[str, RealArray],
    median_window: int,
    noise_types: tuple[str, str],
    plateau_length: int,
    reference: RealArray,
    sample_count: int,
    time: RealArray,
):
    _impulse_name: str = noise_types[1]
    _series: dict[str, RealArray] = {
        "Эталон": reference,
        "Импульсный шум": inputs[_impulse_name],
        **{name: outputs[_impulse_name] for name, outputs in filter_outputs.items()},
    }

    _figure: Figure
    _figure, _axes = plt.subplots(
        len(_series), 1, figsize=(9, 8), sharex=True, sharey=True, layout="constrained"
    )
    _axis: Axes
    for _axis, (_name, _samples) in zip(_axes, _series.items(), strict=True):
        _axis.step(
            time[front_view],
            reference[front_view],
            where="post",
            color="black",
            alpha=0.5,
        )
        _axis.step(time[front_view], _samples[front_view], where="post", label=_name)
        _axis.set_ylabel("Амплитуда")
        _axis.legend(loc="upper right")
    _axes[-1].set_xlabel("Время, с")
    plt.close(_figure)

    _front_mask: BoolArray = np.zeros(sample_count, dtype=bool)
    _radius: int = median_window // 2
    for _front in range(plateau_length, sample_count, plateau_length):
        _front_mask[_front - _radius : _front + _radius] = True
    _residual: RealArray = median_outputs[_impulse_name] - reference
    _front_errors: int = int(np.count_nonzero(_residual[_front_mask]))
    _plateau_errors: int = int(np.count_nonzero(_residual[~_front_mask]))
    mo.vstack(
        [
            _figure,
            mo.md(
                f"Число ошибочных отсчётов после медианной фильтрации "
                f"у фронтов — {_front_errors}, вне фронтов — {_plateau_errors}. "
                "У Винера и КИХ-ФНЧ следы выбросов распределены по нескольким "
                "отсчётам, а переходы между уровнями сглажены."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3. Амплитудные спектры

    Для каждого фильтра и типа шума сравним односторонние амплитудные
    спектры эталона, входа и выхода в децибелах на общей шкале.
    """)
    return


@app.cell
def _(
    amplitude_db,
    filter_outputs: dict[str, dict[str, RealArray]],
    frequency: RealArray,
    inputs: dict[str, RealArray],
    noise_types: tuple[str, str],
    reference: RealArray,
):
    filter_spectra_figure: Figure
    filter_spectra_figure, _axes = plt.subplots(
        2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained"
    )
    _reference_spectrum: RealArray = amplitude_db(reference)
    _axis: Axes
    for _row, _noise_type in enumerate(noise_types):
        _input_spectrum: RealArray = amplitude_db(inputs[_noise_type])
        for _column, (_filter_name, _outputs) in enumerate(filter_outputs.items()):
            _axis = _axes[_row, _column]
            _axis.plot(frequency, _input_spectrum, alpha=0.5, label="Вход")
            _axis.plot(frequency, amplitude_db(_outputs[_noise_type]), label="Выход")
            _axis.plot(
                frequency,
                _reference_spectrum,
                color="black",
                alpha=0.55,
                label="Эталон",
            )
            _axis.set_title(f"{_filter_name}, {_noise_type.lower()} шум")
    _axes[0, 0].legend()
    for _axis in _axes[:, 0]:
        _axis.set_ylabel("Амплитуда, дБ")
    for _axis in _axes[-1]:
        _axis.set_xlabel("Частота, Гц")
    plt.close(filter_spectra_figure)
    mo.vstack(
        [
            filter_spectra_figure,
            mo.md(
                "У Винера и КИХ-ФНЧ снизился высокочастотный фон. "
                "У КИХ-ФНЧ заметны боковые лепестки. После медианной "
                "фильтрации импульсной записи спектр приблизился к эталонному "
                "по всей полосе."
            ),
        ]
    )
    return (filter_spectra_figure,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.4. Сводная таблица

    Строка «Без фильтра» показывает качество зашумлённого входа. Для КИХ-ФНЧ
    дополнительно проверим влияние задержки $N/2$. Совместим выход и эталон
    с помощью линейной интерполяции и пересчитаем MSE на общей части записи.
    """)
    return


@app.cell
def _(
    filter_outputs: dict[str, dict[str, RealArray]],
    noise_types: tuple[str, str],
    primary_metrics: dict[tuple[str, str], Metrics],
):
    _filter_names: tuple[str, ...] = ("Без фильтра", *filter_outputs)
    _columns: pd.MultiIndex = pd.MultiIndex.from_product(
        [noise_types, ("MSE", "SNR, дБ")], names=["Шум", "Метрика"]
    )
    _summary: pd.DataFrame = pd.DataFrame(
        [
            [
                value
                for noise_type in noise_types
                for value in primary_metrics[noise_type, filter_name]
            ]
            for filter_name in _filter_names
        ],
        index=pd.Index(_filter_names, name="Фильтр"),
        columns=_columns,
    )
    _best_filters: list[tuple[float, str]] = [
        min((primary_metrics[noise_type, name][0], name) for name in filter_outputs)
        for noise_type in noise_types
    ]
    _gaussian_mse, _gaussian_filter = _best_filters[0]
    _impulse_mse, _impulse_filter = _best_filters[1]
    mo.vstack(
        [
            _summary.round(6),
            mo.md(
                f"Минимальная MSE на гауссовской записи получена фильтром "
                f"«{_gaussian_filter}» ({_gaussian_mse:.6f}), на импульсной — "
                f"фильтром «{_impulse_filter}» ({_impulse_mse:.6f})."
            ),
        ]
    )
    return


@app.cell
def _(
    fir_delay: float,
    fir_outputs: dict[str, RealArray],
    quality,
    reference: RealArray,
    sample_count: int,
):
    _indices: RealArray = np.arange(sample_count, dtype=np.float64)
    _overlap: int = sample_count - int(np.ceil(fir_delay))
    _alignment: pd.DataFrame = pd.DataFrame(
        [
            (
                noise_type,
                quality(samples[:_overlap], reference[:_overlap])[0],
                quality(
                    np.interp(_indices[:_overlap] + fir_delay, _indices, samples),
                    reference[:_overlap],
                )[0],
            )
            for noise_type, samples in fir_outputs.items()
        ],
        columns=["Шум", "MSE до сдвига", "MSE после сдвига"],
    )
    mo.vstack(
        [
            _alignment.round(6),
            mo.md(
                f"Компенсация задержки в {fir_delay:g} отсчёта уменьшила "
                "MSE КИХ-ФНЧ. Остаточная ошибка включает сглаживание фронтов "
                "и остаточный шум."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 4

    Исследовать влияние длины медианного окна при импульсном шуме и ошибки
    оценки СПМ шума в фильтре Винера при гауссовском шуме. Для каждой точки
    вычислить MSE и SNR, построить графики MSE и объяснить зависимости.
    """)
    return


@app.cell
def _():
    median_windows: tuple[int, ...] = (1, 3, 5, 7, 9, 11, 15)
    psd_errors: tuple[float, ...] = (-0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5)
    return median_windows, psd_errors


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1. Длина окна медианы

    Переберём заданные нечётные $L$. При $L=1$ каждый отсчёт равен
    собственной медиане, поэтому этот случай даёт метрики входа.
    """)
    return


@app.cell
def _(
    inputs: dict[str, RealArray],
    median_filter,
    median_windows: tuple[int, ...],
    noise_types: tuple[str, str],
    quality,
    reference: RealArray,
):
    _results: list[Metrics] = [
        quality(median_filter(inputs[noise_types[1]], width), reference)
        for width in median_windows
    ]
    _mse_values: list[float] = [result[0] for result in _results]
    _table: pd.DataFrame = pd.DataFrame(
        _results,
        index=pd.Index(median_windows, name="Длина окна L"),
        columns=["MSE", "SNR, дБ"],
    )
    _figure: Figure
    _figure, (_axis, _detail_axis) = plt.subplots(
        1, 2, figsize=(10, 3.3), layout="constrained"
    )
    _axis.plot(median_windows, _mse_values, marker="o")
    _axis.set(xlabel="Длина окна L", ylabel="MSE", title="Все значения L")
    _axis.set_xticks(median_windows)
    _detail_axis.plot(median_windows[1:], _mse_values[1:], marker="o")
    _detail_axis.set(xlabel="Длина окна L", ylabel="MSE", title="Окна от 3 отсчётов")
    _detail_axis.set_xticks(median_windows[1:])
    plt.close(_figure)

    _best_mse: float = min(_mse_values)
    _best_width: int = median_windows[_mse_values.index(_best_mse)]
    mo.vstack(
        [
            _table.round(6),
            _figure,
            mo.md(
                f"На этой записи первое окно с минимальной MSE "
                f"({_best_mse:.6f}) имеет длину {_best_width}. "
                "Широкое окно устойчивее к группам выбросов на плато. "
                "Короткая деталь может исчезнуть, если она занимает "
                "меньше половины окна."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.2. Ошибка оценки СПМ шума

    Фиксируем гауссовскую реализацию и меняем только относительную ошибку
    $\delta$ в $S_{vv,\mathrm{est}}=(1+\delta)S_{vv}$. Веса Винера
    вычисляем заново для каждой ошибки.
    """)
    return


@app.cell
def _(
    apply_wiener,
    inputs: dict[str, RealArray],
    noise_psds: dict[str, RealArray],
    noise_types: tuple[str, str],
    psd_errors: tuple[float, ...],
    quality,
    reference: RealArray,
    reference_psd: RealArray,
    wiener_gain,
):
    _gaussian_name: str = noise_types[0]
    _results: list[Metrics] = [
        quality(
            apply_wiener(
                inputs[_gaussian_name],
                wiener_gain(reference_psd, noise_psds[_gaussian_name], error),
            ),
            reference,
        )
        for error in psd_errors
    ]
    _mse_values: list[float] = [result[0] for result in _results]
    _table: pd.DataFrame = pd.DataFrame(
        _results,
        index=pd.Index(
            [f"{error:+.0%}" if error else "0%" for error in psd_errors],
            name="Ошибка СПМ",
        ),
        columns=["MSE", "SNR, дБ"],
    )
    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 3.3), layout="constrained")
    _axis.plot(psd_errors, _mse_values, marker="o")
    _axis.set(
        xlabel="Относительная ошибка СПМ шума",
        ylabel="MSE",
        title="Чувствительность фильтра Винера",
    )
    _axis.set_xticks(psd_errors)
    _axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    plt.close(_figure)

    _best_mse: float = min(_mse_values)
    _best_error: float = psd_errors[_mse_values.index(_best_mse)]
    mo.vstack(
        [
            _table.round(6),
            _figure,
            mo.md(
                "Занижение СПМ шума увеличивает веса и пропускает больше шума. "
                "Завышение уменьшает веса и сильнее сглаживает сигнал. "
                f"На проверенной сетке минимум MSE ({_best_mse:.6f}) "
                f"получен при поправке {_best_error:+.0%}. "
                "При 0% исходная оценка Уэлча используется без поправки."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 5

    Наложить графики эталона, входа и выхода каждого фильтра. Сопоставить
    спектры до и после фильтрации с частотными характеристиками из задания 2.
    """)
    return


@app.cell
def _(
    filter_outputs: dict[str, dict[str, RealArray]],
    filter_spectra_figure: Figure,
    front_view: slice,
    inputs: dict[str, RealArray],
    noise_types: tuple[str, str],
    reference: RealArray,
    response_figure: Figure,
    time: RealArray,
):
    _figure: Figure
    _figure, _axes = plt.subplots(
        2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained"
    )
    _axis: Axes
    for _row, _noise_type in enumerate(noise_types):
        for _column, (_filter_name, _outputs) in enumerate(filter_outputs.items()):
            _axis = _axes[_row, _column]
            _axis.step(
                time[front_view],
                inputs[_noise_type][front_view],
                where="post",
                color="0.60",
                alpha=0.7,
                label="Вход",
            )
            _axis.step(
                time[front_view],
                reference[front_view],
                where="post",
                color="black",
                label="Эталон",
            )
            _axis.plot(
                time[front_view], _outputs[_noise_type][front_view], label="Выход"
            )
            _axis.set_title(f"{_filter_name}, {_noise_type.lower()} шум")
    _axes[0, 0].legend()
    for _axis in _axes[:, 0]:
        _axis.set_ylabel("Амплитуда")
    for _axis in _axes[-1]:
        _axis.set_xlabel("Время, с")
    plt.close(_figure)
    mo.vstack(
        [
            _figure,
            filter_spectra_figure,
            response_figure,
            mo.md(
                "У Винера фронты сглаживаются, у КИХ-ФНЧ они также запаздывают. "
                "Медиана сохраняет резкие переходы и восстанавливает плато "
                "в импульсной записи. У линейных фильтров подавление "
                "спектральных составляющих соответствует участкам малого "
                "усиления. Для медианы показанная кривая измеряет только "
                "основную гармонику при синусоидальном входе."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 6

    Для каждого вида шума провести 10 независимых повторов на одном
    эталонном сигнале. Сравнить среднее и стандартное отклонение MSE и
    SNR, построить диаграммы распределения MSE и оценить стабильность
    фильтров.

    В каждом повторе вход общий для трёх фильтров. Веса Винера
    фиксированы по оценкам СПМ из задания 2. Для СКО используется
    выборочная оценка с делителем 9. При точном восстановлении
    SNR равна $+\infty$. Если в серии есть такие значения, средняя
    SNR равна $+\infty$, а СКО не определено. Для этой серии
    дополнительно приведены среднее и СКО по конечным значениям.
    """)
    return


@app.cell
def _():
    repeat_count: int = 10
    return (repeat_count,)


@app.cell
def _(
    apply_wiener,
    filter_outputs: dict[str, dict[str, RealArray]],
    fir_taps: RealArray,
    impulse_amplitude: float,
    impulse_probability: float,
    median_filter,
    median_window: int,
    noise_types: tuple[str, str],
    quality,
    reference: RealArray,
    repeat_count: int,
    sample_count: int,
    seed: int,
    sigma_absolute: float,
    wiener_gains: dict[str, RealArray],
):
    repeat_metrics: dict[tuple[str, str], list[Metrics]] = {
        (_noise_type, _filter_name): []
        for _noise_type in noise_types
        for _filter_name in filter_outputs
    }
    _repeat_seed: np.random.SeedSequence = np.random.SeedSequence(seed, spawn_key=(1,))
    _realization_seeds: list[np.random.SeedSequence] = _repeat_seed.spawn(repeat_count)
    _trial_seed: np.random.SeedSequence
    _noise_type: str
    _samples: RealArray
    _filter_name: str
    _estimate: RealArray
    for _trial_seed in _realization_seeds:
        _gaussian_seed: np.random.SeedSequence
        _impulse_seed: np.random.SeedSequence
        _gaussian_seed, _impulse_seed = _trial_seed.spawn(2)
        _gaussian_rng: np.random.Generator = np.random.default_rng(_gaussian_seed)
        _impulse_rng: np.random.Generator = np.random.default_rng(_impulse_seed)
        _trial_gaussian: RealArray = reference + _gaussian_rng.normal(
            0.0, sigma_absolute, sample_count
        )
        _trial_mask: BoolArray = _impulse_rng.random(sample_count) < impulse_probability
        _trial_impulse: RealArray = reference.copy()
        _trial_impulse[_trial_mask] = _impulse_rng.uniform(
            -impulse_amplitude, impulse_amplitude, int(np.count_nonzero(_trial_mask))
        )

        for _noise_type, _samples in zip(
            noise_types, (_trial_gaussian, _trial_impulse), strict=True
        ):
            _trial_outputs: dict[str, RealArray] = {
                "Винер": apply_wiener(_samples, wiener_gains[_noise_type]),
                "Медиана": median_filter(_samples, median_window),
                "КИХ-ФНЧ": signal.lfilter(fir_taps, [1.0], _samples),
            }
            for _filter_name, _estimate in _trial_outputs.items():
                repeat_metrics[_noise_type, _filter_name].append(
                    quality(_estimate, reference)
                )
    return (repeat_metrics,)


@app.cell
def _(repeat_metrics: dict[tuple[str, str], list[Metrics]]):
    repeat_summary: dict[tuple[str, str], dict[str, float]] = {}
    _summary_rows: list[dict[str, str | float | int]] = []
    _noise_type: str
    _filter_name: str
    _metrics: list[Metrics]
    for (_noise_type, _filter_name), _metrics in repeat_metrics.items():
        _values: RealArray = np.asarray(_metrics)
        _mse: RealArray = _values[:, 0]
        _snr: RealArray = _values[:, 1]
        _finite_snr: RealArray = _snr[np.isfinite(_snr)]
        _exact_count: int = int(np.count_nonzero(_mse == 0))
        _infinite_snr_count: int = int(np.count_nonzero(np.isposinf(_snr)))
        _finite_snr_mean: float = (
            float(np.mean(_finite_snr)) if _finite_snr.size else float("nan")
        )
        _finite_snr_std: float = (
            float(np.std(_finite_snr, ddof=1)) if _finite_snr.size > 1 else float("nan")
        )
        _stats: dict[str, float] = {
            "MSE_mean": float(np.mean(_mse)),
            "MSE_std": float(np.std(_mse, ddof=1)),
            "SNR_mean": float("inf") if _infinite_snr_count else _finite_snr_mean,
            "SNR_std": float("nan") if _infinite_snr_count else _finite_snr_std,
            "SNR_inf_count": float(_infinite_snr_count),
        }
        repeat_summary[_noise_type, _filter_name] = _stats
        _summary_rows.append(
            {
                "Шум": _noise_type,
                "Фильтр": _filter_name,
                "Средняя MSE": _stats["MSE_mean"],
                "СКО MSE": _stats["MSE_std"],
                "Средняя SNR, дБ": _stats["SNR_mean"],
                "СКО SNR, дБ": _stats["SNR_std"],
                "SNR = +∞": _infinite_snr_count,
                "Точных восстановлений": _exact_count,
                "Средняя конечная SNR, дБ": _finite_snr_mean,
                "СКО конечной SNR, дБ": _finite_snr_std,
            }
        )
    _summary_table: pd.DataFrame = pd.DataFrame(_summary_rows).set_index(
        ["Шум", "Фильтр"]
    )
    _summary_table.round(6)
    return (repeat_summary,)


@app.cell
def _(
    filter_outputs: dict[str, dict[str, RealArray]],
    noise_types: tuple[str, str],
    repeat_metrics: dict[tuple[str, str], list[Metrics]],
):
    _figure: plt.Figure
    _axes: np.ndarray[tuple[int, int], np.dtype[np.object_]]
    _figure, _axes = plt.subplots(2, 3, figsize=(11, 5), layout="constrained")
    _row: int
    _column: int
    _noise_type: str
    _filter_name: str
    for _row, _noise_type in enumerate(noise_types):
        for _column, _filter_name in enumerate(filter_outputs):
            _axis: plt.Axes = _axes[_row, _column]
            _values: RealArray = np.asarray(repeat_metrics[_noise_type, _filter_name])
            _mse: RealArray = _values[:, 0]
            _axis.boxplot(_mse, showfliers=False)
            _axis.scatter(
                1 + np.linspace(-0.08, 0.08, _mse.size),
                _mse,
                s=17,
                alpha=0.7,
                zorder=3,
            )
            _axis.set(
                ylabel="MSE",
                title=f"{_filter_name}, {_noise_type.lower()} шум",
                xticks=[],
                xlim=(0.8, 1.2),
            )
    plt.close(_figure)
    mo.as_html(_figure)
    return


@app.cell(hide_code=True)
def _(
    filter_outputs: dict[str, dict[str, RealArray]],
    noise_types: tuple[str, str],
    repeat_summary: dict[tuple[str, str], dict[str, float]],
):
    _noise_type: str
    _mse_stability: list[str] = []
    _snr_stability: list[str] = []
    _mse_std: float
    _best_mse_filter: str
    _snr_std: float
    _best_snr_filter: str
    for _noise_type in noise_types:
        _mse_std, _best_mse_filter = min(
            (repeat_summary[_noise_type, _filter_name]["MSE_std"], _filter_name)
            for _filter_name in filter_outputs
        )
        _snr_std, _best_snr_filter = min(
            (repeat_summary[_noise_type, _filter_name]["SNR_std"], _filter_name)
            for _filter_name in filter_outputs
            if np.isfinite(repeat_summary[_noise_type, _filter_name]["SNR_std"])
        )
        _mse_stability.append(
            f"{_noise_type.lower()} шум — {_best_mse_filter} ({_mse_std:.6f})"
        )
        _snr_stability.append(
            f"{_noise_type.lower()} шум — {_best_snr_filter} ({_snr_std:.3f} дБ)"
        )
    mo.md(
        f"По разбросу MSE лучшие результаты дали {', '.join(_mse_stability)}. "
        f"По разбросу SNR среди серий с конечным СКО лидируют "
        f"{', '.join(_snr_stability)}. "
        "Малый разброс сам по себе не означает малую среднюю ошибку."
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 7

    Рассчитать теоретическую MSE фильтра Винера и КИХ-ФНЧ,
    сопоставить её со средней экспериментальной MSE из задания 6
    и оценить относительную ошибку.

    ### 7.1. Фильтр Винера

    При стационарной модели с некоррелированными слагаемыми
    интегрируем $S_{ss}S_{vv}/(S_{ss}+S_{vv})$. Односторонние СПМ
    заданы на герц, поэтому используем сумму по частотным
    отсчётам с множителем $\Delta f=f_s/N_s$.
    Для импульсной замены это приближение, поскольку средняя
    ошибка входа при заданном эталоне равна $-ps[n]$.

    ### 7.2. КИХ-ФНЧ

    Из $\widehat S-S=(H-1)S+HV$ следует, что спектральная
    модель MSE при некоррелированных $s$ и $v$ содержит
    $|1-H|^2S_{ss}+|H|^2S_{vv}$. В п. 7.2 методички
    во втором слагаемом напечатано $|1-H|^2S_{vv}$.
    Рассчитаем оба варианта. Используем комплексный $H$,
    чтобы в сигнальном члене учитывать фазу и задержку.

    Для оценки на конкретной записи используем
    $E[(\hat s[n]-s[n])^2]=(E[\hat s[n]]-s[n])^2+
    \operatorname{Var}(\hat s[n])$.
    При гауссовском шуме среднее и дисперсия входа равны
    $s[n]$ и $\sigma^2$. При независимых импульсных заменах
    они равны $(1-p)s[n]$ и $pa^2/3+p(1-p)s[n]^2$,
    где $a$ — максимальная амплитуда замены.
    У причинного КИХ-ФНЧ дисперсии свёртываются с квадратами
    коэффициентов. Для круговой свёртки Винера усреднённая
    дисперсия на выходе равна средней дисперсии на входе,
    умноженной на сумму квадратов импульсной характеристики.

    ### 7.3. Относительная ошибка

    Для каждой модели вычисляем
    $100\,|\mathrm{MSE}_{\mathrm{эксп}}-
    \mathrm{MSE}_{\mathrm{теор}}|/\mathrm{MSE}_{\mathrm{теор}}$.
    """)
    return


@app.cell
def _(
    apply_wiener,
    fir_response: ComplexArray,
    fir_taps: RealArray,
    impulse_amplitude: float,
    impulse_probability: float,
    noise_psds: dict[str, RealArray],
    noise_types: tuple[str, str],
    reference: RealArray,
    reference_psd: RealArray,
    repeat_summary: dict[tuple[str, str], dict[str, float]],
    sample_count: int,
    sampling_rate: int,
    sigma_absolute: float,
    wiener_gains: dict[str, RealArray],
):
    _frequency_step: float = sampling_rate / sample_count
    _fir_distortion_weight: RealArray = np.abs(1 - fir_response) ** 2
    _fir_noise_weight: RealArray = np.abs(fir_response) ** 2
    _input_means: dict[str, RealArray] = {
        "Гауссовский": reference,
        "Импульсный": (1 - impulse_probability) * reference,
    }
    _input_variances: dict[str, RealArray] = {
        "Гауссовский": np.full(sample_count, sigma_absolute**2),
        "Импульсный": (
            impulse_probability * impulse_amplitude**2 / 3
            + impulse_probability * (1 - impulse_probability) * reference**2
        ),
    }
    _theory_rows: list[dict[str, str | float]] = []
    _printed_rows: list[dict[str, str | float]] = []
    _spectral_relative_errors: dict[tuple[str, str], float] = {}
    theory_relative_errors: dict[tuple[str, str], float] = {}
    _noise_type: str
    _filter_name: str
    _spectral_mse: float
    _finite_mse: float
    for _noise_type in noise_types:
        _noise_psd: RealArray = noise_psds[_noise_type]
        _input_mean: RealArray = _input_means[_noise_type]
        _input_variance: RealArray = _input_variances[_noise_type]
        _gain: RealArray = wiener_gains[_noise_type]
        _kernel: RealArray = np.fft.irfft(_gain, n=sample_count)

        _wiener_theory: float = float(
            _frequency_step
            * np.sum(reference_psd * _noise_psd / (reference_psd + _noise_psd))
        )
        _fir_signal_error: RealArray = _fir_distortion_weight * reference_psd
        _fir_theory: float = float(
            _frequency_step * np.sum(_fir_signal_error + _fir_noise_weight * _noise_psd)
        )
        _fir_printed: float = float(
            _frequency_step
            * np.sum(_fir_signal_error + _fir_distortion_weight * _noise_psd)
        )

        _wiener_mean: RealArray = apply_wiener(_input_mean, _gain)
        _wiener_finite: float = float(
            np.mean((_wiener_mean - reference) ** 2)
            + np.sum(_kernel**2) * np.mean(_input_variance)
        )
        _fir_mean: RealArray = signal.lfilter(fir_taps, [1.0], _input_mean)
        _fir_variance: RealArray = signal.lfilter(fir_taps**2, [1.0], _input_variance)
        _fir_finite: float = float(
            np.mean((_fir_mean - reference) ** 2 + _fir_variance)
        )

        for _filter_name, _spectral_mse, _finite_mse in (
            ("Винер", _wiener_theory, _wiener_finite),
            ("КИХ-ФНЧ", _fir_theory, _fir_finite),
        ):
            _key: tuple[str, str] = (_noise_type, _filter_name)
            _experiment_mse: float = repeat_summary[_key]["MSE_mean"]
            _spectral_error: float = (
                100 * abs(_experiment_mse - _spectral_mse) / _spectral_mse
            )
            _finite_error: float = (
                100 * abs(_experiment_mse - _finite_mse) / _finite_mse
            )
            _spectral_relative_errors[_key] = _spectral_error
            theory_relative_errors[_key] = _finite_error
            _theory_rows.append(
                {
                    "Шум": _noise_type,
                    "Фильтр": _filter_name,
                    "MSE эксперимента": _experiment_mse,
                    "MSE по СПМ": _spectral_mse,
                    "Ошибка модели СПМ, %": _spectral_error,
                    "MSE конечной записи": _finite_mse,
                    "Ошибка модели записи, %": _finite_error,
                }
            )

        _fir_experiment: float = repeat_summary[_noise_type, "КИХ-ФНЧ"]["MSE_mean"]
        _printed_rows.append(
            {
                "Шум": _noise_type,
                "MSE эксперимента": _fir_experiment,
                "MSE по формуле из п. 7.2": _fir_printed,
                "Относительная ошибка, %": (
                    100 * abs(_fir_experiment - _fir_printed) / _fir_printed
                ),
            }
        )

    _theory_table: pd.DataFrame = pd.DataFrame(_theory_rows).set_index(
        ["Шум", "Фильтр"]
    )
    _printed_table: pd.DataFrame = pd.DataFrame(_printed_rows).set_index("Шум")
    _best_spectral: tuple[str, str] = min(
        _spectral_relative_errors, key=_spectral_relative_errors.__getitem__
    )
    _best_finite: tuple[str, str] = min(
        theory_relative_errors, key=theory_relative_errors.__getitem__
    )
    mo.vstack(
        [
            _theory_table.round(6),
            mo.md("**КИХ-ФНЧ по напечатанной формуле п. 7.2**"),
            _printed_table.round(6),
            mo.md(
                f"Наименьшее расхождение для модели СПМ "
                f"получено у фильтра «{_best_spectral[1]}» при шуме "
                f"«{_best_spectral[0].lower()}» и составило "
                f"{_spectral_relative_errors[_best_spectral]:.2f}%. "
                f"Для модели конечной записи минимум у фильтра «{_best_finite[1]}» "
                f"при шуме «{_best_finite[0].lower()}» и равен "
                f"{theory_relative_errors[_best_finite]:.2f}%. "
                "Модель записи учитывает конкретные фронты, запуск причинного "
                "КИХ-ФНЧ и зависимость дисперсии импульсной замены от уровня ступени."
            ),
        ]
    )
    return (theory_relative_errors,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 8

    Объяснить результаты фильтрации, влияние параметров $L$, $N$, $M$ и
    неточности СПМ. Предложить способы улучшения и ответить на контрольные вопросы.

    **Фильтр Винера.** Частотное отношение использует оценки вторых моментов
    и предполагает стационарность и некоррелированность сигнала и шума.
    Для ступенчатой записи оценки Уэлча усредняют участки разного вида.
    При импульсной замене среднее ошибки зависит от уровня эталона.
    Линейная фильтрация ослабляет эти выбросы, распределяя их влияние по соседним отсчётам.

    **Медиана.** На длинном плато большинство чистых отсчётов возвращает
    исходный уровень. Сгруппированные выбросы и выбросы у фронтов могут дать
    ошибку. При независимом гауссовском шуме и постоянном полезном уровне
    среднее в окне статистически эффективнее медианы. В данном опыте на MSE
    также влияют сглаживание фронтов, круговые границы Винера и задержка КИХ.

    **Параметры.** Увеличение $L$ повышает устойчивость к одиночным заменам,
    но может удалить короткие детали. Рост $N$ при том же типе окна обычно
    сужает переходную полосу КИХ-ФНЧ и увеличивает его задержку.
    При увеличении $M$ сохраняется больше коэффициентов частотного фильтра.
    Занижение СПМ шума увеличивает веса Винера, завышение уменьшает их.

    **Улучшения.** При смешанных помехах можно сначала заменить только
    отсчёты, отмеченные робастным детектором выбросов, затем применить Винера
    с локальной оценкой СПМ. При офлайн-обработке можно отдельно компенсировать
    групповую задержку КИХ-ФНЧ и оценивать форму фронтов на общей части записей.

    ## Контрольные вопросы

    1. **Почему медиана подавляет импульсные помехи?** Крупные выбросы попадают
       на края упорядоченного окна. Пока чистые отсчёты составляют большинство,
       на плато середина ряда совпадает с исходным уровнем. При гауссовском
       шуме почти все отсчёты уже отклонены от этого уровня.
    2. **В чём ограничение фильтра Винера?** Одни частотные веса подходят для
       согласованных статистик по всей записи. При меняющейся статистике
       нужны локальные или адаптивные оценки. Для использованной формулы
       важна также некоррелированность сигнала и шума.
    3. **Как влияет размер окна?** Более широкое окно выдерживает больше
       одиночных выбросов, но может удалить деталь, занимающую меньше половины
       окна, и увеличивает окрестность влияния фронта.
    4. **Почему ошибка СПМ меняет оптимальность?** Она меняет знаменатель
       $H=S_{ss}/(S_{ss}+S_{vv})$, поэтому баланс остаточного шума и
       искажения эталона сдвигается на каждой частоте.
    5. **Где применять фильтры?** Медиану используют для одиночных выбросов
       датчиков и шума «соль и перец». Винеровская фильтрация подходит для
       восстановления в аддитивном шуме при доступных оценках СПМ.
    """)
    return


@app.cell(hide_code=True)
def _(
    repeat_metrics: dict[tuple[str, str], list[Metrics]],
    repeat_summary: dict[tuple[str, str], dict[str, float]],
    theory_relative_errors: dict[tuple[str, str], float],
):
    _gaussian_mse: float = repeat_summary["Гауссовский", "Медиана"]["MSE_mean"]
    _impulse_mse: float = repeat_summary["Импульсный", "Медиана"]["MSE_mean"]
    _impulse_metrics: list[Metrics] = repeat_metrics["Импульсный", "Медиана"]
    _exact: int = sum(mse == 0 for mse, _ in _impulse_metrics)
    _max_error: float = max(theory_relative_errors.values())
    mo.md(f"""
    ## Общие выводы

    Для ступеней варианта 7 медиана дала наименьшую среднюю MSE среди трёх
    фильтров: **{_gaussian_mse:.6f}** при белом гауссовском шуме и
    **{_impulse_mse:.6f}** при импульсном. Она точно восстановила **{_exact} из
    {len(_impulse_metrics)}** импульсных записей. Частотный Винер уменьшил ошибку
    входа при обоих шумах. В ошибку причинного КИХ-ФНЧ вошли размывание и задержка
    фронтов, а также запуск фильтра.

    Расчёт с учётом границ конечной записи согласовался с повторными
    измерениями MSE линейных фильтров в пределах **{_max_error:.2f}%**.
    """)
    return


if __name__ == "__main__":
    app.run()
