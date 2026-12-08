import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    from itertools import pairwise
    from math import inf, isfinite, sqrt
    from statistics import median
    from sys import float_info

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from scipy.stats import f

    type RealArray = NDArray[np.float64]
    type TableRow = dict[str, str | int | float]


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Лабораторная работа № 3. Ряды динамики

    Вариант 7 · Преподаватель К. В. Кетова
    """)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Задание 1

    Составить статистический ряд, включающий не менее 20 уровней. В таблице
    приведён условный месячный выпуск продукции за два года, в тыс. изделий.
    Чтобы заменить ряд, сначала задайте число месяцев, затем отредактируйте
    выпуск в таблице. При изменении числа месяцев исходные значения
    восстанавливаются, а дополнительные строки нужно заполнить.
    """)


@app.cell
def _():
    initial_levels: list[float] = [
        108.0,
        97.0,
        111.0,
        118.0,
        112.0,
        121.0,
        127.0,
        122.0,
        134.0,
        141.0,
        136.0,
        149.0,
        150.0,
        144.0,
        157.0,
        166.0,
        158.0,
        174.0,
        179.0,
        174.0,
        190.0,
        186.0,
        195.0,
        206.0,
    ]
    minimum_periods: int = 20
    return initial_levels, minimum_periods


@app.cell(hide_code=True)
def _(initial_levels: list[float], minimum_periods: int):
    period_input: mo.ui.number = mo.ui.number(
        start=minimum_periods,
        step=1,
        value=len(initial_levels),
        debounce=True,
        label="Число месяцев",
    )
    mo.as_html(period_input)
    return (period_input,)


@app.cell(hide_code=True)
def _(initial_levels: list[float], minimum_periods: int, period_input: mo.ui.number):
    _period_count: int | float | None = period_input.value
    if (
        _period_count is None
        or not isfinite(_period_count)
        or _period_count < minimum_periods
        or _period_count != int(_period_count)
    ):
        mo.stop(True, mo.md(f"Введите целое число месяцев от {minimum_periods}."))
    assert _period_count is not None

    _input_rows: list[dict[str, int | float | None]] = [
        {"Месяц": _month + 1, "Выпуск": _value}
        for _month, _value in enumerate(initial_levels[: int(_period_count)])
    ]
    _input_rows.extend(
        {"Месяц": _month + 1, "Выпуск": None}
        for _month in range(len(initial_levels), int(_period_count))
    )
    series_editor: mo.ui.data_editor = mo.ui.data_editor(
        _input_rows,
        editable_columns=["Выпуск"],
        label="Выпуск продукции, тыс. изделий",
    )
    mo.as_html(series_editor)
    return (series_editor,)


@app.cell
def _(minimum_periods: int, series_editor: mo.ui.data_editor):
    _edited_rows = series_editor.value
    if not isinstance(_edited_rows, list) or len(_edited_rows) < minimum_periods:
        mo.stop(
            True, mo.md(f"В таблице должно быть не менее {minimum_periods} уровней.")
        )
    assert isinstance(_edited_rows, list)

    _levels: list[float] = []
    _row_number: int
    for _row_number, _row in enumerate(_edited_rows, start=1):
        _raw_level: object = _row.get("Выпуск") if isinstance(_row, dict) else None
        if not isinstance(_raw_level, (str, int, float)) or isinstance(
            _raw_level, bool
        ):
            mo.stop(True, mo.md(f"Введите числовой выпуск в строке {_row_number}."))
        assert isinstance(_raw_level, (str, int, float))
        try:
            _level: float = float(str(_raw_level).replace(",", "."))
        except ValueError:
            mo.stop(True, mo.md(f"Введите числовой выпуск в строке {_row_number}."))
            raise
        if not isfinite(_level) or _level < 0:
            mo.stop(
                True, mo.md(f"В строке {_row_number} введите конечное число от нуля.")
            )
        _levels.append(_level)

    levels: RealArray = np.asarray(_levels, dtype=np.float64)
    level_scale: float = max(_levels) or 1.0
    period_count: int = len(_levels)
    months: RealArray = np.arange(1, period_count + 1, dtype=np.float64)
    return level_scale, levels, months, period_count


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 2

    Проверить наличие тренда методом серий. Обозначим уровни ниже медианы
    буквой $A$, остальные уровни буквой $B$. Серия состоит из соседних
    одинаковых букв. В методичке для числа серий $R$ используется интервал
    $\bar R \pm t \sigma_R$, где $\bar R=(n+1)/2$,
    $\sigma_R=\sqrt{(n-1)/4}$ для близких численностей типов. Выход $R$ за границы интервала говорит
    о неслучайном порядке уровней. Малое число серий характерно для тренда.
    """)


@app.cell
def _():
    runs_critical: float = 1.96
    return (runs_critical,)


@app.cell(hide_code=True)
def _(levels: RealArray, period_count: int, runs_critical: float):
    level_median: float = median(levels.tolist())
    level_types: list[str] = [
        "A" if _level < level_median else "B" for _level in levels
    ]
    _a_count: int = level_types.count("A")
    _b_count: int = period_count - _a_count
    run_count: int = 1 + sum(_left != _right for _left, _right in pairwise(level_types))
    expected_runs: float = (period_count + 1) / 2
    runs_std: float = sqrt((period_count - 1) / 4)
    runs_lower: float = expected_runs - runs_critical * runs_std
    runs_upper: float = expected_runs + runs_critical * runs_std
    if _a_count == 0:
        _runs_verdict: str = (
            "Все уровни попали в один тип. Сравнение числа серий с интервалом "
            "здесь неприменимо."
        )
        if np.all(levels == levels[0]):
            _runs_verdict += " Ряд постоянен."
    elif abs(_a_count - _b_count) > 1:
        _runs_verdict = (
            "Совпадения с медианой нарушили баланс типов. "
            "Интервал из методички здесь не даёт надёжного вывода о тренде."
        )
    elif run_count < runs_lower:
        _runs_verdict = "Серий меньше нижней границы. В ряду есть признаки тренда."
    elif run_count > runs_upper:
        _runs_verdict = (
            "Серий больше верхней границы. Знаки чередуются чаще, чем ожидается "
            "при случайном порядке."
        )
    else:
        _runs_verdict = "Число серий лежит в доверительном интервале. Тренд не выявлен."

    mo.md(f"""
    Медиана **{level_median:.3f} тыс. изделий**. Последовательность
    `{" ".join(level_types)}`. Численности типов $A$ и $B$ — {_a_count} и {_b_count}.

    Число серий **{run_count}**. Доверительный интервал
    **[{runs_lower:.3f}, {runs_upper:.3f}]**.

    {_runs_verdict}
    """)
    return level_median, run_count, runs_lower, runs_upper


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 3

    Выбрать функцию аналитического сглаживания. Сравним прямую и параболу.
    Перенесём начало отсчёта времени в середину ряда, чтобы $\sum t_i=0$.
    Для каждой модели решим нормальные уравнения $X^\mathsf{T} X a=X^\mathsf{T}y$,
    где столбцы $X$ содержат степени $t$. Из двух моделей выберем модель
    с меньшей ошибкой $S=\sqrt{\sum (y_i-\widehat y_i)^2/(n-p-1)}$ по
    методичке. Здесь $p$ — число коэффициентов модели. Перед вычислениями
    делим уровни на их максимум, затем возвращаем коэффициенты и ошибку
    в исходный масштаб.
    """)


@app.cell
def _():
    polynomial_models: tuple[tuple[str, int], ...] = (("Прямая", 2), ("Парабола", 3))
    return (polynomial_models,)


@app.cell(hide_code=True)
def _(
    level_scale: float,
    levels: RealArray,
    months: RealArray,
    period_count: int,
    polynomial_models: tuple[tuple[str, int], ...],
):
    centered_time: RealArray = months - (period_count + 1) / 2
    _scaled_levels: RealArray = levels / level_scale
    _candidates: list[tuple[str, int, RealArray, RealArray, float]] = []
    _model_rows: list[TableRow] = []

    for _name, _parameters in polynomial_models:
        _design: RealArray = np.column_stack(
            [centered_time**_power for _power in range(_parameters)]
        )
        _scaled_coefficients: RealArray = np.linalg.solve(
            _design.T @ _design, _design.T @ _scaled_levels
        )
        _scaled_fitted: RealArray = _design @ _scaled_coefficients
        _squared_error: float = float(np.sum((_scaled_levels - _scaled_fitted) ** 2))
        _model_error: float = sqrt(_squared_error / (period_count - _parameters - 1))
        _candidates.append(
            (_name, _parameters, _scaled_coefficients, _scaled_fitted, _model_error)
        )
        _model_rows.append(
            {
                "Модель": _name,
                "Число коэффициентов": _parameters,
                "S": float(f"{_model_error * level_scale:.5g}"),
            }
        )

    trend_name: str
    trend_parameters: int
    trend_coefficients: RealArray
    analytical_levels: RealArray
    trend_error: float
    trend_name, trend_parameters, trend_coefficients, analytical_levels, trend_error = (
        min(_candidates, key=lambda _candidate: max(_candidate[4], float_info.epsilon))
    )
    trend_coefficients *= level_scale
    analytical_levels *= level_scale

    mo.vstack(
        [
            mo.ui.table(_model_rows, selection=None),
            mo.md(
                f"Выбрана модель **{trend_name.lower()}** по ошибке "
                f"$S={trend_error * level_scale:.5g}$. При равенстве с точностью вычислений "
                "выбирается модель с меньшим числом параметров."
            ),
        ]
    )
    return analytical_levels, trend_coefficients, trend_name, trend_parameters


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 4

    Вычислить уровни аналитического тренда и построить график. В уравнении
    ниже $t$ — номер месяца, отсчитанный от середины ряда.
    """)


@app.cell(hide_code=True)
def _(trend_coefficients: RealArray):
    _equation: str = f"{trend_coefficients[0]:.4f} {trend_coefficients[1]:+.4f}t"
    if len(trend_coefficients) == 3:
        _equation += f" {trend_coefficients[2]:+.4f}t^2"
    mo.md(rf"$$\widehat y_t = {_equation}.$$")


@app.cell(hide_code=True)
def _(
    analytical_levels: RealArray, levels: RealArray, months: RealArray, trend_name: str
):
    _figure: Figure = plt.figure(figsize=(8, 4), layout="constrained")
    _axis: Axes = _figure.subplots()
    _axis.plot(months, levels, "o-", label="Фактические уровни", markersize=4)
    _axis.plot(months, analytical_levels, label=trend_name)
    _axis.set(
        title="Аналитическое выравнивание",
        xlabel="Месяц",
        ylabel="Выпуск, тыс. изделий",
    )
    _axis.grid(alpha=0.25)
    _axis.legend()
    plt.show()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 5

    Вычислить и изобразить скользящие средние по 3 и 5 точкам. Внутри ряда
    берём среднее $k$ соседних уровней с центром в текущем месяце.
    Формула с делителем $2m+1$ в методичке соответствует нечётному окну.

    Для окна из трёх точек $\widetilde y_1=(5y_1+2y_2-y_3)/6$.
    Для окна из пяти точек $\widetilde y_1=(3y_1+2y_2+y_3-y_4)/5$ и
    $\widetilde y_2=(4y_1+3y_2+2y_3+y_4)/10$.
    Последние уровни получаются по тем же формулам с обратным порядком данных.
    """)


@app.cell
def _():
    moving_windows: tuple[int, int] = (3, 5)
    return (moving_windows,)


@app.cell
def _(levels: RealArray, moving_windows: tuple[int, int], period_count: int):
    _three_points: int
    _five_points: int
    _three_points, _five_points = moving_windows
    moving_three: RealArray = np.empty(period_count, dtype=np.float64)
    moving_five: RealArray = np.empty(period_count, dtype=np.float64)

    _center: int
    for _center in range(1, period_count - 1):
        moving_three[_center] = (
            np.sum(levels[_center - 1 : _center + 2]) / _three_points
        )
    moving_three[0] = (5 * levels[0] + 2 * levels[1] - levels[2]) / 6
    moving_three[-1] = (5 * levels[-1] + 2 * levels[-2] - levels[-3]) / 6

    for _center in range(2, period_count - 2):
        moving_five[_center] = np.sum(levels[_center - 2 : _center + 3]) / _five_points
    moving_five[0] = (3 * levels[0] + 2 * levels[1] + levels[2] - levels[3]) / 5
    moving_five[1] = (4 * levels[0] + 3 * levels[1] + 2 * levels[2] + levels[3]) / 10
    moving_five[-1] = (3 * levels[-1] + 2 * levels[-2] + levels[-3] - levels[-4]) / 5
    moving_five[-2] = (
        4 * levels[-1] + 3 * levels[-2] + 2 * levels[-3] + levels[-4]
    ) / 10
    return moving_five, moving_three


@app.cell(hide_code=True)
def _(
    levels: RealArray,
    months: RealArray,
    moving_five: RealArray,
    moving_three: RealArray,
    moving_windows: tuple[int, int],
):
    _figure: Figure = plt.figure(figsize=(8, 4), layout="constrained")
    _axis: Axes = _figure.subplots()
    _axis.plot(
        months, levels, "o-", label="Фактические уровни", markersize=4, alpha=0.6
    )
    _axis.plot(months, moving_three, label=f"Средняя по {moving_windows[0]} точкам")
    _axis.plot(months, moving_five, label=f"Средняя по {moving_windows[1]} точкам")
    _axis.set(
        title="Сглаживание скользящей средней",
        xlabel="Месяц",
        ylabel="Выпуск, тыс. изделий",
    )
    _axis.grid(alpha=0.25)
    _axis.legend()
    plt.show()


@app.cell(hide_code=True)
def _(
    analytical_levels: RealArray,
    levels: RealArray,
    months: RealArray,
    moving_five: RealArray,
    moving_three: RealArray,
):
    _level_rows: list[TableRow] = [
        {
            "Месяц": int(_month),
            "Фактический уровень": round(float(_observed), 3),
            "Аналитический тренд": round(float(_trend), 3),
            "Средняя по 3 точкам": round(float(_three), 3),
            "Средняя по 5 точкам": round(float(_five), 3),
        }
        for _month, _observed, _trend, _three, _five in zip(
            months, levels, analytical_levels, moving_three, moving_five, strict=True
        )
    ]
    mo.ui.table(_level_rows, selection=None)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 6

    Сравнить методы сглаживания по критерию Фишера при $P=0{,}95$.
    Для МНК проверим значимость регрессии по формуле методички
    $$F=\frac{\sigma_{\mathrm{факт}}^2/(p-1)}{\sigma_{\mathrm{ост}}^2/(n-p)},\qquad
    \sigma_{\mathrm{факт}}^2=\frac{1}{n}\sum(\widehat y_i-\bar y)^2,\qquad
    \sigma_{\mathrm{ост}}^2=\frac{1}{n}\sum(y_i-\widehat y_i)^2.$$
    Сравним $F$ с квантилем распределения при $p-1$ и $n-p$ степенях свободы.
    При вычислении дисперсий делим уровни на общий максимум исходного ряда.
    В отношении $F$ масштаб сокращается, а для RMSE возвращаем исходные единицы.

    Для скользящих средних той же формулой считаем сравнительный показатель.
    Эффективное число параметров $p$ берём как след матрицы сглаживания,
    то есть сумму весов текущего уровня во всех сглаженных значениях.
    Для трёх точек $p=(n-2)/3+2\cdot5/6$, для пяти точек
    $p=(n-4)/5+2(3/5+3/10)$. Для этих двух строк значения $F$ и квантиль
    служат ориентирами. Обычная проверка значимости по распределению Фишера
    применима к МНК при стандартных предпосылках об ошибках.
    """)


@app.cell
def _():
    confidence: float = 0.95
    return (confidence,)


@app.cell(hide_code=True)
def _(
    analytical_levels: RealArray,
    confidence: float,
    level_scale: float,
    levels: RealArray,
    moving_five: RealArray,
    moving_three: RealArray,
    period_count: int,
    trend_name: str,
    trend_parameters: int,
):
    _parameters_three: float = (period_count - 2) / 3 + 2 * (5 / 6)
    _parameters_five: float = (period_count - 4) / 5 + 2 * (3 / 5 + 3 / 10)
    _methods: tuple[tuple[str, RealArray, float], ...] = (
        (f"МНК · {trend_name.lower()}", analytical_levels, trend_parameters),
        ("Скользящая средняя · 3 точки", moving_three, _parameters_three),
        ("Скользящая средняя · 5 точек", moving_five, _parameters_five),
    )
    _scaled_levels: RealArray = levels / level_scale
    _mean_level: float = float(np.mean(_scaled_levels))
    _rounding_noise: float = float_info.epsilon**2
    _scores: list[tuple[str, float, float, float]] = []
    _fisher_rows: list[TableRow] = []
    if np.all(levels == levels[0]):
        mo.stop(
            True,
            mo.md("Ряд постоянен. Для него сравнение по критерию Фишера неприменимо."),
        )

    for _name, _fitted, _parameters in _methods:
        _scaled_fitted: RealArray = _fitted / level_scale
        _residual_variance: float = float(
            np.mean((_scaled_levels - _scaled_fitted) ** 2)
        )
        _fitted_variance: float = float(np.mean((_scaled_fitted - _mean_level) ** 2))
        _f_observed: float = (
            _fitted_variance
            * (period_count - _parameters)
            / (_residual_variance * (_parameters - 1))
            if _residual_variance > _rounding_noise
            else inf
        )
        _f_critical: float = float(
            f.ppf(confidence, _parameters - 1, period_count - _parameters)
        )
        _rmse: float = level_scale * sqrt(_residual_variance)
        _scores.append((_name, _f_observed, _f_critical, _rmse))
        _fisher_rows.append(
            {
                "Метод": _name,
                "p": round(_parameters, 3),
                "F расчётное": round(_f_observed, 3) if isfinite(_f_observed) else "∞",
                "F критическое": round(_f_critical, 3),
                "RMSE, тыс. изделий": float(f"{_rmse:.5g}"),
            }
        )

    _analytical_test: str = (
        "Уравнение аналитического тренда значимо на уровне 0,05."
        if _scores[0][1] > _scores[0][2]
        else "Значимость аналитического тренда на уровне 0,05 не подтверждена."
    )
    _best_f: float = max(_score[1] for _score in _scores)
    _leaders: str = ", ".join(_score[0] for _score in _scores if _score[1] == _best_f)
    _smallest_error: tuple[str, float, float, float] = min(
        _scores, key=lambda _score: _score[3]
    )
    mo.vstack(
        [
            mo.ui.table(_fisher_rows, selection=None),
            mo.md(f"""
        {_analytical_test}

        Наибольшее расчётное $F$ получено для **{_leaders}**.
        Наименьшая ошибка по исходным уровням получена для метода
        **{_smallest_error[0]}**.
        """),
        ]
    )
    fisher_results: list[tuple[str, float, float, float]] = _scores
    return (fisher_results,)


if __name__ == "__main__":
    app.run()
