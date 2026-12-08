import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    from itertools import combinations
    from math import atanh, copysign, isfinite, sqrt, tanh

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from scipy.stats import f as fisher_f
    from scipy.stats import t as student_t

    type FloatArray = NDArray[np.float64]
    type TableRow = dict[str, str | int | float]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Лабораторная работа № 4. Множественная регрессия

    Вариант 7. Преподаватель — доктор физико-математических наук, профессор К. В. Кетова.

    # Задание 1

    Подготовить выборку как минимум из 20 наблюдений одного результативного признака
    $Y$ и трёх факторов $X_1$, $X_2$, $X_3$. Взять за основу таблицу методички.
    Предусмотреть ввод исходных данных.

    Первые 19 троек $Y$, $X_1$, $X_2$ взяты из «Лаб. 4.docx».
    Столбец $X_3$ и наблюдение № 20 заданы самостоятельно.
    Сначала выберите число наблюдений, затем отредактируйте значения в таблице.
    Изменение числа наблюдений заново заполняет таблицу.
    """)


@app.cell
def _():
    source_data: list[tuple[float, float, float, float]] = [
        (203.4, 119.0, 105.4, 58.0),
        (63.3, 28.1, 56.0, 42.0),
        (36.1, 15.9, 35.0, 37.0),
        (34.4, 36.8, 36.8, 62.0),
        (45.9, 17.5, 54.2, 47.0),
        (113.7, 50.3, 63.4, 78.0),
        (121.8, 55.9, 26.8, 59.0),
        (70.8, 26.1, 43.2, 45.0),
        (87.8, 21.6, 40.7, 68.0),
        (75.8, 25.4, 66.5, 38.0),
        (49.0, 17.2, 25.10, 53.0),
        (111.8, 119.6, 54.3, 66.0),
        (96.4, 124.2, 41.9, 74.0),
        (80.0, 114.8, 36.2, 46.0),
        (88.9, 166.5, 50.0, 87.0),
        (75.2, 103.5, 58.4, 56.0),
        (61.8, 141.1, 42.8, 71.0),
        (237.7, 154.2, 106.7, 82.0),
        (160.5, 24.4, 36.8, 63.0),
        (108.2, 78.4, 59.6, 51.0),
    ]
    variable_names: tuple[str, ...] = ("Y", "X₁", "X₂", "X₃")
    minimum_rows: int = 20
    return minimum_rows, source_data, variable_names


@app.cell(hide_code=True)
def _(minimum_rows, source_data):
    count_input: mo.ui.number = mo.ui.number(
        start=minimum_rows,
        step=1,
        value=len(source_data),
        debounce=True,
        label="Число наблюдений",
    )
    mo.as_html(count_input)
    return (count_input,)


@app.cell(hide_code=True)
def _(count_input, minimum_rows, source_data, variable_names):
    _count: int | float | None = count_input.value
    if (
        _count is None
        or not isfinite(_count)
        or _count < minimum_rows
        or _count != int(_count)
    ):
        mo.stop(True, mo.md(f"Введите целое число наблюдений от {minimum_rows}."))
    assert _count is not None
    _input_rows: list[dict[str, int | float | None]] = [
        {"№": index, **dict(zip(variable_names, row, strict=True))}
        for index, row in enumerate(source_data, start=1)
    ]
    _input_rows.extend(
        {"№": index, **dict.fromkeys(variable_names)}
        for index in range(len(source_data) + 1, int(_count) + 1)
    )
    data_input: mo.ui.data_editor = mo.ui.data_editor(
        _input_rows,
        editable_columns=list(variable_names),
        label="Наблюдения Y, X₁, X₂, X₃",
    )
    mo.as_html(data_input)
    return (data_input,)


@app.cell(hide_code=True)
def _(data_input, minimum_rows, variable_names):
    _edited = data_input.value
    if not isinstance(_edited, list) or len(_edited) < minimum_rows:
        mo.stop(True, mo.md(f"Введите как минимум {minimum_rows} наблюдений."))
    assert isinstance(_edited, list)
    _rows: list[list[float]] = []
    for _index, _row in enumerate(_edited, start=1):
        _values: list[float] = []
        for _column in variable_names:
            _raw: object = _row.get(_column) if isinstance(_row, dict) else None
            try:
                _value: float = float(str(_raw).replace(",", "."))
            except ValueError:
                _value = float("nan")
            mo.stop(
                not isfinite(_value),
                mo.callout(
                    mo.md(
                        f"Введите конечное число в строке {_index}, столбце {_column}."
                    ),
                    kind="warn",
                ),
            )
            _values.append(_value)
        _rows.append(_values)
    data: FloatArray = np.asarray(_rows, dtype=np.float64)
    return (data,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 2

    Выполнить корреляционный и регрессионный анализ. Рассчитать парные и частные
    коэффициенты корреляции, построить линейную модель, оценить значимость её параметров,
    коэффициенты детерминации и множественной корреляции. Найти доверительные интервалы
    и представить результаты в таблицах и на графиках. Доверительная вероятность — 0,95.
    """)


@app.cell
def _():
    confidence: float = 0.95
    return (confidence,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Матрица парных корреляций

    Вычисляем коэффициенты Пирсона $r_{jk}$ по столбцам выборки. Затем добавляем
    к матрице факторов $X$ столбец единиц и решаем нормальные уравнения раздела
    «Оценка параметров множественной регрессии»

    $$X^T X a=X^T y,\qquad \hat{y}=Xa,\qquad e=y-\hat{y}.$$

    При разложении $X=QR$ с ортонормированными столбцами $Q$ эта же система
    даёт $Ra=Q^Ty$. Так вычисление сохраняет точность при близких к зависимости
    факторах. Расчётные значения получаем как проекцию $QQ^Ty$.
    """)


@app.cell(hide_code=True)
def _(data, variable_names):
    sample_size: int = len(data)
    response: FloatArray = data[:, 0]
    factors: FloatArray = data[:, 1:]
    averages: FloatArray = np.mean(data, axis=0)
    standard_deviations: FloatArray = np.std(data, axis=0, ddof=1)
    mo.stop(
        not bool(np.all(np.isfinite(standard_deviations)))
        or bool(np.any(standard_deviations == 0)),
        mo.callout(
            mo.md(
                "Для анализа каждый признак должен иметь конечный положительный разброс."
            ),
            kind="warn",
        ),
    )
    correlation_matrix: FloatArray = np.corrcoef(data, rowvar=False)
    _matrix_rows: list[TableRow] = [
        {
            "Признак": name,
            **{
                column: round(float(correlation_matrix[row_index, column_index]), 5)
                for column_index, column in enumerate(variable_names)
            },
        }
        for row_index, name in enumerate(variable_names)
    ]
    mo.ui.table(_matrix_rows, selection=None)
    return (
        averages,
        correlation_matrix,
        factors,
        response,
        sample_size,
        standard_deviations,
    )


@app.cell
def _():
    def fit_regression(
        y: FloatArray, predictors: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, float]:
        """Оценить линейную регрессию по разделу об оценке параметров.

        Args:
            y: Наблюдения результативного признака.
            predictors: Наблюдения включённых факторов по столбцам.

        Returns:
            Коэффициенты, расчётные значения, обратная матрица Грама и SSE.
        """
        design: FloatArray = np.column_stack((np.ones(len(y)), predictors))
        orthogonal: FloatArray
        triangular: FloatArray
        orthogonal, triangular = np.linalg.qr(design, mode="reduced")
        projected: FloatArray = orthogonal.T @ y
        coefficients: FloatArray = np.linalg.solve(triangular, projected)
        fitted: FloatArray = orthogonal @ projected
        inverse_triangular: FloatArray = np.linalg.inv(triangular)
        inverse_gram: FloatArray = inverse_triangular @ inverse_triangular.T
        residuals: FloatArray = y - fitted
        sse: float = float(residuals @ residuals)
        return coefficients, fitted, inverse_gram, sse

    return (fit_regression,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Полная модель и вклад факторов

    Для сопоставления факторов вычисляем $\beta_j=a_j s_{x_j}/s_y$ и средние
    эластичности $E_j=a_j\overline{x}_j/\overline{y}$. Сравнение дисперсий
    даёт $R^2=1-\mathrm{SSE}/\mathrm{SST}$, где $\mathrm{SST}=\sum_i(y_i-\overline y)^2$.
    Матричная формула даёт тот же результат,
    $R^2=(a^TX^Ty-n\overline y^2)/\mathrm{SST}$.
    Факторная, остаточная и общая дисперсии рассчитаны с делителем $n-1$,
    как в разделе «Коэффициенты детерминации и множественной корреляции».
    Для проверки общей значимости используем
    $F=\dfrac{R^2}{1-R^2}\dfrac{n-m-1}{m}$ при $m$ факторах.
    """)


@app.cell(hide_code=True)
def _(
    averages,
    confidence,
    factors,
    fit_regression,
    response,
    sample_size,
    standard_deviations,
    variable_names,
):
    _design: FloatArray = np.column_stack((np.ones(sample_size), factors))
    mo.stop(
        int(np.linalg.matrix_rank(_design)) != _design.shape[1],
        mo.callout(
            mo.md("Столбцы факторов линейно зависимы. Измените исходные данные."),
            kind="warn",
        ),
    )
    full_coefficients: FloatArray
    full_fitted: FloatArray
    full_inverse: FloatArray
    full_sse: float
    full_coefficients, full_fitted, full_inverse, full_sse = fit_regression(
        response, factors
    )
    _centered_y: FloatArray = response - averages[0]
    total_ss: float = float(_centered_y @ _centered_y)
    residual_limit: float = float(np.finfo(np.float64).eps) * total_ss
    perfect_fit: bool = full_sse <= residual_limit
    full_r2: float = max(0.0, 1.0 - full_sse / total_ss)
    full_r: float = sqrt(full_r2)
    _matrix_r2: float = float((full_fitted - averages[0]) @ _centered_y) / total_ss
    factor_count: int = factors.shape[1]
    full_dof: int = sample_size - factor_count - 1
    _standardized: FloatArray = (
        full_coefficients[1:] * standard_deviations[1:] / standard_deviations[0]
    )
    _factor_rows: list[TableRow] = [
        {
            "Фактор": name,
            "Коэффициент aⱼ": round(float(full_coefficients[j]), 5),
            "Стандартизированный βⱼ": round(float(_standardized[j - 1]), 5),
            "Средняя эластичность, %": (
                round(float(full_coefficients[j] * averages[j] / averages[0]), 5)
                if averages[0]
                else "Не определена при среднем Y = 0"
            ),
        }
        for j, name in enumerate(variable_names[1:], start=1)
    ]
    _equation: str = f"{full_coefficients[0]:.4f}" + " ".join(
        f" {coef:+.4f}X_{j}" for j, coef in enumerate(full_coefficients[1:], start=1)
    )
    _metrics: list[TableRow] = [
        {"Показатель": label, "Значение": round(value, 6)}
        for label, value in [
            ("Общая дисперсия", total_ss / (sample_size - 1)),
            ("Факторная дисперсия", (total_ss - full_sse) / (sample_size - 1)),
            ("Остаточная дисперсия", full_sse / (sample_size - 1)),
            ("R²", full_r2),
            ("R² по матричной формуле", _matrix_r2),
            ("R", full_r),
        ]
    ]
    _f_summary: str = (
        "Критерий Фишера неприменим при практически нулевой остаточной дисперсии."
    )
    if not perfect_fit:
        _f_critical: float = float(fisher_f.ppf(confidence, factor_count, full_dof))
        _f_value: float = (total_ss - full_sse) / factor_count / (full_sse / full_dof)
        _f_pvalue: float = float(fisher_f.sf(_f_value, factor_count, full_dof))
        _metrics.extend(
            [
                {"Показатель": "F расчётное", "Значение": round(_f_value, 6)},
                {"Показатель": "F критическое", "Значение": round(_f_critical, 6)},
                {"Показатель": "p по критерию Фишера", "Значение": round(_f_pvalue, 6)},
            ]
        )
        _model_significance: str = (
            "значима" if _f_value > _f_critical else "не достигла значимости"
        )
        _f_summary = (
            f"Проверка с $df_1={factor_count}$ и $df_2={full_dof}$ показывает, "
            f"что модель {_model_significance} при уровне значимости {1 - confidence:.0%}."
        )
    mo.vstack(
        [
            mo.md(rf"$$\hat y={_equation}.$$"),
            mo.ui.table(_factor_rows, selection=None),
            mo.ui.table(_metrics, selection=None),
            mo.md(f"Полная модель объясняет {full_r2:.2%} вариации $Y$. {_f_summary}"),
        ]
    )
    return (
        factor_count,
        full_coefficients,
        full_dof,
        full_fitted,
        full_inverse,
        full_sse,
        perfect_fit,
        residual_limit,
        total_ss,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Частные корреляции и интервальные оценки

    Для каждого $X_j$ сравниваем остаточную сумму квадратов полной модели
    и модели с остальными факторами. Частная детерминация равна
    $r^2_{Yj\mid{\rm ост}}=1-\mathrm{SSE}_{\rm полн}/\mathrm{SSE}_{-j}$.
    Знак частной корреляции совпадает со знаком $a_j$.

    При $k$ контролируемых признаках число степеней свободы равно $\nu=n-k-2$.
    В приближённом интервале по разделу «Доверительные интервалы оценки частных
    коэффициентов корреляции» используем $s_r=(1-r^2)/\sqrt{\nu}$.
    Для интервала на шкале Фишера применяем $z=\operatorname{atanh}(r)$,
    $s_z=1/\sqrt{n-k-3}$, множитель $t_{\rm кр}$ из методички
    и обратное преобразование $\tanh$. Для частной корреляции учитываем
    число контролируемых признаков $k$.
    Методичка проверяет $H_0:r=0$ по отношению $t=r/s_r$.
    Для сравнения также приводим $p$-значение стандартного теста
    $t=r\sqrt{\nu/(1-r^2)}$, согласованного с проверкой коэффициентов регрессии.
    """)


@app.cell(hide_code=True)
def _(
    confidence,
    correlation_matrix,
    factor_count,
    factors,
    fit_regression,
    full_coefficients,
    full_sse,
    residual_limit,
    response,
    sample_size,
    variable_names,
):
    _partial_rows: list[TableRow] = []
    _correlations: list[tuple[str, str, float, int]] = [
        (
            "Парная",
            f"{variable_names[left]} и {variable_names[right]}",
            float(correlation_matrix[left, right]),
            0,
        )
        for left, right in combinations(range(len(variable_names)), 2)
    ]
    for _factor in range(factor_count):
        _remaining: list[int] = [j for j in range(factor_count) if j != _factor]
        _reduced_sse: float = fit_regression(response, factors[:, _remaining])[3]
        _factor_name: str = variable_names[_factor + 1]
        if _reduced_sse <= residual_limit:
            _partial_rows.append(
                {
                    "Фактор": _factor_name,
                    "Частный r": "Не определён",
                    "Частный R²": "Не определён",
                }
            )
            continue
        _partial_r2: float = max(0.0, min(1.0, 1.0 - full_sse / _reduced_sse))
        _partial_r: float = copysign(sqrt(_partial_r2), full_coefficients[_factor + 1])
        _partial_rows.append(
            {
                "Фактор": _factor_name,
                "Частный r": round(_partial_r, 5),
                "Частный R²": round(_partial_r2, 5),
            }
        )
        _correlations.append(
            ("Частная", f"Y и {_factor_name}", _partial_r, len(_remaining))
        )

    _intervals: list[TableRow] = []
    _quantile: float = (1 + confidence) / 2
    for _kind, _pair, _r, _controlled in _correlations:
        _degrees: int = sample_size - _controlled - 2
        _r: float = max(-1.0, min(1.0, _r))
        _one_minus_r2: float = 1.0 - _r**2
        _t_critical: float = float(student_t.ppf(_quantile, _degrees))
        _r_error: float = _one_minus_r2 / sqrt(_degrees)
        _r_margin: float = _t_critical * _r_error
        if _one_minus_r2 <= float(np.finfo(np.float64).eps):
            _intervals.append(
                {
                    "Вид": _kind,
                    "Пара": _pair,
                    "r": round(_r, 5),
                    "Интервал на шкале r": "—",
                    "Интервал Фишера": "—",
                    "t по методичке": "—",
                    "Значима по методичке": "Точная связь",
                    "p стандартного теста": "—",
                }
            )
            continue
        _r_lower: float = max(-1.0, _r - _r_margin)
        _r_upper: float = min(1.0, _r + _r_margin)
        _fisher_z: float = atanh(_r)
        _z_margin: float = _t_critical / sqrt(sample_size - _controlled - 3)
        _z_lower: float = tanh(_fisher_z - _z_margin)
        _z_upper: float = tanh(_fisher_z + _z_margin)
        _t_value: float = _r * sqrt(_degrees / _one_minus_r2)
        _pvalue: float = float(2 * student_t.sf(abs(_t_value), _degrees))
        _method_t: float = _r / _r_error
        _intervals.append(
            {
                "Вид": _kind,
                "Пара": _pair,
                "r": round(_r, 5),
                "Интервал на шкале r": f"[{_r_lower:.4f}, {_r_upper:.4f}]",
                "Интервал Фишера": f"[{_z_lower:.4f}, {_z_upper:.4f}]",
                "t по методичке": round(_method_t, 5),
                "Значима по методичке": "Да" if abs(_method_t) > _t_critical else "Нет",
                "p стандартного теста": round(_pvalue, 6),
            }
        )
    mo.vstack(
        [
            mo.ui.table(_partial_rows, selection=None),
            mo.ui.table(_intervals, selection=None),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Проверка параметров и повторное оценивание

    Из раздела «Доверительные интервалы множественной регрессии» берём
    $$s^2=\mathrm{SSE}/(n-m-1),\qquad
      \widehat{\mathrm{Cov}}(a)=s^2(X^TX)^{-1}.$$

    Проверяем $H_0:a_j=0$ по отношению $t_j=a_j/s_{a_j}$ и строим интервалы
    $a_j\pm t_{\rm кр}s_{a_j}$. Для точных t- и F-оценок предполагаем независимые
    нормальные ошибки с нулевым средним и одинаковой дисперсией.
    На каждом шаге исключаем только фактор с наибольшим
    $p\geqslant 0{,}05$ и повторно оцениваем коэффициенты. Свободный член сохраняем.
    """)


@app.cell(hide_code=True)
def _(
    confidence,
    factor_count,
    factors,
    fit_regression,
    full_coefficients,
    full_fitted,
    full_inverse,
    full_sse,
    perfect_fit,
    response,
    sample_size,
    total_ss,
    variable_names,
):
    retained: list[int] = list(range(factor_count))
    final_coefficients: FloatArray = full_coefficients
    final_fitted: FloatArray = full_fitted
    _current_inverse: FloatArray = full_inverse
    final_sse: float = full_sse
    final_mse: float
    final_dof: int
    final_t_critical: float
    _coefficient_rows: list[TableRow] = []
    _steps: list[TableRow] = []
    for _step in range(1, factor_count + 2):
        final_dof = sample_size - len(retained) - 1
        final_mse = final_sse / final_dof
        final_t_critical = float(student_t.ppf((1 + confidence) / 2, final_dof))
        if perfect_fit:
            break
        _errors: FloatArray = np.sqrt(final_mse * np.diag(_current_inverse))
        _t_stats: FloatArray = final_coefficients / _errors
        _p_values: FloatArray = 2 * student_t.sf(np.abs(_t_stats), final_dof)
        _term_names: list[str] = [
            "Свободный член",
            *(variable_names[j + 1] for j in retained),
        ]
        for _position, _term in enumerate(_term_names):
            _coef: float = float(final_coefficients[_position])
            _std_error: float = float(_errors[_position])
            _margin: float = final_t_critical * _std_error
            _p: float = float(_p_values[_position])
            _coefficient_rows.append(
                {
                    "Шаг": _step,
                    "Параметр": _term,
                    "Оценка": round(_coef, 5),
                    "Стандартная ошибка": round(_std_error, 5),
                    "t": round(float(_t_stats[_position]), 5),
                    "p": round(_p, 6),
                    "Доверительный интервал": f"[{_coef - _margin:.4f}, {_coef + _margin:.4f}]",
                    "Значим": "Да" if _p < 1 - confidence else "Нет",
                }
            )
        _least_significant: int = int(np.argmax(_p_values[1:])) if retained else -1
        _remove: bool = bool(retained) and bool(
            _p_values[_least_significant + 1] >= 1 - confidence
        )
        _steps.append(
            {
                "Шаг": _step,
                "Факторы": ", ".join(_term_names[1:]) or "Модель со свободным членом",
                "Степени свободы": final_dof,
                "Критическое t": round(final_t_critical, 5),
                "R²": round(1 - final_sse / total_ss, 6),
                "Исключён": variable_names[retained[_least_significant] + 1]
                if _remove
                else "—",
            }
        )
        if not _remove:
            break
        retained.pop(_least_significant)
        final_coefficients, final_fitted, _current_inverse, final_sse = fit_regression(
            response, factors[:, retained]
        )
    _step_output: mo.Html
    if perfect_fit:
        _step_output = mo.callout(
            mo.md(
                "Полная модель точно воспроизводит выборку. При практически нулевой "
                "остаточной дисперсии t-проверки неприменимы. В итоговую модель входят все факторы."
            ),
            kind="warn",
        )
    else:
        _step_output = mo.vstack(
            [
                mo.ui.table(_steps, selection=None),
                mo.ui.table(_coefficient_rows, selection=None),
            ]
        )
    mo.as_html(_step_output)
    return (
        final_coefficients,
        final_dof,
        final_fitted,
        final_mse,
        final_sse,
        final_t_critical,
        retained,
    )


@app.cell(hide_code=True)
def _(
    averages,
    confidence,
    final_coefficients,
    final_dof,
    final_fitted,
    final_mse,
    final_sse,
    final_t_critical,
    perfect_fit,
    retained,
    sample_size,
    total_ss,
    variable_names,
):
    fitted_mean: float = float(np.mean(final_fitted))
    mean_interval: tuple[float, float] | None = None
    final_r2: float = max(0.0, 1 - final_sse / total_ss)
    _summary: str = f"$R^2={final_r2:.5f}$ и $R={sqrt(final_r2):.5f}$."
    if retained and not perfect_fit:
        _f_value: float = (total_ss - final_sse) / len(retained) / final_mse
        _f_critical: float = float(fisher_f.ppf(confidence, len(retained), final_dof))
        _f_pvalue: float = float(fisher_f.sf(_f_value, len(retained), final_dof))
        _summary += f" $F={_f_value:.4f}$, $F_{{\\rm кр}}={_f_critical:.4f}$, $p={_f_pvalue:.6f}$."
    _equation: str = f"{final_coefficients[0]:.4f}" + " ".join(
        f" {coef:+.4f}X_{j + 1}"
        for j, coef in zip(retained, final_coefficients[1:], strict=True)
    )
    _at: str = ", ".join(
        f"{variable_names[j + 1]} = {averages[j + 1]:.3f}" for j in retained
    )
    _location: str = (
        f"при средних уровнях факторов ({_at})"
        if retained
        else "в модели со свободным членом"
    )
    _interval_summary: str = "Остаточная дисперсия практически нулевая. Доверительный интервал по t-формуле неприменим."
    if not perfect_fit:
        _mean_margin: float = final_t_critical * sqrt(final_mse / sample_size)
        mean_interval = fitted_mean - _mean_margin, fitted_mean + _mean_margin
        _interval_summary = (
            rf"По формуле $\hat y_p\pm t_{{\rm кр}}s\sqrt{{x_p^T(X^TX)^{{-1}}x_p}}$, "
            rf"где при средних уровнях факторов множитель $x_p^T(X^TX)^{{-1}}x_p=1/n$, "
            f"{confidence:.0%}-й доверительный интервал для среднего отклика равен "
            f"**[{mean_interval[0]:.4f}, {mean_interval[1]:.4f}]**."
        )
    mo.md(rf"""
    ## Итоговая модель и доверительный интервал регрессии

    $$\hat y={_equation}.$$

    {_summary}

    Оценка среднего отклика {_location} равна **{fitted_mean:.4f}**.
    {_interval_summary}
    """)
    return final_r2, fitted_mean, mean_interval


@app.cell(hide_code=True)
def _(final_fitted, full_fitted, response, sample_size):
    _rows: list[TableRow] = [
        {
            "№": index,
            "Наблюдение Y": round(float(y), 4),
            "Полная модель": round(float(full), 4),
            "Итоговая модель": round(float(final), 4),
            "Остаток итоговой модели": round(float(y - final), 4),
        }
        for index, (y, full, final) in enumerate(
            zip(response, full_fitted, final_fitted, strict=True), start=1
        )
    ]
    mo.ui.table(_rows, selection=None, pagination=True, page_size=min(10, sample_size))


@app.cell(hide_code=True)
def _(final_fitted, full_fitted, response, sample_size):
    _indices: list[int] = list(range(1, sample_size + 1))
    _figure: Figure = plt.figure(figsize=(8, 6), layout="constrained")
    _fit_axis: Axes = _figure.add_subplot(2, 1, 1)
    _residual_axis: Axes = _figure.add_subplot(2, 1, 2)
    _fit_axis.plot(
        _indices, response, "o-", label="Наблюдения", color="black", markersize=4
    )
    _fit_axis.plot(
        _indices, full_fitted, ":", label="Полная модель", color="tab:orange"
    )
    _fit_axis.plot(
        _indices, final_fitted, "--", label="Итоговая модель", color="tab:blue"
    )
    _fit_axis.set(
        title="Наблюдаемые и расчётные значения",
        xlabel="Номер наблюдения",
        ylabel="Значение Y",
    )
    _fit_axis.legend()
    _residual_axis.scatter(final_fitted, response - final_fitted, color="tab:blue")
    _residual_axis.axhline(0, color="gray", linewidth=1)
    _residual_axis.set(
        title="Остатки итоговой модели",
        xlabel="Расчётное значение Y",
        ylabel="Остаток Y − Ŷ",
    )
    plt.show()


if __name__ == "__main__":
    app.run()
