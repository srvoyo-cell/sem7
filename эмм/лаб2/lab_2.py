import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    from bisect import bisect_right
    from itertools import accumulate, pairwise
    from math import isfinite

    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    type InputColumn = tuple[str, float, float | None, bool]
    type TableRow = dict[str, str | int | float]

    def read_rows(
        rows: object, columns: tuple[InputColumn, ...], count: int
    ) -> list[tuple[float, ...]]:
        """Проверить и прочитать дополнительные строки таблицы.

        Args:
            rows: Данные редактора таблицы.
            columns: Названия, границы и требования целочисленности столбцов.
            count: Число новых наблюдений по таблице 13 методички.

        Returns:
            Числовые строки в порядке столбцов. При ошибке ячейка выводит сообщение.
        """
        if not isinstance(rows, list) or len(rows) != count:
            mo.stop(True, mo.md(f"Введите ровно **{count}** дополнительных строк."))
            return []

        result: list[tuple[float, ...]] = []
        row_number: int
        for row_number, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                mo.stop(True, mo.md(f"Проверьте значения в строке {row_number}."))
                return []
            values: list[float] = []
            name: str
            lower: float
            upper: float | None
            whole: bool
            for name, lower, upper, whole in columns:
                value: object = row.get(name)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not isfinite(value)
                    or value < lower
                    or (upper is not None and value > upper)
                    or (whole and not float(value).is_integer())
                ):
                    requirement: str = "целое число" if whole else "число"
                    limits: str = (
                        f"от {lower:g}"
                        if upper is None
                        else f"от {lower:g} до {upper:g}"
                    )
                    mo.stop(
                        True,
                        mo.md(
                            f"Строка {row_number}, **{name}**. Введите {requirement} "
                            f"{limits}."
                        ),
                    )
                    return []
                values.append(float(value))
            result.append(tuple(values))
        return result

    def add_frequencies(
        boundaries: tuple[int, ...], initial: tuple[int, ...], added: list[float]
    ) -> list[int]:
        """Добавить наблюдения к частотам соседних интервалов.

        Args:
            boundaries: Границы интервалов в порядке возрастания.
            initial: Исходные частоты в том же порядке.
            added: Новые значения, лежащие между крайними границами.

        Returns:
            Новые частоты для интервалов, замкнутых слева. Последний интервал
            включает также правую границу.
        """
        frequencies: list[int] = list(initial)
        value: float
        for value in added:
            index: int = bisect_right(boundaries[1:-1], value)
            frequencies[index] += 1
        return frequencies

    def discrete_median(values: tuple[int, ...], cumulative: list[int]) -> float:
        """Найти медиану по накопленным частотам из раздела «Расчет медианы».

        Args:
            values: Возрастающие значения признака.
            cumulative: Накопленные частоты по этим значениям.

        Returns:
            Среднее двух центральных наблюдений, совпадающих при нечётном объёме.
        """
        lower_position: int = (cumulative[-1] + 1) // 2
        upper_position: int = cumulative[-1] // 2 + 1
        lower_index: int = bisect_right(cumulative, lower_position - 1)
        upper_index: int = bisect_right(cumulative, upper_position - 1)
        return (values[lower_index] + values[upper_index]) / 2


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Лабораторная работа № 2. Средние величины

    **Вариант 7.** Преподаватель — доктор физико-математических наук,
    профессор К. В. Кетова.

    По таблице 13 методички берём количества новых наблюдений для студента № 7.
    Их значения в методичке не заданы. В редакторах приведены примеры в пределах
    указанных диапазонов. При замене значений соответствующие расчёты обновляются.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 1

    Добавить 7 предприятий к данным таблицы 1 и найти средний объём выпуска
    на предприятие. Допустимый выпуск — от 1,3 до 9,4 млн руб.

    Простая арифметическая средняя равна $\bar x=\sum_i x_i/n$.
    """)


@app.cell
def _():
    base_output_1: tuple[float, ...] = (
        2.8,
        9.4,
        1.9,
        2.5,
        3.5,
        3.2,
        2.3,
        2.5,
        8.6,
        1.5,
        3.2,
        4.2,
        3.4,
        1.3,
        3.4,
        5.0,
        4.9,
        3.6,
        6.0,
        3.2,
        2.9,
        5.6,
        5.4,
        5.8,
    )
    added_count_1: int = 7
    columns_1: tuple[InputColumn, ...] = (("Выпуск, млн руб.", 1.3, 9.4, False),)
    initial_output_1: tuple[float, ...] = (3.1, 4.0, 5.2, 2.7, 6.1, 3.8, 4.6)
    return added_count_1, base_output_1, columns_1, initial_output_1


@app.cell(hide_code=True)
def _(columns_1, initial_output_1):
    output_editor_1: mo.ui.data_editor = mo.ui.data_editor(
        [{columns_1[0][0]: value} for value in initial_output_1],
        label="Таблица 1. Выпуск семи добавленных предприятий",
    )
    mo.vstack([output_editor_1])
    return (output_editor_1,)


@app.cell
def _(added_count_1, base_output_1, columns_1, output_editor_1):
    _added_1: list[tuple[float, ...]] = read_rows(
        output_editor_1.value, columns_1, added_count_1
    )
    output_1: list[float] = [*base_output_1, *[row[0] for row in _added_1]]
    total_output_1: float = sum(output_1)
    mean_output_1: float = total_output_1 / len(output_1)
    mo.md(
        f"Общий выпуск **{total_output_1:.2f} млн руб.** на {len(output_1)} "
        f"предприятиях. Средний выпуск **{mean_output_1:.4f} млн руб.**"
    )
    return mean_output_1, output_1, total_output_1


@app.cell(hide_code=True)
def _(base_output_1, mean_output_1, output_1):
    _figure: Figure = plt.figure(figsize=(8, 3.4), layout="constrained")
    _axes: Axes = _figure.subplots()
    _n_base: int = len(base_output_1)
    _axes.bar(range(1, _n_base + 1), base_output_1, label="Таблица 1")
    _axes.bar(
        range(_n_base + 1, len(output_1) + 1),
        output_1[_n_base:],
        label="Новые наблюдения",
    )
    _axes.axhline(mean_output_1, color="black", linestyle="--", label="Среднее")
    _axes.set(
        title="Выпуск продукции по предприятиям",
        xlabel="Номер предприятия",
        ylabel="Выпуск, млн руб.",
    )
    _axes.legend()
    plt.show()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 2

    Дополнить таблицу 2 сведениями о 13 бригадах. Найти среднюю выработку одного
    рабочего за смену как взвешенную арифметическую в дискретном ряду.
    Численность бригады — 2–8 человек, её выработка за час — 7–17 изделий.

    Сумма почасового выпуска $Q_i$ относится ко всей бригаде. Выработка на
    рабочего в этой бригаде равна $Q_i/n_i$, где $n_i$ — её численность.
    Среднее по всем рабочим равно $\sum_i n_i(Q_i/n_i)/\sum_i n_i$.
    """)


@app.cell
def _():
    base_brigades_2: tuple[tuple[int, ...], ...] = (
        (3, 9, 10, 10, 10, 9, 9, 8, 7),
        (2, 11, 12, 12, 11, 11, 12, 10, 9),
        (5, 13, 15, 16, 15, 17, 15, 12, 17),
        (4, 12, 14, 15, 14, 14, 15, 15, 13),
        (8, 10, 11, 12, 11, 11, 11, 12, 10),
    )
    added_count_2: int = 13
    columns_2: tuple[InputColumn, ...] = (
        ("Рабочих", 2, 8, True),
        *[(f"Час {hour}", 7, 17, True) for hour in range(1, 9)],
    )
    initial_brigades_2: tuple[tuple[int, ...], ...] = (
        (3, 9, 11, 11, 10, 12, 11, 10, 8),
        (5, 12, 14, 14, 15, 15, 14, 13, 11),
        (4, 10, 12, 13, 13, 12, 12, 11, 9),
        (6, 12, 13, 15, 16, 15, 14, 13, 12),
        (7, 13, 15, 15, 15, 16, 15, 14, 13),
        (4, 10, 11, 12, 11, 12, 11, 10, 9),
        (5, 12, 12, 14, 14, 13, 14, 12, 10),
        (3, 8, 10, 10, 11, 11, 10, 9, 8),
        (6, 13, 14, 15, 16, 16, 15, 13, 13),
        (8, 14, 15, 16, 17, 16, 16, 15, 14),
        (5, 11, 13, 14, 13, 14, 13, 12, 11),
        (4, 11, 12, 13, 12, 13, 12, 11, 10),
        (7, 13, 14, 16, 16, 17, 16, 14, 13),
    )
    return added_count_2, base_brigades_2, columns_2, initial_brigades_2


@app.cell(hide_code=True)
def _(columns_2, initial_brigades_2):
    _names_2: list[str] = [column[0] for column in columns_2]
    brigades_editor_2: mo.ui.data_editor = mo.ui.data_editor(
        [dict(zip(_names_2, row, strict=True)) for row in initial_brigades_2],
        label="Таблица 2. Новые бригады и выпуск продукции, шт. за час",
    )
    mo.vstack([brigades_editor_2])
    return (brigades_editor_2,)


@app.cell
def _(added_count_2, base_brigades_2, brigades_editor_2, columns_2):
    _added_2: list[tuple[float, ...]] = read_rows(
        brigades_editor_2.value, columns_2, added_count_2
    )
    _brigades_2: list[tuple[float, ...]] = [*base_brigades_2, *_added_2]
    _workers_2: list[int] = [int(row[0]) for row in _brigades_2]
    _shift_output_2: list[int] = [int(sum(row[1:])) for row in _brigades_2]
    _output_per_worker_2: list[float] = [
        output / workers
        for output, workers in zip(_shift_output_2, _workers_2, strict=True)
    ]
    total_workers_2: int = sum(_workers_2)
    total_output_2: int = sum(_shift_output_2)
    mean_output_2: float = total_output_2 / total_workers_2
    _rows_2: list[TableRow] = [
        {
            "Бригада": index,
            "Рабочих": workers,
            "Выпуск, шт.": output,
            "Выпуск на рабочего, шт.": round(per_worker, 4),
        }
        for index, (workers, output, per_worker) in enumerate(
            zip(_workers_2, _shift_output_2, _output_per_worker_2, strict=True), start=1
        )
    ]
    mo.vstack(
        [
            mo.md(
                f"{total_workers_2} рабочих выпустили {total_output_2} изделий. "
                f"Средняя выработка **{mean_output_2:.4f} шт. за смену**."
            ),
            mo.ui.table(_rows_2, selection=None, show_download=False, page_size=18),
        ]
    )
    return mean_output_2, total_output_2, total_workers_2


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 3

    Найти среднюю выработку по интервальным рядам с заданными границами
    (таблица 3) и открытыми крайними интервалами (таблица 4). В таблицу 4
    добавить выработку 7 рабочих. Ввод — целые неотрицательные числа.

    Каждое значение заменяем серединой своего интервала $m_j$ и считаем
    $\bar x = \sum_j m_j f_j / \sum_j f_j$. В таблице 4 ширины крайних групп
    берём равными ширинам соседних групп. Для расчёта середин используем
    условные внешние границы 2 и 13. При распределении рабочих по группам
    крайние интервалы остаются открытыми.
    Значение 11 относится к группе 9–11 по условию «свыше 11».
    """)


@app.cell
def _():
    closed_edges_3: tuple[int, ...] = (3, 5, 7, 9, 11, 13)
    inner_open_edges_3: tuple[int, ...] = (5, 8, 9, 11)
    open_labels_3: tuple[str, ...] = ("до 5", "5–8", "8–9", "9–11", "свыше 11")
    base_frequencies_3: tuple[int, ...] = (10, 30, 40, 15, 5)
    added_count_3: int = 7
    columns_3: tuple[InputColumn, ...] = (("Выработка, шт.", 0, None, True),)
    initial_open_output_3: tuple[int, ...] = (3, 5, 6, 7, 8, 10, 12)
    return (
        added_count_3,
        base_frequencies_3,
        closed_edges_3,
        columns_3,
        initial_open_output_3,
        inner_open_edges_3,
        open_labels_3,
    )


@app.cell(hide_code=True)
def _(columns_3, initial_open_output_3):
    open_editor_3: mo.ui.data_editor = mo.ui.data_editor(
        [{columns_3[0][0]: value} for value in initial_open_output_3],
        label="Таблица 4. Выработка добавленных рабочих",
    )
    mo.vstack([open_editor_3])
    return (open_editor_3,)


@app.cell
def _(
    added_count_3,
    base_frequencies_3,
    closed_edges_3,
    columns_3,
    inner_open_edges_3,
    open_editor_3,
    open_labels_3,
):
    _added_3: list[tuple[float, ...]] = read_rows(
        open_editor_3.value, columns_3, added_count_3
    )
    _open_lower_3: int = inner_open_edges_3[0] - (
        inner_open_edges_3[1] - inner_open_edges_3[0]
    )
    _open_upper_3: int = inner_open_edges_3[-1] + (
        inner_open_edges_3[-1] - inner_open_edges_3[-2]
    )
    open_edges_3: tuple[int, ...] = (_open_lower_3, *inner_open_edges_3, _open_upper_3)

    open_frequencies_3: list[int] = list(base_frequencies_3)
    _value_3: float
    for (_value_3,) in _added_3:
        _group_3: int = bisect_right(inner_open_edges_3, _value_3)
        if _value_3 == inner_open_edges_3[-1]:
            _group_3 -= 1
        open_frequencies_3[_group_3] += 1

    _closed_midpoints_3: list[float] = [
        (lower + upper) / 2 for lower, upper in pairwise(closed_edges_3)
    ]
    _open_midpoints_3: list[float] = [
        (lower + upper) / 2 for lower, upper in pairwise(open_edges_3)
    ]
    _closed_labels_3: list[str] = [
        f"{lower}–{upper}" for lower, upper in pairwise(closed_edges_3)
    ]
    mean_closed_3: float = sum(
        mid * frequency
        for mid, frequency in zip(_closed_midpoints_3, base_frequencies_3, strict=True)
    ) / sum(base_frequencies_3)
    mean_open_3: float = sum(
        mid * frequency
        for mid, frequency in zip(_open_midpoints_3, open_frequencies_3, strict=True)
    ) / sum(open_frequencies_3)

    _rows_3: list[TableRow] = [
        {
            "Таблица": table,
            "Группа, шт.": label,
            "Середина, шт.": mid,
            "Рабочих": frequency,
            "Произведение": mid * frequency,
        }
        for table, labels, midpoints, frequencies in (
            (3, _closed_labels_3, _closed_midpoints_3, base_frequencies_3),
            (4, open_labels_3, _open_midpoints_3, open_frequencies_3),
        )
        for label, mid, frequency in zip(labels, midpoints, frequencies, strict=True)
    ]
    mo.vstack(
        [
            mo.md(
                f"Средняя выработка в таблице 3 **{mean_closed_3:.4f} шт.** "
                f"В дополненной таблице 4 **{mean_open_3:.4f} шт.**"
            ),
            mo.ui.table(_rows_3, selection=None, show_download=False),
        ]
    )
    return mean_closed_3, mean_open_3, open_edges_3, open_frequencies_3


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 4

    Добавить к таблице 5 данные о времени горения 16 ламп и найти взвешенную
    среднюю по способу моментов. Допустимое время — 800–2000 ч.

    Для середины интервала $m_j$ и частоты $f_j$ используем
    $u_j=(m_j-A)/K$ и $f'_j=f_j/k$. Тогда
    $\bar x=A+K\sum_j u_jf'_j/\sum_j f'_j$ при $A=1300$, $K=200$, $k=10$.
    """)


@app.cell
def _():
    edges_4: tuple[int, ...] = (800, 1000, 1200, 1400, 1600, 1800, 2000)
    base_frequencies_4: tuple[int, ...] = (20, 80, 160, 90, 40, 10)
    center_4: float = 1300
    step_4: float = 200
    frequency_scale_4: float = 10
    added_count_4: int = 16
    columns_4: tuple[InputColumn, ...] = (("Время горения, ч", 800, 2000, False),)
    initial_lifetimes_4: tuple[int, ...] = (
        915,
        980,
        1030,
        1095,
        1150,
        1190,
        1220,
        1260,
        1300,
        1330,
        1380,
        1410,
        1490,
        1550,
        1640,
        1850,
    )
    return (
        added_count_4,
        base_frequencies_4,
        center_4,
        columns_4,
        edges_4,
        frequency_scale_4,
        initial_lifetimes_4,
        step_4,
    )


@app.cell(hide_code=True)
def _(columns_4, initial_lifetimes_4):
    lamp_editor_4: mo.ui.data_editor = mo.ui.data_editor(
        [{columns_4[0][0]: float(value)} for value in initial_lifetimes_4],
        label="Таблица 5. Время горения добавленных ламп",
    )
    mo.vstack([lamp_editor_4])
    return (lamp_editor_4,)


@app.cell
def _(
    added_count_4,
    base_frequencies_4,
    center_4,
    columns_4,
    edges_4,
    frequency_scale_4,
    lamp_editor_4,
    step_4,
):
    _added_4: list[tuple[float, ...]] = read_rows(
        lamp_editor_4.value, columns_4, added_count_4
    )
    frequencies_4: list[int] = add_frequencies(
        edges_4, base_frequencies_4, [row[0] for row in _added_4]
    )
    _midpoints_4: list[float] = [
        (lower + upper) / 2 for lower, upper in pairwise(edges_4)
    ]
    _codes_4: list[float] = [(mid - center_4) / step_4 for mid in _midpoints_4]
    _scaled_frequencies_4: list[float] = [
        frequency / frequency_scale_4 for frequency in frequencies_4
    ]
    _moment_4: float = sum(
        code * weight
        for code, weight in zip(_codes_4, _scaled_frequencies_4, strict=True)
    ) / sum(_scaled_frequencies_4)
    mean_moments_4: float = center_4 + step_4 * _moment_4
    mean_direct_4: float = sum(
        mid * frequency
        for mid, frequency in zip(_midpoints_4, frequencies_4, strict=True)
    ) / sum(frequencies_4)
    _rows_4: list[TableRow] = [
        {
            "Интервал, ч": f"{lower}–{upper}",
            "Середина, ч": mid,
            "Ламп": frequency,
            "u": code,
            "f/k": weight,
            "u × f/k": round(code * weight, 4),
        }
        for lower, upper, mid, frequency, code, weight in zip(
            edges_4[:-1],
            edges_4[1:],
            _midpoints_4,
            frequencies_4,
            _codes_4,
            _scaled_frequencies_4,
            strict=True,
        )
    ]
    mo.vstack(
        [
            mo.md(
                f"Первый условный момент **{_moment_4:.6f}**. Среднее время горения "
                f"**{mean_moments_4:.4f} ч**. Прямой расчёт даёт {mean_direct_4:.4f} ч."
            ),
            mo.ui.table(_rows_4, selection=None, show_download=False),
        ]
    )
    return frequencies_4, mean_direct_4, mean_moments_4


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 5

    Дополнить таблицу 6 данными 17 заводов и найти средний процент выполнения
    плана. Допустимые объёмы плана — 18–40 млн руб., проценты выполнения — 90–108%.

    Взвешиваем проценты $p_i$ по плановым объёмам $P_i$.
    Получаем $\bar p=\sum_i P_i p_i/\sum_i P_i$. Фактический выпуск каждого
    завода в млн руб. равен $P_i p_i/100$.
    """)


@app.cell
def _():
    base_plants_5: tuple[tuple[float, float], ...] = (
        (18, 100),
        (22, 105),
        (25, 90),
        (20, 106),
        (40, 108),
    )
    added_count_5: int = 17
    columns_5: tuple[InputColumn, ...] = (
        ("План, млн руб.", 18, 40, False),
        ("Выполнение, %", 90, 108, False),
    )
    initial_plants_5: tuple[tuple[float, float], ...] = (
        (21.5, 101.0),
        (32.0, 103.5),
        (28.0, 96.0),
        (19.0, 93.0),
        (36.0, 106.0),
        (27.5, 100.0),
        (23.0, 102.0),
        (33.0, 104.0),
        (25.0, 98.5),
        (38.0, 107.0),
        (30.0, 95.0),
        (18.5, 99.0),
        (26.0, 105.0),
        (35.0, 101.0),
        (24.0, 97.0),
        (31.0, 104.0),
        (39.0, 102.5),
    )
    return added_count_5, base_plants_5, columns_5, initial_plants_5


@app.cell(hide_code=True)
def _(columns_5, initial_plants_5):
    _names_5: list[str] = [column[0] for column in columns_5]
    plants_editor_5: mo.ui.data_editor = mo.ui.data_editor(
        [dict(zip(_names_5, row, strict=True)) for row in initial_plants_5],
        label="Таблица 6. План и выполнение по новым заводам",
    )
    mo.vstack([plants_editor_5])
    return (plants_editor_5,)


@app.cell
def _(added_count_5, base_plants_5, columns_5, plants_editor_5):
    _added_5: list[tuple[float, ...]] = read_rows(
        plants_editor_5.value, columns_5, added_count_5
    )
    _plants_5: list[tuple[float, ...]] = [*base_plants_5, *_added_5]
    total_plan_5: float = sum(plan for plan, _ in _plants_5)
    total_actual_5: float = sum(
        plan * percentage / 100 for plan, percentage in _plants_5
    )
    mean_percentage_5: float = 100 * total_actual_5 / total_plan_5
    _rows_5: list[TableRow] = [
        {
            "Завод": index,
            "План, млн руб.": plan,
            "Выполнение, %": percentage,
            "Факт, млн руб.": round(plan * percentage / 100, 4),
        }
        for index, (plan, percentage) in enumerate(_plants_5, start=1)
    ]
    mo.vstack(
        [
            mo.md(
                f"Совокупный план **{total_plan_5:.2f} млн руб.** Фактический выпуск "
                f"**{total_actual_5:.4f} млн руб.** Среднее выполнение **{mean_percentage_5:.4f}%**."
            ),
            mo.ui.table(_rows_5, selection=None, show_download=False, page_size=22),
        ]
    )
    return mean_percentage_5, total_actual_5, total_plan_5


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 6

    Найти среднее время обточки детали (таблица 7, 13 новых токарей) и среднюю
    себестоимость изделия (таблица 8, 9 новых заводов). Допустимое время —
    12–16 мин, издержки — 110–460 тыс. руб., себестоимость — 17–25 руб.

    Все токари работают одинаковое время, поэтому среднее время на деталь
    равно простой гармонической $n/\sum_i(1/t_i)$. При издержках $C_i$
    в тысячах рублей и цене производства изделия $c_i$ в рублях количество
    изделий равно $1000C_i/c_i$. Средняя себестоимость равна взвешенной
    гармонической $\sum_i C_i/\sum_i(C_i/c_i)$.
    """)


@app.cell
def _():
    base_times_6: tuple[float, ...] = (12, 15, 14, 16, 14)
    shift_hours_6: int = 8
    time_count_6: int = 13
    time_columns_6: tuple[InputColumn, ...] = (("Время на деталь, мин", 12, 16, False),)
    initial_times_6: tuple[float, ...] = (
        12.5,
        13.0,
        14.0,
        15.0,
        14.5,
        13.5,
        16.0,
        12.0,
        15.5,
        13.0,
        14.0,
        15.0,
        14.5,
    )
    base_costs_6: tuple[tuple[float, float], ...] = (
        (200, 20),
        (460, 23),
        (110, 22),
        (320, 25),
        (280, 17),
    )
    cost_count_6: int = 9
    cost_columns_6: tuple[InputColumn, ...] = (
        ("Издержки, тыс. руб.", 110, 460, False),
        ("Себестоимость, руб.", 17, 25, False),
    )
    initial_costs_6: tuple[tuple[float, float], ...] = (
        (180.0, 18.0),
        (330.0, 22.0),
        (312.0, 24.0),
        (210.0, 20.0),
        (456.0, 24.0),
        (180.0, 25.0),
        (252.0, 21.0),
        (234.0, 18.0),
        (380.0, 19.0),
    )
    return (
        base_costs_6,
        base_times_6,
        cost_columns_6,
        cost_count_6,
        initial_costs_6,
        initial_times_6,
        shift_hours_6,
        time_columns_6,
        time_count_6,
    )


@app.cell(hide_code=True)
def _(cost_columns_6, initial_costs_6, initial_times_6, time_columns_6):
    time_editor_6: mo.ui.data_editor = mo.ui.data_editor(
        [{time_columns_6[0][0]: value} for value in initial_times_6],
        label="Таблица 7. Время обработки детали у новых токарей",
    )
    _cost_names_6: list[str] = [column[0] for column in cost_columns_6]
    costs_editor_6: mo.ui.data_editor = mo.ui.data_editor(
        [dict(zip(_cost_names_6, row, strict=True)) for row in initial_costs_6],
        label="Таблица 8. Новые заводы",
    )
    mo.vstack([time_editor_6, costs_editor_6])
    return costs_editor_6, time_editor_6


@app.cell
def _(base_times_6, time_columns_6, time_count_6, time_editor_6, shift_hours_6):
    _added_times_6: list[tuple[float, ...]] = read_rows(
        time_editor_6.value, time_columns_6, time_count_6
    )
    _times_6: list[float] = [*base_times_6, *[row[0] for row in _added_times_6]]
    mean_time_6: float = len(_times_6) / sum(1 / time for time in _times_6)
    _rows_time_6: list[TableRow] = [
        {
            "Токарь": index,
            "Время на деталь, мин": time,
            "Расчётная выработка, деталей за смену": round(
                60 * shift_hours_6 / time, 4
            ),
        }
        for index, time in enumerate(_times_6, start=1)
    ]
    mo.vstack(
        [
            mo.md(f"Среднее время на обточку одной детали **{mean_time_6:.4f} мин**."),
            mo.ui.table(
                _rows_time_6, selection=None, show_download=False, page_size=18
            ),
        ]
    )
    return (mean_time_6,)


@app.cell
def _(base_costs_6, cost_columns_6, cost_count_6, costs_editor_6):
    _added_costs_6: list[tuple[float, ...]] = read_rows(
        costs_editor_6.value, cost_columns_6, cost_count_6
    )
    _costs_6: list[tuple[float, ...]] = [*base_costs_6, *_added_costs_6]
    total_cost_6: float = sum(cost for cost, _ in _costs_6)
    total_units_6: float = sum(1000 * cost / unit_cost for cost, unit_cost in _costs_6)
    mean_unit_cost_6: float = 1000 * total_cost_6 / total_units_6
    _rows_cost_6: list[TableRow] = [
        {
            "Завод": index,
            "Издержки, тыс. руб.": cost,
            "Себестоимость, руб.": unit_cost,
            "Расчётный выпуск, шт.": round(1000 * cost / unit_cost, 2),
        }
        for index, (cost, unit_cost) in enumerate(_costs_6, start=1)
    ]
    mo.vstack(
        [
            mo.md(
                f"Средняя себестоимость одного изделия **{mean_unit_cost_6:.4f} руб.**"
            ),
            mo.ui.table(
                _rows_cost_6, selection=None, show_download=False, page_size=14
            ),
        ]
    )
    return mean_unit_cost_6, total_cost_6, total_units_6


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 7

    Добавить в таблицу 9 численность персонала 4 предприятий и оценить моду
    числа работников. Допустимая численность — от 100 до 800 человек.

    Модальный интервал имеет наибольшую частоту $f_m$. В ряду с равными
    интервалами используем формулу
    $$M_o=L+h\frac{f_m-f_{m-1}}{(f_m-f_{m-1})+(f_m-f_{m+1})},$$
    где $L$ — нижняя граница модального интервала, $h$ — его ширина.
    """)


@app.cell
def _():
    edges_7: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800)
    base_frequencies_7: tuple[int, ...] = (1, 3, 7, 30, 19, 15, 5)
    added_count_7: int = 4
    columns_7: tuple[InputColumn, ...] = (("Численность, чел.", 100, 800, True),)
    initial_staff_7: tuple[int, ...] = (405, 478, 513, 651)
    return added_count_7, base_frequencies_7, columns_7, edges_7, initial_staff_7


@app.cell(hide_code=True)
def _(columns_7, initial_staff_7):
    mode_editor_7: mo.ui.data_editor = mo.ui.data_editor(
        [{columns_7[0][0]: value} for value in initial_staff_7],
        label="Таблица 9. Численность на добавленных предприятиях",
    )
    mo.vstack([mode_editor_7])
    return (mode_editor_7,)


@app.cell
def _(added_count_7, base_frequencies_7, columns_7, edges_7, mode_editor_7):
    _added_7: list[tuple[float, ...]] = read_rows(
        mode_editor_7.value, columns_7, added_count_7
    )
    frequencies_7: list[int] = add_frequencies(
        edges_7, base_frequencies_7, [row[0] for row in _added_7]
    )
    modal_index_7: int = frequencies_7.index(max(frequencies_7))
    _left_7: int = edges_7[modal_index_7]
    _right_7: int = edges_7[modal_index_7 + 1]
    _modal_frequency_7: int = frequencies_7[modal_index_7]
    _increase_7: int = _modal_frequency_7 - frequencies_7[modal_index_7 - 1]
    _decrease_7: int = _modal_frequency_7 - frequencies_7[modal_index_7 + 1]
    mode_estimate_7: float = _left_7 + (_right_7 - _left_7) * _increase_7 / (
        _increase_7 + _decrease_7
    )
    mo.md(
        f"Модальный интервал **{_left_7}–{_right_7} чел.** содержит {_modal_frequency_7} "
        f"предприятия. Оценка моды **{mode_estimate_7:.2f} чел.**"
    )
    return frequencies_7, modal_index_7, mode_estimate_7


@app.cell(hide_code=True)
def _(edges_7, frequencies_7, modal_index_7, mode_estimate_7):
    _figure: Figure = plt.figure(figsize=(8, 3.4), layout="constrained")
    _axes: Axes = _figure.subplots()
    _widths_7: list[int] = [right - left for left, right in pairwise(edges_7)]
    _colors_7: list[str] = [
        "tab:orange" if index == modal_index_7 else "tab:blue"
        for index in range(len(frequencies_7))
    ]
    _axes.bar(
        edges_7[:-1],
        frequencies_7,
        width=_widths_7,
        align="edge",
        color=_colors_7,
        edgecolor="white",
    )
    _axes.axvline(mode_estimate_7, color="black", linestyle="--", label="Оценка моды")
    _axes.set(
        title="Распределение предприятий по численности персонала",
        xlabel="Численность, чел.",
        ylabel="Предприятий",
    )
    _axes.set_xticks(edges_7)
    _axes.legend()
    plt.show()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 8

    Найти медианы дискретных рядов заработной платы в таблицах 10 и 11.
    Добавить в таблицу 12 сведения о 3 предприятиях и найти медиану численности
    рабочих. Допустимая численность — от 100 до 800 человек.

    В дискретных рядах находим значения центральных наблюдений по накопленным
    частотам. В интервальном ряду медианный интервал первым достигает половины
    объёма $N$. Медиана оценивается по формуле
    $M_e=L+h(N/2-S_{m-1})/f_m$, где $S_{m-1}$ — накопленная частота перед этим
    интервалом, $f_m$ — его частота. Запись «Табл. 1222» в таблице 13 относится
    к таблице 12.
    """)


@app.cell
def _():
    salary_values_8: tuple[int, ...] = (100, 120, 150, 170, 200)
    salary_frequencies_10: tuple[int, ...] = (2, 6, 16, 12, 4)
    salary_frequencies_11: tuple[int, ...] = (2, 6, 12, 16, 4)
    edges_8: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800)
    base_frequencies_8: tuple[int, ...] = (1, 3, 7, 30, 19, 15, 5)
    added_count_8: int = 3
    columns_8: tuple[InputColumn, ...] = (("Численность, чел.", 100, 800, True),)
    initial_staff_8: tuple[int, ...] = (345, 450, 520)
    return (
        added_count_8,
        base_frequencies_8,
        columns_8,
        edges_8,
        initial_staff_8,
        salary_frequencies_10,
        salary_frequencies_11,
        salary_values_8,
    )


@app.cell(hide_code=True)
def _(columns_8, initial_staff_8):
    median_editor_8: mo.ui.data_editor = mo.ui.data_editor(
        [{columns_8[0][0]: value} for value in initial_staff_8],
        label="Таблица 12. Численность на добавленных предприятиях",
    )
    mo.vstack([median_editor_8])
    return (median_editor_8,)


@app.cell
def _(salary_frequencies_10, salary_frequencies_11, salary_values_8):
    _cumulative_10: list[int] = list(accumulate(salary_frequencies_10))
    _cumulative_11: list[int] = list(accumulate(salary_frequencies_11))
    median_salary_10: float = discrete_median(salary_values_8, _cumulative_10)
    median_salary_11: float = discrete_median(salary_values_8, _cumulative_11)
    _rows_salary_8: list[TableRow] = [
        {
            "Зарплата, руб.": salary,
            "Накопленная частота, табл. 10": n_10,
            "Накопленная частота, табл. 11": n_11,
        }
        for salary, n_10, n_11 in zip(
            salary_values_8, _cumulative_10, _cumulative_11, strict=True
        )
    ]
    mo.vstack(
        [
            mo.md(
                f"Медиана в таблице 10 **{median_salary_10:g} руб.** В таблице 11 20-е "
                f"и 21-е наблюдения равны 150 и 170 руб., поэтому медиана **{median_salary_11:g} руб.**"
            ),
            mo.ui.table(_rows_salary_8, selection=None, show_download=False),
        ]
    )
    return median_salary_10, median_salary_11


@app.cell
def _(added_count_8, base_frequencies_8, columns_8, edges_8, median_editor_8):
    _added_8: list[tuple[float, ...]] = read_rows(
        median_editor_8.value, columns_8, added_count_8
    )
    frequencies_8: list[int] = add_frequencies(
        edges_8, base_frequencies_8, [row[0] for row in _added_8]
    )
    cumulative_8: list[int] = list(accumulate(frequencies_8, initial=0))
    half_count_8: float = cumulative_8[-1] / 2
    _median_index_8: int = next(
        index for index, count in enumerate(cumulative_8[1:]) if count >= half_count_8
    )
    _left_8: int = edges_8[_median_index_8]
    _right_8: int = edges_8[_median_index_8 + 1]
    median_staff_8: float = (
        _left_8
        + (_right_8 - _left_8)
        * (half_count_8 - cumulative_8[_median_index_8])
        / frequencies_8[_median_index_8]
    )
    mo.md(
        f"Половина объёма ряда **{half_count_8:g}**. Медианный интервал "
        f"**{_left_8}–{_right_8} чел.** Оценка медианы **{median_staff_8:.2f} чел.**"
    )
    return cumulative_8, frequencies_8, half_count_8, median_staff_8


@app.cell(hide_code=True)
def _(cumulative_8, edges_8, half_count_8, median_staff_8):
    _figure: Figure = plt.figure(figsize=(8, 3.5), layout="constrained")
    _axes: Axes = _figure.subplots()
    _axes.plot(edges_8, cumulative_8, marker="o", label="Накопленные частоты")
    _axes.hlines(
        half_count_8, edges_8[0], median_staff_8, color="tab:orange", linestyle="--"
    )
    _axes.vlines(median_staff_8, 0, half_count_8, color="tab:orange", linestyle="--")
    _axes.scatter(
        [median_staff_8], [half_count_8], color="tab:orange", label="Оценка медианы"
    )
    _axes.set(
        title="Накопленные частоты численности персонала",
        xlabel="Численность, чел.",
        ylabel="Предприятий",
    )
    _axes.set_xticks(edges_8)
    _axes.legend()
    plt.show()


if __name__ == "__main__":
    app.run()
