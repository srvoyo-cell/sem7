import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    from itertools import pairwise
    from math import cos, isclose, isfinite, log10, pi, sin
    from statistics import mean

    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    type TableRow = dict[str, str | int | float | None]
    type Edge = tuple[int, int, float]

    def read_rows(
        text: str, widths: list[int], lower: float, upper: float
    ) -> tuple[list[list[float]], str | None]:
        """Прочитать строки дополнения к таблице исходных данных.

        Args:
            text: Значения, разделённые пробелами, с одной записью на строку.
            widths: Число значений в каждой строке дополнения.
            lower: Нижняя допустимая граница значения.
            upper: Верхняя допустимая граница значения.

        Returns:
            Числовые строки и сообщение об ошибке, если ввод недопустим.
        """
        lines: list[str] = [line for line in text.splitlines() if line.strip()]
        rows: list[list[float]] = []
        if len(lines) != len(widths):
            return (
                rows,
                f"Нужно ввести {len(widths)} строк. Сейчас введено {len(lines)}.",
            )
        row_number: int
        line: str
        width: int
        for row_number, (line, width) in enumerate(zip(lines, widths, strict=True), 1):
            try:
                row: list[float] = [
                    float(value.replace(",", ".")) for value in line.split()
                ]
            except ValueError:
                return (
                    rows,
                    f"Строка {row_number} содержит значение, которое не является числом.",
                )
            if len(row) != width:
                return rows, f"Строка {row_number} должна содержать {width} значений."
            if any(not isfinite(value) or not lower <= value <= upper for value in row):
                return (
                    rows,
                    f"В строке {row_number} допустимы значения от {lower:g} до {upper:g}.",
                )
            rows.append(row)
        return rows, None


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Лабораторная работа № 1. Многомерные группировки в статистике

    Вариант 7 · Преподаватель К. В. Кетова

    По методичке «Лаб. 1.docx» нужно реализовать три метода классификации
    и расширить исходные таблицы соответственно на **7, 13 и 7 элементов**.
    Значения дополнений для варианта в методичке не приведены.
    Поля заполнены демонстрационными данными. Для подстановки значений преподавателя
    отредактируйте соответствующее поле. Числа разделяются пробелами.
    В дробях допустимы точка и запятая.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 1

    Построить дендрид по парным коэффициентам корреляции из таблицы 1
    с добавлением семи признаков $X_{11},\ldots,X_{17}$.
    Цель — выделить группы тесно связанных признаков.

    По § 4.1 для каждого признака сначала выбирается сильнейшая связь.
    Совпадающие пары дают одно ребро. Скопления первого порядка соединяются
    по наибольшему оставшемуся коэффициенту между разными скоплениями.
    Для каждого знака строится свой граф, сила обратной связи равна $|r_{ij}|$.
    Если рёбер данного знака между компонентами нет, эти компоненты остаются отдельными.

    В каждой компоненте упорядочим силы связей $S_1\leqslant\ldots\leqslant S_p$
    и вычислим $i_k=S_k/S_{k-1}$. Среди позиций, для которых $i_k<i_{k+1}$,
    выбирается позиция с наименьшим $i_k$. Удаляются $k-1$ слабейших связей.
    При отсутствии такой позиции компонента сохраняется целиком.

    Коэффициенты таблицы 1 используются как заданные веса рёбер. Для тройки
    $X_8,X_9,X_{10}$ в методичке стоят $r_{8,9}=0{,}54$ и
    $r_{8,10}=r_{9,10}=0{,}99$. Определитель соответствующего блока равен
    $-0{,}193292$, поэтому эти коэффициенты не могут одновременно быть
    выборочными корреляциями трёх признаков. Построение дендрида использует
    порядок весов и применимо к значениям из таблицы.
    """)


@app.cell
def _():
    correlations_upper: list[list[float]] = [
        [0.81, 0.79, 0.67, 0.90, 0.53, 0.98, 0.64, 0.65, 0.77],
        [0.72, 0.76, 0.60, 0.74, 0.94, 0.58, 0.91, 0.95],
        [0.80, 0.79, 0.66, 0.85, 0.68, 0.64, 0.70],
        [0.52, 0.51, 0.63, 0.59, 0.63, 0.67],
        [0.97, 0.99, 0.72, 0.70, 0.71],
        [0.61, 0.70, 0.58, 0.80],
        [0.75, 0.74, 0.68],
        [0.54, 0.99],
        [0.99],
        [],
    ]
    feature_profiles: list[tuple[int, float]] = [
        (1, 0.93),
        (2, 0.91),
        (4, 0.88),
        (5, -0.91),
        (7, 0.94),
        (8, -0.86),
        (10, 0.90),
    ]
    correlation_min: float = -1.0
    correlation_max: float = 1.0
    return (
        correlation_max,
        correlation_min,
        correlations_upper,
        feature_profiles,
    )


@app.cell
def _(
    correlations_upper: list[list[float]],
    feature_profiles: list[tuple[int, float]],
):
    base_feature_count: int = len(correlations_upper)
    base_correlations: list[list[float]] = [
        [1.0 if i == j else 0.0 for j in range(base_feature_count)]
        for i in range(base_feature_count)
    ]
    _first: int
    _second: int
    _coefficient: float
    _upper_row: list[float]
    for _first, _upper_row in enumerate(correlations_upper):
        for _second, _coefficient in enumerate(_upper_row, _first + 1):
            base_correlations[_first][_second] = _coefficient
            base_correlations[_second][_first] = _coefficient

    _feature_defaults: list[str] = []
    _reference: int
    _factor: float
    for _first, (_reference, _factor) in enumerate(feature_profiles):
        _row: list[float] = [
            _factor * _value for _value in base_correlations[_reference - 1]
        ] + [
            _factor
            * _previous_factor
            * base_correlations[_reference - 1][_previous_reference - 1]
            for _previous_reference, _previous_factor in feature_profiles[:_first]
        ]
        _feature_defaults.append(" ".join(f"{_value:.3f}" for _value in _row))

    feature_input = mo.ui.text_area(
        value="\n".join(_feature_defaults),
        label="Связи X11–X17 с предыдущими признаками",
        rows=len(feature_profiles) + 1,
        full_width=True,
        debounce=True,
    )
    mo.vstack(
        [
            mo.md(
                "В каждой строке укажите связи нового признака со всеми предыдущими "
                "по порядку их номеров. Для X11 нужно 10 коэффициентов, для X17 — 16. "
                "Допустимый диапазон от −1 до 1. "
                "В демонстрации дополнительные строки построены на основе "
                "профилей выбранных исходных признаков с множителями из ячейки констант."
            ),
            feature_input,
        ]
    )
    return base_correlations, base_feature_count, feature_input


@app.cell
def _(
    base_correlations: list[list[float]],
    base_feature_count: int,
    correlation_max: float,
    correlation_min: float,
    feature_input,
    feature_profiles: list[tuple[int, float]],
):
    _feature_rows: list[list[float]]
    _error: str | None
    _feature_rows, _error = read_rows(
        feature_input.value,
        list(range(base_feature_count, base_feature_count + len(feature_profiles))),
        correlation_min,
        correlation_max,
    )
    mo.stop(_error is not None, mo.md(f"**Дополнение таблицы 1.** {_error}"))
    correlations: list[list[float]] = [row.copy() for row in base_correlations]
    _row: list[float]
    _index: int
    _value: float
    for _row in _feature_rows:
        for _index, _value in enumerate(_row):
            correlations[_index].append(_value)
        correlations.append([*_row, 1.0])

    _matrix_rows: list[TableRow] = [
        {"Признак": f"X{i + 1}", **{f"X{j + 1}": value for j, value in enumerate(row)}}
        for i, row in enumerate(correlations)
    ]
    mo.ui.table(_matrix_rows, selection=None, pagination=False, show_download=False)
    return (correlations,)


@app.cell
def _(correlations: list[list[float]]):
    feature_count: int = len(correlations)
    dendrites: dict[str, list[Edge]] = {}
    groups_by_sign: dict[str, list[list[int]]] = {}
    removed_by_sign: dict[str, set[Edge]] = {}
    _group_rows: list[TableRow] = []
    _edge_rows: list[TableRow] = []
    _name: str
    _sign: int
    for _name, _sign in [("Прямые", 1), ("Обратные", -1)]:
        _candidates: list[Edge] = [
            (i, j, _sign * correlations[i][j])
            for i in range(feature_count)
            for j in range(i + 1, feature_count)
            if _sign * correlations[i][j] > 0
        ]
        _candidates.sort(key=lambda edge: (-edge[2], edge[0], edge[1]))

        _first_edges: set[Edge] = set()
        _feature: int
        for _feature in range(feature_count):
            _nearest: Edge | None = next(
                (edge for edge in _candidates if _feature in edge[:2]), None
            )
            if _nearest is not None:
                _first_edges.add(_nearest)

        _labels: list[int] = list(range(feature_count))
        _tree: list[Edge] = []
        _edge: Edge
        for _edge in [
            *[edge for edge in _candidates if edge in _first_edges],
            *[edge for edge in _candidates if edge not in _first_edges],
        ]:
            _first: int
            _second: int
            _weight: float
            _first, _second, _weight = _edge
            _left: int = _labels[_first]
            _right: int = _labels[_second]
            if _left != _right:
                _tree.append(_edge)
                _labels = [_left if label == _right else label for label in _labels]

        _removed: set[Edge] = set()
        _ratios: dict[Edge, float] = {}
        _component: int
        for _component in sorted(set(_labels)):
            _ordered: list[Edge] = sorted(
                (edge for edge in _tree if _labels[edge[0]] == _component),
                key=lambda edge: (edge[2], edge[0], edge[1]),
            )
            _previous: Edge
            _current: Edge
            for _previous, _current in pairwise(_ordered):
                _ratios[_current] = _current[2] / _previous[2]
            _cuts: list[int] = [
                index
                for index in range(1, len(_ordered) - 1)
                if _ratios[_ordered[index]] < _ratios[_ordered[index + 1]]
                and not isclose(_ratios[_ordered[index]], _ratios[_ordered[index + 1]])
            ]
            if _cuts:
                _cut_index: int = min(
                    _cuts, key=lambda index: (_ratios[_ordered[index]], index)
                )
                _removed.update(_ordered[:_cut_index])

        _labels = list(range(feature_count))
        for _edge in _tree:
            _first, _second, _weight = _edge
            _left, _right = _labels[_first], _labels[_second]
            if _edge not in _removed:
                _labels = [_left if label == _right else label for label in _labels]

        _components: dict[int, list[int]] = {}
        for _feature, _component in enumerate(_labels):
            _components.setdefault(_component, []).append(_feature)
        _groups: list[list[int]] = list(_components.values())
        dendrites[_name] = _tree
        groups_by_sign[_name] = _groups
        removed_by_sign[_name] = _removed

        _number: int
        _group: list[int]
        for _number, _group in enumerate(_groups, 1):
            _group_rows.append(
                {
                    "Связи": _name,
                    "Группа": _number,
                    "Признаки": ", ".join(f"X{feature + 1}" for feature in _group),
                    "Число признаков": len(_group),
                }
            )
        for _edge in sorted(_tree, key=lambda edge: (edge[2], edge[0], edge[1])):
            _first, _second, _weight = _edge
            _ratio: float | None = _ratios.get(_edge)
            _edge_rows.append(
                {
                    "Связи": _name,
                    "Ребро": f"X{_first + 1} — X{_second + 1}",
                    "Коэффициент корреляции": _sign * _weight,
                    "Этап": "Скопления первого порядка"
                    if _edge in _first_edges
                    else "Объединение скоплений",
                    "Отношение iₖ": round(_ratio, 5) if _ratio is not None else None,
                    "Разрез": "Да" if _edge in _removed else "",
                }
            )

    mo.vstack(
        [
            mo.md("### Рёбра дендридов"),
            mo.ui.table(_edge_rows, selection=None, show_download=False),
            mo.md("### Группы после разреза"),
            mo.ui.table(_group_rows, selection=None, show_download=False),
        ]
    )
    return dendrites, groups_by_sign, removed_by_sign


@app.cell
def _(
    dendrites: dict[str, list[Edge]],
    groups_by_sign: dict[str, list[list[int]]],
    removed_by_sign: dict[str, set[Edge]],
):
    _name: str
    _tree: list[Edge]
    for _name, _tree in dendrites.items():
        if not _tree:
            continue
        _figure: Figure
        _axis: Axes
        _figure, _axis = plt.subplots(figsize=(7, 6), layout="constrained")
        _colors: list[str] = [
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "C6",
            "C7",
            "C8",
            "C9",
        ]
        _order: list[int] = [
            feature for group in groups_by_sign[_name] for feature in group
        ]
        _positions: dict[int, tuple[float, float]] = {
            feature: (
                cos(pi / 2 - 2 * pi * index / len(_order)),
                sin(pi / 2 - 2 * pi * index / len(_order)),
            )
            for index, feature in enumerate(_order)
        }
        _first: int
        _second: int
        _weight: float
        for _first, _second, _weight in _tree:
            _x1, _y1 = _positions[_first]
            _x2, _y2 = _positions[_second]
            _removed_edge: bool = (_first, _second, _weight) in removed_by_sign[_name]
            _axis.plot(
                [_x1, _x2],
                [_y1, _y2],
                color="0.60" if _removed_edge else "0.22",
                linestyle="--" if _removed_edge else "-",
                linewidth=0.8 if _removed_edge else 1.8,
            )

        _group_number: int
        _group: list[int]
        _feature: int
        for _group_number, _group in enumerate(groups_by_sign[_name]):
            _color: str = _colors[_group_number % len(_colors)]
            for _feature in _group:
                _x, _y = _positions[_feature]
                _axis.scatter(_x, _y, color=_color, zorder=3)
                _axis.text(
                    1.13 * _x, 1.13 * _y, f"X{_feature + 1}", ha="center", va="center"
                )
        _axis.set(
            title=f"{_name} связи. Число групп — {len(groups_by_sign[_name])}\nПунктир — удалённые связи",
            aspect="equal",
            xlim=(-1.27, 1.27),
            ylim=(-1.27, 1.30),
        )
        _axis.set_axis_off()
        plt.show()


@app.cell
def _(groups_by_sign: dict[str, list[list[int]]]):
    _findings: list[str] = []
    _direction: str
    _groups: list[list[int]]
    for _direction, _groups in groups_by_sign.items():
        _largest: list[int] = max(_groups, key=len)
        _findings.append(
            f"- {_direction} связи дали **{len(_groups)}** групп, "
            f"признаков в крупнейшей группе **{len(_largest)}**."
        )
    mo.md("\n".join(_findings))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 2

    Применить метод шаров к расстояниям из таблицы 2.
    Добавить 13 объектов $V_{10},\ldots,V_{22}$ и выделить группы по близости объектов.

    Используем первый способ расчёта радиуса из § 4.2.
    Для оставшихся объектов $W$ на каждом шаге
    $$r=\max_{j\in W}\min_{i\in W,\,i\ne j} C_{ij}.$$
    В шар центра $j$ входят все объекты с $C_{ij}\leqslant r$, включая его центр.
    Выбирается шар с наибольшим числом объектов. При равной численности
    в таблице расстояний минимизируем сумму расстояний от центра до объектов шара.
    При равенстве суммы выбираем центр с меньшим номером. После выделения группы
    её объекты удаляются, а радиус пересчитывается.

    В исходной таблице в строке $V_2$ для пары $V_2,V_4$ напечатано 18,
    а в строке $V_4$ стоит 8. Принято симметричное значение 8, которое соответствует
    строке $V_4$ и расстояниям до $V_1$ в этом примере.
    """)


@app.cell
def _():
    distance_upper: list[list[float]] = [
        [6, 11, 14, 18, 23, 26, 32, 38],
        [5, 8, 12, 17, 20, 26, 32],
        [3, 9, 12, 15, 21, 27],
        [4, 9, 12, 18, 24],
        [5, 8, 14, 20],
        [3, 9, 15],
        [6, 12],
        [6],
        [],
    ]
    extra_positions: list[float] = [1, 4, 8, 12, 16, 19, 21, 24, 27, 30, 34, 36, 37]
    minimum_distance: float = 0.0
    return distance_upper, extra_positions, minimum_distance


@app.cell
def _(distance_upper: list[list[float]], extra_positions: list[float]):
    _base_positions: list[float] = [0.0, *distance_upper[0]]
    _positions: list[float] = _base_positions + extra_positions
    _distance_defaults: list[str] = [
        " ".join(f"{abs(position - prior):g}" for prior in _positions[:index])
        for index, position in enumerate(_positions)
        if index >= len(_base_positions)
    ]
    distance_input = mo.ui.text_area(
        value="\n".join(_distance_defaults),
        label="Расстояния от V10–V22 до предыдущих объектов",
        rows=8,
        full_width=True,
        debounce=True,
    )
    mo.vstack(
        [
            mo.md(
                "В строке нового объекта перечислите расстояния до всех предыдущих объектов "
                "по порядку их номеров. Для V10 укажите 9 неотрицательных чисел, для V22 — 21. "
                "В демонстрационных строках расстояния рассчитаны как модули разностей "
                "координат. Для исходных объектов координаты взяты из строки V1."
            ),
            distance_input,
        ]
    )
    return (distance_input,)


@app.cell
def _(
    distance_input,
    distance_upper: list[list[float]],
    extra_positions: list[float],
    minimum_distance: float,
):
    _base_object_count: int = len(distance_upper)
    _distance_rows: list[list[float]]
    _error: str | None
    _distance_rows, _error = read_rows(
        distance_input.value,
        list(range(_base_object_count, _base_object_count + len(extra_positions))),
        minimum_distance,
        float("inf"),
    )
    mo.stop(_error is not None, mo.md(f"**Дополнение таблицы 2.** {_error}"))
    distances: list[list[float]] = [
        [0.0] * _base_object_count for _ in range(_base_object_count)
    ]
    _first: int
    _second: int
    _row: list[float]
    _distance: float
    for _first, _row in enumerate(distance_upper):
        for _second, _distance in enumerate(_row, _first + 1):
            distances[_first][_second] = _distance
            distances[_second][_first] = _distance
    for _row in _distance_rows:
        for _first, _distance in enumerate(_row):
            distances[_first].append(_distance)
        distances.append([*_row, 0.0])

    _matrix_rows: list[TableRow] = [
        {"Объект": f"V{i + 1}", **{f"V{j + 1}": value for j, value in enumerate(row)}}
        for i, row in enumerate(distances)
    ]
    mo.ui.table(_matrix_rows, selection=None, pagination=False, show_download=False)
    return (distances,)


@app.cell
def _(distances: list[list[float]]):
    _remaining: list[int] = list(range(len(distances)))
    ball_groups: list[tuple[int, float, list[int]]] = []
    _rows: list[TableRow] = []
    while _remaining:
        _radius: float = (
            max(min(distances[i][j] for i in _remaining if i != j) for j in _remaining)
            if len(_remaining) > 1
            else 0.0
        )
        _balls: dict[int, list[int]] = {
            center: [
                index for index in _remaining if distances[center][index] <= _radius
            ]
            for center in _remaining
        }
        _chosen: int = min(
            _balls,
            key=lambda center: (
                -len(_balls[center]),
                sum(distances[center][index] for index in _balls[center]),
                center,
            ),
        )
        _group: list[int] = _balls[_chosen]
        ball_groups.append((_chosen, _radius, _group))
        _rows.append(
            {
                "Шаг": len(ball_groups),
                "Радиус": _radius,
                "Центр": f"V{_chosen + 1}",
                "Число объектов": len(_group),
                "Сумма расстояний от центра": sum(
                    distances[_chosen][index] for index in _group
                ),
                "Объекты": ", ".join(f"V{index + 1}" for index in _group),
            }
        )
        _remaining = [index for index in _remaining if index not in _group]

    mo.ui.table(_rows, selection=None, pagination=False, show_download=False)
    return (ball_groups,)


@app.cell
def _(
    ball_groups: list[tuple[int, float, list[int]]],
    distances: list[list[float]],
):
    _order: list[int] = [
        index for _center, _radius, group in ball_groups for index in group
    ]
    _matrix: list[list[float]] = [[distances[i][j] for j in _order] for i in _order]
    _labels: list[str] = [f"V{index + 1}" for index in _order]
    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 7), layout="constrained")
    _image = _axis.imshow(_matrix, cmap="Blues", origin="upper")
    _axis.set_xticks(range(len(_order)), labels=_labels, rotation=45, ha="right")
    _axis.set_yticks(range(len(_order)), labels=_labels)
    _axis.set(
        title="Расстояния между объектами после группировки",
        xlabel="Объект",
        ylabel="Объект",
    )
    _boundary: float = -0.5
    _group: list[int]
    for _center, _radius, _group in ball_groups[:-1]:
        _boundary += len(_group)
        _axis.axhline(_boundary, color="0.30", linewidth=1.0)
        _axis.axvline(_boundary, color="0.30", linewidth=1.0)
    _figure.colorbar(_image, ax=_axis, label="Расстояние")
    plt.show()


@app.cell
def _(ball_groups: list[tuple[int, float, list[int]]]):
    _center, _radius, _largest = max(ball_groups, key=lambda group: len(group[2]))
    _last_radius: float = ball_groups[-1][1]
    mo.md(
        f"Получено **{len(ball_groups)}** групп. Крупнейшая включает **{len(_largest)}** "
        f"объектов с центром $V_{{{_center + 1}}}$ при радиусе **{_radius:g}**. "
        f"На последнем шаге радиус равен **{_last_radius:g}**."
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Задание 3

    По данным таблицы 3 и семи дополнительным строкам вычислить многомерную среднюю,
    распределить объекты по интервалам и найти средние значения признаков в группах.

    По § 4.3 нормируем каждый из трёх признаков по его среднему уровню:
    $$P_{ij}=\frac{X_{ij}}{\overline X_j}, \qquad P_i=\frac13\sum_{j=1}^3 P_{ij}.$$
    Число интервалов $k$ равно округлённому значению $1+3{,}3\lg n$,
    их ширина $h=(\max P_i-\min P_i)/k$. Интервалы замкнуты слева, последний включает
    также максимальное значение. При совпадении всех $P_i$ достаточно одной группы.
    """)


@app.cell
def _():
    base_observations: list[tuple[float, float, float]] = [
        (8, 7, 62),
        (3, 5, 53),
        (2, 15, 78),
        (1, 9, 95),
        (6, 20, 62),
        (2, 9, 46),
        (1, 18, 84),
        (5, 1, 72),
        (6, 15, 40),
        (1, 9, 43),
    ]
    extra_observations: list[tuple[float, float, float]] = [
        (4, 7, 57),
        (7, 17, 88),
        (2, 4, 50),
        (3, 12, 74),
        (5, 19, 66),
        (1, 3, 48),
        (6, 13, 81),
    ]
    feature_names: list[str] = ["X1", "X2", "X3"]
    sturges_factor: float = 3.3
    return base_observations, extra_observations, feature_names, sturges_factor


@app.cell
def _(
    base_observations: list[tuple[float, float, float]],
    extra_observations: list[tuple[float, float, float]],
    feature_names: list[str],
):
    observation_bounds: list[tuple[float, float]] = [
        (
            min(row[j] for row in base_observations),
            max(row[j] for row in base_observations),
        )
        for j in range(len(feature_names))
    ]
    observation_input = mo.ui.text_area(
        value="\n".join(
            " ".join(f"{value:g}" for value in row) for row in extra_observations
        ),
        label="Значения X1, X2 и X3 для объектов 11–17",
        rows=len(extra_observations) + 1,
        full_width=True,
        debounce=True,
    )
    _ranges: str = ", ".join(
        f"{name} от {lower:g} до {upper:g}"
        for name, (lower, upper) in zip(feature_names, observation_bounds, strict=True)
    )
    mo.vstack(
        [
            mo.md(
                f"Введите три значения в строке в пределах исходных диапазонов. {_ranges}."
            ),
            observation_input,
        ]
    )
    return observation_bounds, observation_input


@app.cell
def _(
    base_observations: list[tuple[float, float, float]],
    extra_observations: list[tuple[float, float, float]],
    feature_names: list[str],
    observation_bounds: list[tuple[float, float]],
    observation_input,
):
    _observations_new: list[list[float]]
    _error: str | None
    _observations_new, _error = read_rows(
        observation_input.value,
        [len(feature_names)] * len(extra_observations),
        min(lower for lower, _upper in observation_bounds),
        max(upper for _lower, upper in observation_bounds),
    )
    mo.stop(_error is not None, mo.md(f"**Дополнение таблицы 3.** {_error}"))
    _row_number: int
    _row: list[float]
    for _row_number, _row in enumerate(_observations_new, 1):
        for _value, _name, (_lower, _upper) in zip(
            _row, feature_names, observation_bounds, strict=True
        ):
            mo.stop(
                not _lower <= _value <= _upper,
                mo.md(
                    f"**Дополнение таблицы 3.** В строке {_row_number} значение {_name} "
                    f"должно быть от {_lower:g} до {_upper:g}."
                ),
            )

    observations: list[list[float]] = [
        list(row) for row in base_observations
    ] + _observations_new
    return (observations,)


@app.cell
def _(
    feature_names: list[str],
    observations: list[list[float]],
    sturges_factor: float,
):
    feature_means: list[float] = [
        mean(row[j] for row in observations) for j in range(len(feature_names))
    ]
    normalized_rows: list[list[float]] = [
        [value / average for value, average in zip(row, feature_means, strict=True)]
        for row in observations
    ]
    scores: list[float] = [mean(row) for row in normalized_rows]
    _score_min: float = min(scores)
    _score_max: float = max(scores)
    _group_count: int = (
        round(1 + sturges_factor * log10(len(scores))) if _score_max > _score_min else 1
    )
    _step: float = (_score_max - _score_min) / _group_count
    score_boundaries: list[float] = [
        *[_score_min + index * _step for index in range(_group_count)],
        _score_max,
    ]

    mean_groups: list[list[int]] = [[] for _ in range(_group_count)]
    _object: int
    _score: float
    for _object, _score in enumerate(scores):
        _index: int = sum(_score >= boundary for boundary in score_boundaries[1:-1])
        mean_groups[_index].append(_object)

    _object_rows: list[TableRow] = [
        {
            "Объект": index + 1,
            **dict(zip(feature_names, row, strict=True)),
            **{
                f"{name} / среднее": round(value, 5)
                for name, value in zip(feature_names, normalized, strict=True)
            },
            "Многомерная средняя": round(score, 5),
        }
        for index, (row, normalized, score) in enumerate(
            zip(observations, normalized_rows, scores, strict=True)
        )
    ]
    _group_rows: list[TableRow] = []
    _group_index: int
    _objects: list[int]
    for _group_index, _objects in enumerate(mean_groups):
        _closed: str = "]" if _group_index == len(mean_groups) - 1 else ")"
        _group_rows.append(
            {
                "Группа": _group_index + 1,
                "Интервал": f"[{score_boundaries[_group_index]:.5f} … {score_boundaries[_group_index + 1]:.5f}{_closed}",
                "Число объектов": len(_objects),
                "Объекты": ", ".join(str(index + 1) for index in _objects) or "—",
                **{
                    f"Среднее {name}": round(
                        mean(observations[index][j] for index in _objects), 5
                    )
                    if _objects
                    else None
                    for j, name in enumerate(feature_names)
                },
            }
        )

    _mean_labels: list[str] = [
        f"{name} = {value:.5f}"
        for name, value in zip(feature_names, feature_means, strict=True)
    ]
    mo.vstack(
        [
            mo.md(
                f"Средние уровни признаков — {', '.join(_mean_labels)}. "
                f"Число интервалов **{_group_count}**, ширина **{_step:.5f}**."
            ),
            mo.ui.table(
                _object_rows, selection=None, pagination=False, show_download=False
            ),
            mo.ui.table(
                _group_rows, selection=None, pagination=False, show_download=False
            ),
        ]
    )
    return mean_groups, score_boundaries, scores


@app.cell
def _(
    mean_groups: list[list[int]],
    score_boundaries: list[float],
    scores: list[float],
):
    _group_index_by_object: dict[int, int] = {
        index: group_index
        for group_index, group in enumerate(mean_groups)
        for index in group
    }
    _order: list[int] = sorted(range(len(scores)), key=scores.__getitem__)
    _figure: Figure
    _axis: Axes
    _figure, _axis = plt.subplots(figsize=(8, 5.5), layout="constrained")
    _axis.barh(
        [str(index + 1) for index in _order],
        [scores[index] for index in _order],
        color=[f"C{_group_index_by_object[index]}" for index in _order],
    )
    _boundary: float
    for _boundary in score_boundaries[1:-1]:
        _axis.axvline(_boundary, color="0.35", linestyle="--", linewidth=0.9)
    _axis.set(
        title="Распределение объектов по многомерной средней",
        xlabel="Многомерная средняя (безразмерная величина)",
        ylabel="Номер объекта",
    )
    plt.show()


@app.cell
def _(mean_groups: list[list[int]], scores: list[float]):
    _smallest: int = min(range(len(scores)), key=scores.__getitem__)
    _largest: int = max(range(len(scores)), key=scores.__getitem__)
    _size_labels: str = ", ".join(str(len(group)) for group in mean_groups)
    mo.md(
        f"Численность групп по возрастанию многомерной средней — **{_size_labels}**. "
        f"Минимум **{scores[_smallest]:.5f}** имеет объект **{_smallest + 1}**, "
        f"максимум **{scores[_largest]:.5f}** — объект **{_largest + 1}**."
    )


if __name__ == "__main__":
    app.run()
