import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from copy import deepcopy
    from io import BytesIO
    from time import perf_counter

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from torch import Tensor, nn
    from torch.autograd.graph import Node
    from torch.nn import functional as F

    return (
        BytesIO,
        F,
        Figure,
        FigureCanvasAgg,
        NDArray,
        Node,
        Tensor,
        deepcopy,
        mo,
        nn,
        np,
        perf_counter,
        plt,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Практическая работа № 4. Реализация рекуррентных нейронных сетей

    **Цель** — реализовать, обучить и сравнить RNN, LSTM и GRU, проверить распространение
    градиента во времени и построить прогноз временного ряда без утечек.

    ## Аудиторные задачи
    """)


@app.cell
def _(mo, np, torch):
    device: torch.device = torch.device("mps")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "Для обучения в этом ноутбуке требуется доступный Metal GPU (MPS)."
        )
    mo.md(
        f"PyTorch **{torch.__version__}**, NumPy **{np.__version__}**. Устройство обучения **{device}**."
    )
    return (device,)


@app.cell
def _(BytesIO, Figure, FigureCanvasAgg, mo, plt):
    def show_plot(figure: Figure, description: str) -> mo.Html:
        """Встроить график в ячейку marimo через буфер в оперативной памяти.

        Args:
            figure: График Matplotlib.
            description: Подпись для средств чтения с экрана.

        Returns:
            Изображение для вывода в ноутбуке.
        """
        if plt.isinteractive():
            plt.show()
        with BytesIO() as buffer:
            FigureCanvasAgg(figure).print_png(buffer)
            view: mo.Html = mo.image(buffer.getvalue(), alt=description)
        plt.close(figure)
        return view

    return (show_plot,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 1

    Для $d=16$ и $m=64$ найдите число параметров однослойных RNN, LSTM и GRU,
    двухслойной LSTM и однослойной двунаправленной GRU. Проверьте числа средствами PyTorch.

    Для одного направления каждый из $g$ блоков имеет матрицы на $md$ и $m^2$
    коэффициентов и два вектора смещений по $m$ коэффициентов.
    Получаем $g\,m(d+m+2)$, где $g=1,4,3$ для RNN, LSTM и GRU.
    У второго слоя однонаправленной LSTM вход имеет размер $m$.
    У двунаправленной GRU первого слоя каждому направлению передаётся вход размерности $d$.
    """)


@app.cell
def _():
    input_size_1: int = 16
    hidden_size_1: int = 64
    return hidden_size_1, input_size_1


@app.cell
def _(hidden_size_1, input_size_1, mo, nn):
    _unit: int = hidden_size_1 * (input_size_1 + hidden_size_1 + 2)
    _lstm_second: int = 4 * hidden_size_1 * (2 * hidden_size_1 + 2)
    _configurations: tuple[tuple[str, nn.Module, int], ...] = (
        ("RNN", nn.RNN(input_size_1, hidden_size_1), _unit),
        ("LSTM", nn.LSTM(input_size_1, hidden_size_1), 4 * _unit),
        ("GRU", nn.GRU(input_size_1, hidden_size_1), 3 * _unit),
        (
            "LSTM, 2 слоя",
            nn.LSTM(input_size_1, hidden_size_1, num_layers=2),
            4 * _unit + _lstm_second,
        ),
        (
            "GRU, 2 направления",
            nn.GRU(input_size_1, hidden_size_1, bidirectional=True),
            6 * _unit,
        ),
    )
    _rows: list[dict[str, str | int]] = []
    for _name, _layer, _formula in _configurations:
        _actual: int = sum(_parameter.numel() for _parameter in _layer.parameters())
        assert _actual == _formula
        _rows.append({"Слой": _name, "По формуле": _formula, "PyTorch": _actual})
    mo.ui.table(_rows, selection=None, show_download=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 2

    Перенесите веса из RNN типовой задачи 1 в `nn.RNNCell` и воспроизведите выход.
    Определите формы `output` и `h_n` двухслойной двунаправленной GRU при входе $(B,T,d)$
    и соберите полное финальное представление.

    Выход GRU имеет форму $(B,T,2m)$, финальные состояния — $(4,B,m)$.
    `torch.cat((h_n[-2], h_n[-1]), dim=1)` даёт $(B,2m)$ из состояний
    последнего слоя в двух направлениях. Прямое направление завершает проход
    на позиции $T-1$, обратное — на позиции $0$.
    """)


@app.cell
def _():
    seed_2: int = 42
    batch_2: int = 2
    steps_2: int = 5
    features_2: int = 3
    hidden_2: int = 4
    tolerance_2: float = 1e-6
    return batch_2, features_2, hidden_2, seed_2, steps_2, tolerance_2


@app.cell
def _(
    Tensor,
    batch_2,
    features_2,
    hidden_2,
    mo,
    nn,
    np,
    seed_2,
    steps_2,
    tolerance_2,
    torch,
):
    torch.manual_seed(seed_2)
    np.random.seed(seed_2)
    _input: Tensor = torch.randn(batch_2, steps_2, features_2)
    _rnn: nn.RNN = nn.RNN(features_2, hidden_2, batch_first=True)
    _cell: nn.RNNCell = nn.RNNCell(features_2, hidden_2)
    _gru: nn.GRU = nn.GRU(
        features_2, hidden_2, num_layers=2, bidirectional=True, batch_first=True
    )
    with torch.no_grad():
        _cell.weight_ih.copy_(_rnn.weight_ih_l0)
        _cell.weight_hh.copy_(_rnn.weight_hh_l0)
        _cell.bias_ih.copy_(_rnn.bias_ih_l0)
        _cell.bias_hh.copy_(_rnn.bias_hh_l0)
        _hidden: Tensor = torch.zeros(batch_2, hidden_2)
        _history: list[Tensor] = []
        for _step in _input.unbind(dim=1):
            _hidden = _cell(_step, _hidden)
            _history.append(_hidden)
        _rnn_output, _rnn_final = _rnn(_input)
        _gru_output, _gru_final = _gru(_input)
        _representation: Tensor = torch.cat((_gru_final[-2], _gru_final[-1]), dim=1)
    _error: float = float((torch.stack(_history, dim=1) - _rnn_output).abs().max())
    assert _error <= tolerance_2
    torch.testing.assert_close(_hidden, _rnn_final[0], atol=tolerance_2, rtol=0)
    torch.testing.assert_close(
        _representation[:, :hidden_2], _gru_output[:, -1, :hidden_2]
    )
    torch.testing.assert_close(
        _representation[:, hidden_2:], _gru_output[:, 0, hidden_2:]
    )
    mo.md(f"""
    Максимальное расхождение RNN и RNNCell на всех шагах — **{_error:.2e}**.
    Финальные состояния совпали. Формы GRU: `output = {tuple(_gru_output.shape)}`,
    `h_n = {tuple(_gru_final.shape)}`, полное представление — `{tuple(_representation.shape)}`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 3

    Проверьте оценку (4.4). Для $W_{hh}=\alpha Q$ с ортогональной $Q$ и нулевым
    входным вкладом измерьте $\ln\|\partial L/\partial h_0\|_2$ в зависимости от $T$
    и сравните наклон с $\ln\alpha$.

    При $h_0=0$ все состояния нулевые. Так как $\tanh'(0)=1$, каждый якобиан
    $J_j=\alpha Q$. По (4.3) для $L=\sum_i(h_T)_i$ имеем
    $\nabla_{h_0} L = (\alpha Q^\top)^T \mathbf 1$.
    Ортогональное преобразование сохраняет норму, поэтому
    $\ln\|\nabla_{h_0} L\|_2 = T\ln\alpha+\tfrac12\ln m$.
    """)


@app.cell
def _():
    seed_3: int = 42
    hidden_3: int = 32
    scales_3: tuple[float, ...] = (0.9, 1.0, 1.5)
    steps_3: tuple[int, ...] = (10, 20, 50, 100)
    return hidden_3, scales_3, seed_3, steps_3


@app.cell
def _(Tensor, hidden_3, mo, nn, np, plt, scales_3, seed_3, show_plot, steps_3, torch):
    torch.manual_seed(seed_3)
    np.random.seed(seed_3)
    _orthogonal: Tensor = nn.init.orthogonal_(
        torch.empty(hidden_3, hidden_3, dtype=torch.float64)
    )
    _rows: list[dict[str, float | int]] = []
    _slopes: list[dict[str, float]] = []
    _figure, _axes = plt.subplots(figsize=(7, 4), layout="constrained")
    for _alpha in scales_3:
        _rnn: nn.RNN = nn.RNN(1, hidden_3, batch_first=True, dtype=torch.float64)
        with torch.no_grad():
            _rnn.weight_hh_l0.copy_(_alpha * _orthogonal)
            _rnn.weight_ih_l0.zero_()
            _rnn.bias_ih_l0.zero_()
            _rnn.bias_hh_l0.zero_()
        _logs: list[float] = []
        for _length in steps_3:
            _h0: Tensor = torch.zeros(
                1, 1, hidden_3, dtype=torch.float64, requires_grad=True
            )
            _input: Tensor = torch.randn(1, _length, 1, dtype=torch.float64)
            _, _final = _rnn(_input, _h0)
            (_gradient,) = torch.autograd.grad(_final.sum(), _h0)
            _norm: float = float(_gradient.norm())
            _log_norm: float = float(np.log(_norm))
            _logs.append(_log_norm)
            _rows.append(
                {"α": _alpha, "T": _length, "Норма": _norm, "ln нормы": _log_norm}
            )
        _slope: float = float(np.polyfit(steps_3, _logs, deg=1)[0])
        _expected: float = float(np.log(_alpha))
        assert abs(_slope - _expected) < 1e-10
        _slopes.append({"α": _alpha, "Наклон": _slope, "ln α": _expected})
        _axes.plot(steps_3, _logs, marker="o", label=f"α = {_alpha:g}")
    _axes.set(
        xlabel="Длина последовательности T",
        ylabel="ln нормы градиента",
        title="Градиент по начальному состоянию RNN",
    )
    _axes.legend()
    mo.vstack(
        [
            show_plot(_figure, "Логарифм нормы градиента RNN для трёх значений α"),
            mo.ui.table(_slopes, selection=None, show_download=False),
            mo.ui.table(_rows, selection=None, show_download=False),
            mo.md(
                "При α < 1 градиент затухает, при α = 1 сохраняет норму, при α > 1 растёт экспоненциально."
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 4

    Реализуйте ограничение глобальной $L_2$-нормы по (4.10) и сравните с
    `clip_grad_norm_` с точностью $10^{-6}$.

    Общая норма равна $\sqrt{\sum_p\sum_i g_{p,i}^2}$. В PyTorch все градиенты
    умножаются на $\min(1,\theta/(\|g\|_2+10^{-6}))$.
    Общий множитель сохраняет направление вектора градиента.
    `clip_grad_value_` ограничивает каждую координату по отдельности и может
    изменить направление.
    """)


@app.cell
def _():
    thresholds_4: tuple[float, ...] = (1.0, 20.0)
    gradients_4: tuple[tuple[float, ...], ...] = ((3.0, -4.0, 8.0), (0.3, -2.0))
    epsilon_4: float = 1e-6
    return epsilon_4, gradients_4, thresholds_4


@app.cell
def _(Tensor, epsilon_4, gradients_4, mo, nn, thresholds_4, torch):
    _rows: list[dict[str, float]] = []
    for _threshold in thresholds_4:
        _reference: list[nn.Parameter] = [
            nn.Parameter(torch.zeros(len(_values))) for _values in gradients_4
        ]
        _manual: list[Tensor] = [torch.tensor(_values) for _values in gradients_4]
        for _parameter, _grad in zip(_reference, _manual, strict=True):
            _parameter.grad = _grad.clone()
        _norm: Tensor = torch.cat(_manual).square().sum().sqrt()
        _factor: Tensor = (_threshold / (_norm + epsilon_4)).clamp(max=1)
        _scaled: list[Tensor] = [_grad * _factor for _grad in _manual]
        _library_norm: Tensor = nn.utils.clip_grad_norm_(_reference, _threshold)
        torch.testing.assert_close(_norm, _library_norm, atol=epsilon_4, rtol=0)
        _errors: list[float] = []
        for _parameter, _scaled_grad in zip(_reference, _scaled, strict=True):
            _reference_grad: Tensor | None = _parameter.grad
            assert _reference_grad is not None
            _errors.append(float((_reference_grad - _scaled_grad).abs().max()))
        assert max(_errors) <= epsilon_4
        _rows.append(
            {
                "Порог": _threshold,
                "Норма до": float(_norm),
                "Норма после": float(torch.cat(_scaled).norm()),
                "Макс. расхождение": max(_errors),
            }
        )
    mo.ui.table(_rows, selection=None, show_download=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 5

    Скопируйте веса из слоёв в `nn.LSTMCell` и `nn.GRUCell`. Воспроизведите
    один шаг вручную и проверьте состояния.

    Для LSTM PyTorch хранит гейты в порядке $(i,f,g,o)$, как в (4.5)–(4.7).
    Для GRU порядок $(r,z,n)$. По (4.8)–(4.9) с двумя смещениями PyTorch
    $n=\tanh(W_{in}x+b_{in}+r\odot(W_{hn}h+b_{hn}))$,
    $h'=(1-z)\odot n+z\odot h$.
    """)


@app.cell
def _():
    seed_5: int = 42
    batch_5: int = 2
    features_5: int = 3
    hidden_5: int = 4
    tolerance_5: float = 1e-6
    return batch_5, features_5, hidden_5, seed_5, tolerance_5


@app.cell
def _(Tensor, batch_5, features_5, hidden_5, mo, nn, np, seed_5, tolerance_5, torch):
    torch.manual_seed(seed_5)
    np.random.seed(seed_5)
    _x: Tensor = torch.randn(batch_5, features_5)
    _h: Tensor = torch.randn(batch_5, hidden_5)
    _c: Tensor = torch.randn(batch_5, hidden_5)
    _lstm: nn.LSTM = nn.LSTM(features_5, hidden_5)
    _gru: nn.GRU = nn.GRU(features_5, hidden_5)
    _lstm_cell: nn.LSTMCell = nn.LSTMCell(features_5, hidden_5)
    _gru_cell: nn.GRUCell = nn.GRUCell(features_5, hidden_5)

    with torch.no_grad():
        for _layer, _cell in ((_lstm, _lstm_cell), (_gru, _gru_cell)):
            _cell.weight_ih.copy_(_layer.weight_ih_l0)
            _cell.weight_hh.copy_(_layer.weight_hh_l0)
            _cell.bias_ih.copy_(_layer.bias_ih_l0)
            _cell.bias_hh.copy_(_layer.bias_hh_l0)

        _lstm_gates: Tensor = (
            _x @ _lstm_cell.weight_ih.T
            + _lstm_cell.bias_ih
            + _h @ _lstm_cell.weight_hh.T
            + _lstm_cell.bias_hh
        )
        _i, _f, _g, _o = _lstm_gates.chunk(4, dim=1)
        _c_new: Tensor = _f.sigmoid() * _c + _i.sigmoid() * _g.tanh()
        _h_lstm: Tensor = _o.sigmoid() * _c_new.tanh()
        _lib_h, _lib_c = _lstm_cell(_x, (_h, _c))

        _xr, _xz, _xn = (_x @ _gru_cell.weight_ih.T + _gru_cell.bias_ih).chunk(3, dim=1)
        _hr, _hz, _hn = (_h @ _gru_cell.weight_hh.T + _gru_cell.bias_hh).chunk(3, dim=1)
        _r: Tensor = (_xr + _hr).sigmoid()
        _z: Tensor = (_xz + _hz).sigmoid()
        _n: Tensor = (_xn + _r * _hn).tanh()
        _h_gru: Tensor = (1 - _z) * _n + _z * _h
        _lib_gru: Tensor = _gru_cell(_x, _h)

    _rows: list[dict[str, str | float]] = []
    for _state, _manual, _library in (
        ("LSTM h", _h_lstm, _lib_h),
        ("LSTM c", _c_new, _lib_c),
        ("GRU h", _h_gru, _lib_gru),
    ):
        torch.testing.assert_close(_manual, _library, atol=tolerance_5, rtol=0)
        _rows.append(
            {
                "Состояние": _state,
                "Макс. расхождение": float((_manual - _library).abs().max()),
            }
        )
    mo.ui.table(_rows, selection=None, show_download=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 6

    Обучите LSTM прогнозировать следующий отсчёт ряда из 1000 значений.
    Сравните полную развёртку и TBPTT с окнами $K=50$, измерив время эпохи
    и пиковое число узлов графа от функции потерь.

    Для одинакового веса каждого отсчёта суммарная квадратичная ошибка каждого окна
    делится на общее число прогнозов. В обеих схемах оптимизатор делает один шаг за
    эпоху. В TBPTT градиенты по параметрам накапливаются, а `detach()` сохраняет
    значения $h,c$ при передаче в следующее окно и обрывает пути через границу.
    В (4.3) для потери шага $t$ из окна, начинающегося на шаге $a$, выпадают слагаемые
    с $k<a$. Узлы считаем в первой эпохе, время усредняем по остальным.
    """)


@app.cell
def _():
    sample_count_6: int = 1000
    window_6: int = 50
    hidden_6: int = 16
    epochs_6: int = 5
    learning_rate_6: float = 0.01
    seeds_6: tuple[int, ...] = (7, 19, 41)
    angular_frequencies_6: tuple[float, float] = (0.05, 0.13)
    harmonic_amplitude_6: float = 0.5
    return (
        angular_frequencies_6,
        epochs_6,
        harmonic_amplitude_6,
        hidden_6,
        learning_rate_6,
        sample_count_6,
        seeds_6,
        window_6,
    )


@app.cell
def _(Node, Tensor):
    def graph_size(loss: Tensor) -> int:
        """Посчитать уникальные узлы графа, достижимые от функции потерь.

        Args:
            loss: Скалярная потеря до вызова backward.

        Returns:
            Число узлов autograd, включая узлы аккумуляции градиентов.
        """
        root: Node | None = loss.grad_fn
        if root is None:
            return 0
        pending: list[Node] = [root]
        visited: set[Node] = set()
        while pending:
            node: Node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            pending.extend(
                parent for parent, _ in node.next_functions if parent is not None
            )
        return len(visited)

    return (graph_size,)


@app.cell
def _(
    Tensor,
    angular_frequencies_6,
    device,
    epochs_6,
    graph_size,
    harmonic_amplitude_6,
    hidden_6,
    learning_rate_6,
    mo,
    nn,
    np,
    perf_counter,
    sample_count_6,
    seeds_6,
    torch,
    window_6,
):
    _time: Tensor = torch.arange(sample_count_6, device=device, dtype=torch.float32)
    _frequency1, _frequency2 = angular_frequencies_6
    _series: Tensor = (
        torch.sin(_frequency1 * _time)
        + harmonic_amplitude_6 * torch.sin(_frequency2 * _time)
    ).view(1, -1, 1)
    _inputs: Tensor = _series[:, :-1]
    _targets: Tensor = _series[:, 1:]
    _count: int = _targets.numel()
    _rows: list[dict[str, str | int | float]] = []
    for _scheme, _window in (("Полный BPTT", _count), ("TBPTT", window_6)):
        _times: list[float] = []
        _losses: list[float] = []
        _peak_nodes: int = 0
        for _seed in seeds_6:
            torch.manual_seed(_seed)
            np.random.seed(_seed)
            _cell: nn.LSTMCell = nn.LSTMCell(1, hidden_6).to(device)
            _head: nn.Linear = nn.Linear(hidden_6, 1).to(device)
            _optimizer: torch.optim.Adam = torch.optim.Adam(
                [*_cell.parameters(), *_head.parameters()], lr=learning_rate_6
            )
            for _epoch in range(epochs_6):
                torch.mps.synchronize()
                _start_time: float = perf_counter()
                _optimizer.zero_grad(set_to_none=True)
                _h: Tensor = torch.zeros(1, hidden_6, device=device)
                _c: Tensor = torch.zeros_like(_h)
                _epoch_loss: Tensor = torch.zeros((), device=device)
                for _start in range(0, _count, _window):
                    _end: int = min(_start + _window, _count)
                    _states: list[Tensor] = []
                    for _input in _inputs[:, _start:_end].unbind(dim=1):
                        _h, _c = _cell(_input, (_h, _c))
                        _states.append(_h)
                    _prediction: Tensor = _head(torch.stack(_states, dim=1))
                    _loss: Tensor = (
                        _prediction - _targets[:, _start:_end]
                    ).square().sum() / _count
                    if _epoch == 0:
                        _peak_nodes = max(_peak_nodes, graph_size(_loss))
                    _loss.backward()
                    _epoch_loss = _epoch_loss + _loss.detach()
                    _h, _c = _h.detach(), _c.detach()
                _optimizer.step()
                torch.mps.synchronize()
                if _epoch > 0:
                    _times.append(perf_counter() - _start_time)
            _losses.append(float(_epoch_loss))
        _rows.append(
            {
                "Схема": _scheme,
                "Шагов в окне": _window,
                "Пик узлов": _peak_nodes,
                "Среднее время эпохи, с": round(float(np.mean(_times)), 3),
                "Средний MSE последней эпохи": round(float(np.mean(_losses)), 5),
            }
        )
    tbptt_rows: list[dict[str, str | int | float]] = _rows
    mo.vstack(
        [
            mo.ui.table(tbptt_rows, selection=None, show_download=False),
            mo.md(
                f"Пик числа узлов уменьшился с {_rows[0]['Пик узлов']} до {_rows[1]['Пик узлов']}. "
                "Число рекуррентных шагов за эпоху одинаково, поэтому усечение "
                "уменьшает размер графа, а время эпохи остаётся сопоставимым."
            ),
        ]
    )
    return (tbptt_rows,)


@app.cell
def _(F, Tensor, nn, torch):
    class SequenceModel(nn.Module):
        """Рекуррентный слой и линейный прогноз по последнему состоянию."""

        def __init__(self, architecture: str, hidden_size: int) -> None:
            """Выбрать слой для одномерного входа и скалярного выхода.

            Args:
                architecture: Имя слоя RNN, LSTM или GRU.
                hidden_size: Размер скрытого состояния.
            """
            super().__init__()
            layers: dict[str, type[nn.RNN | nn.LSTM | nn.GRU]] = {
                "RNN": nn.RNN,
                "LSTM": nn.LSTM,
                "GRU": nn.GRU,
            }
            self.recurrent: nn.RNN | nn.LSTM | nn.GRU = layers[architecture](
                1, hidden_size, batch_first=True
            )
            self.head: nn.Linear = nn.Linear(hidden_size, 1)

        def forward(self, inputs: Tensor) -> Tensor:
            """Вернуть по одному логиту или прогнозу для каждой последовательности.

            Args:
                inputs: Пакет рядов формы (batch, time, 1).

            Returns:
                Тензор формы (batch,).
            """
            outputs, _ = self.recurrent(inputs)
            return self.head(outputs[:, -1]).squeeze(-1)

    def train_epoch(
        model: SequenceModel,
        inputs: Tensor,
        targets: Tensor,
        optimizer: torch.optim.Optimizer,
        batch_size: int,
        clip_norm: float,
        classification: bool,
    ) -> None:
        """Выполнить один проход по перемешанным окнам на устройстве модели.

        Args:
            model: Рекуррентная модель.
            inputs: Входные окна в хронологическом порядке внутри каждого окна.
            targets: Метки или цели, соответствующие окнам.
            optimizer: Оптимизатор параметров модели.
            batch_size: Максимальный размер пакета.
            clip_norm: Порог общей нормы по формуле (4.10).
            classification: Выбор BCE с логитами для классификации или MSE для прогноза.
        """
        model.train()
        order: Tensor = torch.randperm(len(inputs), device=inputs.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            predictions: Tensor = model(inputs[indices])
            expected: Tensor = targets[indices]
            loss: Tensor = (
                F.binary_cross_entropy_with_logits(predictions, expected)
                if classification
                else F.mse_loss(predictions, expected)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm, foreach=False)
            optimizer.step()

    return SequenceModel, train_epoch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 7

    Воспроизведите пайплайн с нормировкой по всему ряду и случайным выделением
    800 обучающих окон. Исправьте обе ошибки, измерьте разницу тестовой RMSE
    и предложите разбиение с зазором $L$.

    Используем ряд из типовой задачи 2 и по 1000 окон длины $L=32$ в каждом
    эксперименте. В исправленном варианте первые 800 целей образуют train,
    а последние 200 — test. Статистики нормировки берутся по значениям до первой
    тестовой цели. Гиперпараметры фиксированы заранее. Дополнительно сравниваем
    обе модели на одних и тех же целях — пересечении их тестовых частей.
    """)


@app.cell
def _():
    window_7: int = 32
    train_windows_7: int = 800
    test_windows_7: int = 200
    seeds_7: tuple[int, ...] = (7, 19, 41)
    hidden_7: int = 32
    batch_7: int = 128
    epochs_7: int = 12
    rate_7: float = 0.003
    clip_7: float = 1.0
    noise_7: float = 0.05
    signal_7: tuple[float, float, float, float] = (0.05, 0.13, 0.5, 1.0)
    return (
        batch_7,
        clip_7,
        epochs_7,
        hidden_7,
        noise_7,
        rate_7,
        seeds_7,
        signal_7,
        test_windows_7,
        train_windows_7,
        window_7,
    )


@app.cell
def _(
    NDArray,
    SequenceModel,
    Tensor,
    batch_7,
    clip_7,
    device,
    epochs_7,
    hidden_7,
    mo,
    noise_7,
    np,
    rate_7,
    seeds_7,
    signal_7,
    test_windows_7,
    torch,
    train_epoch,
    train_windows_7,
    window_7,
):
    _count: int = train_windows_7 + test_windows_7
    _time: NDArray[np.int64] = np.arange(window_7 + _count, dtype=np.int64)
    _first, _second, _amplitude, _phase = signal_7
    _rows: list[dict[str, int | float]] = []
    _chronological_test: NDArray[np.int64] = np.arange(
        train_windows_7, _count, dtype=np.int64
    )
    for _seed in seeds_7:
        np.random.seed(_seed)
        _series: NDArray[np.float64] = (
            np.sin(_first * _time)
            + _amplitude * np.sin(_second * _time + _phase)
            + np.random.normal(0.0, noise_7, size=len(_time))
        )
        _shuffled: NDArray[np.int64] = np.random.permutation(_count)
        _common: NDArray[np.int64] = np.intersect1d(
            _shuffled[train_windows_7:], _chronological_test
        )
        _full_scores: list[float] = []
        _common_scores: list[float] = []
        for _with_leakage in (True, False):
            _fit_values: NDArray[np.float64] = (
                _series if _with_leakage else _series[: window_7 + train_windows_7]
            )
            _train_indices: NDArray[np.int64] = (
                _shuffled[:train_windows_7]
                if _with_leakage
                else np.arange(train_windows_7, dtype=np.int64)
            )
            _test_indices: NDArray[np.int64] = (
                _shuffled[train_windows_7:] if _with_leakage else _chronological_test
            )
            _mean: float = float(_fit_values.mean())
            _std: float = float(_fit_values.std())
            _normalized: Tensor = torch.tensor(
                (_series - _mean) / _std, dtype=torch.float32, device=device
            )
            _inputs: Tensor = (
                _normalized[:-1].unfold(0, window_7, 1).unsqueeze(-1).contiguous()
            )
            _targets: Tensor = _normalized[window_7:]
            _train: Tensor = torch.tensor(_train_indices, device=device)
            _test: Tensor = torch.tensor(_test_indices, device=device)
            _shared_test: Tensor = torch.tensor(_common, device=device)
            torch.manual_seed(_seed)
            _model: SequenceModel = SequenceModel("LSTM", hidden_7).to(device)
            _optimizer: torch.optim.Adam = torch.optim.Adam(
                _model.parameters(), lr=rate_7
            )
            for _ in range(epochs_7):
                train_epoch(
                    _model,
                    _inputs[_train],
                    _targets[_train],
                    _optimizer,
                    batch_7,
                    clip_7,
                    False,
                )
            _model.eval()
            with torch.no_grad():
                _full_scores.append(
                    float(
                        (_model(_inputs[_test]) - _targets[_test])
                        .square()
                        .mean()
                        .sqrt()
                    )
                    * _std
                )
                _common_scores.append(
                    float(
                        (_model(_inputs[_shared_test]) - _targets[_shared_test])
                        .square()
                        .mean()
                        .sqrt()
                    )
                    * _std
                )
        _rows.append(
            {
                "Seed": _seed,
                "RMSE, случайный тест": _full_scores[0],
                "RMSE, временной тест": _full_scores[1],
                "Общих целей": len(_common),
                "RMSE с утечкой на общих целях": _common_scores[0],
                "RMSE без утечки на общих целях": _common_scores[1],
                "Разница на общих целях": _common_scores[1] - _common_scores[0],
            }
        )
    leakage_rows: list[dict[str, int | float]] = _rows
    _average: float = float(
        np.mean([_row["Разница на общих целях"] for _row in leakage_rows])
    )
    _full_difference: float = float(
        np.mean(
            [
                _row["RMSE, временной тест"] - _row["RMSE, случайный тест"]
                for _row in leakage_rows
            ]
        )
    )
    _effect: str = (
        "занижена" if _average > 0 else "завышена" if _average < 0 else "такая же"
    )
    mo.vstack(
        [
            mo.ui.table(leakage_rows, selection=None, show_download=False),
            mo.md(f"""
        Средняя разница RMSE «временной минус случайный» на собственных тестах — **{_full_difference:+.4f}**.
        На общих целях разница — **{_average:+.4f}**. В этом эксперименте RMSE с утечкой
        на одинаковых целях **{_effect}**. Знак эффекта зависит от ряда и обучающей выборки.

        Для полностью непересекающихся окон после последней обучающей цели пропускаем
        {window_7} тестовых целей. Первый независимый тест тогда прогнозирует отсчёт
        с индексом {train_windows_7 + 2 * window_7} (нумерация с нуля).
        Зазор нужен, когда протокол требует раздельных исходных отсчётов, независимых
        блоков или наблюдения поступают с задержкой. При честном одношаговом прогнозе
        можно использовать уже наблюдавшуюся историю непосредственно перед целью.
        """),
        ]
    )
    return (leakage_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Домашние задачи

    # Задание Д1

    Для $T\in\{20,50,100\}$ сравните RNN, LSTM и GRU на задаче определения знака
    первого отсчёта по финальному состоянию. Первый отсчёт имеет распределение
    $U(-1,1)$, последующие — независимые $N(0,1)$, метка равна $1[x_0>0]$.
    Используйте $m=32$, clipping и три зерна. Покажите accuracy с разбросом,
    число параметров и время обучения.

    Для одинаковых $T$ и зерна все архитектуры получают одни и те же данные.
    Чекпойнт выбираем по минимальной BCE на независимой валидационной части.
    Время обучения включает проходы по валидационной части. Тестовые последовательности
    используются для итоговой оценки.
    """)


@app.cell
def _():
    lengths_d1: tuple[int, ...] = (20, 50, 100)
    architectures_d1: tuple[str, ...] = ("RNN", "LSTM", "GRU")
    seeds_d1: tuple[int, ...] = (7, 19, 41)
    hidden_d1: int = 32
    sizes_d1: tuple[int, int, int] = (768, 384, 768)
    epochs_d1: int = 12
    batch_d1: int = 128
    rate_d1: float = 0.003
    clip_d1: float = 1.0
    return (
        architectures_d1,
        batch_d1,
        clip_d1,
        epochs_d1,
        hidden_d1,
        lengths_d1,
        rate_d1,
        seeds_d1,
        sizes_d1,
    )


@app.cell
def _(F, SequenceModel, Tensor, deepcopy, nn, np, perf_counter, torch, train_epoch):
    def train_memory_classifier(
        architecture: str,
        length: int,
        seed: int,
        sizes: tuple[int, int, int],
        hidden_size: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        clip_norm: float,
        device: torch.device,
        forget_bias: float | None = None,
    ) -> tuple[SequenceModel, Tensor, list[float], float, float]:
        """Обучить классификатор Д1 и вернуть лучшую модель и метрики.

        Args:
            architecture: Рекуррентный слой.
            length: Число отсчётов в последовательности.
            seed: Зерно генераторов данных и параметров.
            sizes: Размеры train, validation и test.
            hidden_size: Размер скрытого состояния.
            epochs: Число эпох.
            batch_size: Размер пакета.
            learning_rate: Шаг Adam.
            clip_norm: Максимальная общая норма градиента.
            device: Устройство обучения.
            forget_bias: Значение входного смещения forget-гейта для Д5.

        Returns:
            Модель, её тестовые входы, кривая accuracy на валидации, тестовая
            accuracy и время обучения в секундах.
        """
        np.random.seed(seed)
        torch.manual_seed(seed)
        random: torch.Generator = torch.Generator(device="cpu").manual_seed(seed)
        inputs: Tensor = torch.randn(sum(sizes), length, 1, generator=random)
        inputs[:, 0, 0].uniform_(-1, 1, generator=random)
        targets: Tensor = (inputs[:, 0, 0] > 0).float()
        train_x, val_x, test_x = inputs.to(device).split(sizes)
        train_y, val_y, test_y = targets.to(device).split(sizes)
        model: SequenceModel = SequenceModel(architecture, hidden_size).to(device)
        if forget_bias is not None:
            recurrent: nn.RNN | nn.LSTM | nn.GRU = model.recurrent
            assert isinstance(recurrent, nn.LSTM)
            with torch.no_grad():
                recurrent.bias_ih_l0[hidden_size : 2 * hidden_size].fill_(forget_bias)
        optimizer: torch.optim.Adam = torch.optim.Adam(
            model.parameters(), lr=learning_rate
        )
        best_loss: float = float("inf")
        best_state = deepcopy(model.state_dict())
        val_accuracy: list[float] = []
        torch.mps.synchronize()
        started: float = perf_counter()
        for _ in range(epochs):
            train_epoch(model, train_x, train_y, optimizer, batch_size, clip_norm, True)
            model.eval()
            with torch.no_grad():
                logits: Tensor = model(val_x)
                val_loss: float = float(
                    F.binary_cross_entropy_with_logits(logits, val_y)
                )
                val_accuracy.append(
                    float(((logits > 0) == (val_y > 0.5)).float().mean())
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = deepcopy(model.state_dict())
        torch.mps.synchronize()
        elapsed: float = perf_counter() - started
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_accuracy: float = float(
                ((model(test_x) > 0) == (test_y > 0.5)).float().mean()
            )
        return model, test_x, val_accuracy, test_accuracy, elapsed

    return (train_memory_classifier,)


@app.cell
def _(
    SequenceModel,
    Tensor,
    architectures_d1,
    batch_d1,
    clip_d1,
    device,
    epochs_d1,
    hidden_d1,
    lengths_d1,
    mo,
    np,
    plt,
    rate_d1,
    seeds_d1,
    show_plot,
    sizes_d1,
    train_memory_classifier,
):
    _rows: list[dict[str, str | int | float]] = []
    _summary: list[dict[str, str | int | float]] = []
    d1_lstm_runs: list[tuple[SequenceModel, Tensor, list[float], float, float]] = []
    _figure, _axes = plt.subplots(figsize=(8, 4), layout="constrained")

    for _architecture in architectures_d1:
        _means: list[float] = []
        _deviations: list[float] = []
        for _length in lengths_d1:
            _accuracies: list[float] = []
            _times: list[float] = []
            _params: int = 0
            for _seed in seeds_d1:
                _result: tuple[SequenceModel, Tensor, list[float], float, float] = (
                    train_memory_classifier(
                        _architecture,
                        _length,
                        _seed,
                        sizes_d1,
                        hidden_d1,
                        epochs_d1,
                        batch_d1,
                        rate_d1,
                        clip_d1,
                        device,
                    )
                )
                _model, _, _, _accuracy, _elapsed = _result
                _params = sum(_parameter.numel() for _parameter in _model.parameters())
                _accuracies.append(_accuracy)
                _times.append(_elapsed)
                _rows.append(
                    {
                        "Модель": _architecture,
                        "T": _length,
                        "Seed": _seed,
                        "Accuracy": round(_accuracy, 4),
                        "Время, с": round(_elapsed, 3),
                    }
                )
                if _architecture == "LSTM" and _length == max(lengths_d1):
                    d1_lstm_runs.append(_result)
            _mean: float = float(np.mean(_accuracies))
            _deviation: float = float(np.std(_accuracies, ddof=1))
            _means.append(_mean)
            _deviations.append(_deviation)
            _summary.append(
                {
                    "Модель": _architecture,
                    "T": _length,
                    "Параметры": _params,
                    "Средняя accuracy": round(_mean, 4),
                    "Стандартное отклонение": round(_deviation, 4),
                    "Среднее время, с": round(float(np.mean(_times)), 3),
                }
            )
        _axes.errorbar(
            lengths_d1,
            _means,
            yerr=_deviations,
            marker="o",
            capsize=4,
            label=_architecture,
        )
    _axes.axhline(0.5, color="gray", linestyle="--", label="Случайный ответ")
    _axes.set(
        xlabel="Длина последовательности T",
        ylabel="Тестовая accuracy",
        title="Классификация знака первого отсчёта",
        xticks=lengths_d1,
    )
    _axes.legend()
    d1_summary: list[dict[str, str | int | float]] = _summary
    _shortest: str = ", ".join(
        f"{_row['Модель']} {_row['Средняя accuracy']}"
        for _row in _summary
        if _row["T"] == min(lengths_d1)
    )
    _longest: str = ", ".join(
        f"{_row['Модель']} {_row['Средняя accuracy']}"
        for _row in _summary
        if _row["T"] == max(lengths_d1)
    )
    mo.vstack(
        [
            show_plot(_figure, "Тестовая accuracy RNN, LSTM и GRU для трёх длин"),
            mo.ui.table(d1_summary, selection=None, show_download=False),
            mo.ui.table(_rows, selection=None, show_download=False),
            mo.md(f"""
        Средняя accuracy при $T={min(lengths_d1)}$ составила {_shortest},
        при $T={max(lengths_d1)}$ — {_longest}.
        Формула (4.4) объясняет, почему при сжатии якобианов сигнал о первом отсчёте
        теряется. В (4.6) LSTM вводит путь через состояние памяти, вдоль которого
        градиент масштабируется forget-гейтами. GRU может сохранять состояние через
        гейт обновления. Если гейты не научились удерживать первый отсчёт, качество
        остаётся близким к случайному. Столбцы ошибок показывают одно выборочное
        стандартное отклонение по трём зёрнам.
        """),
        ]
    )
    return d1_lstm_runs, d1_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание Д2

    Реализуйте шаг LSTM по формулам (4.5)–(4.7) как чистую функцию. Проверьте
    $h'$ и $c'$ на случайных входах и ненулевых начальных состояниях с допуском
    $10^{-6}$. Выполните `gradcheck` в `float64` по всем семи входным тензорам.

    Для вычисления численных производных используем CPU с поддержкой `float64`.
    """)


@app.cell
def _():
    seed_d2: int = 42
    batch_d2: int = 2
    features_d2: int = 3
    hidden_d2: int = 4
    tolerance_d2: float = 1e-6
    return batch_d2, features_d2, hidden_d2, seed_d2, tolerance_d2


@app.cell
def _(Tensor):
    def lstm_step(
        x: Tensor,
        h: Tensor,
        c: Tensor,
        weight_ih: Tensor,
        weight_hh: Tensor,
        bias_ih: Tensor,
        bias_hh: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Вычислить шаг LSTM по (4.5)–(4.7) с двумя смещениями PyTorch.

        Args:
            x: Текущий вход.
            h: Предыдущее скрытое состояние.
            c: Предыдущее состояние памяти.
            weight_ih: Веса входа.
            weight_hh: Рекуррентные веса.
            bias_ih: Смещение входного преобразования.
            bias_hh: Смещение рекуррентного преобразования.

        Returns:
            Новое скрытое состояние и новое состояние памяти.
        """
        gates: Tensor = x @ weight_ih.T + bias_ih + h @ weight_hh.T + bias_hh
        input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=-1)
        c_new: Tensor = (
            forget_gate.sigmoid() * c + input_gate.sigmoid() * candidate.tanh()
        )
        h_new: Tensor = output_gate.sigmoid() * c_new.tanh()
        return h_new, c_new

    return (lstm_step,)


@app.cell
def _(
    Tensor,
    batch_d2,
    features_d2,
    hidden_d2,
    lstm_step,
    mo,
    nn,
    np,
    seed_d2,
    tolerance_d2,
    torch,
):
    torch.manual_seed(seed_d2)
    np.random.seed(seed_d2)
    _cell: nn.LSTMCell = nn.LSTMCell(features_d2, hidden_d2, dtype=torch.float64)
    _x: Tensor = torch.randn(
        batch_d2, features_d2, dtype=torch.float64, requires_grad=True
    )
    _h: Tensor = torch.randn(
        batch_d2, hidden_d2, dtype=torch.float64, requires_grad=True
    )
    _c: Tensor = torch.randn(
        batch_d2, hidden_d2, dtype=torch.float64, requires_grad=True
    )
    _inputs: tuple[Tensor, ...] = (
        _x,
        _h,
        _c,
        _cell.weight_ih,
        _cell.weight_hh,
        _cell.bias_ih,
        _cell.bias_hh,
    )
    with torch.no_grad():
        _h_manual, _c_manual = lstm_step(*_inputs)
        _h_reference, _c_reference = _cell(_x, (_h, _c))
        torch.testing.assert_close(_h_manual, _h_reference, atol=tolerance_d2, rtol=0)
        torch.testing.assert_close(_c_manual, _c_reference, atol=tolerance_d2, rtol=0)
    gradcheck_d2: bool = bool(torch.autograd.gradcheck(lstm_step, _inputs))
    assert gradcheck_d2
    _error_h: float = float((_h_manual - _h_reference).abs().max())
    _error_c: float = float((_c_manual - _c_reference).abs().max())
    mo.md(
        f"Максимальное расхождение для $h'$ — **{_error_h:.2e}**, для $c'$ — **{_error_c:.2e}**. "
        f"`gradcheck` по входам, состояниям, весам и смещениям — **{gradcheck_d2}**."
    )
    return (gradcheck_d2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание Д3

    Для $y_t=0.002t+\sin(2\pi t/50)+0.5\sin(2\pi t/17)+\varepsilon_t$,
    $\varepsilon_t\sim N(0,0.1^2)$, $N=3000$, сравните на последних 20% ряда:
    наивный и сезонно-наивный ($s=50$) прогнозы, МНК «тренд + гармоники»,
    LSTM и GRU. Посчитайте RMSE, MAE и sMAPE по (4.12).
    Используйте три расширяющихся окна walk-forward.

    Для ошибок $e_t=y_t-\hat y_t$ вычисляем
    $\mathrm{RMSE}=\sqrt{\operatorname{mean}(e_t^2)}$,
    $\mathrm{MAE}=\operatorname{mean}(|e_t|)$ и
    $\mathrm{sMAPE}=200\%\cdot\operatorname{mean}(|e_t|/(|y_t|+|\hat y_t|+\epsilon))$.

    Первый прогноз в каждом интервале использует предшествующую наблюдавшуюся историю.
    Внутри интервала прогноз одношаговый: для следующего шага уже доступен фактический
    отсчёт предыдущего. Наивные методы дают $\hat y_t=y_{t-1}$ и $\hat y_t=y_{t-50}$.
    МНК использует константу, линейный тренд, синусы и косинусы периодов 50 и 17.
    Шесть коэффициентов получаем из нормальной системы $A^\top A\beta=A^\top y$ на MPS.
    В столбце тренда используем $t/N$, чтобы масштаб признаков был сопоставимым.

    Число эпох для каждой сети выбираем по средней RMSE трёх валидационных
    интервалов и трёх зёрен. Затем переобучаем сети на первых 80% ряда
    и оцениваем последние 20%. Среднее и стандартное отклонение для нормировки
    считаются заново по обучающему префиксу каждого окна.
    """)


@app.cell
def _():
    sample_count_d3: int = 3000
    data_seed_d3: int = 42
    seeds_d3: tuple[int, ...] = (7, 19, 41)
    periods_d3: tuple[int, int] = (50, 17)
    slope_d3: float = 0.002
    amplitude_d3: float = 0.5
    noise_d3: float = 0.1
    test_fraction_d3: float = 0.2
    folds_d3: tuple[tuple[int, int], ...] = ((900, 1400), (1400, 1900), (1900, 2400))
    window_d3: int = 64
    hidden_d3: int = 32
    batch_d3: int = 256
    epochs_d3: int = 16
    rate_d3: float = 0.003
    clip_d3: float = 1.0
    epsilon_d3: float = 1e-8
    architectures_d3: tuple[str, ...] = ("LSTM", "GRU")
    return (
        amplitude_d3,
        architectures_d3,
        batch_d3,
        clip_d3,
        data_seed_d3,
        epochs_d3,
        epsilon_d3,
        folds_d3,
        hidden_d3,
        noise_d3,
        periods_d3,
        rate_d3,
        sample_count_d3,
        seeds_d3,
        slope_d3,
        test_fraction_d3,
        window_d3,
    )


@app.cell
def _(
    Tensor,
    amplitude_d3,
    data_seed_d3,
    device,
    noise_d3,
    np,
    periods_d3,
    sample_count_d3,
    slope_d3,
    test_fraction_d3,
    torch,
):
    np.random.seed(data_seed_d3)
    _time: Tensor = torch.arange(sample_count_d3, dtype=torch.float32, device=device)
    _phase1: Tensor = (2 * np.pi / periods_d3[0]) * _time
    _phase2: Tensor = (2 * np.pi / periods_d3[1]) * _time
    _noise: Tensor = torch.tensor(
        np.random.normal(0.0, noise_d3, size=sample_count_d3),
        dtype=torch.float32,
        device=device,
    )
    series_d3: Tensor = (
        slope_d3 * _time + _phase1.sin() + amplitude_d3 * _phase2.sin() + _noise
    )
    harmonics_d3: Tensor = torch.stack(
        (
            torch.ones_like(_time),
            _time / sample_count_d3,
            _phase1.sin(),
            _phase1.cos(),
            _phase2.sin(),
            _phase2.cos(),
        ),
        dim=1,
    )
    split_d3: int = sample_count_d3 - round(sample_count_d3 * test_fraction_d3)
    return harmonics_d3, series_d3, split_d3


@app.cell
def _(Tensor, torch):
    def fit_harmonics(design: Tensor, targets: Tensor) -> Tensor:
        """Оценить коэффициенты полноранговой модели МНК из нормальной системы.

        Args:
            design: Матрица тренда и гармоник на обучающем префиксе.
            targets: Наблюдения на том же префиксе.

        Returns:
            Вектор коэффициентов на устройстве матрицы признаков.
        """
        return torch.linalg.solve(design.T @ design, design.T @ targets)

    def series_windows(
        series: Tensor, train_end: int, eval_end: int, window: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Нормировать по train и собрать окна по индексу целевого отсчёта.

        Args:
            series: Ряд на устройстве обучения.
            train_end: Индекс первой цели валидации или теста.
            eval_end: Правая граница оценки без включения.
            window: Число предшествующих отсчётов.

        Returns:
            Входные окна, их цели, среднее и стандартное отклонение train.
            Первое окно соответствует цели с индексом window.
        """
        train_values: Tensor = series[:train_end]
        mean: Tensor = train_values.mean()
        std: Tensor = train_values.std(correction=0)
        normalized: Tensor = (series[:eval_end] - mean) / std
        inputs: Tensor = normalized[:-1].unfold(0, window, 1).unsqueeze(-1).contiguous()
        return inputs, normalized[window:], mean, std

    def forecast_metrics(
        expected: Tensor, predicted: Tensor, epsilon: float
    ) -> tuple[float, float, float]:
        """Вычислить RMSE, MAE и sMAPE в исходном масштабе по разделу 2.7.

        Args:
            expected: Фактические значения.
            predicted: Прогнозы для тех же индексов.
            epsilon: Защита знаменателя sMAPE по формуле (4.12).

        Returns:
            RMSE, MAE и sMAPE в процентах.
        """
        errors: Tensor = expected - predicted
        rmse: float = float(errors.square().mean().sqrt())
        mae: float = float(errors.abs().mean())
        smape: float = 200 * float(
            (errors.abs() / (expected.abs() + predicted.abs() + epsilon)).mean()
        )
        return rmse, mae, smape

    return fit_harmonics, forecast_metrics, series_windows


@app.cell
def _(
    SequenceModel,
    Tensor,
    architectures_d3,
    batch_d3,
    clip_d3,
    device,
    epochs_d3,
    epsilon_d3,
    fit_harmonics,
    folds_d3,
    forecast_metrics,
    harmonics_d3,
    hidden_d3,
    mo,
    np,
    periods_d3,
    rate_d3,
    seeds_d3,
    series_d3,
    series_windows,
    split_d3,
    torch,
    train_epoch,
    window_d3,
):
    _validation_rows: list[dict[str, str | int | float]] = []
    best_epochs_d3: dict[str, int] = {}
    assert folds_d3[-1][1] == split_d3
    for _fold, (_fit_end, _val_end) in enumerate(folds_d3, start=1):
        _expected: Tensor = series_d3[_fit_end:_val_end]
        _season: int = periods_d3[0]
        _coefficients: Tensor = fit_harmonics(
            harmonics_d3[:_fit_end], series_d3[:_fit_end]
        )
        for _name, _prediction in (
            ("Наивный", series_d3[_fit_end - 1 : _val_end - 1]),
            ("Сезонно-наивный", series_d3[_fit_end - _season : _val_end - _season]),
            ("МНК", harmonics_d3[_fit_end:_val_end] @ _coefficients),
        ):
            _rmse, _, _ = forecast_metrics(_expected, _prediction, epsilon_d3)
            _validation_rows.append(
                {
                    "Окно": _fold,
                    "Train до": _fit_end,
                    "Val до": _val_end,
                    "Метод": _name,
                    "RMSE": _rmse,
                }
            )

    for _architecture in architectures_d3:
        _curve: list[list[list[float]]] = []
        for _fit_end, _val_end in folds_d3:
            _inputs, _targets, _mean, _std = series_windows(
                series_d3, _fit_end, _val_end, window_d3
            )
            _val_start: int = _fit_end - window_d3
            _fold_scores: list[list[float]] = []
            for _seed in seeds_d3:
                torch.manual_seed(_seed)
                np.random.seed(_seed)
                _model: SequenceModel = SequenceModel(_architecture, hidden_d3).to(
                    device
                )
                _optimizer: torch.optim.Adam = torch.optim.Adam(
                    _model.parameters(), lr=rate_d3
                )
                _seed_scores: list[float] = []
                for _ in range(epochs_d3):
                    train_epoch(
                        _model,
                        _inputs[:_val_start],
                        _targets[:_val_start],
                        _optimizer,
                        batch_d3,
                        clip_d3,
                        False,
                    )
                    _model.eval()
                    with torch.no_grad():
                        _difference: Tensor = (
                            _model(_inputs[_val_start:]) - _targets[_val_start:]
                        )
                        _seed_scores.append(
                            float(_difference.square().mean().sqrt() * _std)
                        )
                _fold_scores.append(_seed_scores)
            _curve.append(_fold_scores)

        _mean_curve: np.ndarray = np.asarray(_curve).mean(axis=(0, 1))
        _best_epoch: int = int(_mean_curve.argmin()) + 1
        best_epochs_d3[_architecture] = _best_epoch
        for _fold, ((_fit_end, _val_end), _values) in enumerate(
            zip(folds_d3, _curve, strict=True), start=1
        ):
            _validation_rows.append(
                {
                    "Окно": _fold,
                    "Train до": _fit_end,
                    "Val до": _val_end,
                    "Метод": _architecture,
                    "RMSE": float(
                        np.mean([_scores[_best_epoch - 1] for _scores in _values])
                    ),
                }
            )

    _epoch_text: str = ", ".join(
        f"{_name} — {_epoch}" for _name, _epoch in best_epochs_d3.items()
    )
    mo.vstack(
        [
            mo.ui.table(_validation_rows, selection=None, show_download=False),
            mo.md(
                f"Число эпох по walk-forward: **{_epoch_text}**. RMSE сетей в таблице усреднена по трём зёрнам."
            ),
        ]
    )
    return (best_epochs_d3,)


@app.cell
def _(
    SequenceModel,
    Tensor,
    architectures_d3,
    batch_d3,
    best_epochs_d3,
    clip_d3,
    device,
    epsilon_d3,
    fit_harmonics,
    forecast_metrics,
    harmonics_d3,
    hidden_d3,
    mo,
    np,
    periods_d3,
    rate_d3,
    sample_count_d3,
    seeds_d3,
    series_d3,
    series_windows,
    split_d3,
    torch,
    train_epoch,
    window_d3,
):
    _inputs, _targets, _mean, _std = series_windows(
        series_d3, split_d3, sample_count_d3, window_d3
    )
    _test_start: int = split_d3 - window_d3
    _truth: Tensor = series_d3[split_d3:]
    _season: int = periods_d3[0]
    _coefficients: Tensor = fit_harmonics(harmonics_d3[:split_d3], series_d3[:split_d3])
    _results: dict[str, list[tuple[float, float, float]]] = {
        "Наивный": [forecast_metrics(_truth, series_d3[split_d3 - 1 : -1], epsilon_d3)],
        "Сезонно-наивный": [
            forecast_metrics(
                _truth, series_d3[split_d3 - _season : -_season], epsilon_d3
            )
        ],
        "МНК": [
            forecast_metrics(
                _truth, harmonics_d3[split_d3:] @ _coefficients, epsilon_d3
            )
        ],
    }

    _seed_rows: list[dict[str, str | int | float]] = []
    for _architecture in architectures_d3:
        _results[_architecture] = []
        for _seed in seeds_d3:
            torch.manual_seed(_seed)
            np.random.seed(_seed)
            _model: SequenceModel = SequenceModel(_architecture, hidden_d3).to(device)
            _optimizer: torch.optim.Adam = torch.optim.Adam(
                _model.parameters(), lr=rate_d3
            )
            for _ in range(best_epochs_d3[_architecture]):
                train_epoch(
                    _model,
                    _inputs[:_test_start],
                    _targets[:_test_start],
                    _optimizer,
                    batch_d3,
                    clip_d3,
                    False,
                )
            _model.eval()
            with torch.no_grad():
                _predicted: Tensor = _model(_inputs[_test_start:]) * _std + _mean
            _scores: tuple[float, float, float] = forecast_metrics(
                _truth, _predicted, epsilon_d3
            )
            _results[_architecture].append(_scores)
            _seed_rows.append(
                {
                    "Модель": _architecture,
                    "Seed": _seed,
                    "RMSE": _scores[0],
                    "MAE": _scores[1],
                    "sMAPE, %": _scores[2],
                }
            )

    forecast_rows: list[dict[str, str | float]] = []
    for _name, _runs in _results.items():
        _rmse, _mae, _smape = np.mean(_runs, axis=0)
        forecast_rows.append(
            {
                "Метод": _name,
                "RMSE": float(_rmse),
                "MAE": float(_mae),
                "sMAPE, %": float(_smape),
            }
        )
    _best_rmse: float = min(float(_row["RMSE"]) for _row in forecast_rows)
    _best_name: str = next(
        str(_row["Метод"]) for _row in forecast_rows if _row["RMSE"] == _best_rmse
    )
    mo.vstack(
        [
            mo.ui.table(forecast_rows, selection=None, show_download=False),
            mo.ui.table(_seed_rows, selection=None, show_download=False),
            mo.md(f"""
        На {sample_count_d3 - split_d3} тестовых отсчётах минимальную RMSE получила модель
        **{_best_name}** (**{_best_rmse:.4f}**). Для нейросетей в первой таблице приведены
        средние по трём зёрнам. Вторая таблица показывает разброс отдельных запусков.

        Линейный тренд и обе гармоники заданы в самой формуле генерации ряда. МНК
        оценивает всего шесть коэффициентов, и его ожидаемая RMSE близка к стандартному
        отклонению шума. Сезонный лаг 50 повторяет одну гармонику, но пропускает фазу
        компоненты с периодом 17 и сдвиг тренда. Для рекуррентных моделей тестовый
        уровень ряда выше из-за тренда, поэтому прогноз требует экстраполяции.
        Нейросеть оправдана при достаточном
        объёме данных, нелинейных зависимостях или меняющихся режимах, которые
        невозможно адекватно описать трендом и фиксированными гармониками.
        """),
        ]
    )
    return (forecast_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание Д5

    При $T=100$ сравните LSTM из Д1 со стандартной инициализацией и с заполнением
    входного среза forget-гейта единицами. Используйте три попарно совпадающих зерна,
    постройте кривые обучения и среднее значение $f_t$ на каждом шаге теста.

    **Гипотеза.** Положительное смещение увеличивает $f_t=\sigma(a_f)$ на старте.
    По (4.6) больший $f_t$ ослабляет затухание по прямому пути через $c_t$
    и может улучшить запоминание первого отсчёта.

    **Эксперимент.** Для каждой пары фиксируем данные, прочие параметры и порядок
    батчей. Заполняем только срез `bias_ih_l0[m:2*m]`, как в методичке.
    Второе смещение `bias_hh_l0` остаётся инициализированным PyTorch и участвует
    в формуле гейта. $f_t$ считаем после обучения на тестовой выборке.
    """)


@app.cell
def _():
    length_d5: int = 100
    forget_bias_d5: float = 1.0
    modes_d5: tuple[str, str] = ("Стандартная", "Входное смещение = 1")
    return forget_bias_d5, length_d5, modes_d5


@app.cell
def _(F, SequenceModel, Tensor, nn, torch):
    @torch.no_grad()
    def forget_gate_profile(model: SequenceModel, inputs: Tensor) -> Tensor:
        """Восстановить средний forget-гейт по шагам из весов обученной LSTM.

        Args:
            model: Обученный однослойный LSTM-классификатор из Д1 или Д5.
            inputs: Тестовый пакет одномерных последовательностей.

        Returns:
            По одному среднему значению f_t на шаг по примерам и каналам.
            Состояния восстановлены по формулам (4.5)–(4.7).
        """
        layer: nn.RNN | nn.LSTM | nn.GRU = model.recurrent
        assert isinstance(layer, nn.LSTM)
        h: Tensor = inputs.new_zeros((len(inputs), layer.hidden_size))
        c: Tensor = torch.zeros_like(h)
        input_projection: Tensor = F.linear(
            inputs, layer.weight_ih_l0, layer.bias_ih_l0
        )
        gates_by_step: list[Tensor] = []
        for step in input_projection.unbind(dim=1):
            gates: Tensor = step + F.linear(h, layer.weight_hh_l0, layer.bias_hh_l0)
            input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=-1)
            f: Tensor = forget_gate.sigmoid()
            c = f * c + input_gate.sigmoid() * candidate.tanh()
            h = output_gate.sigmoid() * c.tanh()
            gates_by_step.append(f.mean())
        reference, _ = layer(inputs)
        torch.testing.assert_close(h, reference[:, -1], rtol=1e-4, atol=1e-5)
        return torch.stack(gates_by_step)

    return (forget_gate_profile,)


@app.cell
def _(
    SequenceModel,
    Tensor,
    batch_d1,
    clip_d1,
    d1_lstm_runs,
    device,
    epochs_d1,
    forget_bias_d5,
    forget_gate_profile,
    hidden_d1,
    length_d5,
    mo,
    modes_d5,
    np,
    plt,
    rate_d1,
    seeds_d1,
    show_plot,
    sizes_d1,
    train_memory_classifier,
):
    _forget_runs: list[tuple[SequenceModel, Tensor, list[float], float, float]] = []
    for _seed in seeds_d1:
        _forget_runs.append(
            train_memory_classifier(
                "LSTM",
                length_d5,
                _seed,
                sizes_d1,
                hidden_d1,
                epochs_d1,
                batch_d1,
                rate_d1,
                clip_d1,
                device,
                forget_bias_d5,
            )
        )
    _figure, (_learning, _gates) = plt.subplots(
        1, 2, figsize=(11, 4), layout="constrained"
    )
    _epoch_numbers: np.ndarray = np.arange(1, epochs_d1 + 1)
    _step_numbers: np.ndarray = np.arange(1, length_d5 + 1)
    _rows: list[dict[str, str | int | float]] = []
    _means: list[float] = []
    _gate_means: list[float] = []
    for _label, _runs in zip(modes_d5, (d1_lstm_runs, _forget_runs), strict=True):
        _curves: list[list[float]] = []
        _profiles: list[list[float]] = []
        _test_scores: list[float] = []
        for _seed, (_model, _test_x, _history, _score, _) in zip(
            seeds_d1, _runs, strict=True
        ):
            _profile: Tensor = forget_gate_profile(_model, _test_x)
            _curves.append(_history)
            _profiles.append(_profile.cpu().tolist())
            _test_scores.append(_score)
            _rows.append(
                {
                    "Инициализация": _label,
                    "Seed": _seed,
                    "Тестовая accuracy": _score,
                    "Средний forget-гейт": float(_profile.mean()),
                }
            )
        _curve: np.ndarray = np.mean(_curves, axis=0)
        _std: np.ndarray = np.std(_curves, axis=0, ddof=1)
        _profile_mean: np.ndarray = np.mean(_profiles, axis=0)
        _line = _learning.plot(_epoch_numbers, _curve, marker=".", label=_label)[0]
        _learning.fill_between(
            _epoch_numbers,
            _curve - _std,
            _curve + _std,
            alpha=0.15,
            color=_line.get_color(),
        )
        _gates.plot(_step_numbers, _profile_mean, label=_label)
        _means.append(float(np.mean(_test_scores)))
        _gate_means.append(float(np.mean(_profile_mean)))
    _learning.set(
        title="Кривые обучения LSTM", xlabel="Эпоха", ylabel="Accuracy на валидации"
    )
    _gates.set(
        title="Профиль forget-гейта на тесте",
        xlabel="Шаг",
        ylabel="Среднее значение fₜ",
    )
    _learning.legend()
    _gates.legend()

    d5_delta: float = _means[1] - _means[0]
    _d5_gate_delta: float = _gate_means[1] - _gate_means[0]
    mo.vstack(
        [
            show_plot(_figure, "Кривые обучения и средние значения forget-гейта LSTM"),
            mo.ui.table(_rows, selection=None, show_download=False),
            mo.md(f"""
        **Вывод.** Средняя тестовая accuracy для стандартной инициализации —
        **{_means[0]:.4f}**, для единичного входного смещения — **{_means[1]:.4f}**.
        Эффект составил **{100 * d5_delta:+.2f} п.п.** Среднее значение forget-гейта
        по всем шагам изменилось на **{_d5_gate_delta:+.4f}**. Полупрозрачная область
        показывает одно выборочное стандартное отклонение по трём зёрнам.
        Более открытый forget-гейт улучшает перенос состояния памяти на один шаг.
        Для $T=100$ сохранение сигнала всё ещё зависит от произведения гейтов и от
        того, насколько хорошо входной гейт записывает первый отсчёт.
        """),
        ]
    )
    return (d5_delta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Вопросы к защите

    **Почему градиент BPTT содержит сумму произведений якобианов?**
    У каждого применения $W_{hh}$ есть свой непосредственный вклад в состояние $h_k$.
    Потеря шага $t$ получает этот вклад через $J_t\cdots J_{k+1}$ по цепному правилу.
    Поскольку матрица одна для всех шагов, складываем все пути по $k$ и $t$.
    В свёртке таким же образом складываются вклады от всех применений одного ядра,
    только индекс меняется по пространству.

    **Почему clipping помогает при взрыве градиентов?**
    Масштабирование из (4.10) ограничивает размер шага, вызванного большим
    градиентом, и сохраняет его направление. Множитель лежит между нулём и единицей,
    поэтому малый градиент он усилить не может. Для дальних зависимостей
    важны гейты и инициализация.

    **Как интерпретировать GRU как один шаг Эйлера?**
    Из (4.9) следует $h_t=h_{t-1}+(1-z_t)\odot(n_t-h_{t-1})$. Вектор $1-z_t$
    играет роль адаптивного покоординатного шага к кандидату $n_t$.
    Прямой путь $h_{t-1}$ имеет вид остаточного соединения.
    """)


if __name__ == "__main__":
    app.run()
