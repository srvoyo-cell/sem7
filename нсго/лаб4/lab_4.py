import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from io import BytesIO
    from math import exp, log
    from time import perf_counter

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from numpy.typing import NDArray
    from torch import Tensor, nn
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    return (
        Axes,
        BytesIO,
        F,
        Figure,
        FigureCanvasAgg,
        NDArray,
        Tensor,
        exp,
        log,
        mo,
        nn,
        np,
        pack_padded_sequence,
        pad_packed_sequence,
        perf_counter,
        plt,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Лабораторная работа № 4. Анализ последовательностей с помощью RNN

    **Нейронные сети глубокого обучения · Вариант 7**

    ИжГТУ имени М. Т. Калашникова, кафедра прикладной математики и информационных технологий.

    Выполнил М. А. Панин, группа Б23-183-1. Преподаватель — д. т. н., профессор В. Г. Суфиянов.

    **Цель** — вывести BPTT, исследовать устойчивость градиентов и проверить,
    насколько хорошо GRU и другие рекуррентные архитектуры копируют блок после паузы.

    Методические указания «ЛР № 4 НСГО (2026)», разделы 1, 3, 6–8.
    """)


@app.cell
def _(BytesIO, Figure, FigureCanvasAgg, mo, plt):
    def render_figure(figure: Figure, description: str) -> mo.Html:
        """Преобразовать figure в изображение marimo с текстом description в памяти."""
        with BytesIO() as buffer:
            FigureCanvasAgg(figure).print_png(buffer)
            output: mo.Html = mo.image(buffer.getvalue(), alt=description)
        plt.close(figure)
        return output

    return (render_figure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 1

    Построить генератор данных для варианта 7 и показать примеры.
    В задаче many-to-many длина входа $T=60$. Вход состоит из случайного блока
    $s_1,\dots,s_m$, независимой шумовой паузы из $T-2m$ отсчётов и $m$ позиций
    воспроизведения. Первую позицию воспроизведения занимает маркер $M$,
    остальные содержат пустой символ $B$.

    $$
    x=(s_1,\ldots,s_m,\eta_1,\ldots,\eta_{T-2m},M,B^{m-1}),\qquad
    y_{T-m+j}=s_j,\quad j=1,\ldots,m.
    $$

    Символы блока равномерно и независимо выбираются из $\{0,1,2,3\}$.
    Для шума используются два отдельных символа. Все входы кодируются
    one-hot, а шумовые признаки масштабируются фиксированным коэффициентом.
    Потеря и метрики вычисляются только по целевым позициям. Лаг между исходным
    символом и его копией одинаков для всех $j$ и равен $T-m$.
    При случайном независимом угадывании точность символов равна $1/4$,
    вероятность верно воспроизвести весь блок составляет $4^{-m}$.
    """)


@app.cell
def _():
    sequence_length: int = 60
    block_sizes: tuple[int, ...] = (2, 4, 8)
    comparison_block: int = 4
    alphabet_size: int = 4
    input_size: int = 8
    noise_amplitude: float = 0.15
    example_count: int = 3
    example_seed: int = 42
    return (
        alphabet_size,
        block_sizes,
        comparison_block,
        example_count,
        example_seed,
        input_size,
        noise_amplitude,
        sequence_length,
    )


@app.cell
def _(F, Tensor, alphabet_size, input_size, noise_amplitude, torch):
    def make_copy_data(
        count: int, lengths: Tensor, block_size: int, seed: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Построить данные варианта 7 по § 7.1.

        count — число примеров, lengths — их истинные длины, block_size — длина
        копии, seed — зерно генератора. Возвращает входы, цели с маской -100,
        исходные блоки и номера входных символов (-1 обозначает padding).
        """
        generator: torch.Generator = torch.Generator().manual_seed(seed)
        width: int = int(lengths.max().item())
        time: Tensor = torch.arange(width).unsqueeze(0)
        recall_start: Tensor = lengths.unsqueeze(1) - block_size
        valid: Tensor = time < lengths.unsqueeze(1)
        recall: Tensor = (time >= recall_start) & valid
        block: Tensor = torch.randint(
            alphabet_size, (count, block_size), generator=generator
        )
        tokens: Tensor = torch.randint(
            alphabet_size, alphabet_size + 2, (count, width), generator=generator
        )
        tokens[:, :block_size] = block
        tokens[recall] = alphabet_size + 3
        tokens[(time == recall_start) & valid] = alphabet_size + 2
        inputs: Tensor = F.one_hot(tokens, num_classes=input_size).float()
        inputs[:, :, alphabet_size : alphabet_size + 2] *= noise_amplitude
        inputs[~valid] = 0.0
        tokens[~valid] = -1
        targets: Tensor = torch.full((count, width), -100, dtype=torch.long)
        targets[recall] = block.flatten()
        return inputs, targets, block, tokens

    return (make_copy_data,)


@app.cell
def _(
    Axes,
    Figure,
    Tensor,
    comparison_block,
    example_count,
    example_seed,
    make_copy_data,
    plt,
    render_figure,
    sequence_length,
    torch,
):
    _lengths: Tensor = torch.full((example_count,), sequence_length, dtype=torch.long)
    example_inputs, example_targets, _block, _tokens = make_copy_data(
        example_count, _lengths, comparison_block, example_seed
    )
    _figure: Figure
    _figure, _panels = plt.subplots(
        example_count, 1, figsize=(10, 6), sharex=True, layout="constrained"
    )
    _time: range = range(1, sequence_length + 1)
    _row: int
    for _row in range(example_count):
        _axes: Axes = _panels[_row]
        _axes.step(
            _time,
            _tokens[_row].tolist(),
            where="mid",
            alpha=0.7,
            label=f"Вход {_row + 1}",
        )
        _axes.plot(
            range(sequence_length - comparison_block + 1, sequence_length + 1),
            _block[_row].tolist(),
            "o",
            markersize=4,
            color="tab:red",
            label="Целевые символы",
        )
        _axes.axvspan(0.5, comparison_block + 0.5, alpha=0.08, color="tab:green")
        _axes.axvspan(
            sequence_length - comparison_block + 0.5,
            sequence_length + 0.5,
            alpha=0.1,
            color="tab:red",
        )
        _axes.set(
            yticks=range(8),
            yticklabels=("0", "1", "2", "3", "шум 1", "шум 2", "M", "B"),
        )
        _axes.legend(ncols=2, loc="upper center", fontsize=8)
    _panels[0].set_title("Примеры входных последовательностей и целевых символов")
    _panels[-1].set_xlabel("Шаг времени")
    render_figure(_figure, "Три примера сигналов с отмеченными целевыми символами")
    return (example_inputs, example_targets)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 2

    Реализовать Elman RNN с явным циклом по времени, вывести BPTT и
    проверить производные центральными разностями.

    Пусть $a_t=W_{xh}x_t+W_{hh}h_{t-1}+b_h$, $h_t=\tanh a_t$ и
    $\hat y_t=W_{hy}h_t+b_y$ по (4.1)–(4.3). Состояние динамической
    системы — $h_t$, внешний управляющий вход — $x_t$.
    Обозначим $D_t=\operatorname{diag}(1-h_t^2)$ и
    $J_t=D_tW_{hh}$ по (4.6). Для $s\le t$ возмущение $h_s$
    последовательно умножается на $J_{s+1},\ldots,J_t$, поэтому
    $\partial h_t/\partial h_s=J_t\cdots J_{s+1}$. При $s=t$
    пустое произведение равно единичной матрице.

    Для суммы потерь (4.4) положим $g_t=\partial \ell_t/\partial h_t$
    и $B_s[\Delta W]=D_s\Delta W h_{s-1}$, где $h_{s-1}$ зафиксировано.
    Вклад одного $\ell_t$ в (4.5) суммируется по всем применениям общих весов
    $W_{hh}$ на шагах $s\le t$. Отсюда для полной потери
    $$
    dL[\Delta W]=\sum_{t=1}^{T}\sum_{s=1}^{t}
    g_t^\top J_t\cdots J_{s+1} B_s[\Delta W].
    $$
    При вычислении в обратном порядке
    $q_t=g_t+J_{t+1}^\top q_{t+1}$, $q_T=g_T$.
    С $\delta_t=D_tq_t$ получаем
    $$
    \nabla_{W_{hh}} L=\sum_{t=1}^T\delta_t h_{t-1}^\top,qquad
    \nabla_{W_{xh}} L=\sum_{t=1}^T\delta_t x_t^\top,qquad
    \nabla_{b_h} L=\sum_{t=1}^T\delta_t.
    $$
    Autograd применяет те же локальные производные к состояниям прямого прохода.
    Для проверки берём потерю последнего шага, считаем производные вручную, через
    autograd и центральными разностями по (4.28). Сравниваем по (4.29).
    $$
    g_i^{\mathrm{num}}=
    \frac{L(\theta+\varepsilon e_i)-L(\theta-\varepsilon e_i)}{2\varepsilon},
    \qquad
    \mathrm{err}_i=
    \frac{|g_i-g_i^{\mathrm{num}}|}{\max(1,|g_i|+|g_i^{\mathrm{num}}|)} .
    $$
    """)


@app.cell
def _():
    rnn_demo_length: int = 8
    rnn_demo_count: int = 4
    rnn_demo_hidden: int = 6
    rnn_demo_rho: float = 0.9
    rnn_demo_seed: int = 51
    difference_step: float = 1e-6
    difference_checks: int = 3
    difference_tolerance: float = 1e-6
    return (
        difference_checks,
        difference_step,
        difference_tolerance,
        rnn_demo_count,
        rnn_demo_hidden,
        rnn_demo_length,
        rnn_demo_rho,
        rnn_demo_seed,
    )


@app.cell
def _(F, Tensor, nn, torch):
    class ManualRNNCell(nn.Module):
        """Учебная ячейка Elman RNN с одним смещением по (4.1)–(4.2)."""

        def __init__(self, inputs: int, hidden: int, radius: float) -> None:
            """Создать веса для inputs входов, hidden состояний и радиуса radius."""
            super().__init__()
            self.weight_x: nn.Parameter = nn.Parameter(torch.empty(hidden, inputs))
            self.weight_h: nn.Parameter = nn.Parameter(torch.empty(hidden, hidden))
            self.bias: nn.Parameter = nn.Parameter(torch.zeros(hidden))
            nn.init.xavier_uniform_(self.weight_x)
            nn.init.orthogonal_(self.weight_h)
            with torch.no_grad():
                self.weight_h.mul_(radius)

        def forward(self, x: Tensor, previous: Tensor) -> Tensor:
            """Вернуть новое состояние по входу x и previous согласно (4.1)–(4.2)."""
            preactivation: Tensor = F.linear(x, self.weight_x, self.bias)
            preactivation = preactivation + F.linear(previous, self.weight_h)
            return torch.tanh(preactivation)

    class ManualRNN(nn.Module):
        """Явная развёртка RNN с общей выходной проекцией (4.3)."""

        def __init__(
            self, inputs: int, hidden: int, outputs: int, radius: float
        ) -> None:
            """Создать рекуррентную ячейку и проекцию для заданных размерностей."""
            super().__init__()
            self.hidden: int = hidden
            self.cell: ManualRNNCell = ManualRNNCell(inputs, hidden, radius)
            self.head: nn.Linear = nn.Linear(hidden, outputs)

        def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
            """Вернуть логиты по шагам и исходные узлы h_0,…,h_T для BPTT."""
            state: Tensor = x.new_zeros((x.size(0), self.hidden))
            states: list[Tensor] = [state]
            step: Tensor
            for step in x.unbind(dim=1):
                state = self.cell(step, state)
                states.append(state)
            return self.head(torch.stack(states[1:], dim=1)), states

    return (ManualRNN,)


@app.cell
def _(
    F,
    ManualRNN,
    Tensor,
    alphabet_size,
    difference_checks,
    difference_step,
    difference_tolerance,
    input_size,
    make_copy_data,
    mo,
    rnn_demo_count,
    rnn_demo_hidden,
    rnn_demo_length,
    rnn_demo_rho,
    rnn_demo_seed,
    torch,
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rnn_demo_seed)
        _model: ManualRNN = ManualRNN(
            input_size, rnn_demo_hidden, alphabet_size, rnn_demo_rho
        ).double()
    _lengths: Tensor = torch.full((rnn_demo_count,), rnn_demo_length, dtype=torch.long)
    _x, _y, _, _ = make_copy_data(rnn_demo_count, _lengths, 2, rnn_demo_seed)
    _x = _x.double()
    _last: Tensor = _y[:, -1]
    _logits, _states = _model(_x)
    _loss: Tensor = F.cross_entropy(_logits[:, -1], _last)
    _loss.backward()
    _rows: list[dict[str, str | int]] = []

    with torch.no_grad():
        _score_grad: Tensor = (
            _logits[:, -1].softmax(dim=-1) - F.one_hot(_last, alphabet_size)
        ) / rnn_demo_count
        _grad_h: Tensor = _score_grad @ _model.head.weight
        _manual: dict[str, Tensor] = {
            "cell.weight_x": torch.zeros_like(_model.cell.weight_x),
            "cell.weight_h": torch.zeros_like(_model.cell.weight_h),
            "cell.bias": torch.zeros_like(_model.cell.bias),
            "head.weight": _score_grad.T @ _states[-1],
            "head.bias": _score_grad.sum(dim=0),
        }
        _step: int
        for _step in range(rnn_demo_length, 0, -1):
            _delta: Tensor = _grad_h * (1.0 - _states[_step].square())
            _manual["cell.weight_x"] += _delta.T @ _x[:, _step - 1]
            _manual["cell.weight_h"] += _delta.T @ _states[_step - 1]
            _manual["cell.bias"] += _delta.sum(dim=0)
            _grad_h = _delta @ _model.cell.weight_h

        finite_difference_error: float = 0.0
        manual_bptt_error: float = 0.0
        _selector: torch.Generator = torch.Generator().manual_seed(rnn_demo_seed)
        _name: str
        _parameter: Tensor
        for _name, _parameter in _model.named_parameters():
            _gradient: Tensor | None = _parameter.grad
            assert _gradient is not None
            _manual_error: float = (_manual[_name] - _gradient).abs().max().item()
            manual_bptt_error = max(manual_bptt_error, _manual_error)
            _flat: Tensor = _parameter.view(-1)
            _index: int
            for _index in torch.randperm(_flat.numel(), generator=_selector)[
                :difference_checks
            ].tolist():
                _original: float = _flat[_index].item()
                _flat[_index] = _original + difference_step
                _plus_logits, _ = _model(_x)
                _plus: float = F.cross_entropy(_plus_logits[:, -1], _last).item()
                _flat[_index] = _original - difference_step
                _minus_logits, _ = _model(_x)
                _minus: float = F.cross_entropy(_minus_logits[:, -1], _last).item()
                _flat[_index] = _original
                _numerical: float = (_plus - _minus) / (2 * difference_step)
                _auto: float = _gradient.flatten()[_index].item()
                _analytical: float = _manual[_name].flatten()[_index].item()
                _error: float = abs(_analytical - _numerical) / max(
                    1.0, abs(_analytical) + abs(_numerical)
                )
                finite_difference_error = max(finite_difference_error, _error)
                _rows.append(
                    {
                        "Параметр": _name,
                        "Индекс": _index,
                        "Ручной BPTT": f"{_analytical:.8e}",
                        "Autograd": f"{_auto:.8e}",
                        "Конечная разность": f"{_numerical:.8e}",
                        "Ошибка (4.29)": f"{_error:.2e}",
                    }
                )

    mo.vstack(
        [
            mo.ui.table(_rows, pagination=False, selection=None),
            mo.md(
                f"Максимальная разностная ошибка — **{finite_difference_error:.2e}** "
                f"при допуске **{difference_tolerance:.0e}**. "
                f"Максимальное расхождение ручного BPTT и autograd — **{manual_bptt_error:.2e}**."
            ),
        ]
    )
    return (finite_difference_error, manual_bptt_error)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 3

    Измерить $G(t)=\|\partial\ell_T/\partial h_t\|_2$ по (4.30)
    для разных спектральных радиусов и длин последовательности.

    Из (4.6) и субмультипликативности нормы следует оценка (4.7)
    $$
    \frac{G(t)}{G(T)}\le
    \|J_T\cdots J_{t+1}\|_2
    \le(\gamma\|W_{hh}\|_2)^{T-t},
    \qquad \gamma=\sup_a|\phi'(a)|=1
    $$
    для $\phi=\tanh$. Для использованной матрицы $W_{hh}=\rho Q$,
    $Q^\top Q=I$, выполняется $\|W_{hh}\|_2=\rho(W_{hh})=\rho$ (4.8).
    В общем случае радиус сам по себе не даёт равномерной оценки для
    меняющихся якобианов. На нулевой траектории $D_t=I$ и граница
    достигается. На входах задачи копирования насыщение tanh уменьшает
    перенос градиента, даже если $\rho\ge 1$.

    На графике показано отношение $G(t)/G(T)$. При линейной аппроксимации
    $\ln[G(t)/G(T)]\approx a(T-t)+b$ множитель за один шаг равен $e^a$.
    Условный горизонт по градиенту отмечен на уровне $10^{-3}$ от $G(T)$.
    """)


@app.cell
def _():
    gradient_lengths: tuple[int, ...] = (60, 120)
    spectral_radii: tuple[float, ...] = (0.5, 0.9, 1.0, 1.5)
    gradient_samples: int = 12
    gradient_hidden: int = 32
    gradient_seed: int = 84
    gradient_threshold: float = 1e-3
    return (
        gradient_hidden,
        gradient_lengths,
        gradient_samples,
        gradient_seed,
        gradient_threshold,
        spectral_radii,
    )


@app.cell
def _(
    Axes,
    F,
    Figure,
    ManualRNN,
    NDArray,
    Tensor,
    alphabet_size,
    comparison_block,
    exp,
    gradient_hidden,
    gradient_lengths,
    gradient_samples,
    gradient_seed,
    gradient_threshold,
    input_size,
    make_copy_data,
    mo,
    np,
    plt,
    render_figure,
    spectral_radii,
    torch,
):
    _figure: Figure
    _panels: NDArray[np.object_]
    _figure, _panels = plt.subplots(
        2, 2, figsize=(11, 7), sharex="col", layout="constrained"
    )
    gradient_rows: list[dict[str, str | int]] = []
    _column: int
    _length: int
    for _column, _length in enumerate(gradient_lengths):
        _lengths: Tensor = torch.full((gradient_samples,), _length, dtype=torch.long)
        _inputs, _targets, _, _ = make_copy_data(
            gradient_samples, _lengths, comparison_block, gradient_seed
        )
        _inputs = _inputs.double()
        _distance: NDArray[np.int64] = np.arange(_length, dtype=np.int64)
        _row: int
        _condition: str
        _x: Tensor
        for _row, (_condition, _x) in enumerate(
            (
                ("Нулевой вход", torch.zeros_like(_inputs)),
                ("Вход задачи копирования", _inputs),
            )
        ):
            _axes: Axes = _panels[_row, _column]
            _radius: float
            for _radius in spectral_radii:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(gradient_seed)
                    _model: ManualRNN = ManualRNN(
                        input_size, gradient_hidden, alphabet_size, _radius
                    ).double()
                _matrix: Tensor = _model.cell.weight_h.detach()
                _actual_radius: float = torch.linalg.eigvals(_matrix).abs().max().item()
                _bound: float = torch.linalg.matrix_norm(_matrix, ord=2).item()
                _output, _states = _model(_x)
                _loss: Tensor = F.cross_entropy(_output[:, -1], _targets[:, -1])
                _gradients: tuple[Tensor, ...] = torch.autograd.grad(_loss, _states[1:])
                _norms: NDArray[np.float64] = np.array(
                    [
                        torch.linalg.vector_norm(_gradient).item()
                        for _gradient in reversed(_gradients)
                    ]
                )
                _relative: NDArray[np.float64] = _norms / _norms[0]
                _slope: float = float(np.polyfit(_distance, np.log(_relative), 1)[0])
                _crossing: NDArray[np.int64] = np.flatnonzero(
                    _relative < gradient_threshold
                )
                _axes.semilogy(_distance, _relative, label=f"ρ = {_radius:g}")
                gradient_rows.append(
                    {
                        "Вход": _condition,
                        "T": _length,
                        "Задано ρ": f"{_radius:g}",
                        "Фактическое ρ": f"{_actual_radius:.6f}",
                        "Оценка γ‖W‖₂": f"{_bound:.6f}",
                        "Множитель exp(a)": f"{exp(_slope):.6f}",
                        "G(T)": f"{_norms[0]:.2e}",
                        "G(1) / G(T)": f"{_relative[-1]:.2e}",
                        "Первое пересечение 10⁻³": int(_crossing[0])
                        if _crossing.size
                        else f"> {_length - 1}",
                    }
                )
            _axes.axhline(gradient_threshold, color="0.35", ls=":", lw=1)
            _axes.set(title=f"{_condition}, T = {_length}", ylabel="G(t) / G(T)")
            _axes.grid(alpha=0.18)
            if _row == 1:
                _axes.set_xlabel("Расстояние до последней потери, T − t")
    _panels[0, 0].legend(loc="lower left")
    mo.vstack(
        [
            render_figure(
                _figure, "Нормы градиентов на нулевом входе и в задаче копирования"
            ),
            mo.ui.table(gradient_rows, pagination=False, selection=None),
        ]
    )
    return (gradient_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 4

    Реализовать ячейки LSTM и GRU и сравнить состояния с PyTorch при
    одинаковых весах, ненулевых смещениях и одинаковом начальном состоянии.

    В LSTM порядок блоков $i,f,g,o$. По (4.11)–(4.16)
    $c_t=f_t\odot c_{t-1}+i_t\odot g_t$, $h_t=o_t\odot\tanh(c_t)$.
    Если затворы зафиксированы, прямой путь по состоянию ячейки имеет
    якобиан $\operatorname{diag}(f_t)$ (4.17). При $f_t$ около единицы
    этот путь может долго сохранять сигнал. В полном якобиане есть также
    пути через производные $f_t,i_t,g_t$ по предыдущему скрытому состоянию.

    Ручная GRU повторяет соглашение PyTorch. Для раздельных линейных
    преобразований $a^x=W_{ih}x_t+b_{ih}$ и $a^h=W_{hh}h_{t-1}+b_{hh}$
    используются блоки $r,z,n$.
    $$
    r_t=\sigma(a^x_r+a^h_r),\qquad z_t=\sigma(a^x_z+a^h_z),\qquad
    n_t=\tanh(a^x_n+r_t\odot a^h_n),\qquad
    h_t=z_t\odot h_{t-1}+(1-z_t)\odot n_t.
    $$
    По сравнению с (4.18)–(4.21), в PyTorch затвор сброса применяется
    после рекуррентного линейного преобразования кандидата, а $z_t$
    обозначает долю старого состояния.
    """)


@app.cell
def _():
    gate_check_inputs: int = 3
    gate_check_hidden: int = 8
    gate_check_samples: int = 5
    gate_check_steps: int = 6
    gate_check_seed: int = 71
    gate_check_tolerance: float = 1e-12
    return (
        gate_check_hidden,
        gate_check_inputs,
        gate_check_samples,
        gate_check_seed,
        gate_check_steps,
        gate_check_tolerance,
    )


@app.cell
def _(F, Tensor, torch):
    def lstm_step(
        x: Tensor,
        state: tuple[Tensor, Tensor],
        weight_x: Tensor,
        weight_h: Tensor,
        bias: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Вычислить h, c и f по (4.11)–(4.16) из x, состояния, весов и суммы смещений."""
        h_previous, c_previous = state
        gates: Tensor = F.linear(x, weight_x, bias) + F.linear(h_previous, weight_h)
        raw_i, raw_f, raw_g, raw_o = gates.chunk(4, dim=-1)
        forget: Tensor = raw_f.sigmoid()
        memory: Tensor = forget * c_previous + raw_i.sigmoid() * raw_g.tanh()
        hidden: Tensor = raw_o.sigmoid() * memory.tanh()
        return hidden, memory, forget

    def gru_step(
        x: Tensor,
        previous: Tensor,
        weight_x: Tensor,
        weight_h: Tensor,
        bias_x: Tensor,
        bias_h: Tensor,
    ) -> Tensor:
        """Вернуть h по (4.18)–(4.21) в соглашении PyTorch из x, h и двух наборов весов и смещений."""
        input_r, input_z, input_n = F.linear(x, weight_x, bias_x).chunk(3, dim=-1)
        hidden_r, hidden_z, hidden_n = F.linear(previous, weight_h, bias_h).chunk(
            3, dim=-1
        )
        reset: Tensor = torch.sigmoid(input_r + hidden_r)
        keep: Tensor = torch.sigmoid(input_z + hidden_z)
        candidate: Tensor = torch.tanh(input_n + reset * hidden_n)
        return keep * previous + (1.0 - keep) * candidate

    return gru_step, lstm_step


@app.cell
def _(
    Tensor,
    gate_check_hidden,
    gate_check_inputs,
    gate_check_samples,
    gate_check_seed,
    gate_check_steps,
    gate_check_tolerance,
    gru_step,
    lstm_step,
    mo,
    nn,
    torch,
):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(gate_check_seed)
        _lstm: nn.LSTMCell = nn.LSTMCell(gate_check_inputs, gate_check_hidden).double()
        _gru: nn.GRUCell = nn.GRUCell(gate_check_inputs, gate_check_hidden).double()
        _sequence: Tensor = torch.randn(
            gate_check_steps, gate_check_samples, gate_check_inputs, dtype=torch.float64
        )
        _h: Tensor = torch.randn(
            gate_check_samples, gate_check_hidden, dtype=torch.float64
        )
        _c: Tensor = torch.randn_like(_h)
        _reference_h: Tensor = _h
        _reference_c: Tensor = _c
        _gru_h: Tensor = _h
        _reference_gru_h: Tensor = _h
        _bias: Tensor = _lstm.bias_ih + _lstm.bias_hh
        lstm_h_error: float = 0.0
        lstm_c_error: float = 0.0
        gru_h_error: float = 0.0
        _step: Tensor
        for _step in _sequence:
            _h, _c, _ = lstm_step(
                _step, (_h, _c), _lstm.weight_ih, _lstm.weight_hh, _bias
            )
            _gru_h = gru_step(
                _step,
                _gru_h,
                _gru.weight_ih,
                _gru.weight_hh,
                _gru.bias_ih,
                _gru.bias_hh,
            )
            _reference_h, _reference_c = _lstm(_step, (_reference_h, _reference_c))
            _reference_gru_h = _gru(_step, _reference_gru_h)
            lstm_h_error = max(lstm_h_error, (_h - _reference_h).abs().max().item())
            lstm_c_error = max(lstm_c_error, (_c - _reference_c).abs().max().item())
            gru_h_error = max(
                gru_h_error, (_gru_h - _reference_gru_h).abs().max().item()
            )

    mo.md(f"""
    Сравнение за {gate_check_steps} шагов в float64, допуск {gate_check_tolerance:.0e}.

    | Состояние | Максимальная абсолютная ошибка |
    | --- | ---: |
    | LSTM, $h$ | {lstm_h_error:.2e} |
    | LSTM, $c$ | {lstm_c_error:.2e} |
    | GRU, $h$ | {gru_h_error:.2e} |
    """)
    return gru_h_error, lstm_c_error, lstm_h_error


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 5

    Обучить GRU для разных длин блока и сравнить RNN, LSTM и GRU
    при $m=4$. Повторить обучение GRU с TBPTT и сравнить с полным BPTT.

    Все модели однослойные, однонаправленные, с $d_h=48$. При $m=8$ блок
    содержит $8\log_2 4=16$ бит. Размер состояния выбран одинаковым,
    чтобы сопоставить архитектуры на длинной паузе при умеренной стоимости.
    В LSTM и GRU начальное смещение соответствующего затвора удержания
    равно 2,5, чтобы начальное значение сигмоиды было около 0,92.
    Для всех рекуррентных матриц блоки инициализируются ортогонально.
    У RNN начальный спектральный радиус равен 0,9.

    Train, validation и test создаются независимыми вызовами генератора с
    разными seed. Целевой блок берётся только из начала своей последовательности,
    шум независим, вход на позициях ответа содержит маркер и пустой символ.
    Статистики по выборке не оцениваются, так как масштаб шума задан
    генератором. Временной шкалы между независимыми примерами и перекрывающихся
    окон здесь нет. В каждой выборке порядок шагов сохранён.
    Эпоха выбирается по минимуму validation cross-entropy.

    В TBPTT значения состояния передаются между блоками, а на границе
    отсоединяются по (4.9). Градиенты целевых шагов суммируются внутри
    мини-пакета, а оптимизатор обновляется один раз после всего мини-пакета.
    При $T=60$, $m=4$ лаг равен 56. Для $K=8$ и $K=32$
    входной блок и целевые позиции разделены границей усечения.

    Глобальный клиппинг (4.10) ограничивает евклидову норму вектора градиентов.
    Измеряются норма до ограничения и доля мини-пакетов, в которых оно сработало.
    """)


@app.cell
def _(sequence_length):
    hidden_size: int = 48
    epochs: int = 100
    train_count: int = 2048
    validation_count: int = 384
    test_count: int = 512
    batch_size: int = 128
    learning_rate: float = 0.003
    clip_norm: float = 1.0
    seed_train: int = 42
    seed_val: int = 43
    seed_test: int = 44
    seed_shuffle: int = 900
    initial_rnn_radius: float = 0.9
    retention_bias: float = 2.5
    truncations: tuple[int, ...] = (8, 32, sequence_length)
    cpu_threads: int = 2
    return (
        batch_size,
        clip_norm,
        cpu_threads,
        epochs,
        hidden_size,
        initial_rnn_radius,
        learning_rate,
        retention_bias,
        seed_shuffle,
        seed_test,
        seed_train,
        seed_val,
        test_count,
        train_count,
        truncations,
        validation_count,
    )


@app.cell
def _(Tensor, nn, torch):
    class CopyModel(nn.Module):
        """Однонаправленная рекуррентная сеть с линейной проекцией на каждом шаге."""

        def __init__(
            self,
            kind: str,
            inputs: int,
            hidden: int,
            outputs: int,
            radius: float,
            retention: float,
        ) -> None:
            """Создать архитектуру kind и инициализировать рекуррентные матрицы и затворы."""
            super().__init__()
            recurrent_types: dict[str, type[nn.RNN | nn.LSTM | nn.GRU]] = {
                "RNN": nn.RNN,
                "LSTM": nn.LSTM,
                "GRU": nn.GRU,
            }
            self.recurrent: nn.RNN | nn.LSTM | nn.GRU = recurrent_types[kind](
                inputs,
                hidden,
                batch_first=True,
            )
            self.head: nn.Linear = nn.Linear(hidden, outputs)
            gate_count: int = {"RNN": 1, "LSTM": 4, "GRU": 3}[kind]
            with torch.no_grad():
                weight: Tensor
                for weight in self.recurrent.weight_hh_l0.chunk(gate_count):
                    nn.init.orthogonal_(weight)
                if kind == "RNN":
                    self.recurrent.weight_hh_l0.mul_(radius)
                else:
                    self.recurrent.bias_ih_l0[hidden : 2 * hidden].fill_(retention)
                    self.recurrent.bias_hh_l0[hidden : 2 * hidden].zero_()

        def forward(self, x: Tensor) -> Tensor:
            """Вычислить логиты класса для всех отсчётов батча x."""
            hidden, _ = self.recurrent(x)
            return self.head(hidden)

    return (CopyModel,)


@app.cell
def _(CopyModel, F, Tensor, torch):
    def copy_metrics(logits: Tensor, targets: Tensor) -> tuple[float, float, float]:
        """Вернуть cross-entropy, посимвольную и полную точность по валидным целям."""
        valid: Tensor = targets >= 0
        predicted: Tensor = logits.argmax(dim=-1)
        correct: Tensor = predicted == targets
        loss: float = F.cross_entropy(logits.transpose(1, 2), targets).item()
        symbol_accuracy: float = correct[valid].float().mean().item()
        block_accuracy: float = (correct | ~valid).all(dim=1).float().mean().item()
        return loss, symbol_accuracy, block_accuracy

    @torch.no_grad()
    def evaluate(
        model: CopyModel,
        x: Tensor,
        y: Tensor,
        batch_size: int,
    ) -> tuple[float, float, float]:
        """Посчитать метрики на x, y пакетами размера batch_size без обновления модели."""
        model.eval()
        logits: Tensor = torch.cat([model(chunk) for chunk in x.split(batch_size)])
        return copy_metrics(logits, y)

    return copy_metrics, evaluate


@app.cell
def _(
    CopyModel,
    F,
    Tensor,
    alphabet_size,
    batch_size,
    block_sizes,
    clip_norm,
    comparison_block,
    cpu_threads,
    epochs,
    evaluate,
    hidden_size,
    initial_rnn_radius,
    input_size,
    learning_rate,
    make_copy_data,
    nn,
    perf_counter,
    retention_bias,
    seed_shuffle,
    seed_test,
    seed_train,
    seed_val,
    sequence_length,
    test_count,
    torch,
    train_count,
    truncations,
    validation_count,
):
    torch.set_num_threads(cpu_threads)
    histories: dict[
        str, list[tuple[float, float, float, float, float, float, float, float]]
    ] = {}
    trained_models: dict[str, CopyModel] = {}
    training_results: dict[
        str, tuple[int, int, int, int, float, float, float, float, float]
    ] = {}
    test_datasets: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    _experiments: list[tuple[str, str, int, int, float]] = [
        (kind, kind, comparison_block, sequence_length, clip_norm)
        for kind in ("RNN", "LSTM", "GRU")
    ]
    _experiments += [
        (f"GRU m={size}", "GRU", size, sequence_length, clip_norm)
        for size in block_sizes
        if size != comparison_block
    ]
    _experiments += [
        (f"GRU K={k}", "GRU", comparison_block, k, clip_norm)
        for k in truncations
        if k != sequence_length
    ]
    _experiments.append(
        ("GRU без клиппинга", "GRU", comparison_block, sequence_length, float("inf"))
    )

    _datasets: dict[int, tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = {}
    _size: int
    for _size in block_sizes:
        _train_x, _train_y, _, _ = make_copy_data(
            train_count,
            torch.full((train_count,), sequence_length),
            _size,
            seed_train,
        )
        _val_x, _val_y, _, _ = make_copy_data(
            validation_count,
            torch.full((validation_count,), sequence_length),
            _size,
            seed_val,
        )
        _test_x, _test_y, _test_block, _ = make_copy_data(
            test_count,
            torch.full((test_count,), sequence_length),
            _size,
            seed_test,
        )
        _datasets[_size] = (_train_x, _train_y, _val_x, _val_y, _test_x, _test_y)
        test_datasets[_size] = (_test_x, _test_y, _test_block)

    _label: str
    _kind: str
    _chunk_size: int
    _limit: float
    for _label, _kind, _size, _chunk_size, _limit in _experiments:
        _train_x, _train_y, _val_x, _val_y, _test_x, _test_y = _datasets[_size]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_train)
            _model: CopyModel = CopyModel(
                _kind,
                input_size,
                hidden_size,
                alphabet_size,
                initial_rnn_radius,
                retention_bias,
            )
        _optimizer: torch.optim.Adam = torch.optim.Adam(
            _model.parameters(), lr=learning_rate
        )
        _shuffle: torch.Generator = torch.Generator().manual_seed(seed_shuffle)
        _history: list[
            tuple[float, float, float, float, float, float, float, float]
        ] = []
        _best_weights: dict[str, Tensor] = {}
        _best_val: float = float("inf")
        _best_epoch: int = 0
        _epoch: int
        for _epoch in range(1, epochs + 1):
            _model.train()
            _correct: int = 0
            _loss_total: float = 0.0
            _norms: list[float] = []
            _start_time: float = perf_counter()
            _indices: Tensor
            for _indices in torch.randperm(train_count, generator=_shuffle).split(
                batch_size
            ):
                _x: Tensor = _train_x[_indices]
                _y: Tensor = _train_y[_indices]
                _target_count: int = _indices.numel() * _size
                _optimizer.zero_grad(set_to_none=True)
                _state: Tensor | tuple[Tensor, Tensor] | None = None
                _start: int
                for _start in range(0, sequence_length, _chunk_size):
                    _stop: int = min(_start + _chunk_size, sequence_length)
                    _piece: Tensor = _x[:, _start:_stop]
                    if _stop <= sequence_length - _size:
                        with torch.no_grad():
                            _, _state = _model.recurrent(_piece, _state)
                        continue

                    _features, _state = _model.recurrent(_piece, _state)
                    _offset: int = max(0, sequence_length - _size - _start)
                    _logits: Tensor = _model.head(_features[:, _offset:])
                    _target: Tensor = _y[:, _start + _offset : _stop]
                    _loss: Tensor = F.cross_entropy(
                        _logits.transpose(1, 2), _target, reduction="sum"
                    )
                    (_loss / _target_count).backward()
                    if isinstance(_state, tuple):
                        _state = _state[0].detach(), _state[1].detach()
                    else:
                        _state = _state.detach()
                    _loss_total += _loss.item()
                    _correct += int(
                        (_logits.detach().argmax(dim=-1) == _target).sum().item()
                    )

                _norm: float = nn.utils.clip_grad_norm_(
                    _model.parameters(),
                    max_norm=_limit,
                    error_if_nonfinite=True,
                ).item()
                _norms.append(_norm)
                _optimizer.step()

            _seconds: float = perf_counter() - _start_time
            _validation_loss, _validation_symbols, _validation_block = evaluate(
                _model,
                _val_x,
                _val_y,
                batch_size,
            )
            _history.append(
                (
                    _loss_total / (train_count * _size),
                    _correct / (train_count * _size),
                    _validation_loss,
                    _validation_symbols,
                    _validation_block,
                    sum(_norms) / len(_norms),
                    sum(value > _limit for value in _norms) / len(_norms),
                    _seconds,
                )
            )
            if _validation_loss < _best_val:
                _best_val = _validation_loss
                _best_epoch = _epoch
                _best_weights = {
                    name: parameter.detach().clone()
                    for name, parameter in _model.state_dict().items()
                }

        _model.load_state_dict(_best_weights)
        _, _train_accuracy, _ = evaluate(_model, _train_x, _train_y, batch_size)
        _test_loss, _test_accuracy, _test_exact = evaluate(
            _model, _test_x, _test_y, batch_size
        )
        _parameters: int = sum(parameter.numel() for parameter in _model.parameters())
        _mean_epoch: float = sum(row[7] for row in _history) / epochs
        histories[_label] = _history
        trained_models[_label] = _model
        training_results[_label] = (
            _size,
            _chunk_size,
            _best_epoch,
            _parameters,
            _mean_epoch,
            _train_accuracy,
            _test_loss,
            _test_accuracy,
            _test_exact,
        )
    return histories, test_datasets, trained_models, training_results


@app.cell
def _(
    Axes,
    Figure,
    NDArray,
    alphabet_size,
    block_sizes,
    comparison_block,
    epochs,
    hidden_size,
    histories,
    input_size,
    mo,
    np,
    plt,
    render_figure,
    sequence_length,
    training_results,
):
    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(
        2, 3, figsize=(12, 6.8), layout="constrained", sharex=True
    )
    _steps: range = range(1, epochs + 1)
    _row: int
    _group: list[tuple[str, str]]
    for _row, _group in enumerate(
        (
            [(kind, kind) for kind in ("RNN", "LSTM", "GRU")],
            [
                ("GRU" if size == comparison_block else f"GRU m={size}", f"m = {size}")
                for size in block_sizes
            ],
        )
    ):
        _name: str
        _label: str
        for _name, _label in _group:
            _history: list[
                tuple[float, float, float, float, float, float, float, float]
            ] = histories[_name]
            _legend: str = _label
            if _row == 1:
                _legend = (
                    f"{_label}, лаг {sequence_length - training_results[_name][0]}"
                )
            _metric: int
            _axis: Axes
            for _metric, _axis in zip((2, 3, 4), _axes[_row], strict=True):
                _line = _axis.plot(
                    _steps, [item[_metric] for item in _history], label=_legend, lw=1.3
                )[0]
                if _row == 0 and _metric in (2, 3):
                    _axis.plot(
                        _steps,
                        [item[_metric - 2] for item in _history],
                        color=_line.get_color(),
                        ls="--",
                        alpha=0.55,
                        lw=1.0,
                    )
        _axes[_row, 0].legend(fontsize=8)
        _axes[_row, 1].axhline(1 / alphabet_size, ls=":", lw=1, color="0.4")
        _axes[_row, 1].set_ylim(0, 1.03)
        _axes[_row, 2].set_ylim(0, 1.03)

    _axes[0, 0].set_title("RNN, LSTM и GRU при m = 4")
    _axes[1, 0].set_title("GRU при разной длине блока")
    _axes[0, 1].set_title("Посимвольная точность")
    _axes[0, 2].set_title("Доля полностью верных блоков")
    for _row in range(2):
        _axes[_row, 0].set_ylabel("Cross-entropy")
        _axes[_row, 1].set_ylabel("Посимвольная точность")
    for _axis in _axes.flat:
        _axis.grid(alpha=0.18)
    for _axis in _axes[1]:
        _axis.set_xlabel("Эпоха")

    _rows: list[dict[str, str | int]] = []
    _name: str
    for _name, _result in training_results.items():
        _m, _k, _epoch, _actual, _seconds, _train, _loss, _accuracy, _exact = _result
        _gates: int = {"RNN": 1, "LSTM": 4}.get(_name, 3)
        _expected: int = _gates * hidden_size * (
            input_size + hidden_size + 2
        ) + alphabet_size * (hidden_size + 1)
        _rows.append(
            {
                "Модель": _name,
                "m": _m,
                "K": _k,
                "dₕ": hidden_size,
                "Параметры (расчёт / факт)": f"{_expected} / {_actual}",
                "Эпоха, с": f"{_seconds:.3f}",
                "Лучшая эпоха": _epoch,
                "Train, символы": f"{_train:.2%}",
                "Test, потеря": f"{_loss:.4f}",
                "Test, символы": f"{_accuracy:.2%}",
                "Test, блоки": f"{_exact:.2%}",
            }
        )

    mo.vstack(
        [
            render_figure(_figure, "Кривые обучения для разных моделей и длин блока"),
            mo.md(
                r"""
            Сплошные линии показывают метрики на validation. Штриховые линии
            первого ряда показывают средние за эпоху метрики на train. Точечная
            горизонтальная линия показывает случайную посимвольную точность. Для одного направления
            и слоя с $g$ блоками весов число параметров равно
            $g d_h(d_x+d_h+2)+4(d_h+1)$.
            Значения $g$ для RNN, LSTM и GRU равны 1, 4 и 3. Два смещения на блок
            входят в рекуррентную часть, четыре класса — в выходную проекцию.
            Время эпохи измерено на CPU только для обучения мини-пакетов.
            """
            ),
            mo.ui.table(_rows, pagination=False, selection=None),
        ]
    )


@app.cell
def _(
    Axes,
    Figure,
    NDArray,
    clip_norm,
    epochs,
    histories,
    mo,
    np,
    plt,
    render_figure,
    sequence_length,
):
    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
    _steps: range = range(1, epochs + 1)
    _labels: tuple[tuple[str, str], ...] = (
        ("GRU", f"K = {sequence_length}"),
        ("GRU K=32", "K = 32"),
        ("GRU K=8", "K = 8"),
        ("GRU без клиппинга", f"K = {sequence_length}, без клиппинга"),
    )
    _name: str
    _label: str
    for _name, _label in _labels:
        _data: list[tuple[float, float, float, float, float, float, float, float]] = (
            histories[_name]
        )
        _axes[0, 0].plot(_steps, [item[2] for item in _data], label=_label)
        _axes[0, 1].plot(_steps, [item[4] for item in _data], label=_label)
        _axes[1, 0].plot(_steps, [item[5] for item in _data], label=_label)
        _axes[1, 1].plot(_steps, [item[6] for item in _data], label=_label)
    _axes[0, 0].set_ylabel("Validation cross-entropy")
    _axes[0, 1].set_ylabel("Доля полностью верных блоков")
    _axes[1, 0].axhline(clip_norm, color="0.35", ls=":", lw=1)
    _axes[1, 0].set_ylabel("Средняя норма до клиппинга")
    _axes[1, 1].set_ylabel("Доля ограниченных мини-пакетов")
    _axes[0, 0].legend(fontsize=8)
    _axis: Axes
    for _axis in _axes.flat:
        _axis.set_xlabel("Эпоха")
        _axis.grid(alpha=0.18)
    mo.vstack(
        [
            render_figure(
                _figure, "Кривые обучения и нормы градиента при TBPTT и клиппинге"
            ),
            mo.md(
                "Доля ограниченных мини-пакетов показывает срабатывания даже в эпохах, "
                "когда средняя норма градиента ниже порога."
            ),
        ]
    )


@app.cell
def _(
    Axes,
    Figure,
    NDArray,
    Tensor,
    comparison_block,
    hidden_size,
    lstm_step,
    mo,
    np,
    plt,
    render_figure,
    sequence_length,
    test_datasets,
    torch,
    trained_models,
):
    _input, _, _ = test_datasets[comparison_block]
    _layer = trained_models["LSTM"].recurrent
    _hidden: Tensor = _input.new_zeros((_input.size(0), hidden_size))
    _memory: Tensor = torch.zeros_like(_hidden)
    _gate_steps: list[Tensor] = []
    with torch.no_grad():
        _bias: Tensor = _layer.bias_ih_l0 + _layer.bias_hh_l0
        _step: Tensor
        for _step in _input.unbind(dim=1):
            _hidden, _memory, _forget = lstm_step(
                _step,
                (_hidden, _memory),
                _layer.weight_ih_l0,
                _layer.weight_hh_l0,
                _bias,
            )
            _gate_steps.append(_forget)
        _gates: Tensor = torch.stack(_gate_steps, dim=1)
        _mean_f: Tensor = _gates.mean(dim=0)
        _mean_steps: Tensor = _mean_f.mean(dim=-1)
        _pause: Tensor = _gates[
            :, comparison_block : sequence_length - comparison_block
        ]
        _mean_retention: float = _pause.prod(dim=1).mean().item()
        _pause_mean: float = _pause.mean().item()

    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(
        2,
        1,
        figsize=(10, 5.4),
        layout="constrained",
        sharex=True,
        height_ratios=(2, 1),
    )
    _map = _axes[0].imshow(
        _mean_f.T.numpy(),
        aspect="auto",
        origin="lower",
        vmin=0,
        vmax=1,
        extent=(0.5, sequence_length + 0.5, 0.5, hidden_size + 0.5),
        cmap="viridis",
    )
    _figure.colorbar(
        _map, ax=_axes[0], label="Среднее значение f по примерам", pad=0.02
    )
    _axes[0].set(ylabel="Номер нейрона", title="Затвор забывания обученной LSTM")
    _axes[1].plot(
        range(1, sequence_length + 1), _mean_steps.tolist(), color="tab:purple"
    )
    _axes[1].set(xlabel="Шаг времени", ylabel="Среднее f", ylim=(0, 1.02))
    _axis: Axes
    for _axis in _axes:
        _axis.axvline(comparison_block + 0.5, ls=":", lw=1, color="0.48")
        _axis.axvline(
            sequence_length - comparison_block + 0.5, ls=":", lw=1, color="0.48"
        )
    mo.vstack(
        [
            render_figure(
                _figure, "Значения затвора забывания обученной LSTM по шагам"
            ),
            mo.md(
                f"На шумовой паузе среднее значение затвора равно **{_pause_mean:.3f}**. "
                f"Среднее по нейронам и примерам произведение значений вдоль паузы равно "
                f"**{_mean_retention:.3e}**. Оно оценивает прямой путь через память по (4.17). "
                "Нейроны с большими значениями произведения дольше удерживают состояние."
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 6

    Сравнить обученные модели при изменении длины паузы и проверить обработку
    входов переменной длины. Размер блока фиксирован: $m=4$.
    Модели обучались при $T=60$, поэтому другие длины проверяют перенос
    на изменённую паузу. Условным горизонтом считаем наибольший из проверенных
    лагов, при котором посимвольная точность достигает 50 %.

    При упаковке длины передаются в `pack_padded_sequence`.
    После распаковки метрика считается по маске целевых позиций.
    Сравниваем с плотным проходом и той же маской. У однонаправленного
    слоя правый padding не влияет на предыдущие валидные состояния.
    Дополнительно измеряем ошибку при чтении последних $m$ позиций
    дополненного тензора без учёта истинных длин.
    """)


@app.cell
def _():
    lag_lengths: tuple[int, ...] = (12, 24, 36, 48, 60, 72, 84)
    lag_samples_per_length: int = 384
    lag_seed: int = 145
    memory_accuracy_threshold: float = 0.5
    return lag_lengths, lag_samples_per_length, lag_seed, memory_accuracy_threshold


@app.cell
def _(
    Axes,
    Figure,
    NDArray,
    Tensor,
    alphabet_size,
    batch_size,
    comparison_block,
    copy_metrics,
    lag_lengths,
    lag_samples_per_length,
    lag_seed,
    make_copy_data,
    memory_accuracy_threshold,
    mo,
    np,
    pack_padded_sequence,
    pad_packed_sequence,
    plt,
    render_figure,
    sequence_length,
    torch,
    trained_models,
):
    _lengths: Tensor = torch.tensor(lag_lengths).repeat(lag_samples_per_length)
    _inputs, _targets, _blocks, _ = make_copy_data(
        _lengths.numel(), _lengths, comparison_block, lag_seed
    )
    _lags: list[int] = [length - comparison_block for length in lag_lengths]
    _figure: Figure
    _axes: NDArray[np.object_]
    _figure, _axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    lag_results: dict[str, list[tuple[int, float, float]]] = {}
    padding_checks: dict[str, tuple[float, float, float, float, float, int]] = {}
    _rows: list[dict[str, str | int]] = []
    _name: str
    for _name in ("RNN", "LSTM", "GRU"):
        _model = trained_models[_name]
        _model.eval()
        _packed_outputs: list[Tensor] = []
        _dense_outputs: list[Tensor] = []
        with torch.no_grad():
            _batch_inputs: Tensor
            _batch_lengths: Tensor
            for _batch_inputs, _batch_lengths in zip(
                _inputs.split(batch_size), _lengths.split(batch_size), strict=True
            ):
                _packed = pack_padded_sequence(
                    _batch_inputs,
                    _batch_lengths,
                    batch_first=True,
                    enforce_sorted=False,
                )
                _packed_hidden, _ = _model.recurrent(_packed)
                _unpacked, _ = pad_packed_sequence(
                    _packed_hidden, batch_first=True, total_length=_inputs.size(1)
                )
                _packed_outputs.append(_model.head(_unpacked))
                _dense_outputs.append(_model(_batch_inputs))
            _packed_logits: Tensor = torch.cat(_packed_outputs)
            _dense_logits: Tensor = torch.cat(_dense_outputs)

        _valid: Tensor = _targets >= 0
        _delta: float = (
            (_packed_logits[_valid] - _dense_logits[_valid]).abs().max().item()
        )
        _, _packed_accuracy, _packed_exact = copy_metrics(_packed_logits, _targets)
        _, _dense_accuracy, _dense_exact = copy_metrics(_dense_logits, _targets)
        _, _naive_accuracy, _ = copy_metrics(
            _dense_logits[:, -comparison_block:], _blocks
        )
        _changed: int = int(
            (
                _packed_logits[_valid].argmax(dim=-1)
                != _dense_logits[_valid].argmax(dim=-1)
            )
            .sum()
            .item()
        )
        padding_checks[_name] = (
            _delta,
            _packed_accuracy,
            _dense_accuracy,
            _packed_exact,
            _dense_exact,
            _changed,
        )

        _results: list[tuple[int, float, float]] = []
        _length: int
        _lag: int
        for _length, _lag in zip(lag_lengths, _lags, strict=True):
            _group: Tensor = _lengths == _length
            _, _accuracy, _exact = copy_metrics(
                _packed_logits[_group], _targets[_group]
            )
            _results.append((_lag, _accuracy, _exact))
        lag_results[_name] = _results
        _qualified: list[int] = [
            _lag
            for _lag, _accuracy, _ in _results
            if _accuracy >= memory_accuracy_threshold
        ]
        _rows.append(
            {
                "Модель": _name,
                "С упаковкой": f"{_packed_accuracy:.2%}",
                "Плотный проход с маской": f"{_dense_accuracy:.2%}",
                "Последние m позиций без маски": f"{_naive_accuracy:.2%}",
                "Δ логитов на целях": f"{_delta:.2e}",
                "Разные предсказания": _changed,
                "Лаги от 50 %": ", ".join(map(str, _qualified)) or "порог не достигнут",
                "Условный горизонт": max(_qualified) if _qualified else "—",
            }
        )
        _axes[0].plot(_lags, [item[1] for item in _results], "o-", label=_name)
        _axes[1].plot(_lags, [item[2] for item in _results], "o-", label=_name)

    _axes[0].axhline(
        1 / alphabet_size, color="0.4", ls=":", lw=1, label="Случайное угадывание"
    )
    _axes[0].axhline(
        memory_accuracy_threshold, color="0.55", ls="--", lw=1, label="Порог горизонта"
    )
    _axes[1].axhline(alphabet_size ** (-comparison_block), color="0.4", ls=":", lw=1)
    _axes[0].set_ylabel("Посимвольная точность")
    _axes[1].set_ylabel("Доля полностью верных блоков")
    _axis: Axes
    for _axis in _axes:
        _axis.axvline(
            sequence_length - comparison_block,
            color="0.6",
            ls="-.",
            lw=1,
            label="Лаг обучения",
        )
        _axis.set(
            xlabel="Лаг между символом и его копией", xticks=_lags, ylim=(0, 1.03)
        )
        _axis.grid(alpha=0.18)
    _axes[0].legend(fontsize=8)

    _packed_steps: int = int(_lengths.sum().item())
    _dense_steps: int = int(_inputs.size(0) * _inputs.size(1))
    mo.vstack(
        [
            render_figure(
                _figure, "Точность копирования на семи лагах у RNN, LSTM и GRU"
            ),
            mo.md(
                f"Упаковка использовала **{_packed_steps:,}** валидных отсчётов, "
                f"плотный тензор содержал **{_dense_steps:,}** позиций. "
                "В таблице приведена посимвольная точность на смешанном наборе длин."
            ),
            mo.ui.table(_rows, pagination=False, selection=None),
            mo.md(
                "Таблица показывает все лаги, прошедшие порог. При немонотонной зависимости "
                "условный горизонт обозначает только максимальный успешный лаг."
            ),
        ]
    )
    return lag_results, padding_checks


@app.cell
def _(
    alphabet_size,
    block_sizes,
    comparison_block,
    finite_difference_error,
    gradient_rows,
    gru_h_error,
    log,
    lstm_c_error,
    lstm_h_error,
    manual_bptt_error,
    mo,
    sequence_length,
    training_results,
):
    _architectures: tuple[str, ...] = ("RNN", "LSTM", "GRU")
    _best_architecture: str = max(
        _architectures,
        key=lambda kind: (training_results[kind][8], training_results[kind][7]),
    )
    _copy_bullets: str = "\n    ".join(
        f"- При m = {size} и лаге {sequence_length - size} — "
        f"{training_results['GRU' if size == comparison_block else f'GRU m={size}'][7]:.2%} символов и "
        f"{training_results['GRU' if size == comparison_block else f'GRU m={size}'][8]:.2%} целых блоков."
        for size in block_sizes
    )
    _bptt_bullets: str = ", ".join(
        f"K = {result[1]} — {result[8]:.2%}"
        for name, result in training_results.items()
        if name == "GRU" or name.startswith("GRU K=")
    )
    _saturated: dict[str, str | int] = next(
        row
        for row in gradient_rows
        if row["Вход"] == "Вход задачи копирования"
        and row["T"] == sequence_length
        and row["Задано ρ"] == "1.5"
    )
    _reduction: float = (
        training_results["GRU"][8] - training_results["GRU без клиппинга"][8]
    )
    _copy_ratio: float = 0.9 ** (sequence_length - comparison_block)
    _threshold_horizon: float = log(1e-3) / log(0.9)
    mo.md(f"""
    ## Выводы

    Ручной BPTT совпал с autograd с максимальной ошибкой **{manual_bptt_error:.2e}**.
    Максимальная ошибка относительно конечных разностей **{finite_difference_error:.2e}**,
    а расхождение состояний ручных LSTM и GRU с PyTorch не превышает
    **{max(lstm_h_error, lstm_c_error, gru_h_error):.2e}**.

    При лаге {sequence_length - comparison_block} и радиусе 0,9 граница (4.7)
    для относительной нормы равна **{_copy_ratio:.2e}**. На нулевой траектории
    уровень $10^{{-3}}$ пересекается после **{_threshold_horizon:.1f}** шага.
    Для входа задачи при ρ = 1,5 и T = {sequence_length} подогнанный множитель
    равен **{_saturated["Множитель exp(a)"]}**. Сравнение с нулевой траекторией
    показывает влияние производной tanh на перенос градиента.

    На тесте, при случайной посимвольной точности {1 / alphabet_size:.0%}, GRU получила

    {_copy_bullets}

    При фиксированном $T$ увеличение $m$ укорачивает лаг и одновременно
    увеличивает объём информации, которую нужно сохранить. Эксперимент с
    фиксированным $m=4$ показывает, как меняется результат при одной лишь смене паузы.

    При m = {comparison_block} по доле полных копий лидирует **{_best_architecture}**
    с результатом **{training_results[_best_architecture][8]:.2%}**.
    Доля полных копий при TBPTT и полном BPTT составляет {_bptt_bullets}.
    При одинаковом K включение клиппинга изменило эту метрику на
    **{100 * _reduction:+.2f} п. п.** в одном воспроизводимом запуске.

    Согласно (4.26), на каждом шаге рекуррентный слой выполняет
    матричные операции порядка $d_h(d_x+d_h)$ с множителем 1, 4 или 3
    по числу блоков весов. Среднее время эпохи на CPU для RNN, LSTM и GRU равно
    соответственно {training_results["RNN"][4]:.3f}, {training_results["LSTM"][4]:.3f}
    и {training_results["GRU"][4]:.3f} с. На время также влияют реализация ядра
    и операции над состояниями. Тест показывает долю верных копий в пределах
    выбранной длительности обучения и при одной инициализации.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Контрольные вопросы

    1. Рекуррентный слой — дискретная динамическая система
       $h_t=F_\theta(h_{t-1},x_t)$. Её состояние $h_t$ переносится между
       шагами, а внешний вход $x_t$ управляет переходом.
    2. Общие веса применяются на каждом шаге. Влияние их изменения на шаге
       $s$ на потерю на шаге $t$ проходит через $J_t\cdots J_{s+1}$ по
       цепному правилу. По всем путям и потерям складываются уже
       получившиеся вклады. Развёрнутый вывод приведён в задании 2.
    3. При tanh $J_t=\operatorname{diag}(1-h_t^2)W_{hh}$. С насыщением
       $h_t\to\pm 1$ производная соответствующей компоненты стремится к нулю.
    4. Условие $\gamma\|W_{hh}\|_2<1$ гарантирует равномерное затухание.
       Для нормальной матрицы оно равносильно $\gamma\rho(W_{hh})<1$.
       Условие достаточное: локальные производные могут давать затухание
       и при большей норме весов.
    5. Взрыв влечёт огромные шаги, скачки потерь и возможное переполнение
       до Inf или NaN. При затухании обучение может оставаться устойчивым,
       но дальние отсчёты мало влияют на обновление.
    6. Формула (4.10) умножает градиент на положительный общий коэффициент.
       Направление градиента сохраняется, норма ограничивается сверху.
       Для SGD без момента ограничивается длина самого шага, а у Adam
       шаг также зависит от накопленных моментов.
    7. У LSTM есть прямой путь $c_{t-1}\to c_t$ с множителем $f_t$.
       Если считать затворы и кандидата фиксированными,
       $\partial c_t/\partial c_{t-1}=\operatorname{diag}(f_t)$.
       В полной производной возникают дополнительные члены через
       $h_{t-1}$ и зависимости $f_t,i_t,g_t$ от него.
    8. При равных $d_x,d_h$ рекуррентные слои PyTorch содержат
       $d_h(d_x+d_h+2)$ параметров на блок. Соотношение RNN, LSTM, GRU
       равно $1:4:3$ для самих слоёв. Общая выходная проекция уменьшает
       отношение полных моделей.
    9. GRU имеет одно состояние и два затвора. LSTM явно разделяет
       скрытое состояние и память. GRU может быть выгодна при ограничении
       памяти и времени, если одного состояния достаточно для задачи.
    10. Перенос данных при TBPTT возможен между блоками, но градиент
        пересекает только шаги внутри блока. При выборе $K$ имеют значение
        характерный лаг и расположение границ. Даже $K$ чуть больше лага
        может отсечь нужный путь при неудачном положении границы.
    11. Переходы по фиктивному хвосту меняют финальное состояние. Кроме того,
        учёт фиктивных целей в потере или метрике меняет веса вкладов и
        создаёт ошибочный сигнал для обучения. Используем истинные длины
        и маску целевых шагов.
    12. В прогнозе в реальном времени обратный проход может обратиться к
        будущим отсчётам. При офлайн-разметке вся входная запись доступна
        к моменту применения модели, и обратный контекст допустим.
    13. Типичные утечки — статистики по всем данным, окна через границы
        выборок и признаки из будущего. Нормировку оценивают по train,
        окна строят внутри хронологических частей, признаки и модель
        ограничивают данными, доступными к моменту прогноза.
    14. $h_t$ зависит от $h_{t-1}$, поэтому шаги RNN последовательны, хотя
        операции внутри шага и примеры пакета параллелятся. При фиксированных
        размерах слоя её стоимость линейна по $T$. Обычный self-attention
        обрабатывает позиции параллельно, но вычисляет попарные веса
        с затратами $O(T^2d)$.
    """)


if __name__ == "__main__":
    app.run()
