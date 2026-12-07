import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from io import BytesIO
    from os import environ
    from pathlib import Path
    from time import perf_counter

    import marimo as mo
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from torch import Tensor, nn
    from torch.nn import functional as F
    from torchvision.datasets import CIFAR10
    from torchvision.models import ResNet18_Weights, resnet18

    return (
        Axes,
        BytesIO,
        CIFAR10,
        F,
        Figure,
        FigureCanvasAgg,
        Path,
        ResNet18_Weights,
        Tensor,
        environ,
        mo,
        nn,
        perf_counter,
        plt,
        resnet18,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Практическая работа № 3. Свёрточные нейронные сети для классификации изображений

    ## Аудиторные задачи
    """)


@app.cell
def _(BytesIO, Figure, FigureCanvasAgg, mo, plt):
    def display_plot(figure: Figure, description: str) -> mo.Html:
        """Встроить график Matplotlib в вывод marimo через буфер в памяти.

        Args:
            figure: Готовый график.
            description: Текстовое описание изображения.

        Returns:
            Элемент для показа графика в ячейке.
        """
        if plt.isinteractive():
            plt.show()
        with BytesIO() as buffer:
            FigureCanvasAgg(figure).print_png(buffer)
            result: mo.Html = mo.image(buffer.getvalue(), alt=description)
        plt.close(figure)
        return result

    return (display_plot,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 1

    Для CNN из методички с входом $224\times224\times3$ вычислить форму выхода и число
    обучаемых параметров каждого слоя. Посчитать FLOPs прямого прохода одного изображения
    без BatchNorm и активаций.

    Для свёртки и обычного пулинга $H'=\lfloor (H+2p-k)/s\rfloor+1$, аналогично для $W'$.
    Свёртка со смещением имеет $(k^2C_{in}+1)C_{out}$ параметров, BatchNorm — $2C$, полносвязный
    слой — $(n_{in}+1)n_{out}$. Один MAC считаем за 2 FLOPs по подсказке в методичке.
    Для FLOPs складываем MAC трёх свёрток и полносвязного слоя.
    """)


@app.cell
def _():
    input_shape_1: tuple[int, int, int] = (3, 224, 224)
    stages_1: tuple[tuple[int, int, int, int], ...] = (
        (64, 7, 2, 3),
        (128, 3, 1, 1),
        (256, 3, 1, 1),
    )
    max_pools_1: tuple[tuple[int, int, int], ...] = ((3, 2, 1), (2, 2, 0))
    adaptive_size_1: int = 7
    classes_1: int = 1000
    return adaptive_size_1, classes_1, input_shape_1, max_pools_1, stages_1


@app.cell
def _(
    Tensor,
    adaptive_size_1,
    classes_1,
    input_shape_1,
    max_pools_1,
    mo,
    nn,
    stages_1,
    torch,
):
    channels_1: int = input_shape_1[0]
    side_1: int = input_shape_1[1]
    layers_1: list[nn.Module] = []
    rows_1: list[tuple[str, tuple[int, ...], int, int]] = [
        ("Вход", input_shape_1, 0, 0)
    ]
    for _index, (_channels, _kernel, _stride, _padding) in enumerate(stages_1, start=1):
        layers_1.extend(
            (
                nn.Conv2d(channels_1, _channels, _kernel, _stride, _padding),
                nn.BatchNorm2d(_channels),
                nn.ReLU(),
            )
        )
        side_1 = (side_1 + 2 * _padding - _kernel) // _stride + 1
        _shape: tuple[int, ...] = (_channels, side_1, side_1)
        rows_1.extend(
            (
                (
                    f"Conv{_index}",
                    _shape,
                    (_kernel**2 * channels_1 + 1) * _channels,
                    2 * _kernel**2 * channels_1 * _channels * side_1**2,
                ),
                (f"BatchNorm{_index}", _shape, 2 * _channels, 0),
                (f"ReLU{_index}", _shape, 0, 0),
            )
        )
        channels_1 = _channels
        if _index <= len(max_pools_1):
            _pool_kernel, _pool_stride, _pool_pad = max_pools_1[_index - 1]
            layers_1.append(nn.MaxPool2d(_pool_kernel, _pool_stride, _pool_pad))
            side_1 = (side_1 + 2 * _pool_pad - _pool_kernel) // _pool_stride + 1
            rows_1.append((f"MaxPool{_index}", (channels_1, side_1, side_1), 0, 0))

    flattened_1: int = channels_1 * adaptive_size_1**2
    layers_1.extend(
        (
            nn.AdaptiveAvgPool2d((adaptive_size_1, adaptive_size_1)),
            nn.Flatten(),
            nn.Linear(flattened_1, classes_1),
        )
    )
    rows_1.extend(
        (
            ("AdaptiveAvgPool", (channels_1, adaptive_size_1, adaptive_size_1), 0, 0),
            ("Flatten", (flattened_1,), 0, 0),
            (
                "Linear",
                (classes_1,),
                (flattened_1 + 1) * classes_1,
                2 * flattened_1 * classes_1,
            ),
        )
    )
    _x: Tensor = torch.zeros(1, *input_shape_1)
    with torch.no_grad():
        for _layer, (_, _expected, _params, _) in zip(
            layers_1, rows_1[1:], strict=True
        ):
            _x = _layer.eval()(_x)
            assert tuple(_x.shape[1:]) == _expected
            assert (
                sum(p.numel() for p in _layer.parameters() if p.requires_grad)
                == _params
            )

    total_params_1: int = sum(row[2] for row in rows_1)
    total_flops_1: int = sum(row[3] for row in rows_1)
    pool_area_1: int = (side_1 // adaptive_size_1) ** 2
    avg_pool_flops_1: int = flattened_1 * pool_area_1
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "Слой": name,
                        "Размер без batch": " × ".join(map(str, shape)),
                        "Параметры": params,
                        "FLOPs": flops,
                    }
                    for name, shape, params, flops in rows_1
                ],
                page_size=len(rows_1),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            mo.md(
                f"Всего **{total_params_1:,}** обучаемых параметров и **{total_flops_1:,}** FLOPs "
                f"(**{total_flops_1 // 2:,}** MAC). Формы и параметры сверены прямым проходом PyTorch.\n\n"
                f"При учёте усреднения каждый выход AdaptiveAvgPool требует {pool_area_1 - 1} сложений "
                f"и одного деления. Это ещё **{avg_pool_flops_1:,}** FLOPs, всего "
                f"**{total_flops_1 + avg_pool_flops_1:,}**. MaxPool использует операции сравнения."
            ),
        ]
    )
    return total_flops_1, total_params_1


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Задание 2

    Реализовать `ConvBlock` из `Conv2d → BatchNorm2d → ReLU → Dropout2d(0.1)` и построить
    сеть с четырьмя блоками на 32, 64, 128 и 256 каналов. После каждого блока поставить
    `MaxPool2d(2, 2)`. Для входа CIFAR-10 используем ядро 3×3 с padding 1 и шагом 1,
    а после четвёртого пула добавим глобальное усреднение и классификатор на 10 классов.
    """)


@app.cell
def _():
    input_shape_2: tuple[int, int, int] = (3, 32, 32)
    widths_2: tuple[int, ...] = (32, 64, 128, 256)
    kernel_2: int = 3
    stride_2: int = 1
    padding_2: int = 1
    dropout_2: float = 0.1
    pool_size_2: int = 2
    classes_2: int = 10
    return (
        classes_2,
        dropout_2,
        input_shape_2,
        kernel_2,
        padding_2,
        pool_size_2,
        stride_2,
        widths_2,
    )


@app.cell
def _(
    Tensor,
    classes_2,
    dropout_2,
    input_shape_2,
    kernel_2,
    mo,
    nn,
    padding_2,
    pool_size_2,
    stride_2,
    torch,
    widths_2,
):
    class ConvBlock(nn.Sequential):
        """Свёртка, нормализация, ReLU и поканальный dropout из аудиторной задачи 2."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel: int,
            stride: int,
            padding: int,
            dropout: float,
        ) -> None:
            """Собрать блок с заданными каналами, геометрией свёртки и вероятностью dropout.

            Args:
                in_channels: Число каналов на входе.
                out_channels: Число выходных фильтров.
                kernel: Сторона квадратного ядра.
                stride: Шаг свёртки.
                padding: Ширина нулевого дополнения с каждой стороны.
                dropout: Вероятность выключения канала при обучении.
            """
            super().__init__(
                nn.Conv2d(in_channels, out_channels, kernel, stride, padding),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Dropout2d(dropout),
            )

    _layers: list[nn.Module] = []
    for _incoming, _outgoing in zip(
        (input_shape_2[0], *widths_2[:-1]), widths_2, strict=True
    ):
        _layers.extend(
            (
                ConvBlock(
                    _incoming, _outgoing, kernel_2, stride_2, padding_2, dropout_2
                ),
                nn.MaxPool2d(pool_size_2, pool_size_2),
            )
        )
    network_2: nn.Sequential = nn.Sequential(
        *_layers,
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(widths_2[-1], classes_2),
    ).eval()
    _x: Tensor = torch.zeros(2, *input_shape_2)
    _table: list[dict[str, str | int]] = []
    with torch.no_grad():
        for _number, _layer in enumerate(network_2, start=1):
            _x = _layer(_x)
            _table.append(
                {
                    "№": _number,
                    "Слой": type(_layer).__name__,
                    "Размер без batch": " × ".join(map(str, _x.shape[1:])),
                }
            )
    assert tuple(_x.shape) == (2, classes_2)
    mo.ui.table(
        _table,
        page_size=len(_table),
        selection=None,
        show_download=False,
        show_search=False,
    )
    return (network_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Задание 3

    Обучить три CNN на CIFAR-10 с ядрами 3×3, 5×5 и 7×7. Сравнить число параметров,
    тестовую точность и разрыв между обучающей и тестовой точностью. Дополнение $(k-1)/2$
    сохраняет размеры карт признаков и позволяет менять размер ядра при фиксированной архитектуре.

    Во всех CNN сравниваем модели при одинаковом порядке мини-пакетов, числе эпох и
    аугментации. Точность на train и test считаем в режиме `eval` на исходных изображениях,
    чтобы разрыв между ними не зависел от сложности случайной аугментации.
    """)


@app.cell
def _(Path, environ):
    kernels_3: tuple[int, ...] = (3, 5, 7)
    widths_3: tuple[int, ...] = (16, 32, 64)
    epochs_3: int = 5
    seed: int = 7
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    image_size: int = 32
    crop_padding: int = 4
    mean_rgb: tuple[float, ...] = (0.4914, 0.4822, 0.4465)
    std_rgb: tuple[float, ...] = (0.2470, 0.2435, 0.2616)
    data_root: Path = Path(
        environ.get("NSGO_CIFAR10_ROOT", Path.home() / ".cache" / "torchvision")
    )
    return (
        batch_size,
        crop_padding,
        data_root,
        epochs_3,
        image_size,
        kernels_3,
        learning_rate,
        mean_rgb,
        seed,
        std_rgb,
        weight_decay,
        widths_3,
    )


@app.cell
def _(CIFAR10, Tensor, data_root, mo, torch):
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device: torch.device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    _train = CIFAR10(data_root, train=True, download=True)
    _test = CIFAR10(data_root, train=False)
    train_images: Tensor = torch.from_numpy(_train.data).contiguous()
    train_labels: Tensor = torch.tensor(_train.targets, dtype=torch.long)
    test_images: Tensor = torch.from_numpy(_test.data).contiguous()
    test_labels: Tensor = torch.tensor(_test.targets, dtype=torch.long)
    class_names: list[str] = _train.classes
    mo.md(
        f"CIFAR-10 · обучение **{len(train_labels):,}**, тест **{len(test_labels):,}** · устройство **{device}**."
    )
    return class_names, device, test_images, test_labels, train_images, train_labels


@app.cell
def _(
    F,
    Tensor,
    batch_size,
    crop_padding,
    device,
    image_size,
    learning_rate,
    mean_rgb,
    nn,
    perf_counter,
    std_rgb,
    torch,
    weight_decay,
):
    mean: Tensor = torch.tensor(mean_rgb, device=device).view(1, 3, 1, 1)
    std: Tensor = torch.tensor(std_rgb, device=device).view(1, 3, 1, 1)

    def prepare_images(images: Tensor) -> Tensor:
        """Перевести изображения NHWC uint8 в нормированные тензоры NCHW на устройстве обучения.

        Args:
            images: Пакет исходных или аугментированных изображений CIFAR-10.

        Returns:
            Тензор с поканальной нормализацией из примера 1 методички.
        """
        pixels: Tensor = (
            images.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255
        )
        return (pixels - mean) / std

    def build_cnn(
        widths: tuple[int, ...],
        kernel: int,
        padding: int | str,
        classes: int,
        separable: type[nn.Module] | None = None,
    ) -> nn.Sequential:
        """Собрать CNN по примеру 1 методички с двумя пулингами и глобальным усреднением.

        Args:
            widths: Число выходных каналов свёрточных слоёв.
            kernel: Сторона ядра при обычной свёртке.
            padding: Ширина дополнения или режим same при обычной свёртке.
            classes: Число выходных классов.
            separable: Класс разделимой свёртки 3×3 с padding 1, если она нужна.

        Returns:
            Сеть, возвращающая логиты классов.
        """
        layers: list[nn.Module] = []
        for index, (incoming, outgoing) in enumerate(
            zip((3, *widths[:-1]), widths, strict=True)
        ):
            convolution: nn.Module = (
                nn.Conv2d(
                    incoming,
                    outgoing,
                    kernel,
                    padding="same" if padding == "same" else int(padding),
                )
                if separable is None
                else separable(incoming, outgoing)
            )
            layers.extend((convolution, nn.BatchNorm2d(outgoing), nn.ReLU()))
            if index < len(widths) - 1:
                layers.append(nn.MaxPool2d(2, 2))
        layers.extend(
            (nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(widths[-1], classes))
        )
        return nn.Sequential(*layers)

    def fit_cnn(
        model: nn.Module,
        train: tuple[Tensor, Tensor],
        test: tuple[Tensor, Tensor],
        epochs: int,
        seed: int,
    ) -> tuple[float, float, float]:
        """Обучить CNN по схеме примера 1 методички и измерить итоговое качество.

        Args:
            model: Сеть со свежими начальными весами.
            train: RGB изображения NHWC и метки обучения.
            test: RGB изображения NHWC и тестовые метки.
            epochs: Число эпох Adam.
            seed: Зерно перемешивания и аугментаций.

        Returns:
            Точность train и test в процентах и среднее время обучающей эпохи в секундах.
        """
        images, labels = train
        model.to(device=device, memory_format=torch.channels_last)
        optimizer: torch.optim.Adam = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        generator: torch.Generator = torch.Generator().manual_seed(seed)
        positions: Tensor = torch.arange(image_size)
        padded: Tensor = F.pad(
            images, (0, 0, crop_padding, crop_padding, crop_padding, crop_padding)
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if device.type == "mps":
            torch.mps.synchronize()
        start: float = perf_counter()
        model.train()
        for _ in range(epochs):
            order: Tensor = torch.randperm(len(labels), generator=generator)
            for ids in order.split(batch_size):
                size: int = len(ids)
                offsets: Tensor = torch.randint(
                    0, 2 * crop_padding + 1, (2, size, 1), generator=generator
                )
                flip: Tensor = torch.rand((size, 1), generator=generator) < 0.5
                rows: Tensor = offsets[0] + positions
                cols: Tensor = offsets[1] + torch.where(
                    flip, positions.flip(0), positions
                )
                crops: Tensor = padded[
                    ids[:, None, None], rows[:, :, None], cols[:, None, :]
                ]
                target: Tensor = labels[ids].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits: Tensor = model(prepare_images(crops))
                loss: Tensor = F.cross_entropy(logits, target)
                loss.backward()
                optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if device.type == "mps":
            torch.mps.synchronize()
        epoch_seconds: float = (perf_counter() - start) / epochs

        model.eval()
        accuracies: list[float] = []
        with torch.no_grad():
            for eval_images, eval_labels in (train, test):
                correct: Tensor = torch.zeros((), dtype=torch.long, device=device)
                for inputs, targets in zip(
                    eval_images.split(batch_size),
                    eval_labels.split(batch_size),
                    strict=True,
                ):
                    predicted: Tensor = model(prepare_images(inputs)).argmax(dim=1)
                    correct += (predicted == targets.to(device)).sum()
                accuracies.append(100 * int(correct.item()) / len(eval_labels))
        return accuracies[0], accuracies[1], epoch_seconds

    return build_cnn, fit_cnn, prepare_images


@app.cell
def _(
    Axes,
    Figure,
    display_plot,
    build_cnn,
    class_names,
    epochs_3,
    fit_cnn,
    kernels_3,
    mo,
    nn,
    plt,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
    widths_3,
):
    kernel_results: list[tuple[int, int, float, float]] = []
    for _kernel in kernels_3:
        torch.manual_seed(seed)
        _model: nn.Sequential = build_cnn(
            widths_3, _kernel, _kernel // 2, len(class_names)
        )
        _train_acc, _test_acc, _ = fit_cnn(
            _model,
            (train_images, train_labels),
            (test_images, test_labels),
            epochs_3,
            seed,
        )
        kernel_results.append(
            (
                _kernel,
                sum(p.numel() for p in _model.parameters()),
                _train_acc,
                _test_acc,
            )
        )

    _fig: Figure
    _ax: Axes
    _fig, _ax = plt.subplots(figsize=(6.3, 3.4), layout="constrained")
    _ax.plot(
        [row[1] for row in kernel_results], [row[3] for row in kernel_results], "o-"
    )
    for _kernel, _params, _, _test_acc in kernel_results:
        _ax.annotate(
            f"{_kernel}×{_kernel}",
            (_params, _test_acc),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )
    _ax.set(
        title="Размер ядра и Test Accuracy",
        xlabel="Обучаемые параметры",
        ylabel="Test Accuracy, %",
    )
    _ax.margins(y=0.25)
    _ax.grid(alpha=0.25)
    _rows: list[dict[str, str | int]] = [
        {
            "Ядро": f"{kernel}×{kernel}",
            "Параметры": params,
            "Train, %": f"{train:.2f}",
            "Test, %": f"{test:.2f}",
            "Train − test, п. п.": f"{train - test:+.2f}",
        }
        for kernel, params, train, test in kernel_results
    ]
    _best = max(kernel_results, key=lambda row: row[3])
    _smallest, _largest = kernel_results[0], kernel_results[-1]
    mo.vstack(
        [
            mo.ui.table(
                _rows,
                page_size=len(_rows),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            display_plot(_fig, "Тестовая точность по числу параметров"),
            mo.md(
                f"За {epochs_3} эпох наибольшая тестовая точность у ядра **{_best[0]}×{_best[0]}**. "
                f"Переход от {_smallest[0]}×{_smallest[0]} к {_largest[0]}×{_largest[0]} увеличивает число параметров "
                f"в **{_largest[1] / _smallest[1]:.2f} раза**. Изменение тестовой точности составляет "
                f"**{_largest[3] - _smallest[3]:+.2f} п. п.**, изменение разрыва train–test — "
                f"**{(_largest[2] - _largest[3]) - (_smallest[2] - _smallest[3]):+.2f} п. п.**. "
                "Большое положительное значение разрыва указывает на переобучение в этом режиме. "
                "При одинаковом бюджете эпох на точность влияют и ёмкость сети, и скорость оптимизации."
            ),
        ]
    )
    return (kernel_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 4

    Для сети из задания 2 вычислить и изобразить теоретическое рецептивное поле каждого
    слоя. По формуле из методички $r_0=j_0=1$, $r_l=r_{l-1}+(k_l-1)j_{l-1}$,
    $j_l=j_{l-1}s_l$, где $j_l$ — шаг между соседними выходными позициями в пикселях входа.
    Для BatchNorm в режиме `eval`, ReLU и Dropout2d пространственное поле не увеличивается.
    У глобального усреднения ядро охватывает всю входную карту 2×2.
    """)


@app.cell
def _(Axes, Figure, display_plot, input_shape_2, mo, network_2, nn, plt):
    _field: int = 1
    _jump: int = 1
    _side: int = input_shape_2[1]
    rf_rows: list[tuple[str, int, int, int]] = [("Вход", _side, _jump, _field)]
    _block: int = 0
    for _module in network_2:
        _parts: list[nn.Module] = (
            list(_module) if isinstance(_module, nn.Sequential) else [_module]
        )
        if isinstance(_module, nn.Sequential):
            _block += 1
        for _layer in _parts:
            _name: str = type(_layer).__name__
            if isinstance(_layer, nn.Conv2d):
                _k, _s, _p = _layer.kernel_size[0], _layer.stride[0], _layer.padding[0]
            elif isinstance(_layer, nn.MaxPool2d):
                assert (
                    isinstance(_layer.kernel_size, int)
                    and isinstance(_layer.stride, int)
                    and isinstance(_layer.padding, int)
                )
                _k, _s, _p = _layer.kernel_size, _layer.stride, _layer.padding
            elif isinstance(_layer, nn.AdaptiveAvgPool2d):
                _k, _s, _p = _side, 1, 0
            else:
                _k, _s, _p = 1, 1, 0
            _field += (_k - 1) * _jump
            _jump *= _s
            _side = (_side + 2 * _p - _k) // _s + 1
            if isinstance(_module, (nn.Sequential, nn.MaxPool2d)):
                _name = f"{_name} {_block}"
            rf_rows.append((_name, _side, _jump, _field))

    _positions: list[int] = [
        i for i, row in enumerate(rf_rows) if i == 0 or row[3] != rf_rows[i - 1][3]
    ]
    _fig: Figure
    _ax: Axes
    _fig, _ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    _ax.step(range(len(rf_rows)), [row[3] for row in rf_rows], where="post")
    _ax.scatter(_positions, [rf_rows[i][3] for i in _positions], s=18)
    _ax.set_xticks(
        _positions, [rf_rows[i][0] for i in _positions], rotation=30, ha="right"
    )
    _ax.set(
        title="Рост рецептивного поля",
        xlabel="Слой",
        ylabel="Сторона поля, пиксели входа",
    )
    _ax.grid(axis="y", alpha=0.25)
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "Слой": name,
                        "Сторона карты": side
                        if name not in ("Flatten", "Linear")
                        else "—",
                        "Шаг j": jump if side > 1 else "—",
                        "Поле r": field,
                    }
                    for name, side, jump, field in rf_rows
                ],
                page_size=len(rf_rows),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            display_plot(_fig, "Рецептивное поле по слоям"),
            mo.md(
                f"После четвёртого MaxPool поле имеет сторону **{rf_rows[-4][3]}**, после глобального усреднения — **{_field}**. "
                "Поле может выходить за границы изображения из-за нулевого дополнения. Реальные входные пиксели лежат в пределах 32×32."
            ),
        ]
    )
    return (rf_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Задание 5

    Обучить на CIFAR-10 две сети с общим свёрточным основанием и выходом 512×8×8. В первой
    применить Flatten и `Linear(512×8×8, 10)`, во второй — Global Average Pooling,
    Flatten и `Linear(512, 10)`. Сравнить параметры, среднее время обучающей эпохи,
    тестовую точность и разрыв train–test.
    """)


@app.cell
def _():
    widths_5: tuple[int, int, int] = (16, 32, 64)
    output_channels_5: int = 512
    output_side_5: int = 8
    epochs_5: int = 5
    return epochs_5, output_channels_5, output_side_5, widths_5


@app.cell
def _(
    Tensor,
    build_cnn,
    class_names,
    epochs_5,
    fit_cnn,
    mo,
    nn,
    output_channels_5,
    output_side_5,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
    widths_5,
):
    heads_5: list[tuple[str, int, int, float, float, float]] = []
    for _head_name in ("Flatten", "GAP"):
        torch.manual_seed(seed)
        _base: nn.Sequential = build_cnn(widths_5, 3, 1, len(class_names))[:-3]
        _features: nn.Sequential = nn.Sequential(
            _base,
            nn.Conv2d(widths_5[-1], output_channels_5, 1),
            nn.BatchNorm2d(output_channels_5),
            nn.ReLU(),
        )
        with torch.no_grad():
            _sample: Tensor = _features.eval()(torch.zeros(1, 3, 32, 32))
        assert tuple(_sample.shape[1:]) == (
            output_channels_5,
            output_side_5,
            output_side_5,
        )

        _head: nn.Sequential = (
            nn.Sequential(
                nn.Flatten(),
                nn.Linear(output_channels_5 * output_side_5**2, len(class_names)),
            )
            if _head_name == "Flatten"
            else nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(output_channels_5, len(class_names)),
            )
        )
        _model: nn.Sequential = nn.Sequential(_features, _head)
        _train, _test, _seconds = fit_cnn(
            _model,
            (train_images, train_labels),
            (test_images, test_labels),
            epochs_5,
            seed,
        )
        heads_5.append(
            (
                _head_name,
                sum(p.numel() for p in _model.parameters()),
                sum(p.numel() for p in _head.parameters()),
                _train,
                _test,
                _seconds,
            )
        )
    _flat, _gap = heads_5
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "Голова": name,
                        "Параметры всего": params,
                        "Параметры головы": head,
                        "Секунд на эпоху": f"{seconds:.2f}",
                        "Train, %": f"{train:.2f}",
                        "Test, %": f"{test:.2f}",
                        "Train − test, п. п.": f"{train - test:+.2f}",
                    }
                    for name, params, head, train, test, seconds in heads_5
                ],
                page_size=len(heads_5),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            mo.md(
                f"GAP заменяет 64 пространственных значения каждого канала их средним. "
                f"Это уменьшает число параметров классификатора с **{_flat[2]:,}** до **{_gap[2]:,}**. "
                f"После {epochs_5} эпох изменение тестовой точности при переходе к GAP составляет "
                f"**{_gap[4] - _flat[4]:+.2f} п. п.**, а изменение разрыва train–test — "
                f"**{(_gap[3] - _gap[4]) - (_flat[3] - _flat[4]):+.2f} п. п.**. "
                "Время зависит также от свёрточной части, которая одинакова в двух сетях."
            ),
        ]
    )
    return (heads_5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Задание 6

    Загрузить `resnet18(weights=ResNet18_Weights.DEFAULT)`, заменить `fc` на `Linear(512, 10)`
    и обучить только этот слой 10 эпох. Сравнить с `SimpleCNN` из демонстрационного примера 1,
    где три свёртки обучаются с нуля в течение 20 эпох. Аудиторное задание 1 задаёт сеть для
    аналитического расчёта на входе 224×224 с 1000 выходами, поэтому базовую модель берём из примера 1.

    ResNet обрабатывает изображения штатными преобразованиями весов ImageNet. Свёрточное
    основание заморожено и работает в режиме `eval`. Для детерминированных входов его выходы
    вычисляем один раз. Обучение `fc` на этих признаках даёт те же градиенты по `fc`, что и
    повторный прямой проход через замороженное основание.
    """)


@app.cell
def _():
    baseline_widths: tuple[int, ...] = (32, 64, 128)
    baseline_kernel: int = 3
    baseline_padding: int = 1
    baseline_epochs: int = 20
    transfer_epochs: int = 10
    transfer_feature_batch: int = 96
    transfer_in_features: int = 512
    return (
        baseline_epochs,
        baseline_kernel,
        baseline_padding,
        baseline_widths,
        transfer_epochs,
        transfer_feature_batch,
        transfer_in_features,
    )


@app.cell
def _(
    baseline_epochs,
    baseline_kernel,
    baseline_padding,
    baseline_widths,
    build_cnn,
    class_names,
    fit_cnn,
    nn,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
):
    torch.manual_seed(seed)
    baseline: nn.Sequential = build_cnn(
        baseline_widths, baseline_kernel, baseline_padding, len(class_names)
    )
    baseline_scores: tuple[float, float, float] = fit_cnn(
        baseline,
        (train_images, train_labels),
        (test_images, test_labels),
        baseline_epochs,
        seed,
    )
    return baseline, baseline_scores


@app.cell
def _(
    F,
    ResNet18_Weights,
    Tensor,
    batch_size,
    class_names,
    device,
    learning_rate,
    nn,
    resnet18,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
    transfer_epochs,
    transfer_feature_batch,
    transfer_in_features,
    weight_decay,
):
    _weights: ResNet18_Weights = ResNet18_Weights.DEFAULT
    _resnet = resnet18(weights=_weights)
    _resnet.requires_grad_(False)
    torch.manual_seed(seed)
    _head: nn.Linear = nn.Linear(transfer_in_features, len(class_names))
    _resnet.fc = _head
    _resnet.to(device=device, memory_format=torch.channels_last).eval()
    _extractor: nn.Sequential = nn.Sequential(
        *list(_resnet.children())[:-1], nn.Flatten()
    )
    assert sum(p.numel() for p in _resnet.parameters() if p.requires_grad) == (
        transfer_in_features + 1
    ) * len(class_names)
    _preprocess: nn.Module = _weights.transforms()
    _features: list[Tensor] = []
    with torch.no_grad():
        for _images in (train_images, test_images):
            _batches: list[Tensor] = []
            for _inputs in _images.split(transfer_feature_batch):
                _pixels: Tensor = _preprocess(_inputs.permute(0, 3, 1, 2))
                _batches.append(
                    _extractor(
                        _pixels.to(device=device, memory_format=torch.channels_last)
                    ).cpu()
                )
            _features.append(torch.cat(_batches).to(device))
    _train_features, _test_features = _features
    assert _train_features.shape == (len(train_labels), transfer_in_features)
    assert _test_features.shape == (len(test_labels), transfer_in_features)

    _generator: torch.Generator = torch.Generator().manual_seed(seed)
    _optimizer: torch.optim.Adam = torch.optim.Adam(
        _head.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    _labels: Tensor = train_labels.to(device)
    _head.train()
    for _epoch in range(transfer_epochs):
        for _ids in torch.randperm(len(_labels), generator=_generator).split(
            batch_size
        ):
            _ids = _ids.to(device)
            _optimizer.zero_grad(set_to_none=True)
            _loss: Tensor = F.cross_entropy(_head(_train_features[_ids]), _labels[_ids])
            _loss.backward()
            _optimizer.step()
    _head.eval()
    with torch.no_grad():
        transfer_train: float = 100 * float(
            (_head(_train_features).argmax(1) == _labels).float().mean().item()
        )
        transfer_test: float = 100 * float(
            (_head(_test_features).argmax(1) == test_labels.to(device))
            .float()
            .mean()
            .item()
        )
    transfer_parameters: int = sum(
        p.numel() for p in _resnet.parameters() if p.requires_grad
    )
    return transfer_parameters, transfer_test, transfer_train


@app.cell
def _(
    baseline,
    baseline_epochs,
    baseline_scores,
    mo,
    transfer_epochs,
    transfer_parameters,
    transfer_test,
    transfer_train,
):
    _train, _test, _ = baseline_scores
    _baseline_parameters: int = sum(
        p.numel() for p in baseline.parameters() if p.requires_grad
    )
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "Модель": "SimpleCNN с нуля",
                        "Эпохи": baseline_epochs,
                        "Обучаемые параметры": _baseline_parameters,
                        "Train, %": f"{_train:.2f}",
                        "Test, %": f"{_test:.2f}",
                    },
                    {
                        "Модель": "ResNet-18, только fc",
                        "Эпохи": transfer_epochs,
                        "Обучаемые параметры": transfer_parameters,
                        "Train, %": f"{transfer_train:.2f}",
                        "Test, %": f"{transfer_test:.2f}",
                    },
                ],
                page_size=2,
                selection=None,
                show_download=False,
                show_search=False,
            ),
            mo.md(
                f"Разница ResNet-18 − SimpleCNN на тесте составляет **{transfer_test - _test:+.2f} п. п.**. "
                "Результат сравнивает два способа решения задачи. На него одновременно влияют предобучение, "
                "архитектура и преобразования входов."
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Домашние задачи

    Выполнены задачи 3, 4 и 6 из раздела для домашнего решения.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Задание 3

    Обучить на CIFAR-10 одну архитектуру с padding 0, `same` и 1. Сравнить параметры,
    время и тестовую точность. Показать карты признаков одного тестового изображения.
    Свёртки выполняются с шагом 1 и ядром 3×3. `same` дополняет вход одним нулём по каждой
    границе, поэтому математически совпадает с padding 1. При padding 0 карта теряет
    по два пикселя по высоте и ширине в каждой свёртке. GAP сохраняет размер классификатора.
    """)


@app.cell
def _():
    paddings_hw3: tuple[tuple[str, int | str], ...] = (
        ("0 (valid)", 0),
        ("same", "same"),
        ("1", 1),
    )
    widths_hw3: tuple[int, ...] = (16, 32, 64)
    kernel_hw3: int = 3
    epochs_hw3: int = 5
    example_hw3: int = 0
    channel_hw3: int = 0
    return channel_hw3, epochs_hw3, example_hw3, kernel_hw3, paddings_hw3, widths_hw3


@app.cell
def _(
    Figure,
    display_plot,
    Tensor,
    build_cnn,
    channel_hw3,
    class_names,
    epochs_hw3,
    example_hw3,
    fit_cnn,
    kernel_hw3,
    mo,
    nn,
    paddings_hw3,
    plt,
    prepare_images,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
    widths_hw3,
):
    padding_scores: list[tuple[str, int, float, float]] = []
    _all_maps: list[list[Tensor]] = []
    for _name, _padding in paddings_hw3:
        torch.manual_seed(seed)
        _model: nn.Sequential = build_cnn(
            widths_hw3, kernel_hw3, _padding, len(class_names)
        )
        _, _test, _seconds = fit_cnn(
            _model,
            (train_images, train_labels),
            (test_images, test_labels),
            epochs_hw3,
            seed,
        )
        padding_scores.append(
            (_name, sum(p.numel() for p in _model.parameters()), _test, _seconds)
        )
        _maps: list[Tensor] = []
        with torch.no_grad():
            _x: Tensor = prepare_images(test_images[example_hw3 : example_hw3 + 1])
            for _layer in _model:
                _x = _layer(_x)
                if isinstance(_layer, nn.ReLU):
                    _maps.append(_x[0, channel_hw3].cpu())
        _all_maps.append(_maps)

    _fig: Figure
    _fig, _axes = plt.subplots(
        len(widths_hw3),
        len(paddings_hw3),
        squeeze=False,
        figsize=(7.1, 7.4),
        layout="constrained",
    )
    _label: str = class_names[int(test_labels[example_hw3].item())]
    _fig.suptitle(
        f"Карты признаков после ReLU · канал {channel_hw3} · CIFAR-10 #{example_hw3} ({_label})"
    )
    for _row, _stage_maps in enumerate(zip(*_all_maps, strict=True)):
        _max: float = max(float(feature.max().item()) for feature in _stage_maps)
        for _col, _feature in enumerate(_stage_maps):
            _ax = _axes[_row, _col]
            _ax.imshow(_feature.numpy(), cmap="viridis", vmin=0, vmax=max(_max, 1e-8))
            _ax.set_title(
                f"{paddings_hw3[_col][0]} · слой {_row + 1} · {_feature.shape[0]}×{_feature.shape[1]}",
                fontsize=9,
            )
            _ax.set_axis_off()

    _same_delta: float = max(
        float((left - right).abs().max().item())
        for left, right in zip(_all_maps[1], _all_maps[2], strict=True)
    )
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "Padding": name,
                        "Параметры": params,
                        "Секунд на эпоху": f"{seconds:.2f}",
                        "Test, %": f"{test:.2f}",
                    }
                    for name, params, test, seconds in padding_scores
                ],
                page_size=len(padding_scores),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            display_plot(_fig, "Карты признаков для трёх вариантов padding"),
            mo.md(
                f"На каждом слое карты показаны в общей цветовой шкале. Максимальное расхождение "
                f"показанных активаций между `same` и `1` равно **{_same_delta:.3g}**. "
                f"У `valid` итоговая карта имеет сторону **{_all_maps[0][-1].shape[-1]}**, "
                f"у `same` — **{_all_maps[1][-1].shape[-1]}**. При одинаковом числе параметров "
                "`valid` обрабатывает меньше пространственных позиций. Время также зависит от реализации операции на устройстве."
            ),
        ]
    )
    return (padding_scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 4

    Реализовать `DepthwiseSeparableConv` и сравнить со свёрткой 3×3 на преобразовании
    $64\times64\times128 \to 64\times64\times256$. Обучить на CIFAR-10 две CNN, отличающиеся
    только заменой обычных свёрток на depthwise + pointwise, и сравнить их точность.

    По формулам раздела о свёртках в методичке обычная свёртка имеет $k^2C_{in}C_{out}$ весов,
    разделимая — $k^2C_{in}+C_{in}C_{out}$, поскольку каждая группа первого слоя видит один
    канал. Считаем смещения обоих слоёв в параметрах и считаем 2 FLOPs на MAC, как в задании 1.
    """)


@app.cell
def _():
    input_channels_hw4: int = 128
    output_channels_hw4: int = 256
    side_hw4: int = 64
    kernel_hw4: int = 3
    return input_channels_hw4, kernel_hw4, output_channels_hw4, side_hw4


@app.cell
def _(
    Tensor, input_channels_hw4, kernel_hw4, mo, nn, output_channels_hw4, side_hw4, torch
):
    class DepthwiseSeparableConv(nn.Sequential):
        """Разделимая свёртка 3×3 с сохранением пространственного размера."""

        def __init__(self, in_channels: int, out_channels: int) -> None:
            """Собрать два слоя по условию домашней задачи 4.

            Args:
                in_channels: Число входных каналов и групп первого слоя.
                out_channels: Число выходных каналов после смешивания свёрткой 1×1.
            """
            super().__init__(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_hw4,
                    padding=kernel_hw4 // 2,
                    groups=in_channels,
                ),
                nn.Conv2d(in_channels, out_channels, 1),
            )

    _usual_weights: int = kernel_hw4**2 * input_channels_hw4 * output_channels_hw4
    _separable_weights: int = (
        kernel_hw4**2 * input_channels_hw4 + input_channels_hw4 * output_channels_hw4
    )
    separable_layer_rows: list[tuple[str, int, int]] = [
        (
            "Обычная 3×3",
            _usual_weights + output_channels_hw4,
            2 * side_hw4**2 * _usual_weights,
        ),
        (
            "Depthwise 3×3 + pointwise 1×1",
            _separable_weights + input_channels_hw4 + output_channels_hw4,
            2 * side_hw4**2 * _separable_weights,
        ),
    ]
    _modules: tuple[nn.Module, ...] = (
        nn.Conv2d(
            input_channels_hw4, output_channels_hw4, kernel_hw4, padding=kernel_hw4 // 2
        ),
        DepthwiseSeparableConv(input_channels_hw4, output_channels_hw4),
    )
    with torch.no_grad():
        _sample: Tensor = torch.zeros(1, input_channels_hw4, side_hw4, side_hw4)
        for _module, (_, _params, _) in zip(
            _modules, separable_layer_rows, strict=True
        ):
            assert _module(_sample).shape == (
                1,
                output_channels_hw4,
                side_hw4,
                side_hw4,
            )
            assert sum(p.numel() for p in _module.parameters()) == _params
    mo.ui.table(
        [
            {"Операция": name, "Параметры": params, "FLOPs": flops}
            for name, params, flops in separable_layer_rows
        ],
        page_size=len(separable_layer_rows),
        selection=None,
        show_download=False,
        show_search=False,
    )
    return DepthwiseSeparableConv, separable_layer_rows


@app.cell
def _(
    DepthwiseSeparableConv,
    baseline,
    baseline_epochs,
    baseline_kernel,
    baseline_padding,
    baseline_scores,
    baseline_widths,
    build_cnn,
    class_names,
    fit_cnn,
    mo,
    nn,
    seed,
    test_images,
    test_labels,
    torch,
    train_images,
    train_labels,
):
    torch.manual_seed(seed)
    _separable: nn.Sequential = build_cnn(
        baseline_widths,
        baseline_kernel,
        baseline_padding,
        len(class_names),
        DepthwiseSeparableConv,
    )
    separable_scores: tuple[float, float, float] = fit_cnn(
        _separable,
        (train_images, train_labels),
        (test_images, test_labels),
        baseline_epochs,
        seed,
    )
    _base_train, _base_test, _base_time = baseline_scores
    _sep_train, _sep_test, _sep_time = separable_scores
    _base_params: int = sum(p.numel() for p in baseline.parameters())
    _sep_params: int = sum(p.numel() for p in _separable.parameters())
    mo.vstack(
        [
            mo.ui.table(
                [
                    {
                        "CNN": name,
                        "Параметры": params,
                        "Train, %": f"{train:.2f}",
                        "Test, %": f"{test:.2f}",
                        "Секунд на эпоху": f"{seconds:.2f}",
                    }
                    for name, params, train, test, seconds in (
                        ("Обычная", _base_params, _base_train, _base_test, _base_time),
                        ("Разделимая", _sep_params, _sep_train, _sep_test, _sep_time),
                    )
                ],
                page_size=2,
                selection=None,
                show_download=False,
                show_search=False,
            ),
            mo.md(
                f"У разделимой CNN в **{_base_params / _sep_params:.2f} раза** меньше параметров. "
                f"При {baseline_epochs} эпохах разность тестовой точности относительно обычной CNN равна "
                f"**{_sep_test - _base_test:+.2f} п. п.**. Отношение FLOPs отдельных слоёв и ускорение обучения "
                "зависят от разных факторов. На время обучения также влияют отдельные вызовы двух свёрток "
                "и производительность групповых операций на выбранном устройстве."
            ),
        ]
    )
    return (separable_scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Задание 6

    Реализовать Grad-CAM и показать на нескольких тестовых изображениях, какие области
    повышают логит предсказанного класса. Используем обученную SimpleCNN из аудиторной задачи 6.

    Для выхода последней свёртки $A^k$ и логита $y^c$ вычисляем веса
    $\alpha_k^c=(HW)^{-1}\sum_{ij}\partial y^c/\partial A^k_{ij}$, затем
    $L^c=\mathrm{ReLU}(\sum_k\alpha_k^c A^k)$ по алгоритму методички.
    Для наложения увеличиваем карту до 32×32 и нормируем её к $[0,1]$.
    """)


@app.cell
def _():
    cam_examples: tuple[int, ...] = (0, 1, 3, 10)
    return (cam_examples,)


@app.cell
def _(
    F,
    Figure,
    display_plot,
    Tensor,
    baseline,
    cam_examples,
    class_names,
    mo,
    nn,
    plt,
    prepare_images,
    test_images,
    test_labels,
    torch,
):
    _ids: Tensor = torch.tensor(cam_examples, dtype=torch.long)
    _raw: Tensor = test_images[_ids]
    _last_conv: int = max(
        i for i, layer in enumerate(baseline) if isinstance(layer, nn.Conv2d)
    )
    baseline.eval()
    _features: Tensor = baseline[: _last_conv + 1](prepare_images(_raw))
    _logits: Tensor = baseline[_last_conv + 1 :](_features)
    _predicted: Tensor = _logits.argmax(dim=1)
    _target_logit: Tensor = _logits.gather(1, _predicted[:, None]).sum()
    (_gradient,) = torch.autograd.grad(_target_logit, _features)
    _weights: Tensor = _gradient.mean(dim=(2, 3), keepdim=True)
    _low: Tensor = (_weights * _features.detach()).sum(dim=1, keepdim=True).relu()
    cam_maps: Tensor = F.interpolate(
        _low, size=tuple(_raw.shape[1:3]), mode="bilinear", align_corners=False
    ).cpu()
    _min: Tensor = cam_maps.amin(dim=(2, 3), keepdim=True)
    _max: Tensor = cam_maps.amax(dim=(2, 3), keepdim=True)
    cam_maps = (cam_maps - _min) / (_max - _min).clamp_min(1e-12)
    assert bool(torch.isfinite(cam_maps).all().item())
    _certainty: Tensor = _logits.detach().softmax(dim=1).amax(dim=1).cpu()
    _predicted = _predicted.cpu()
    _fig: Figure
    _fig, _axes = plt.subplots(
        2, len(cam_examples), squeeze=False, figsize=(9.4, 4.7), layout="constrained"
    )
    _fig.suptitle("Исходный снимок и Grad-CAM для предсказанного класса")
    _rows: list[dict[str, str | int]] = []
    _side: int = _raw.shape[1]
    _areas: Tensor = (cam_maps > 0.5).float().mean(dim=(1, 2, 3))
    for _i, _sample_id in enumerate(cam_examples):
        _true_name: str = class_names[int(test_labels[_sample_id].item())]
        _pred_name: str = class_names[int(_predicted[_i].item())]
        _original = _raw[_i].numpy()
        _heat: Tensor = cam_maps[_i, 0]
        _axes[0, _i].imshow(_original)
        _axes[0, _i].set_title(f"#{_sample_id} · {_true_name}")
        _axes[1, _i].imshow(_original)
        _axes[1, _i].imshow(
            _heat.numpy(), cmap="inferno", vmin=0, vmax=1, alpha=0.65 * _heat.numpy()
        )
        _axes[1, _i].set_title(f"{_pred_name} · {float(_certainty[_i]):.0%}")
        _axes[0, _i].set_axis_off()
        _axes[1, _i].set_axis_off()
        _peak_y, _peak_x = divmod(int(_heat.argmax().item()), _side)
        _rows.append(
            {
                "Кадр": _sample_id,
                "Истинный класс": _true_name,
                "Предсказание": _pred_name,
                "Пик (x, y), px": f"({_peak_x}, {_peak_y})"
                if float(_heat.max().item()) > 0
                else "Нет выраженного пика",
                "Область с интенсивностью > 0,5": f"{float(_areas[_i].item()):.1%}",
            }
        )
    _correct: int = int((_predicted == test_labels[_ids]).sum().item())
    _smallest_area: int = int(_areas.argmin().item())
    _largest_area: int = int(_areas.argmax().item())
    mo.vstack(
        [
            display_plot(_fig, "Карты Grad-CAM и исходные изображения"),
            mo.ui.table(
                _rows,
                page_size=len(_rows),
                selection=None,
                show_download=False,
                show_search=False,
            ),
            mo.md(
                f"Среди показанных кадров правильно классифицировано **{_correct} из {len(cam_examples)}**. "
                f"Последняя свёртка даёт карту {_low.shape[-2]}×{_low.shape[-1]}. "
                "Высокая интенсивность отмечает области с положительным вкладом в выбранный логит. "
                f"Область с интенсивностью выше 0,5 занимает от {float(_areas[_smallest_area].item()):.1%} "
                f"кадра #{cam_examples[_smallest_area]} до {float(_areas[_largest_area].item()):.1%} "
                f"кадра #{cam_examples[_largest_area]}. "
                "При неверном предсказании карта относится к ошибочно выбранному классу."
            ),
        ]
    )
    return (cam_maps,)


if __name__ == "__main__":
    app.run()
