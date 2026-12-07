import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import random
    from collections.abc import Callable, Iterable
    from itertools import pairwise
    from math import isfinite
    from os import getenv
    from tempfile import TemporaryDirectory
    from time import perf_counter
    from typing import overload

    import marimo as mo
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from torch import Tensor, nn
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torchvision.datasets import CIFAR100
    from torchvision.datasets.utils import download_and_extract_archive


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Лабораторная работа № 2. Стохастические методы оптимизации

    **НСГО, вариант 7:** функция Леви, начальная точка $(2,2)$;
    CIFAR-100 (подвыборка), свёрточная нейронная сеть.
    Дополнительная задача — сравнение качества обобщения.

    # Задание 1

    Зафиксировать случайность и реализовать SGD, SGD с инерцией, Adam и AdamW.

    Обучение минимизирует эмпирический риск (2.3):
    $L(\theta)=N^{-1}\sum_i\ell(f_\theta(x_i),y_i)$.
    В (2.4) полный градиент заменяется средним по мини-пакету.
    При равномерном выборе объектов эта оценка несмещённая;
    увеличение пакета уменьшает её дисперсию.

    В SGD используются (2.5), а при инерции — (2.6)–(2.7):
    $u_{t+1}=\gamma u_t+g_t$, $\theta_{t+1}=\theta_t-\eta u_{t+1}$.
    При $\gamma=0$ это обычный SGD. Инерция накапливает согласованные
    направления градиента и помогает проходить пологие участки.

    В Adam моменты обновляются по (2.8)–(2.9), корректируются
    по (2.10)–(2.11), затем применяется (2.12):
    $\theta_{t+1}=\theta_t-\eta\widehat m/(\sqrt{\widehat v}+\varepsilon)$.
    AdamW дополнительно умножает прежние веса на $1-\eta\lambda$
    по (2.14) из §1.5. При $\lambda=0$ эта реализация даёт Adam.
    В отличие от $L_2$-штрафа (2.13), затухание не входит в моменты градиента.
    """)


@app.cell
def _():
    seed: int = 42
    momentum: float = 0.9
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    adamw_decay: float = 0.01
    return adamw_decay, betas, epsilon, momentum, seed


@app.cell
def _(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    device: torch.device = torch.device("mps")
    mo.md(
        f"Seed: **{seed}**. Вычисления: **{device}**, одинаковые веса и порядок пакетов во всех сравниваемых прогонах."
    )
    return (device,)


@app.cell
def _():
    class CustomSGD(Optimizer):
        """SGD по (2.5) и Momentum по (2.6)–(2.7); L2 по (2.13)."""

        def __init__(
            self,
            params: Iterable[Tensor],
            lr: float,
            momentum: float = 0.0,
            weight_decay: float = 0.0,
        ) -> None:
            """Принять параметры, шаг, инерцию и коэффициент L2-штрафа."""
            super().__init__(
                params, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
            )

        @overload
        def step(self, closure: None = None) -> None: ...

        @overload
        def step(self, closure: Callable[[], float]) -> float: ...

        @torch.no_grad()
        def step(self, closure: Callable[[], float] | None = None) -> float | None:
            """Обновить веса по (2.5)–(2.7), с L2 по (2.13).

            Args:
                closure: Необязательное вычисление функции потерь.

            Returns:
                Значение closure либо None.
            """
            loss: float | None = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                rate: float = group["lr"]
                gamma: float = group["momentum"]
                decay: float = group["weight_decay"]
                parameters: list[Tensor] = group["params"]
                for parameter in parameters:
                    gradient: Tensor | None = parameter.grad
                    if gradient is None:
                        continue
                    if decay != 0.0:
                        gradient = gradient.add(parameter, alpha=decay)
                    if gamma != 0.0:
                        if "velocity" not in self.state[parameter]:
                            self.state[parameter]["velocity"] = torch.zeros_like(
                                parameter
                            )
                        velocity: Tensor = self.state[parameter]["velocity"]
                        velocity.mul_(gamma).add_(gradient)
                        gradient = velocity
                    parameter.add_(gradient, alpha=-rate)
            return loss

    class CustomAdamW(Optimizer):
        """Adam по (2.8)–(2.12), AdamW по (2.14) из §1.5."""

        def __init__(
            self,
            params: Iterable[Tensor],
            lr: float,
            betas: tuple[float, float],
            eps: float,
            weight_decay: float,
        ) -> None:
            """Принять веса, шаг, коэффициенты моментов, ε и затухание."""
            super().__init__(
                params,
                {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay},
            )

        @overload
        def step(self, closure: None = None) -> None: ...

        @overload
        def step(self, closure: Callable[[], float]) -> float: ...

        @torch.no_grad()
        def step(self, closure: Callable[[], float] | None = None) -> float | None:
            """Выполнить шаг по (2.8)–(2.12) и (2.14) из §1.5.

            Args:
                closure: Необязательное вычисление функции потерь.

            Returns:
                Значение closure либо None. При нулевом затухании получается Adam.
            """
            loss: float | None = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                rate: float = group["lr"]
                beta1: float = group["betas"][0]
                beta2: float = group["betas"][1]
                eps: float = group["eps"]
                decay: float = group["weight_decay"]
                parameters: list[Tensor] = group["params"]
                for parameter in parameters:
                    gradient: Tensor | None = parameter.grad
                    if gradient is None:
                        continue
                    if not self.state[parameter]:
                        self.state[parameter]["step"] = 0
                        self.state[parameter]["first"] = torch.zeros_like(parameter)
                        self.state[parameter]["second"] = torch.zeros_like(parameter)
                    self.state[parameter]["step"] += 1
                    step: int = self.state[parameter]["step"]
                    first: Tensor = self.state[parameter]["first"]
                    second: Tensor = self.state[parameter]["second"]
                    first.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                    second.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                    corrected_first: Tensor = first / (1.0 - beta1**step)
                    corrected_second: Tensor = second / (1.0 - beta2**step)
                    parameter.mul_(1.0 - rate * decay)
                    parameter.addcdiv_(
                        corrected_first, corrected_second.sqrt().add_(eps), value=-rate
                    )
            return loss

    return CustomAdamW, CustomSGD


@app.cell
def _(
    CustomAdamW,
    CustomSGD,
    adamw_decay: float,
    betas: tuple[float, float],
    epsilon: float,
    momentum: float,
):
    def make_optimizer(
        name: str, parameters: Iterable[Tensor], rate: float
    ) -> Optimizer:
        """Создать один из четырёх ручных оптимизаторов задания 1.

        Args:
            name: SGD, Momentum, Adam или AdamW.
            parameters: Обучаемые тензоры.
            rate: Скорость обучения.

        Returns:
            Оптимизатор с выбранной схемой обновления.
        """
        if name in ("SGD", "Momentum"):
            return CustomSGD(parameters, rate, momentum if name == "Momentum" else 0.0)
        if name in ("Adam", "AdamW"):
            return CustomAdamW(
                parameters,
                rate,
                betas,
                epsilon,
                adamw_decay if name == "AdamW" else 0.0,
            )
        raise ValueError(f"Неизвестный оптимизатор: {name}")

    return (make_optimizer,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Поправка на смещение Adam.** При постоянном градиенте
    $m_t=(1-\beta_1^t)g$, $v_t=(1-\beta_2^t)g^2$.
    Без коррекции множитель шага составляет
    $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ (без учёта малого $\varepsilon$).
    При стандартных коэффициентах на первом шаге это **3.162**.
    Поэтому утверждение упражнения §1.4 об обязательно меньшем шаге
    некорректно: отношение двух смещённых моментов может быть больше единицы.

    # Задание 2

    Сравнить траектории четырёх методов на функции Леви (§5.1, пункт 7)
    со стартом $(2,2)$, показать линии уровня и конечные значения:

    $$f(x,y)=\sin^2(3\pi x)+(x-1)^2(1+\sin^2(3\pi y))
    +(y-1)^2(1+\sin^2(2\pi y)).$$

    Все слагаемые неотрицательны, глобальный минимум $f(1,1)=0$.
    Для этого опыта вычисляем точный градиент без искусственного шума.

    Для каждого метода используем косинусный планировщик `CosineAnnealingLR`
    без перезапусков. Он уменьшает скорость обучения по правилу

    $$\eta_t=\eta_{\min}+\frac{\eta_0-\eta_{\min}}{2}
    \left(1+\cos\frac{\pi t}{T}\right),\qquad 0\le t\le T.$$

    Здесь $T=300$, $\eta_{\min}=0.01\eta_0$. После каждого обновления весов
    вызывается `scheduler.step()`, задающий скорость следующего обновления.
    В таблице показаны начальная скорость и её значение после всех шагов.

    Малые начальные скорости из предыдущего опыта удерживали методы около
    локального минимума с $f\approx1.98$. Поэтому начальные скорости подобраны
    отдельно для каждого метода по пробным запускам этой функции: сначала
    допускаются крупные перемещения, затем косинусное уменьшение уточняет точку.
    Это сравнение при индивидуально настроенных шагах, а не гарантия глобальной
    сходимости планировщика. Слишком большой шаг может вызвать расходимость.

    Проверяем близость к известному глобальному минимуму по двум условиям:
    $f(x,y)\le10^{-4}$ и $\|(x,y)-(1,1)\|_2\le10^{-2}$.
    """)


@app.cell
def _():
    start_2d: tuple[float, float] = (2.0, 2.0)
    steps_2d: int = 300
    min_rate_ratio_2d: float = 0.01
    minimum_2d: tuple[float, float] = (1.0, 1.0)
    function_tolerance_2d: float = 1e-4
    point_tolerance_2d: float = 1e-2
    rates_2d: dict[str, float] = {
        "SGD": 0.03,
        "Momentum": 0.02425,
        "Adam": 0.375,
        "AdamW": 0.35,
    }
    contour_bounds: tuple[float, float] = (-0.85, 2.45)
    zoom_bounds: tuple[float, float] = (0.98, 1.02)
    contour_points: int = 250
    return (
        contour_bounds,
        contour_points,
        function_tolerance_2d,
        min_rate_ratio_2d,
        minimum_2d,
        point_tolerance_2d,
        rates_2d,
        start_2d,
        steps_2d,
        zoom_bounds,
    )


@app.function
def levy(x: Tensor, y: Tensor) -> Tensor:
    """Вычислить функцию Леви из §5.1, пункт 7, без номера формулы.

    Args:
        x: Первая координата либо сетка.
        y: Вторая координата либо совместимая сетка.

    Returns:
        Значения функции с сохранением графа автодифференцирования.
    """
    return (
        torch.sin(3 * torch.pi * x).square()
        + (x - 1).square() * (1 + torch.sin(3 * torch.pi * y).square())
        + (y - 1).square() * (1 + torch.sin(2 * torch.pi * y).square())
    )


@app.cell
def optimize_levy(
    function_tolerance_2d: float,
    make_optimizer,
    min_rate_ratio_2d: float,
    minimum_2d: tuple[float, float],
    point_tolerance_2d: float,
    rates_2d: dict[str, float],
    start_2d: tuple[float, float],
    steps_2d: int,
):
    trajectories: dict[str, Tensor] = {}
    losses_2d: dict[str, list[float]] = {}
    results_2d: list[dict[str, str | float]] = []
    _minimum: Tensor = torch.tensor(minimum_2d, dtype=torch.float64)
    for _name, _rate in rates_2d.items():
        _point: Tensor = torch.tensor(start_2d, dtype=torch.float64, requires_grad=True)
        _optimizer: Optimizer = make_optimizer(_name, [_point], _rate)
        _scheduler: CosineAnnealingLR = CosineAnnealingLR(
            _optimizer, T_max=steps_2d, eta_min=_rate * min_rate_ratio_2d
        )
        _points: list[Tensor] = [_point.detach().clone()]
        _losses: list[float] = [float(levy(_point[0], _point[1]).item())]
        for _step in range(steps_2d):
            _optimizer.zero_grad()
            _loss: Tensor = levy(_point[0], _point[1])
            _loss.backward()
            _optimizer.step()
            _scheduler.step()
            _points.append(_point.detach().clone())
            _losses.append(float(levy(_point[0], _point[1]).item()))
        _gradient: Tensor = torch.autograd.grad(levy(_point[0], _point[1]), _point)[0]
        _distance: float = float(
            torch.linalg.vector_norm(_point.detach() - _minimum).item()
        )
        _converged: bool = (
            _losses[-1] <= function_tolerance_2d and _distance <= point_tolerance_2d
        )
        trajectories[_name] = torch.stack(_points)
        losses_2d[_name] = _losses
        results_2d.append(
            {
                "Метод": _name,
                "η начальное": _rate,
                "η в конце": float(_scheduler.get_last_lr()[0]),
                "x": float(_point[0].item()),
                "y": float(_point[1].item()),
                "f после последнего шага": _losses[-1],
                "Норма градиента": float(torch.linalg.vector_norm(_gradient).item()),
                "Расстояние до (1, 1)": _distance,
                "Глобальный минимум с заданной точностью": "Да"
                if _converged
                else "Нет",
                "Шагов с ростом f": sum(
                    after > before + 1e-10 for before, after in pairwise(_losses)
                ),
            }
        )
    mo.ui.table(results_2d, pagination=False)
    return losses_2d, results_2d, trajectories


@app.cell
def plot_levy(
    contour_bounds: tuple[float, float],
    contour_points: int,
    losses_2d: dict[str, list[float]],
    start_2d: tuple[float, float],
    trajectories: dict[str, Tensor],
    zoom_bounds: tuple[float, float],
):
    _grid: Tensor = torch.linspace(*contour_bounds, contour_points, dtype=torch.float64)
    _local: Tensor = torch.linspace(*zoom_bounds, contour_points, dtype=torch.float64)
    _x: Tensor
    _y: Tensor
    _local_x: Tensor
    _local_y: Tensor
    _x, _y = torch.meshgrid(_grid, _grid, indexing="xy")
    _local_x, _local_y = torch.meshgrid(_local, _local, indexing="xy")
    figure_2d: Figure = plt.figure(figsize=(11, 8), layout="constrained")
    _contour: Axes = figure_2d.add_subplot(2, 2, 1)
    _zoom: Axes = figure_2d.add_subplot(2, 2, 2)
    _curve: Axes = figure_2d.add_subplot(2, 1, 2)
    _contour.contour(_x, _y, levy(_x, _y), levels=35, alpha=0.5)
    _zoom.contour(_local_x, _local_y, levy(_local_x, _local_y), levels=25, alpha=0.5)
    for _name, _path in trajectories.items():
        _contour.plot(_path[:, 0], _path[:, 1], label=_name)
        _zoom.plot(_path[:, 0], _path[:, 1], label=_name)
        _zoom.scatter(_path[-1, 0], _path[-1, 1], s=25)
        _curve.plot(losses_2d[_name], label=_name)
    _contour.scatter(*start_2d, marker="x", color="black", label="Старт")
    _contour.scatter(1, 1, marker="*", color="red", label="Глобальный минимум")
    _contour.set(xlabel="x", ylabel="y", title="Функция Леви и траектории")
    _zoom.scatter(1, 1, marker="*", color="red", label="Глобальный минимум")
    _zoom.set(
        xlabel="x",
        ylabel="y",
        title="Окрестность глобального минимума",
        xlim=zoom_bounds,
        ylim=zoom_bounds,
    )
    _curve.set(
        xlabel="Шаг",
        ylabel="f(x, y), логарифмическая шкала",
        title="Сходимость",
        yscale="log",
    )
    _contour.legend()
    _zoom.legend()
    _curve.legend()
    plt.show()
    mo.as_html(figure_2d)


@app.cell(hide_code=True)
def _(results_2d: list[dict[str, str | float]]):
    _best: dict[str, str | float] = min(
        results_2d, key=lambda row: float(row["f после последнего шага"])
    )
    _converged_count: int = sum(
        row["Глобальный минимум с заданной точностью"] == "Да" for row in results_2d
    )
    mo.md(f"""
    Наименьшее конечное значение: **{_best["Метод"]}**, **{float(_best["f после последнего шага"]):.3e}**.
    Критериям близости к глобальному минимуму удовлетворяют
    **{_converged_count} из {len(results_2d)}** методов.
    Сравнение проводится при указанных начальных шагах, косинусном уменьшении
    скорости обучения и одинаковом числе обновлений.
    Крупные начальные перемещения позволяют покинуть прежнюю локальную впадину;
    число повышений функции видно в таблице. Уменьшение шага затем помогает
    уточнить найденную точку. AdamW немного смещает точку
    из-за затухания весов, поэтому градиент исходной функции может оставаться ненулевым.

    # Задание 3

    Обучить CNN на подвыборке CIFAR-100 всеми четырьмя оптимизаторами.
    Построить train/test loss и accuracy; сравнить тестовую ошибку,
    разрыв обобщения, устойчивость и время.

    По каждому из 100 классов выбираем 50 train и 10 validation изображений
    из официальной обучающей части, 20 test — из официальной тестовой.
    Итого **5000 / 1000 / 2000**. Части train и validation не пересекаются.
    Нормализация вычисляется только по train.

    Архив загружается с зеркала Zenodo во временный каталог, проверяется по MD5
    torchvision и удаляется после чтения данных. Для готовой локальной копии
    можно задать `CIFAR100_ROOT`.
    """)


@app.cell
def _():
    train_per_class: int = 50
    val_per_class: int = 10
    test_per_class: int = 20
    classes: int = 100
    cnn_epochs: int = 5
    cnn_batch_size: int = 128
    rates_cnn: dict[str, float] = {
        "SGD": 0.05,
        "Momentum": 0.05,
        "Adam": 0.001,
        "AdamW": 0.001,
    }
    cifar_archive_url: str = (
        "https://zenodo.org/records/10089977/files/cifar-100-python.tar.gz?download=1"
    )
    return (
        cifar_archive_url,
        classes,
        cnn_batch_size,
        cnn_epochs,
        rates_cnn,
        test_per_class,
        train_per_class,
        val_per_class,
    )


@app.cell
def _(
    cifar_archive_url: str,
    classes: int,
    seed: int,
    test_per_class: int,
    train_per_class: int,
    val_per_class: int,
):
    _root: str | None = getenv("CIFAR100_ROOT")
    with TemporaryDirectory(prefix="nsgo-lab2-") as _temporary:
        _source: str = _root if _root is not None else _temporary
        if _root is None:
            download_and_extract_archive(
                cifar_archive_url,
                _source,
                filename=CIFAR100.filename,
                md5=CIFAR100.tgz_md5,
                remove_finished=True,
            )
        _official_train: CIFAR100 = CIFAR100(_source, train=True, download=False)
        _official_test: CIFAR100 = CIFAR100(_source, train=False, download=False)
    _generator: torch.Generator = torch.Generator().manual_seed(seed)
    _train_targets: Tensor = torch.tensor(_official_train.targets, dtype=torch.long)
    _test_targets: Tensor = torch.tensor(_official_test.targets, dtype=torch.long)
    _train_ids: list[Tensor] = []
    _val_ids: list[Tensor] = []
    _test_ids: list[Tensor] = []
    for _class in range(classes):
        _ids: Tensor = torch.where(_train_targets == _class)[0]
        _ids = _ids[torch.randperm(len(_ids), generator=_generator)]
        _train_ids.append(_ids[:train_per_class])
        _val_ids.append(_ids[train_per_class : train_per_class + val_per_class])
        _ids_test: Tensor = torch.where(_test_targets == _class)[0]
        _ids_test = _ids_test[torch.randperm(len(_ids_test), generator=_generator)]
        _test_ids.append(_ids_test[:test_per_class])
    train_ids: Tensor = torch.cat(_train_ids)
    val_ids: Tensor = torch.cat(_val_ids)
    test_ids: Tensor = torch.cat(_test_ids)
    _train_pixels: Tensor = torch.from_numpy(_official_train.data)
    _test_pixels: Tensor = torch.from_numpy(_official_test.data)
    _train_images: Tensor = _train_pixels[train_ids].permute(0, 3, 1, 2).float() / 255
    _val_images: Tensor = _train_pixels[val_ids].permute(0, 3, 1, 2).float() / 255
    _test_images: Tensor = _test_pixels[test_ids].permute(0, 3, 1, 2).float() / 255
    channel_mean: Tensor = _train_images.mean(dim=(0, 2, 3), keepdim=True)
    channel_std: Tensor = _train_images.std(dim=(0, 2, 3), keepdim=True, correction=0)
    train_data: tuple[Tensor, Tensor] = (
        (_train_images - channel_mean) / channel_std,
        _train_targets[train_ids],
    )
    val_data: tuple[Tensor, Tensor] = (
        (_val_images - channel_mean) / channel_std,
        _train_targets[val_ids],
    )
    test_data: tuple[Tensor, Tensor] = (
        (_test_images - channel_mean) / channel_std,
        _test_targets[test_ids],
    )
    mo.ui.table(
        [
            {"Часть": name, "Объектов": len(data[1]), "Классов": len(data[1].unique())}
            for name, data in [
                ("Train", train_data),
                ("Validation", val_data),
                ("Test", test_data),
            ]
        ],
        pagination=False,
    )
    return test_data, train_data, val_data


@app.cell(hide_code=True)
def _():
    mo.md("""
    CNN: Conv(3→16, 3×3, stride=2) → ReLU → Conv(16→32, 3×3) → ReLU
    → MaxPool(2) → Conv(32→64, 3×3) → ReLU → MaxPool(2)
    → Flatten → Linear(1024→100). У свёрток padding=1.
    Выход — 100 логитов; минимизируется кросс-энтропия без отдельного softmax.

    Все модели получают одинаковые начальные веса и порядок объектов.
    Train и test оцениваются **после каждой эпохи при одинаковых текущих весах**.
    Их разность характеризует разрыв обобщения. Время включает оценку метрик.
    """)


@app.cell
def _(classes: int):
    def make_cnn(initial_seed: int) -> nn.Sequential:
        """Создать CNN для задания 3.

        Args:
            initial_seed: Seed повторяемой инициализации.

        Returns:
            Сеть для RGB-изображений 32×32 с логитами 100 классов.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initial_seed)
            return nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(64 * 4 * 4, classes),
            )

    return (make_cnn,)


@app.cell
def _(device: torch.device, make_cnn, make_optimizer):
    def epoch_metrics(
        model: nn.Sequential,
        data: tuple[Tensor, Tensor],
        order: Tensor,
        batch_size: int,
        optimizer: Optimizer | None,
    ) -> tuple[float, float]:
        """Обучить либо оценить сеть по средней потере (2.3) и accuracy.

        Args:
            model: Оцениваемая CNN.
            data: Изображения и метки.
            order: Порядок индексов объектов.
            batch_size: Число объектов в пакете.
            optimizer: Оптимизатор либо None для оценки без градиентов.

        Returns:
            Потеря и точность, взвешенные по числу объектов; при нечисловой
            потере — два NaN. Мини-пакетный градиент соответствует (2.4).
        """
        images: Tensor = data[0]
        labels: Tensor = data[1]
        total_loss: float = 0.0
        correct: int = 0
        criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
        model.train(optimizer is not None)
        with torch.set_grad_enabled(optimizer is not None):
            for batch in order.split(batch_size):
                if optimizer is not None:
                    optimizer.zero_grad()
                logits: Tensor = model(images[batch].to(device))
                targets: Tensor = labels[batch].to(device)
                loss: Tensor = criterion(logits, targets)
                if not isfinite(float(loss.item())):
                    return float("nan"), float("nan")
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                total_loss += float(loss.item()) * batch.numel()
                correct += int((logits.argmax(dim=1) == targets).sum().item())
        return total_loss / order.numel(), correct / order.numel()

    def fit(
        name: str,
        rate: float,
        batch_size: int,
        epochs: int,
        initial_seed: int,
        train: tuple[Tensor, Tensor],
        holdout: tuple[Tensor, Tensor],
    ) -> tuple[dict[str, list[float]], float]:
        """Обучить CNN по шагу 3 §2.3 с выбранным оптимизатором.

        Args:
            name: Название ручного оптимизатора.
            rate: Скорость обучения.
            batch_size: Размер пакета.
            epochs: Число эпох.
            initial_seed: Seed весов и порядка объектов.
            train: Обучающие данные.
            holdout: Validation либо test только для оценки.

        Returns:
            История потерь и точности после эпох, время в секундах.
            При нечисловой потере обучение останавливается.
        """
        model: nn.Sequential = make_cnn(initial_seed).to(device)
        optimizer: Optimizer = make_optimizer(name, model.parameters(), rate)
        generator: torch.Generator = torch.Generator().manual_seed(initial_seed)
        train_order: Tensor = torch.arange(len(train[1]))
        eval_order: Tensor = torch.arange(len(holdout[1]))
        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_accuracy": [],
            "holdout_loss": [],
            "holdout_accuracy": [],
        }
        started: float = perf_counter()
        for epoch in range(epochs):
            order: Tensor = torch.randperm(len(train[1]), generator=generator)
            online_loss: float = epoch_metrics(
                model, train, order, batch_size, optimizer
            )[0]
            train_loss: float
            train_accuracy: float
            train_loss, train_accuracy = epoch_metrics(
                model, train, train_order, 256, None
            )
            eval_loss: float
            eval_accuracy: float
            eval_loss, eval_accuracy = epoch_metrics(
                model, holdout, eval_order, 256, None
            )
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["holdout_loss"].append(eval_loss)
            history["holdout_accuracy"].append(eval_accuracy)
            print(
                f"{name}, B={batch_size}, η={rate:g}, эпоха {epoch + 1}/{epochs}: "
                f"train loss={train_loss:.4f}, holdout accuracy={eval_accuracy:.2%}",
                flush=True,
            )
            if not all(
                isfinite(value) for value in (online_loss, train_loss, eval_loss)
            ):
                break
        return history, perf_counter() - started

    return (fit,)


@app.cell
def _(
    cnn_batch_size: int,
    cnn_epochs: int,
    fit,
    rates_cnn: dict[str, float],
    seed: int,
    test_data: tuple[Tensor, Tensor],
    train_data: tuple[Tensor, Tensor],
):
    cnn_results: dict[str, tuple[dict[str, list[float]], float]] = {}
    for _name, _rate in rates_cnn.items():
        cnn_results[_name] = fit(
            _name, _rate, cnn_batch_size, cnn_epochs, seed, train_data, test_data
        )
    return (cnn_results,)


@app.cell
def _(
    cnn_epochs: int,
    cnn_results: dict[str, tuple[dict[str, list[float]], float]],
):
    learning_figure: Figure = plt.figure(figsize=(11, 8), layout="constrained")
    for _position, _metric, _title, _ylabel in [
        (1, "train_loss", "Train: потери", "Кросс-энтропия"),
        (2, "holdout_loss", "Test: потери", "Кросс-энтропия"),
        (3, "train_accuracy", "Train: точность", "Доля правильных ответов"),
        (4, "holdout_accuracy", "Test: точность", "Доля правильных ответов"),
    ]:
        _axis: Axes = learning_figure.add_subplot(2, 2, _position)
        for _name, (_history, _seconds) in cnn_results.items():
            _axis.plot(
                range(1, len(_history[_metric]) + 1),
                _history[_metric],
                marker="o",
                label=_name,
            )
        _axis.set(
            xlabel="Эпоха",
            ylabel=_ylabel,
            title=_title,
            xticks=range(1, cnn_epochs + 1),
        )
        _axis.grid(alpha=0.25)
        _axis.legend()
    plt.show()
    mo.as_html(learning_figure)


@app.cell
def _(
    cnn_results: dict[str, tuple[dict[str, list[float]], float]],
    rates_cnn: dict[str, float],
):
    cnn_rows: list[dict[str, str | float]] = []
    for _name, (_history, _seconds) in cnn_results.items():
        cnn_rows.append(
            {
                "Оптимизатор": _name,
                "η": rates_cnn[_name],
                "Train loss": _history["train_loss"][-1],
                "Train accuracy, %": 100 * _history["train_accuracy"][-1],
                "Test loss": _history["holdout_loss"][-1],
                "Test accuracy, %": 100 * _history["holdout_accuracy"][-1],
                "Test error, %": 100 * (1 - _history["holdout_accuracy"][-1]),
                "Train − test, п.п.": 100
                * (_history["train_accuracy"][-1] - _history["holdout_accuracy"][-1]),
                "Время, с": _seconds,
            }
        )
    mo.ui.table(cnn_rows, pagination=False)


@app.cell(hide_code=True)
def _(cnn_results: dict[str, tuple[dict[str, list[float]], float]]):
    _valid: list[str] = [
        name
        for name, (history, _) in cnn_results.items()
        if isfinite(history["train_loss"][-1]) and isfinite(history["holdout_loss"][-1])
    ]
    _conclusion: str
    if _valid:
        _best: str = max(
            _valid, key=lambda name: cnn_results[name][0]["holdout_accuracy"][-1]
        )
        _fastest: str = min(_valid, key=lambda name: cnn_results[name][1])
        _smoothest: str = min(
            _valid,
            key=lambda name: sum(
                max(0.0, after - before)
                for before, after in zip(
                    cnn_results[name][0]["holdout_loss"],
                    cnn_results[name][0]["holdout_loss"][1:],
                )
            ),
        )
        _conclusion = (
            f"Наибольшая тестовая точность у **{_best}**: **{cnn_results[_best][0]['holdout_accuracy'][-1]:.2%}**. "
            f"Наименьшее время у **{_fastest}**. Минимальная сумма повышений test loss у **{_smoothest}** "
            "(при равенстве выбран первый). Малый разрыв train − test при низких обеих точностях "
            "указывает на недообучение, а не на высокое качество. Вывод относится к одной инициализации, "
            "небольшой подвыборке и пяти эпохам."
        )
    else:
        _conclusion = "Все прогоны остановлены из-за нечисловых потерь."
    mo.md(_conclusion)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Задание 4

    Исследовать влияние размера мини-пакета и скорости обучения:
    для SGD выполнить сетку из листинга 2.15 по две эпохи на конфигурацию.
    Показать таблицу, тепловую карту и выводы об устойчивости и обобщении.

    Параметры подбираются по validation, отдельно от test. Число эпох фиксировано:
    маленький пакет даёт больше обновлений. Поэтому эксперимент отражает
    одновременно шум градиента и число шагов.
    """)


@app.cell
def _():
    batch_sizes: tuple[int, ...] = (16, 64, 256, 1024)
    learning_rates: tuple[float, ...] = (0.1, 0.01, 0.001, 0.0001)
    grid_epochs: int = 2
    return batch_sizes, grid_epochs, learning_rates


@app.cell
def _(
    batch_sizes: tuple[int, ...],
    fit,
    grid_epochs: int,
    learning_rates: tuple[float, ...],
    seed: int,
    train_data: tuple[Tensor, Tensor],
    val_data: tuple[Tensor, Tensor],
):
    grid_results: dict[tuple[int, float], tuple[dict[str, list[float]], float]] = {}
    for _size in batch_sizes:
        for _rate in learning_rates:
            grid_results[(_size, _rate)] = fit(
                "SGD", _rate, _size, grid_epochs, seed, train_data, val_data
            )
    return (grid_results,)


@app.cell
def _(
    grid_epochs: int,
    grid_results: dict[tuple[int, float], tuple[dict[str, list[float]], float]],
    train_data: tuple[Tensor, Tensor],
):
    grid_rows: list[dict[str, int | float | str]] = []
    for (_size, _rate), (_history, _seconds) in grid_results.items():
        _finite: bool = len(_history["train_loss"]) == grid_epochs and all(
            isfinite(value)
            for value in _history["train_loss"] + _history["holdout_loss"]
        )
        grid_rows.append(
            {
                "Размер пакета": _size,
                "η": _rate,
                "Обновлений": len(_history["train_loss"])
                * ((len(train_data[1]) + _size - 1) // _size),
                "Train loss": _history["train_loss"][-1],
                "Validation loss": _history["holdout_loss"][-1],
                "Validation accuracy, %": 100 * _history["holdout_accuracy"][-1],
                "Train − validation, п.п.": 100
                * (_history["train_accuracy"][-1] - _history["holdout_accuracy"][-1]),
                "Δ validation loss": _history["holdout_loss"][-1]
                - _history["holdout_loss"][0],
                "Время, с": _seconds,
                "Статус": "Конечные потери" if _finite else "Расходимость",
            }
        )
    mo.ui.table(grid_rows, pagination=False)
    return (grid_rows,)


@app.cell
def _(
    batch_sizes: tuple[int, ...],
    grid_results: dict[tuple[int, float], tuple[dict[str, list[float]], float]],
    learning_rates: tuple[float, ...],
):
    grid_quality: list[list[float]] = [
        [
            100 * grid_results[(size, rate)][0]["holdout_accuracy"][-1]
            if isfinite(grid_results[(size, rate)][0]["holdout_loss"][-1])
            else float("nan")
            for rate in learning_rates
        ]
        for size in batch_sizes
    ]
    heatmap_figure: Figure = plt.figure(figsize=(8, 5), layout="constrained")
    _axis: Axes = heatmap_figure.add_subplot()
    _heatmap = _axis.imshow(grid_quality, cmap="viridis")
    heatmap_figure.colorbar(_heatmap, ax=_axis, label="Validation accuracy, %")
    _axis.set(
        xlabel="Скорость обучения η",
        ylabel="Размер мини-пакета",
        title="SGD после двух эпох",
        xticks=range(len(learning_rates)),
        xticklabels=[str(rate) for rate in learning_rates],
        yticks=range(len(batch_sizes)),
        yticklabels=[str(size) for size in batch_sizes],
    )
    for _row in range(len(batch_sizes)):
        for _col in range(len(learning_rates)):
            _value: float = grid_quality[_row][_col]
            _axis.text(
                _col,
                _row,
                f"{_value:.1f}" if isfinite(_value) else "Сбой",
                ha="center",
                va="center",
                color="white",
                bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none"},
            )
    plt.show()
    mo.as_html(heatmap_figure)


@app.cell(hide_code=True)
def _(
    batch_sizes: tuple[int, ...],
    grid_rows: list[dict[str, int | float | str]],
):
    _valid: list[dict[str, int | float | str]] = [
        row for row in grid_rows if row["Статус"] == "Конечные потери"
    ]
    _conclusion: str
    if _valid:
        _best: dict[str, int | float | str] = max(
            _valid, key=lambda row: float(row["Validation accuracy, %"])
        )
        _decreasing: list[float] = sorted(
            {float(row["η"]) for row in _valid if float(row["Δ validation loss"]) < 0}
        )
        _same_rate: list[dict[str, int | float | str]] = [
            row for row in grid_rows if row["η"] == _best["η"]
        ]
        _small: dict[str, int | float | str] = next(
            row for row in _same_rate if row["Размер пакета"] == min(batch_sizes)
        )
        _large: dict[str, int | float | str] = next(
            row for row in _same_rate if row["Размер пакета"] == max(batch_sizes)
        )
        _comparison: str = (
            "Сравнение крайних пакетов ограничено расходимостью одного из прогонов."
        )
        if _small["Статус"] == _large["Статус"] == "Конечные потери":
            _comparison = (
                "Ухудшение качества при минимальном пакете относительно максимального наблюдается."
                if float(_small["Validation accuracy, %"])
                < float(_large["Validation accuracy, %"])
                else "Ухудшение качества при минимальном пакете относительно максимального не наблюдается."
            )
        _conclusion = f"""
        Лучшая validation accuracy: **{float(_best["Validation accuracy, %"]):.2f}%**,
        пакет **{_best["Размер пакета"]}**, шаг **{_best["η"]}**.
        Снижение validation loss на второй эпохе хотя бы при одном пакете:
        η **{", ".join(str(rate) for rate in _decreasing) or "—"}**.

        При шаге {_best["η"]} минимальный пакет дал **{float(_small["Validation accuracy, %"]):.2f}%**,
        максимальный — **{float(_large["Validation accuracy, %"]):.2f}%**. {_comparison}

        Малый шаг ограничивает продвижение за две эпохи. Большой шаг может
        вызывать колебания или рост потерь, что проверяется по таблице.
        Малые пакеты дают более шумный градиент, но больше обновлений за эпоху;
        крупные уменьшают шум и число обновлений. Для окончательного сравнения
        нужны несколько seed и более длительное обучение.
        """
    else:
        _conclusion = "Конфигураций с конечными потерями нет; требуется уменьшить шаг."
    mo.md(_conclusion)


if __name__ == "__main__":
    app.run()
