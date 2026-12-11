#import "title_page_lab.typ": title_page
#import "listings.typ": setup-listings, listing

#set document(title: "Решение задач математической физики методом Фурье")
#show: setup-listings
#set page(
  paper: "a4",
  margin: (top: 2cm, bottom: 2cm, left: 3cm, right: 1.5cm),
  numbering: none,
  number-align: center,
)
#set text(font: "Times New Roman", size: 14pt, lang: "ru", overhang: false)
#set par(
  leading: 0.65em,
  spacing: 0.65em,
  first-line-indent: (amount: 1.25cm, all: true),
  justify: true,
)
#show heading: it => block(above: 1.5em, below: 1.5em, sticky: true)[
  #set par(first-line-indent: 0pt)
  #text(size: 14pt, weight: "bold", it.body)
]
#show outline.entry.where(level: 1): strong
#let chart(path, number, caption, width: 100%, input: none) = block(
  breakable: false, width: 100%, above: 0.65em, below: 0.65em,
)[
  #set par(first-line-indent: 0pt, justify: false)
  #if input != none {
    block(width: 100%, above: 0pt, below: 0pt, align(center, image(input, width: width)))
  }
  #block(width: 100%, above: 0pt, below: 0pt, align(center, image(path, width: width, alt: caption)))
  #block(width: 100%, above: 0.35em, below: 0pt, align(center, strong[Рисунок #number — #caption]))
]

#title_page(3, "Компьютерные технологии математических исследований", 7,
  тема: "Решение задач математической физики методом Фурье",
  проверил: (должность: [д. т. н., профессор], фио: [В. Г. Суфиянов]),
)
#pagebreak()
#block[
  #set par(first-line-indent: 0pt, justify: false)
  #align(center, strong[СОДЕРЖАНИЕ])
  #outline(title: none, indent: auto, depth: 2)
]
#pagebreak()
#set page(numbering: "1")
#counter(page).update(3)

= Введение

Цель работы — построить ряд Фурье для функции одной переменной и решить одномерную задачу теплопроводности методом Фурье. Символьные вычисления выполнены в Python с помощью SymPy. Для вычисления значений на сетке использован NumPy, для построения графика — Matplotlib.

= Задание 1. Разложение функции в ряд Фурье

По условию варианта 7 функция $f(x) = sin x$ задана на отрезке $[0, pi]$. В выполненном символьном расчёте границы отрезка заданы как $0$ и $2 pi$. Разложение ниже относится к отрезку $[0, 2 pi]$.

Для этого отрезка период равен $2 pi$, а тригонометрический ряд имеет вид

$ f(x) = a_0/2 + sum_(n=1)^infinity (a_n cos(n x) + b_n sin(n x)), $

где $x$ — аргумент функции, $a_0/2$ — среднее значение на периоде, $a_n$ и $b_n$ — косинусный и синусный коэффициенты, $n$ — номер гармоники.

В листинге 1.1 функция #raw("fourier_series") строит символьное разложение для заданного интервала. Разложение содержит единственную первую синусную гармонику с коэффициентом $b_1 = 1$. Постоянная составляющая и остальные коэффициенты равны нулю. Подготовка ряда показана на рисунке 1.1, частичная сумма — на рисунке 2.1.

#block(breakable: false)[
#listing("1.1", "Построение символьного ряда Фурье")[
```python
import sympy as sp

x = sp.symbols('x', real=True)

f = sp.sin(x)
a, b = 0, 2 * sp.pi

FS = sp.fourier_series(f, (x, a, b))
```
]

#chart("screenshots/fourier-setup.png", "1.1", "Подготовка ряда Фурье")
]

= Задание 2. Точность аппроксимации функции

В листинге 2.1 вызов #raw("truncate()") формирует конечное выражение из ряда Фурье. В выводе получена исходная функция $sin x$. При включении первой гармоники частичная сумма уже совпадает с исходной функцией на использованном интервале.

#block(breakable: false)[
#listing("2.1", "Вывод частичной суммы ряда")[
```python
display(FS.truncate())
```
]

#chart("screenshots/fourier-result.png", "2.1", "Вывод частичной суммы ряда Фурье")
]

$ S_N (x) = f(x), quad epsilon_N (x) = abs(f(x) - S_N (x)) = 0, quad N >= 1, $

где $S_N (x)$ — частичная сумма с гармониками до номера $N$, а $epsilon_N (x)$ — абсолютная погрешность в точке $x$. Это следствие единственного ненулевого коэффициента ряда на $[0, 2 pi]$. Численное сравнение нескольких сумм и графики для этого задания отсутствуют.

= Задание 3. Одномерная задача теплопроводности

== Постановка задачи и однородные границы

В варианте 7 требуется решить уравнение теплопроводности на отрезке $[0, pi]$ с нулевой начальной температурой и линейно растущей температурой на правой границе.

$ (partial u)/(partial t) = a (partial^2 u)/(partial x^2),
  quad 0 <= x <= l, quad 0 <= t <= 10, $
$ a = 5/2, quad l = pi, quad u(x, 0) = 0,
  quad u(0, t) = 0, quad u(l, t) = t, $

где $u(x, t)$ — температура, $x$ — пространственная координата, $t$ — время, $a$ — коэффициент температуропроводности, $l$ — длина отрезка.

Из решения выделяется составляющая $w(x,t)$, линейная по координате и принимающая заданные значения на границах. Оставшаяся часть $v(x,t)$ имеет нулевые значения на границах и в начальный момент.

$ u(x,t) = w(x,t) + v(x,t), quad w(x,t) = t x / pi. $

#block(breakable: false)[
После подстановки этого разложения уравнение для поправки принимает вид

$ (partial v)/(partial t) = a (partial^2 v)/(partial x^2) + F(x),
  quad F(x) = a (partial^2 w)/(partial x^2) - (partial w)/(partial t) = -x/pi, $

где $F(x)$ — правая часть уравнения для $v(x,t)$.
]

В листинге 3.1 параметры #raw("phi"), #raw("mu1") и #raw("mu2") задают начальную температуру и два граничных значения. Выражение #raw("w") интерполирует граничные значения, а #raw("f") вычисляет правую часть уравнения для поправки.

#block(breakable: false)[
#listing("3.1", "Ввод параметров и приведение к однородным граничным условиям")[
```python
x, t = sp.symbols('x t', real=True)
n = sp.symbols('n', integer=True, positive=True)

a = sp.Rational(5, 2)
l = sp.pi
phi = 0
mu1 = 0
mu2 = t

w = mu1 + (mu2 - mu1) * x / l

f = a * sp.diff(w, x, 2) - sp.diff(w, t)
```
]

#chart("screenshots/heat-boundary.png", "3.1", "Вывод линейной составляющей решения",
  input: "screenshots/heat-boundary-input.png",
)
]

== Коэффициенты ряда

Пространственные функции, соответствующие нулевым краевым условиям, равны $X_n (x) = sin(n x)$. Подстановка разложения для $v(x,t)$ даёт отдельное уравнение для каждого коэффициента $T_n (t)$.

$ v(x,t) = sum_(n=1)^infinity T_n (t) X_n (x), $
$ T_(n)' (t) + (5 n^2)/2 T_n (t) = F_n, quad T_n (0) = C_n, $
$ F_n = 2/pi integral_0^pi F(x) sin(n x) dif x = (2 (-1)^n)/(pi n), quad C_n = 0, $

где $T_n (t)$ — временной коэффициент, $T_(n)' (t)$ — его производная по времени, $F_n$ — синусный коэффициент правой части, а $C_n$ — синусный коэффициент начального условия для $v$.

В листинге 3.2 SymPy вычисляет интегралы для #raw("Fn") и #raw("Cn"), используя одну и ту же пространственную функцию #raw("Xn"). Так как начальная температура равна нулю и $w(x,0) = 0$, получаются нулевые начальные коэффициенты.

#block(breakable: false)[
#listing("3.2", "Проекции правой части и начального условия")[
```python
Xn = sp.sin(n * sp.pi * x / l)

Fn = sp.simplify(
    2 / l * sp.integrate(f * Xn, (x, 0, l))
)

Cn = sp.simplify(
    2 / l * sp.integrate(
        (phi - w.subs(t, 0)) * Xn,
        (x, 0, l)
    )
)
```
]

#chart("screenshots/heat-source.png", "3.2", "Вывод коэффициента правой части",
  input: "screenshots/heat-source-input.png",
)
]

== Решение и проверка условий

Временные коэффициенты и итоговое решение имеют вид

$ T_n (t) = (4 (-1)^n)/(5 pi n^3) (1 - exp(- (5 n^2 t)/2)), $
$ u(x,t) = (t x)/pi + sum_(n=1)^infinity T_n (t) sin(n x), $

где $T_n (t)$ — вес $n$-й гармоники в момент $t$, а $(t x)/pi$ — линейная составляющая, обеспечивающая граничные температуры.

В листинге 3.3 уравнение для #raw("Tn") решается вызовом #raw("dsolve") с начальным значением #raw("Cn"). Сумма произведений временных коэффициентов на пространственные функции образует поправку #raw("v"). К ней добавляется линейная часть #raw("w").

#block(breakable: false)[
#listing("3.3", "Символьное решение уравнения теплопроводности")[
```python
T = sp.Function('T')

ode = sp.Eq(
    sp.diff(T(t), t) +
    a * (n * sp.pi / l)**2 * T(t),
    Fn
)

Tn = sp.dsolve(
    ode, T(t),
    ics={T(0): Cn}
).rhs

v = sp.Sum(Tn * Xn, (n, 1, sp.oo))

u = w + v
```
]

#chart("screenshots/heat-symbolic.png", "3.3", "Вывод символьного решения",
  input: "screenshots/heat-symbolic-input.png",
)
]

В листинге 3.4 подстановки $x = 0$, $x = l$ и $t = 0$ дают $0$, $t$ и $0$ соответственно.

#block(breakable: false)[
#listing("3.4", "Проверка начального и граничных условий")[
```python
display(sp.simplify(u.subs(x, 0)))
display(sp.simplify(u.subs(x, l)))
display(sp.simplify(u.subs(t, 0)))
```
]

#chart("screenshots/heat-conditions.png", "3.4", "Проверка начального и граничных условий")
]

#pagebreak()

= Задание 4. Численное представление решения

Для построения графика бесконечный ряд заменяется частичной суммой.

$ u_N (x,t) = (t x)/pi + sum_(n=1)^N T_n (t) sin(n x), quad N = 50, $

где $u_N (x,t)$ — приближённая температура, а $N$ — число учтённых гармоник. В листинге 4.1 операция #raw("doit()") раскрывает конечную сумму, после чего #raw("lambdify") преобразует выражение в функцию для вычислений над массивами NumPy. Решение вычисляется на сетке из 150 точек по координате и 150 по времени.

#block(breakable: false)[
#listing("4.1", "Вычисление частичной суммы на сетке")[
```python
import numpy as np
import matplotlib.pyplot as plt

N = 50

u_N = w + sp.Sum(
    Tn * Xn, (n, 1, N)
).doit()

u_num = sp.lambdify((x, t), u_N, 'numpy')

X, Time = np.meshgrid(
    np.linspace(0, np.pi, 150),
    np.linspace(0, 10, 150)
)

U = u_num(X, Time)
```
]

#chart("screenshots/heat-grid.png", "4.1", "Расчёт температуры на сетке")
]

#block(breakable: false)[
В листинге 4.2 функция #raw("plot_surface") строит поверхность по массивам координаты, времени и температуры.

#listing("4.2", "Построение поверхности температуры")[
```python
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Time, U, cmap='viridis')

ax.set_xlabel('x')
ax.set_ylabel('t')
ax.set_zlabel('u(x, t)')
ax.set_title('Решение уравнения теплопроводности')

plt.show()
```
]

#chart("screenshots/heat-plot.png", "4.2", "Построение поверхности в ячейке")
]

#chart("assets/heat-surface.png", "4.3", "Решение уравнения теплопроводности, 50 гармоник", width: 90%)

На рисунке 4.3 правая граница соответствует росту температуры со временем. Для расчёта выбрано одно значение $N = 50$. Сравнение при разных $N$ и отдельные графики для фиксированных моментов времени отсутствуют.

= Заключение

При символьном разложении функции $sin x$ на использованном отрезке $[0, 2 pi]$ получена одна синусная гармоника. Заданный в варианте отрезок для этого расчёта отличается от использованного.

Для задачи теплопроводности найдено решение в виде суммы линейной части и ряда Фурье. Подстановка подтвердила выполнение начального и граничных условий. Для частичной суммы с 50 гармониками построена поверхность температуры.
