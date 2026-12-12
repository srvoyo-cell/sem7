// Typst 0.15.1. Исходник автономен: наблюдения, ссылки, расчёты и график в этом файле.
#set document(title: "Цены видеокарт NVIDIA GeForce в России, 2017–2026")
#set page(paper: "a4", margin: (x: 20mm, top: 17mm, bottom: 17mm), numbering: "1")
#set text(font: ("Times New Roman", "Libertinus Serif"), lang: "ru", size: 12pt)
#set par(justify: false, leading: .60em, spacing: .85em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 12.5pt)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 8pt, below: 10pt)
#set figure.caption(separator: [. ])
#show figure.caption: set text(size: 10.5pt)
#show link: set text(fill: rgb("#205780"))

#let reviews = (
  "https://3dnews.ru/960931/kompyuter-mesyatsa-noyabr-2017-goda",
  "https://3dnews.ru/977752/kompyuter-mesyatsa-noyabr-2018-goda",
  "https://3dnews.ru/996535/kompyuter-mesyatsa-noyabr-2019-goda/page-2.html",
  "https://3dnews.ru/1024905/kompyuter-mesyatsa-noyabr-2020-goda/",
  "https://3dnews.ru/1053237/kompyuter-mesyatsa-noyabr-2021-goda/page-1.html",
  "https://overclockers.ru/news/lenta/29-11-2022",
  "https://3dnews.ru/1095570/kompyuter-mesyatsa-noyabr-2023-goda",
  "https://pcstonks.com/catalog/7079-videokarta-msi-geforce-rtx-3050-ventus-2x-xs-oc",
  "https://3dnews.ru/1131724/kompyuter-mesyatsa-noyabr-2025-goda?ext=subscribe&source=subscribeRu",
  "https://pcnews.ru/articles/komputer_mesaca__noabr_2026_goda-1853206.html",
)
#let mid-2020 = "https://3dnews.ru/1024905/kompyuter-mesyatsa-noyabr-2020-goda/page-2.html"
#let low-2019-source = "https://www.ferra.ru/review/computers/palit-gtx-1660-super.htm"
#let top-2020 = "https://www.ixbt.com/3dv/asus-tuf-gaming-geforce-rtx-3090-oc-edition-review.html"
#let top-2022 = "https://hi-tech.mail.ru/news/100109-videokarta-za-200-tyis-v-rossii-podorozhali-komplektuyuschie-dlya-pk/"
#let archive-3050-2025 = "https://pcstonks.com/catalog/17681-videokarta-palit-geforce-rtx-3050-dual-v1"
#let archive-4070 = "https://pcstonks.com/catalog/7591-videokarta-asus-geforce-rtx-4070-dual-oc-edition"
#let archive-4090 = "https://pcstonks.com/catalog/10-videokarta-palit-geforce-rtx-4090-gamerock-oc"
#let archive-5090 = "https://pcstonks.com/catalog/15537-videokarta-palit-geforce-rtx-5090-gamerock"
#let november-5090 = "https://3dnews.ru/1151092/rtx-5090-ischezaet-dage-iz-gotovih-pk-v-ssha-a-v-rossii-takie-sistemi-stoyat-bolshe-11-mln-rubley?ext=subscribe&source=subscribeRu"
#let december-retail = "https://itvse.ru/stati/ceny-na-videokarty/"
#let december-5070 = "https://itvse.ru/product/palit-geforce-rtx-5070-infinity-3oc-12-gb-ne75070s19k9-gb2050s/"
#let december-5090 = "https://itvse.ru/product/palit-geforce-rtx-5090-gamerock-oc-32-gb-ne75090s19r5-gb2020g/"
#let last-observation-date = "09.12.2026"
#let low-2018 = 13500 - 1000
#let low-2019 = (9000 + 11000) / 2

// В каждой годовой строке по порядку идут три сегмента из массива segments.
#let card(model, price, url) = (model: model, price: price, url: url)
#let segments = ("Бюджетный", "Среднебюджетный", "Топовый")
#let annual = (
  (2017, (
    card("GTX 1050 Ti", 11000, reviews.at(0)),
    card("GTX 1070", 31000, reviews.at(0)),
    card("GTX 1080 Ti", 57000, reviews.at(0)),
  )),
  (2018, (
    card("GTX 1050 Ti (оценка)", low-2018, reviews.at(1)),
    card("GTX 1070", 30500, reviews.at(1)),
    card("RTX 2080 Ti", 96000, reviews.at(1)),
  )),
  (2019, (
    card("GTX 1050 Ti (оценка)", low-2019, low-2019-source),
    card("RTX 2070 SUPER", 38000, reviews.at(2)),
    card("RTX 2080 Ti", 90000, reviews.at(2)),
  )),
  (2020, (
    card("GTX 1650 SUPER", 15000, reviews.at(3)),
    card("RTX 3070", 59000, mid-2020),
    card("RTX 3090", 150000, top-2020),
  )),
  (2021, (
    card("GTX 1650 SUPER", 40000, reviews.at(4)),
    card("RTX 3070 LHR", 92000, reviews.at(4)),
    card("RTX 3090", 261000, reviews.at(4)),
  )),
  (2022, (
    card("RTX 3050, 8 ГБ", 22690, reviews.at(5)),
    card("RTX 3070", 43000, reviews.at(5)),
    card("RTX 4090", 154000, top-2022),
  )),
  (2023, (
    card("RTX 3050, 8 ГБ", 24999, reviews.at(7)),
    card("RTX 4070", 74999, archive-4070),
    card("RTX 4090", 217999, archive-4090),
  )),
  (2024, (
    card("RTX 3050, 8 ГБ", 26999, reviews.at(7)),
    card("RTX 4070", 74999, archive-4070),
    card("RTX 4090", 260999, archive-4090),
  )),
  (2025, (
    card("RTX 3050, 8 ГБ", 21999, archive-3050-2025),
    card("RTX 5070", 64000, reviews.at(8)),
    card("RTX 5090", 259999, archive-5090),
  )),
  (2026, (
    card("RTX 3050, 8 ГБ", 37262, december-retail),
    card("RTX 5070, 12 ГБ", 129470, december-5070),
    card("RTX 5090, 32 ГБ", 989900, december-5090),
  )),
)

#let years = annual.map(((year, cards)) => year)
#let prices = range(segments.len()).map(segment => annual.map(((year, cards)) => cards.at(segment).price))
#let observation(year, segment) = annual.at(year - years.first()).at(1).at(segment)
#let observation-count = annual.len()
#let interval-count = observation-count - 1
#let ratio(first, last) = last / first
#let index(first, last) = 100 * ratio(first, last)
#let growth(first, last) = 100 * (ratio(first, last) - 1)
#let mean-price(values) = values.sum() / values.len()
#let mean-change(values) = (values.last() - values.first()) / interval-count
#let mean-growth(values) = 100 * (calc.pow(ratio(values.first(), values.last()), 1 / interval-count) - 1)
#let indices = prices.map(values => values.map(value => index(values.first(), value)))

// Форматирование русских чисел с неразрывными разрядами. Вычисления выполняются до округления.
#let group-digits(digits) = {
  if digits.len() <= 3 { digits }
  else { group-digits(digits.slice(0, -3)) + "\u{00a0}" + digits.slice(-3) }
}
#let fmt(value, digits: 0, signed: false) = {
  let scale = int(calc.pow(10, digits))
  let rounded = int(calc.round(calc.abs(value) * scale))
  let whole = group-digits(str(calc.quo(rounded, scale)))
  let sign = if rounded == 0 { "" } else if value < 0 { "−" } else if signed { "+" } else { "" }
  if digits == 0 { sign + whole } else {
    let tail = str(calc.rem(rounded, scale))
    sign + whole + "," + "0" * (digits - tail.len()) + tail
  }
}
#let pct(value, digits: 1, signed: true) = fmt(value, digits: digits, signed: signed) + "\u{00a0}%"
#let price-link(item) = link(item.url, underline(fmt(item.price)))
#let price-cell(item) = [#item.model#linebreak()#price-link(item)]

#let report-table(headers, cells, columns, alignments, compact: false) = {
  set text(size: if compact { 10.5pt } else { 11pt })
  set par(leading: .38em)
  table(
    columns: columns,
    align: (col, row) => if row == 0 { center + horizon } else { alignments.at(col) + horizon },
    inset: (x: 7pt, y: if compact { 3.5pt } else { 5pt }),
    stroke: .45pt + rgb("#a6afb6"),
    fill: (_, row) => if row == 0 { rgb("#eaf0f3") } else { white },
    table.header(..headers.map(heading => strong(heading))),
    ..cells,
  )
}

// Векторный график из стандартных line, place, circle, square и polygon.
#let segment-colors = (rgb("#22718f"), rgb("#8a6715"), rgb("#923754"))
#let marker(segment, color, hollow: false) = {
  if segment == 0 { circle(radius: 2.4pt, fill: if hollow { white } else { color }, stroke: 1pt + color) }
  else if segment == 1 { square(size: 4.8pt, fill: color, stroke: none) }
  else { polygon((2.7pt, 0pt), (5.4pt, 2.7pt), (2.7pt, 5.4pt), (0pt, 2.7pt), fill: color, stroke: none) }
}
#let series-chart() = layout(size => {
  let plot-left = 27pt
  let plot-right = size.width - 43pt
  let plot-top = 30pt
  let plot-bottom = 177pt
  let max-index = calc.max(..indices.flatten())
  let tick = int(calc.ceil(max-index / 900)) * 100
  let ceiling = int(calc.ceil(max-index / tick)) * tick
  let x-at(i) = plot-left + (plot-right - plot-left) * i / interval-count
  let y-at(level) = plot-bottom - (plot-bottom - plot-top) * level / ceiling
  let point(i, values) = (x-at(i), y-at(index(values.first(), values.at(i))))
  box(width: size.width, height: 197pt, {
    for level in range(0, ceiling + 1, step: tick) {
      let y = y-at(level)
      let grid-color = if level == 100 { rgb("#9baeb9") } else { rgb("#dbe3e7") }
      place(top + left, line(start: (plot-left, y), end: (plot-right + 4pt, y), stroke: .45pt + grid-color))
      place(top + left, dx: 0pt, dy: y - 5pt,
        box(width: 21pt, align(right, text(size: 8.5pt, str(level)))))
    }
    for (i, year) in years.enumerate() {
      place(top + left, dx: x-at(i) - 15pt, dy: plot-bottom + 6pt,
        box(width: 30pt, align(center, text(size: 8.5pt, str(year)))))
    }
    for (s, values) in prices.enumerate() {
      let color = segment-colors.at(s)
      for i in range(interval-count) {
        place(top + left, line(start: point(i, values), end: point(i + 1, values), stroke: 1.15pt + color))
      }
      for i in range(observation-count) {
        let (x, y) = point(i, values)
        let radius = if s == 2 { 2.7pt } else { 2.4pt }
        place(top + left, dx: x - radius, dy: y - radius,
          marker(s, color, hollow: s == 0 and years.at(i) in (2018, 2019)))
      }
      let (x, y) = point(interval-count, values)
      let dy = if s == 2 { -5pt } else if indices.at(s).last() > indices.at(1 - s).last() { -10pt } else { 2pt }
      place(top + left, dx: x + 7pt, dy: y + dy,
        text(size: 9pt, fill: color, weight: "bold", fmt(index(values.first(), values.last()), digits: 1)))
    }
    place(top + left, dx: plot-left, grid(
      columns: (120pt, 155pt, auto),
      ..segments.enumerate().map(((i, name)) => [
        #box(baseline: 18%, marker(i, segment-colors.at(i))) #h(4pt)#text(size: 9pt, name)
      ]),
    ))
  })
})

#align(center)[
  #text(size: 19pt, weight: "bold")[Цены видеокарт NVIDIA GeForce в России]
  #v(5pt)
  Бюджетные, среднебюджетные и топовые модели, 2017–2026 годы
]

#let top-ratio = ratio(prices.last().first(), prices.last().last())
#let low-ratio = ratio(prices.first().first(), prices.first().last())
#let mid-ratio = ratio(prices.at(1).first(), prices.at(1).last())
*С ноября 2017 по 9 декабря 2026 года цена выбранного флагмана выросла в #fmt(top-ratio, digits: 2) раза при смене поколений.* Бюджетный ориентир вырос в #fmt(low-ratio, digits: 2) раза, среднебюджетный — в #fmt(mid-ratio, digits: 2) раза.

= Что сравниваем

В выборке только настольные видеокарты NVIDIA GeForce. Бюджетная линия состоит из моделей класса GTX 1050 Ti, GTX 1650 SUPER и RTX 3050. Среднебюджетная следует за моделями класса x70 от GTX 1070 до RTX 5070. Топовая представлена флагманскими GeForce соответствующих поколений. Одну модель оставляли в соседних годах, если для неё удалось найти сопоставимые архивные цены.

За 2017–2025 годы использованы ноябрьские цены предложений и оценки из обзоров. За 2026 год взяты минимальные цены карт в мониторинге российских интернет-магазинов IT ВСЁ на #last-observation-date. Цены указаны в номинальных рублях за одну новую видеокарту без доставки. Магазины и исполнения карт могут различаться.

#let chart-alt = "Индексы цен в конце периода. " + segments.zip(indices).map(((name, values)) => (
  name + " — " + fmt(values.last(), digits: 1)
)).join("; ") + "."
#figure(
  series-chart(),
  kind: image,
  alt: chart-alt,
  caption: [Индексы цен, 2017 год = 100. Последний срез — 9 декабря 2026 года. Пустые маркеры обозначают оценки 2018 и 2019 годов.],
) <fig-index>

#report-table(
  ([Сегмент], [11.2017, руб.], [09.12.2026, руб.], [Прирост, руб.], [Прирост, %]),
  segments.zip(prices).map(((name, values)) => (
    name, fmt(values.first()), fmt(values.last()), fmt(values.last() - values.first(), signed: true),
    pct(growth(values.first(), values.last())),
  )).flatten(),
  (1.43fr, .86fr, .94fr, 1fr, .97fr), (left, right, right, right, right),
)

#pagebreak()
= Видеокарты и цены по годам

Цены указаны в рублях. По ссылке на цену открывается источник наблюдения. Последняя строка содержит декабрьский срез, предыдущие строки — ноябрьские.

#report-table(
  ([Год], ..segments),
  annual.map(((year, cards)) => (if year == 2026 { [09.12.#linebreak()2026] } else { str(year) }, ..cards.map(price-cell))).flatten(),
  (.46fr, 1.53fr, 1.50fr, 1.45fr), (center, left, left, left), compact: true,
)

На 9 декабря 2026 года в мониторинге минимальные цены зафиксированы для Afox RTX 3050 Gaming 8 ГБ, Palit RTX 5070 Infinity 3 OC 12 ГБ и Palit RTX 5090 GameRock OC 32 ГБ. #link(december-retail)[IT ВСЁ].

#pagebreak()
= Формулы расчёта

Пусть $P_(s,t)$ — цена в рублях для сегмента $s$ в срезе года $t$. Базовый год $t_0 = 2017$, последний год $t_1 = 2026$, число наблюдений $n = #observation-count$. Между наблюдениями #box($n-1 = #interval-count$) интервалов. Последний интервал длиннее остальных примерно на месяц из-за декабрьского среза.

== Базисное сравнение

Базисный абсолютный прирост цены $Delta_(s,t)^("б")$ в рублях вычислялся по формуле

$ Delta_(s,t)^("б") = P_(s,t) - P_(s,t_0), $ <eq-base-delta>

где $P_(s,t)$ — цена в срезе рассматриваемого года, а $P_(s,t_0)$ — цена в том же сегменте в ноябре 2017 года.

Индекс цены $I_(s,t)$ для графика вычислялся по формуле

$ I_(s,t) = frac(P_(s,t), P_(s,t_0)) dot 100, $ <eq-base-index>

где $P_(s,t)$ — цена рассматриваемого года, $P_(s,t_0)$ — базовая цена. Множитель 100 задаёт базовый уровень индекса. Индекс 200 означает, что цена стала вдвое выше базовой. Результаты показаны на #ref(<fig-index>, supplement: [рис.]).

Базисный темп прироста $T_(s,t)^("б")$ в процентах вычислялся по формуле

$ T_(s,t)^("б") = (frac(P_(s,t), P_(s,t_0)) - 1) dot 100 %, $ <eq-base-growth>

где $P_(s,t)$ — цена рассматриваемого года, а $P_(s,t_0)$ — базовая цена. Вычитание единицы даёт долю изменения относительно базы.

== Цепное сравнение

Цепной абсолютный прирост цены $Delta_(s,t)^("ц")$ в рублях вычислялся по формуле

$ Delta_(s,t)^("ц") = P_(s,t) - P_(s,t-1), $ <eq-chain-delta>

где $P_(s,t)$ — цена в текущем срезе, а $P_(s,t-1)$ — цена в предыдущем срезе того же сегмента.

Цепной коэффициент роста $K_(s,t)^("ц")$ вычислялся по формуле

$ K_(s,t)^("ц") = frac(P_(s,t), P_(s,t-1)), $ <eq-chain-ratio>

где $P_(s,t)$ — цена в текущем срезе, а $P_(s,t-1)$ — цена в предыдущем. Коэффициент показывает, во сколько раз различаются цены.

Цепной темп прироста $T_(s,t)^("ц")$ в процентах вычислялся по формуле

$ T_(s,t)^("ц") = (K_(s,t)^("ц") - 1) dot 100 %, $ <eq-chain>

где $K_(s,t)^("ц")$ — цепной коэффициент роста из формулы #ref(<eq-chain-ratio>, supplement: none). Положительное значение означает подорожание, отрицательное — снижение цены.

#pagebreak()
== Пример расчёта для RTX 3070

#let mid-prev = observation(2020, 1).price
#let mid-last = observation(2021, 1).price
Для цепного сравнения RTX 3070 подставили в формулы цены двух соседних лет. Цена предыдущего ноября составила #fmt(mid-prev) руб. в 2020 году. Цена текущего ноября составила #fmt(mid-last) руб. за модификацию LHR в 2021 году.

$
  Delta_("сред",2021)^("ц") &= #fmt(mid-last) - #fmt(mid-prev) = #fmt(mid-last - mid-prev) quad "руб.", \
  T_("сред",2021)^("ц") &= frac(#fmt(mid-last) - #fmt(mid-prev), #fmt(mid-prev)) dot 100 % = #pct(growth(mid-prev, mid-last), digits: 2, signed: false) .
$ <eq-example>

Разность цен показывает прирост в рублях. Деление этой разности на цену ноября 2020 года и умножение на 100 переводят прирост в проценты.

== Средние показатели

Средняя арифметическая цена $overline(P)_s$ в рублях вычислялась по формуле

$ overline(P)_s = frac(sum_(t=t_0)^(t_1) P_(s,t), n), $ <eq-average-price>

где $P_(s,t)$ — цена сегмента $s$ в срезе года $t$, а $n$ — число наблюдений. Сумма в числителе включает все десять цен с $t_0 = 2017$ по $t_1 = 2026$ год.

#let low-values = prices.first()
Например, сумма десяти цен бюджетного сегмента составила #fmt(low-values.sum()) руб. Средняя цена равна #box($frac(#fmt(low-values.sum()), #str(observation-count)) = #fmt(mean-price(low-values), digits: 1)$) руб.

Средний абсолютный прирост $overline(Delta)_s$ в рублях за один интервал вычислялся по формуле

$ overline(Delta)_s = frac(P_(s,t_1) - P_(s,t_0), n - 1), $ <eq-average-delta>

где $P_(s,t_1)$ и $P_(s,t_0)$ — цены в последнем и первом срезах, а $n-1$ — число интервалов между ними. Десять наблюдений дают девять интервалов.

Средний геометрический темп прироста $overline(T)_s$ в процентах за один интервал вычислялся по формуле

$ overline(T)_s = (root(n - 1, frac(P_(s,t_1), P_(s,t_0))) - 1) dot 100 %, $ <eq-average-growth>

где $P_(s,t_1) / P_(s,t_0)$ — отношение конечной цены к начальной, а $n-1$ — число интервалов. Корень степени $n-1$ даёт постоянный коэффициент, который за девять интервалов привёл бы к тому же итоговому изменению. В таблицах показатели округлены после вычислений.

#pagebreak()
= Динамика по сегментам

В таблице показан цепной темп прироста по формуле #ref(<eq-chain>, supplement: none). Для базового года цепное сравнение отсутствует. Строка за 2026 год сопоставляет декабрь 2026 года с ноябрём 2025 года.

#let change-cells = years.enumerate().map(((i, year)) => (
  str(year), ..prices.map(values => if i == 0 { "—" } else { pct(growth(values.at(i - 1), values.at(i)), digits: 2) }),
)).flatten()
#report-table(([Год], ..segments), change-cells, (.6fr, 1.2fr, 1.34fr, 1.2fr),
  (center, right, right, right), compact: true)

== Средние показатели за период

#report-table(
  ([Сегмент], [Среднее 10 цен, руб.], [Прирост за интервал, руб.], [Средний темп прироста]),
  segments.zip(prices).map(((name, values)) => (
    name, fmt(mean-price(values)), fmt(mean-change(values), signed: true), pct(mean-growth(values), digits: 2),
  )).flatten(),
  (1.03fr, 1.05fr, 1.12fr, 1.25fr), (left, right, right, right), compact: true,
)

== Когда менялись цены

#let change(segment, first-year, last-year) = growth(observation(first-year, segment).price, observation(last-year, segment).price)
В 2021 году цены выросли во всех трёх сегментах. GTX 1650 SUPER прибавила #pct(change(0, 2020, 2021), digits: 2, signed: false), RTX 3070 — #pct(change(1, 2020, 2021), digits: 2, signed: false), RTX 3090 — #pct(change(2, 2020, 2021), digits: 2, signed: false). В ноябре 2022 года RTX 3070 стоила #fmt(observation(2022, 1).price) руб. — на #pct(calc.abs(change(1, 2021, 2022)), digits: 2, signed: false) дешевле, чем годом ранее.

К 9 декабря 2026 года все три ценовых ориентира выросли относительно ноября 2025 года. RTX 3050 на 8 ГБ прибавила #pct(change(0, 2025, 2026), digits: 2, signed: false), RTX 5070 — #pct(change(1, 2025, 2026), digits: 2, signed: false), RTX 5090 — #pct(change(2, 2025, 2026), digits: 2, signed: false).

В 2021 году дефицит видеокарт совпал с высоким спросом со стороны майнеров. В сентябре 2022 года сеть Ethereum отказалась от майнинга. В 2026 году TrendForce отмечала ограниченное предложение видеопамяти. #link("https://www.kommersant.ru/doc/5693632")[«Коммерсантъ»], #link("https://ethereum.org/roadmap/merge/")[Ethereum], #link("https://www.trendforce.com/presscenter/news/20260930-13258.html")[TrendForce].

#pagebreak()
= Как менялись цены одной модели

В каждой строке сопоставлена одна и та же модель графического ускорителя. Для трёх подписанных вариантов MSI, ASUS и Palit совпадают исполнение карты и магазин.

Процентное изменение цены между выбранными датами $T$ вычислялось по формуле

$ T = frac(P_2 - P_1, P_1) dot 100 %, $ <eq-paired-growth>

где $P_1$ — цена в первом срезе, а $P_2$ — цена в следующем срезе. Значение относится ко всему интервалу между двумя указанными датами.

#let quote(year, segment, when: auto) = {
  let point = observation(year, segment)
  let date-label = if year == 2026 { last-observation-date } else { "11." + str(year) }
  (when: if when == auto { date-label } else { when }, price: point.price, url: point.url)
}
#let paired = (
  ("GeForce GTX 1050 Ti", quote(2017, 0), quote(2019, 0, when: "11.2019, оценка")),
  ("GeForce GTX 1070", quote(2017, 1), quote(2018, 1)),
  ("GeForce GTX 1650 SUPER", quote(2020, 0), quote(2021, 0)),
  ("GeForce RTX 2080 Ti", quote(2018, 2), quote(2019, 2)),
  ("GeForce RTX 3070", quote(2020, 1), quote(2021, 1, when: "11.2021 (LHR)")),
  ("MSI RTX 3050 Ventus 2X XS OC", quote(2023, 0, when: "23.11.2023"), quote(2024, 0, when: "19.11.2024")),
  ("ASUS RTX 4070 Dual OC", quote(2023, 1, when: "20.11.2023"), quote(2024, 1, when: "14.11.2024")),
  ("Palit RTX 4090 GameRock OC", quote(2023, 2, when: "01.11.2023"), quote(2024, 2, when: "20.11.2024")),
  ("GeForce RTX 5070", quote(2025, 1), quote(2026, 1)),
  ("GeForce RTX 5090", quote(2025, 2, when: "13.11.2025"), quote(2026, 2)),
)
#let quote-cell(item) = [#item.when#linebreak()#price-link(item)]
#report-table(
  ([Модель], [Первый срез, руб.], [Следующий срез, руб.], [Изменение]),
  paired.map(((name, first, last)) => (name, quote-cell(first), quote-cell(last), pct(growth(first.price, last.price), digits: 2))).flatten(),
  (1.62fr, .98fr, 1.10fr, .90fr), (left, center, center, right), compact: true,
)

== Что показывает сравнение

В DNS цена ASUS RTX 4070 Dual OC совпала в двух выбранных ноябрьских срезах. За тот же период MSI RTX 3050 Ventus 2X XS OC подорожала на #pct(change(0, 2023, 2024), digits: 2, signed: false), а Palit RTX 4090 GameRock OC — на #pct(change(2, 2023, 2024), digits: 2, signed: false).

Для RTX 5090 3DNews приводил цену от 459 999 руб. в DNS 10 ноября 2026 года. В декабрьском мониторинге IT ВСЁ за 9 декабря указана цена #fmt(observation(2026, 2).price) руб. за Palit GameRock OC. Это предложения из разных источников и в разные дни. #link(november-5090)[3DNews], #link(december-5090)[IT ВСЁ].
