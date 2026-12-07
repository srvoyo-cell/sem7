#import "title_page_lab.typ": title_page
#import "listings.typ": setup-listings, listing, tbl-caption

#show: setup-listings
#set page(
  paper: "a4",
  margin: (top: 2cm, bottom: 2cm, left: 3cm, right: 1.5cm),
  numbering: none,
  number-align: center,
)
#set text(font: "Times New Roman", size: 14pt, lang: "ru")
#set par(
  leading: 0.65em,
  spacing: 0.65em,
  justify: true,
  first-line-indent: (amount: 1.25cm, all: true),
)
#set heading(numbering: none)
#show heading: set text(size: 14pt, weight: "bold")
#show heading: it => block(above: 1.5em, below: 1.5em, sticky: true)[
  #set par(first-line-indent: 0pt)
  #it.body
]
#show outline.entry.where(level: 1): strong

#let result-table(num, title, columns, ..cells) = block(
  width: 100%, breakable: false, above: 1em, below: 1em,
)[
  #set par(first-line-indent: 0pt, justify: false)
  #tbl-caption(num, title)
  #block(width: 100%, above: 0pt, below: 0pt)[
    #align(center, table(
      columns: columns,
      fill: (_, row) => if row == 0 { luma(220) } else { white },
      stroke: 0.5pt,
      inset: 6pt,
      align: (column, _) => if column == 0 { left + horizon } else { center + horizon },
      ..cells.pos(),
    ))
  ]
]

#let chart(path, number, title) = block(
  width: 100%, breakable: false, above: 0.8em, below: 0.8em,
)[
  #set par(first-line-indent: 0pt, justify: false)
  #block(width: 100%, above: 0pt, below: 0pt)[
    #align(center, image(path, width: 96%))
  ]
  #block(width: 100%, above: 0.3em, below: 0pt)[
    #align(center, strong[Рисунок #number — #title])
  ]
]

#title_page(
  3, "Информационные технологии анализа и обработки данных", 7,
  проверил: (должность: [доктор технических наук, профессор], фио: [В. Г. Суфиянов]),
)
#pagebreak()
#[
  #set par(first-line-indent: 0pt, justify: false)
  #block(width: 100%, below: 0.65em)[
    #align(center, strong[СОДЕРЖАНИЕ])
  ]
  #outline(title: none, indent: auto, depth: 2)
]
#pagebreak()
#set page(numbering: "1")
#counter(page).update(3)

= Введение

Цель работы — освоить трансформацию и визуализацию данных в R. С помощью `pivottabler` строятся две сводные таблицы, по числу покупок и по выручке. Результаты выгружаются в Excel и Word и отображаются на графиках `ggplot2`.

Для анализа использован набор #link("https://www.kaggle.com/datasets/ihelon/coffee-sales")[Coffee Sales] из лабораторной работы № 2.

= Задание 1. Получение и подготовка данных

Набор данных охватывает покупки в кофейном автомате с 1 марта по 23 декабря 2024 года.

Каждая строка соответствует одной покупке. Для расчёта использованы дата и время покупки, название напитка, способ оплаты и сумма платежа. Способ оплаты берётся из поля `cash_type`. Номер карты пуст у 89 покупок за наличные. Способ оплаты в этих строках известен, поэтому все 89 покупок входят в оба расчёта.

Месяц определяется по дате покупки. По часу из `datetime` выделяются утро (до 12:00), день (с 12:00 до 18:00) и вечер (с 18:00). Границы совпадают с лабораторной № 2. Суммы переводятся в сотые доли денежной единицы и складываются как целые числа. После проверки дат, способов оплаты и сумм в расчёт вошли все 2~623 строки.

#listing("1.1", "Месяц, часть суток и сумма платежа")[
  ```r
  hours <- as.integer(substr(sales$datetime, 12, 13))
  sales <- sales |>
    mutate(
      month = format(date, "%Y-%m"),
      period = cut(
        hours, c(0, 12, 18, 24), labels = period_labels,
        right = FALSE
      ),
      amount_cents = round(100 * money)
    )
  ```
]

#pagebreak()
= Задание 2. Агрегирование и показ сводок в RStudio

В первой сводке строки соответствуют напиткам, столбцы — способам оплаты. Для каждого сочетания `n()` считает число покупок. Во второй сводке строки соответствуют месяцам, столбцы — частям суток. Выручка равна сумме платежей по выбранному сочетанию месяца и части суток. Обе таблицы содержат итоги по строкам и столбцам.

#listing("2.1", "Настройка измерений и расчётной меры")[
  ```r
  pivot$addData(data)
  pivot$addRowDataGroups(
    row, header = row_title, totalCaption = "Всего"
  )
  pivot$addColumnDataGroups(column, totalCaption = "Всего")
  pivot$defineCalculation(
    calculationName = "Measure",
    summariseExpression = calculation, noDataValue = 0
  )
  pivot$evaluatePivot()
  ```
]

#result-table(
  "2.1", "Число покупок по напиткам и способам оплаты",
  (2.25fr, 0.85fr, 1fr, 0.8fr),
  table.header([*Напиток*], [*Картой*], [*Наличными*], [*Всего*]),
  [Американо с молоком], [606], [15], [621],
  [Латте], [593], [25], [618],
  [Капучино], [353], [15], [368],
  [Американо], [313], [14], [327],
  [Кортадо], [242], [5], [247],
  [Горячий шоколад], [200], [6], [206],
  [Какао], [135], [4], [139],
  [Эспрессо], [92], [5], [97],
  [*Всего*], [*2~534*], [*89*], [*2~623*],
)

Картой оплачено 96,6~% покупок. Американо с молоком лидирует по общему числу покупок (621), а среди оплат наличными больше всего покупок латте (25).

Обе сводки просмотрены в RStudio.

#result-table(
  "2.2", "Выручка по месяцам и частям суток, ден. ед.",
  (0.95fr, 1fr, 1fr, 1fr, 1.09fr),
  table.header([*Месяц*], [*Утро*], [*День*], [*Вечер*], [*Всего*]),
  [2024-03], [2~078,50], [4~001,50], [970,20], [7~050,20],
  [2024-04], [1~538,38], [3~529,10], [1~653,08], [6~720,56],
  [2024-05], [2~494,60], [3~372,66], [3~196,16], [9~063,42],
  [2024-06], [2~252,84], [2~201,90], [3~304,02], [7~758,76],
  [2024-07], [2~736,16], [2~065,16], [2~114,62], [6~915,94],
  [2024-08], [3~226,42], [2~322,26], [2~065,16], [7~613,84],
  [2024-09], [3~489,52], [2~969,36], [3~529,76], [9~988,64],
  [2024-10], [4~879,84], [5~135,58], [3~875,74], [13~891,16],
  [2024-11], [2~670,64], [3~709,66], [2~210,24], [8~590,54],
  [2024-12], [2~223,90], [2~097,02], [1~732,12], [6~053,04],
  [*Всего*], [*27~590,80*], [*31~404,20*], [*24~651,10*], [*83~646,10*],
)

Из 83~646,10 ден. ед. на день приходится 31~404,20 ден. ед. Это наибольший итог среди трёх интервалов.

= Задание 3. Форматирование и выгрузка

Для сводки покупок выбран тёмно-синий заголовок, для сводки выручки — бирюзовый. Итоговые значения выделены полужирным. При выгрузке в Excel сводки размещены на отдельных листах, а выручка представлена числами с двумя знаками после запятой.

Те же сводки оформлены для Word средствами `flextable`. В обеих выгрузках сохранены значения и итоги.

#listing("3.1", "Перенос сводки в Excel и оформление для Word")[
  ```r
  purchases_pivot$writeToExcelWorksheet(
    wb = workbook, wsName = "Покупки по оплате",
    topRowNumber = 2L, leftMostColumnNumber = 2L,
    showRowGroupHeaders = TRUE
  )
  purchases_table <- purchases_pivot$asDataFrame(
    rowGroupsAsColumns = TRUE
  )
  word_table(purchases_table, purchase_colours, 0L)
  ```
]

#pagebreak()
= Задание 4. Визуализация

На рисунке 4.1 общая длина столбца показывает число покупок напитка. Цветом обозначен способ оплаты. Почти одинаковые по длине столбцы американо с молоком и латте соответствуют разнице всего в три покупки. Доля наличных остаётся небольшой для всех напитков.

#listing("4.1", "Столбчатая диаграмма покупок")[
  ```r
  purchase_plot <- ggplot(
    purchases_data,
    aes(
      x = purchases,
      y = factor(drink, levels = rev(drink_order)),
      fill = payment
    )
  ) + geom_col(width = 0.7)
  ```
]

#chart(
  "assets/drink-payments.png", "4.1", "Покупки по напиткам и способам оплаты",
)

#pagebreak()
На рисунке 4.2 каждый ряд соответствует одной части суток. Все три ряда достигли максимума в октябре. На дневные часы в этом месяце пришлось 5~135,58 из 13~891,16 ден. ед. Декабрь представлен по 23 число.

#listing("4.2", "Линии выручки по частям суток")[
  ```r
  revenue_plot <- ggplot(
    revenue_data,
    aes(
      x = month, y = amount_cents / 100,
      colour = period, group = period
    )
  ) +
    geom_line(linewidth = 0.9) +
    geom_point(aes(shape = period), size = 2.5)
  ```
]

#chart(
  "assets/part-of-day-revenue.png", "4.2", "Месячная выручка по частям суток",
)

= Задание 5. Проверка результатов и подготовка отчёта

Число покупок и выручка независимо рассчитаны по исходным записям. При сверке суммы сравнивались в сотых долях денежной единицы. Все значения и итоги обеих сводок совпали с контрольными расчётами.

= Заключение

Большинство покупок оплачено картой. Чаще всего покупали американо с молоком и латте. Наибольшая выручка за весь период получена в дневные часы, а самый высокий месячный итог пришёлся на октябрь.
