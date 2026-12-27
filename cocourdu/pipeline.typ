// How COCO-Urdu is built and evaluated. Counts come from scripts/12_figures.py pipeline.
#let d = json("data.json")
#let ink = rgb("#191919")
#let muted = rgb("#555555")
#let blue = rgb("#2a78d6")
#let line-color = rgb("#8a8f98")
#set page(width: 6.3in, height: auto, margin: 1pt)
#set text(font: "Fira Sans", size: 7.5pt, fill: ink)
#set par(leading: 3.5pt, spacing: 5pt)

#let W = 451.6pt
#let gap = 17pt
#let top-w = (W - 3 * gap) / 4
#let top-h = 116pt
#let low-w = (W - 2 * 10pt) / 3
#let drop = 24pt

#let urdu(body, size: 8.6pt, fill: ink) = text(font: "Noto Nastaliq Urdu", size: size, lang: "ur", dir: rtl, fill: fill, top-edge: 1em, bottom-edge: -0.55em, body)
#let card(w, h, title, body, fill: rgb("#f4f6f9"), stroke: 0.6pt + rgb("#d5dae1"), title-fill: ink) = box(width: w, height: h, fill: fill, stroke: stroke, radius: 3pt, inset: (x: 7pt, y: 7pt), clip: true)[
  #text(weight: 500, size: 8.5pt, fill: title-fill, title)
  #v(1pt)
  #body
]
#let count(n, what, fill: ink, sub: muted) = [#text(weight: 500, fill: fill, n) #text(fill: sub, what)]
#let head(dir) = if dir == "right" { polygon(fill: line-color, (0pt, 0pt), (4.5pt, 2.5pt), (0pt, 5pt)) } else { polygon(fill: line-color, (0pt, 0pt), (5pt, 0pt), (2.5pt, 4.5pt)) }
#let arrow = box(width: gap, height: top-h, {
  place(dx: 3pt, dy: top-h / 2, line(length: gap - 9pt, stroke: 0.9pt + line-color))
  place(dx: gap - 7pt, dy: top-h / 2 - 2.5pt, head("right"))
})

#stack(dir: ltr,
  card(top-w, top-h, "1. MS-COCO")[
    #count(d.src_images, "images") \
    #count(d.src_captions, "English captions")
    #v(1fr)
    #box(width: 100%, height: 42pt, clip: true, radius: 2pt, image(d.photo, width: 100%, height: 100%, fit: "cover"))
    #text(fill: muted, size: 7pt, d.en)
  ],
  arrow,
  card(top-w, top-h, "2. Translate")[
    #text(fill: muted)[Gemma 3 27B, 4-bit] \
    #count(d.src_captions, "Urdu captions")
    #v(1fr)
    #align(right, urdu(d.ur))
  ],
  arrow,
  card(top-w, top-h, "3. Clean")[
    #count(d.removed, "captions removed") \
    #count(d.script_pct, "wrong script fixed") \
    #count(d.words_pct, "wrong words fixed")
    #v(1fr)
    #align(center, grid(columns: (auto, auto, auto), column-gutter: 9pt, row-gutter: 5pt, align: center + horizon,
      urdu(size: 11pt, fill: line-color)[زیرہ], text(fill: line-color, size: 9pt)[→], urdu(size: 11pt)[زرافہ],
      text(fill: muted, size: 7pt)[cumin], [], text(fill: muted, size: 7pt)[giraffe],
    ))
  ],
  arrow,
  card(top-w, top-h, "4. COCO-Urdu", fill: blue, stroke: none, title-fill: white)[
    #set text(fill: white)
    #v(1fr)
    #text(size: 15pt, weight: 500, d.captions) \
    Urdu captions
    #v(5pt)
    #text(size: 15pt, weight: 500, d.images) \
    images
    #v(1fr)
  ],
)
#v(0pt, weak: true)
#block(width: W, height: drop, above: 0pt, below: 0pt, {
  let s = 0.9pt + line-color
  let from = W - top-w / 2
  let xs = range(3).map(i => low-w / 2 + i * (low-w + 10pt))
  place(line(start: (from, 2pt), end: (from, 11pt), stroke: s))
  place(line(start: (xs.at(0), 11pt), end: (from, 11pt), stroke: s))
  for x in xs {
    place(line(start: (x, 11pt), end: (x, drop - 6pt), stroke: s))
    place(dx: x - 2.5pt, dy: drop - 6.5pt, head("down"))
  }
})
#stack(dir: ltr, spacing: 10pt,
  card(low-w, 44pt, "Quality estimation", fill: white)[
    #text(fill: muted)[COMET-Kiwi, no references needed] \
    #count("all " + d.captions, "captions")
  ],
  card(low-w, 44pt, "Human evaluation", fill: white)[
    #text(fill: muted)[Adequacy and fluency, 0–100] \
    #count(d.study, "captions") #h(3pt) #count(d.raters, "raters") #h(3pt) #count(d.ratings, "ratings")
  ],
  card(low-w, 44pt, "Retrieval, 3 models", fill: white)[
    #count("Train", d.train_images + " images, " + d.train_captions + " captions") \
    #count("Test", d.test_images + " images, " + d.test_captions + " captions")
  ],
)
