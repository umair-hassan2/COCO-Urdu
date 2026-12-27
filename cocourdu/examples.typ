// Photo cards with an English caption and its Urdu translation. Filled in by scripts/12_figures.py dataset_examples.
#set page(width: 6.3in, height: auto, margin: 1pt)
#set text(font: "Fira Sans", size: 7.5pt, fill: rgb("#191919"))
#let card(c) = block(breakable: false)[
  #block(width: 100%, height: 1.36in, clip: true, radius: 2pt, image(c.img, width: 100%, height: 100%, fit: "cover"))
  #v(-5pt)
  #text(fill: rgb("#555555"), c.en)
  #v(-0.5pt)
  #block(width: 100%)[
    #set text(font: "Noto Nastaliq Urdu", size: 8.6pt, lang: "ur", dir: rtl, top-edge: 1em, bottom-edge: -0.55em)
    #set par(leading: 3pt)
    #align(right, c.ur)
  ]
]
#grid(columns: (1fr,) * 3, column-gutter: 9pt, row-gutter: 9pt, ..json("cards.json").map(card))
