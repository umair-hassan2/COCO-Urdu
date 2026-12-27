// One Urdu query per block, its top images before training above those after training.
// Filled in by scripts/12_figures.py search_before_after.
#let blue = rgb("#2a78d6")
#let muted = rgb("#666666")
#set page(width: 6.3in, height: auto, margin: (x: 1pt, top: 3pt, bottom: 10pt))
#set text(font: "Fira Sans", size: 8pt, fill: rgb("#191919"), overhang: false)
#set par(leading: 4pt)
#set block(spacing: 8pt)
#let query-w = 122pt
#let photo-w = 60pt
#let photo-h = 43pt

#let thumb(i) = box(width: photo-w, height: photo-h, {
  if i.whole { image(i.img, width: 100%, height: 100%, fit: "contain") } // license allows no changes, so no cropping
  else { place(box(width: photo-w, height: photo-h, clip: true, radius: 2pt, image(i.img, width: 100%, height: 100%, fit: "cover"))) }
  if i.hit { place(rect(width: photo-w, height: photo-h, radius: 2pt, stroke: 2pt + blue)) }
})
#let ordinal(n) = str(n) + if calc.rem(n, 100) in (11, 12, 13) { "th" } else { ("th", "st", "nd", "rd", "th", "th", "th", "th", "th", "th").at(calc.rem(n, 10)) }
#let results(label, l, rank) = (
  text(weight: if label == "After" { 500 } else { 400 }, label),
  stack(dir: ltr, spacing: 5pt, ..l.map(thumb)),
  if rank == 1 { text(weight: 500, fill: blue, ordinal(rank)) } else { text(fill: muted, ordinal(rank)) },
)

#let rows = json("rows.json")
#grid(columns: (query-w, 1fr), column-gutter: 16pt, row-gutter: 5pt,
  align(right, text(fill: muted)[Urdu query]),
  grid(columns: (30pt, 1fr, auto), [], text(fill: muted)[Top 4 images], text(fill: muted)[Rank of correct image]),
)
#for r in rows {
  line(length: 100%, stroke: 0.5pt + rgb("#dfe3e8"))
  grid(columns: (query-w, 1fr), column-gutter: 16pt, align: horizon,
    [
      #block(width: 100%, below: 7pt)[
        #set text(font: "Noto Nastaliq Urdu", size: 10.5pt, lang: "ur", dir: rtl, top-edge: 1em, bottom-edge: -0.55em)
        #set par(leading: 4pt)
        #align(right, r.ur)
      ]
      #block(width: 100%, inset: (left: 16pt), align(right, text(size: 7.5pt, fill: muted, r.en)))
    ],
    grid(columns: (30pt, 1fr, auto), row-gutter: 6pt, align: (left + horizon, left + horizon, right + horizon),
      ..results("Before", r.before_top, r.before), ..results("After", r.after_top, r.after)),
  )
}
