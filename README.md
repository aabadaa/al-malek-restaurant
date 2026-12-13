# مطعم الملك — Al Malek restaurant ordering site

A static, single-page ordering site for Al Malek restaurant (eastern cooking and grills).
Customers pick dishes, see the order laid out to scale on a table, and send it to the
restaurant as a ready WhatsApp message. There is no server and no payment: the cart lives
in the visitor's browser.

## How it works

1. **Menu** – each dish has a picture. Dishes with a لحم / دجاج choice switch picture with the choice.
2. **Cart (سفرتك)** – quantities, name, delivery or pickup, address, notes. Saved in `localStorage`.
3. **Table view** – before sending, the order is drawn from above on a table, with one
   tray or plate for each one ordered, next to a normal dinner plate and a 50 cm scale bar.
4. **Send** – a `https://wa.me/<number>?text=<order>` link opens WhatsApp with the order typed in. The cart is then
   cleared; the sent message stays on screen until that view is closed, in case WhatsApp did not open.

## Files

| Path | What it is |
|---|---|
| `index.html` | The whole site: markup, styles and script |
| `img/tray.jpg` | The spinning tray in the header |
| `img/table.jpg` | The table surface in the table view |
| `img/dishes/*.jpg` | One picture per dish and per meat / chicken choice |
| `img/dishes/*-pieces.jpg` | Kibbeh for the table view, where each piece can be shown or hidden |
| `credits.html` | Photo sources and licences. Update it when a photo changes |
| `tools/` | Python scripts that generated the current stand-in pictures |

## Still to confirm with the restaurant

The page carries a visible draft note until these are settled.

- **Photos.** The dish photos are freely licensed pictures of the same or a similar dish, not the
  restaurant's own food. Replace the files in `img/dishes/` with real photos under the same names:
  square, shot from directly above, with the tray or plate filling the frame. Then remove that photo
  from `credits.html`.
- **Prices.** None are set, so the page says the restaurant confirms the price on WhatsApp.
- **Tray and plate sizes.** The `SERVING` table in the script is a guess.

## Editing

Everything is in `index.html`.

- **WhatsApp number and currency:** `CONFIG` at the top of the script.
- **A dish:** one `<li class="dish">` block. Copy a block to add one.
  - `data-id` – unique ASCII id. Keep it stable; saved carts use it.
  - `data-name` – the name shown in the cart and written in the WhatsApp message.
  - `data-unit` – `mansaf` (a tray for 4 to 10 people, or a single takeaway plate), `kg` (steps of 0.5),
    `bird` (a whole chicken), `piece` or `meal`.
  - `data-price` – a number per unit, or empty. Once every dish in a cart has a price, the
    total appears in the cart and in the message.
  - `data-price-meal` – mansaf only: the price of a single plate. `data-price` is then per person on a tray.
  - `data-plate` – `piece` only: how many pieces one plate holds in the table view.
  - `data-from` – `piece` only: the angle where the first piece starts in the picture.
    For round pieces use `data-spots` instead: the centre of each piece, in %. With a new photo, update or remove these.
  - `data-img` – the dish picture.
  - A choice (لحم / دجاج) is a radio input, and each may carry its own `data-price` and `data-img`.
- **Serving sizes:** `SERVING` in the script holds the diameters in cm. `PEOPLE` holds the smallest and largest tray.
- **Draft notes:** search for `DRAFT NOTE` and delete those two elements when the content is confirmed.

## Regenerating the stand-in pictures

Needs Python 3 with `numpy` and `opencv-python`.

```sh
python3 tools/tray.py img/tray.jpg 960          # header tray
# name the dishes: without names it draws all of them over the photos
python3 tools/dishes.py img/dishes 512 kibbeh-mabroumeh,kibbeh-fried-pieces,kibbeh-grilled-pieces
python3 tools/table.py img/table.jpg            # table surface
```

## Hosting

Any static host works. On GitHub Pages, serve the repository root of the `main` branch.
