#!/usr/bin/env python3
"""Contact sheet from a neighbours CSV (21_neighbors.py run with --config so image paths are filled):
one block per (concept, query): the query thumbnail, then the teacher's top-k and the student's top-k,
same-concept neighbours framed green, others red. Writes a PNG per concept.

    python scripts/24_contact_sheet.py --csv report/neighbors_inat2021_birds_mobileclip2_s0.csv --out report/sheets --thumb 112
"""
import argparse, csv, os
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont


def thumb(path, size):
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        im = Image.new("RGB", (size, size), (200, 200, 200))
    w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", default="report/sheets")
    ap.add_argument("--thumb", type=int, default=112); ap.add_argument("--pad", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = list(csv.DictReader(open(args.csv)))
    if not rows or not rows[0].get("query_image"):
        raise SystemExit("no image paths in the CSV: re-run 21_neighbors.py with --config configs/<dataset>.yaml")
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        by[r["concept"]][r["query_id"]][r["model"]].append(r)
    T, P = args.thumb, args.pad
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
    for concept, queries in by.items():
        # teacher row first (openclip_* names), then students; labels "T:" / "S:" for the paper figure
        models = sorted({m for q in queries.values() for m in q},
                        key=lambda m: (0 if m.startswith("openclip") else 1, m))
        k = max(len(v) for q in queries.values() for v in q.values())
        W = P + (T + P) * (k + 1) + 140; H = P + len(queries) * (len(models) * (T + P) + P)
        sheet = Image.new("RGB", (W, H), "white"); draw = ImageDraw.Draw(sheet)
        y = P
        for qid, per_model in queries.items():
            for mi, m in enumerate(models):
                nbrs = sorted(per_model.get(m, []), key=lambda r: int(r["rank"]))
                x = P
                lab = ("teacher " if m.startswith("openclip") else "student ") + m.replace("openclip_", "").replace("mobileclip2_", "MC2-")[:12]
                draw.text((x, y + T // 2 - 6), lab, fill="black", font=font); x += 140
                if mi == 0 and nbrs:
                    sheet.paste(thumb(nbrs[0]["query_image"], T), (x, y))
                    draw.rectangle([x, y, x + T - 1, y + T - 1], outline="black", width=3)
                x += T + P
                for r in nbrs:
                    sheet.paste(thumb(r["neighbor_image"], T), (x, y))
                    col = (40, 160, 60) if r["same_concept"] == "1" else (200, 50, 50)
                    draw.rectangle([x, y, x + T - 1, y + T - 1], outline=col, width=3)
                    draw.text((x + 3, y + T - 14), r["neighbor_concept"][:16], fill=col, font=font)
                    x += T + P
                y += T + P
            y += P
        p = os.path.join(args.out, f"{os.path.basename(args.csv)[:-4]}_{concept.replace(' ', '_').replace('/', '_')}.png")
        sheet.save(p); print("wrote", p)


if __name__ == "__main__":
    main()
