import json
from pathlib import Path

DAY_MS = 86_400_000
START_MS = 1_700_000_000_000
records = []


def add_product(product_id, ratings, tied_positions=None):
    tied_positions = tied_positions or {}
    for position, rating in enumerate(ratings):
        day = tied_positions.get(position, position)
        records.append({
            "parent_asin": product_id,
            "asin": f"{product_id}-variant",
            "user_id": f"{product_id}-reviewer-{position}",
            "timestamp": START_MS + day * DAY_MS,
            "rating": rating,
        })


normal = [5, 5, 4, 5, 3, 5, 4, 4, 5, 5, 4, 2, 5, 4, 4]
risk = [5, 5, 4, 5, 3, 5, 4, 2, 5, 1, 4, 2, 5, 1, 4]
for number in range(1, 11):
    add_product(f"NORMAL-{number:02}", normal)
    add_product(f"RISK-{number:02}", risk)

add_product("UNDER-15", normal[:14])
add_product("TIE-10", normal, {9: 8})
add_product("TIE-16", normal + [5], {15: 14})
records.append(records[0].copy())

path = Path("data/fixtures/reviews.jsonl")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as destination:
    for record in reversed(records):
        destination.write(json.dumps(record) + "\n")
    destination.write("{bad json\n")
