"""The bakery's 'backend': plain Python functions. The model never runs these. Your code does.

In a real shop these would hit a database, a POS or a Google Sheet. Here it's a dict and a JSON file.
"""
import json
import os
from datetime import date, timedelta

# Prices in INR. per = what one unit means.
MENU = {
    "chocolate truffle cake": {"price": 850, "per": "1 kg", "lead_days": 1, "eggless_ok": True},
    "red velvet cake":        {"price": 950, "per": "1 kg", "lead_days": 1, "eggless_ok": True},
    "fresh fruit cake":       {"price": 900, "per": "1 kg", "lead_days": 1, "eggless_ok": False},
    "banana walnut bread":    {"price": 320, "per": "loaf", "lead_days": 0, "eggless_ok": True},
    "butter croissant":       {"price": 90,  "per": "piece", "lead_days": 0, "eggless_ok": False},
    "brownie box":            {"price": 480, "per": "box of 6", "lead_days": 0, "eggless_ok": True},
}
EGGLESS_SURCHARGE = 50          # per unit
DAILY_CAKE_CAPACITY = 6         # oven limit: cakes per day
DELIVERY = {"560034": 40, "560095": 40, "560047": 60, "560038": 80}   # pincode -> fee; others = pickup only
FREE_DELIVERY_ABOVE = 1500
ORDERS_FILE = "orders.json"
OWNER_INBOX = "owner_inbox.json"


class ToolError(Exception):
    """A problem the MODEL should hear about and fix (bad item, full day). Not a crash."""


def _orders() -> list[dict]:
    if not os.path.exists(ORDERS_FILE):
        return []
    with open(ORDERS_FILE) as f:
        return json.load(f)

def _order_notifications() -> list[dict]:
    if not os.path.exists(OWNER_INBOX):
        return []
    with open(OWNER_INBOX) as f:
        return json.load(f)


def _item(name: str) -> dict:
    key = name.strip().lower()
    if key not in MENU:
        raise ToolError(f"'{name}' is not on the menu. Menu items: {', '.join(MENU)}")
    return MENU[key]


# ---------- the three tools ----------

def get_menu() -> dict:
    return {"items": MENU, "eggless_surcharge_per_unit": EGGLESS_SURCHARGE,
            "delivery_pincodes": DELIVERY, "free_delivery_above": FREE_DELIVERY_ABOVE}


def check_availability(item: str, date_str: str, quantity: int) -> dict:
    it = _item(item)
    d = date.fromisoformat(date_str)
    if d < date.today() + timedelta(days=it["lead_days"]):
        raise ToolError(f"{item} needs {it['lead_days']} day(s) notice. Earliest date: "
                        f"{date.today() + timedelta(days=it['lead_days'])}")
    if "cake" in item.lower():
        booked = sum(o["quantity"] for o in _orders() if o["date"] == date_str and "cake" in o["item"])
        left = DAILY_CAKE_CAPACITY - booked
        return {"available": quantity <= left, "cakes_left_that_day": left}
    return {"available": True}


def quote_price(item: str, quantity: int, eggless: bool, pincode: str | None) -> dict:
    # Maths in code, never in the model (lesson from build 02).
    it = _item(item)
    if eggless and not it["eggless_ok"]:
        raise ToolError(f"{item} can't be made eggless.")
    subtotal = (it["price"] + (EGGLESS_SURCHARGE if eggless else 0)) * quantity
    if pincode is None:
        fee, mode = 0, "pickup"
    elif pincode in DELIVERY:
        fee, mode = (0 if subtotal > FREE_DELIVERY_ABOVE else DELIVERY[pincode]), "delivery"
    else:
        raise ToolError(f"No delivery to {pincode}. We deliver to {', '.join(DELIVERY)}; otherwise pickup.")
    return {"subtotal": subtotal, "delivery_fee": fee, "total": subtotal + fee, "mode": mode}


def place_order(item: str, quantity: int, date_str: str, eggless: bool, pincode: str | None,
                customer_name: str, phone: str, message_on_cake: str | None) -> dict:
    # Re-check everything. Never trust that the model "already checked".
    if not check_availability(item, date_str, quantity)["available"]:
        raise ToolError(f"Not enough capacity on {date_str}.")
    q = quote_price(item, quantity, eggless, pincode)
    orders = _orders()
    order = {"order_id": f"ORD-{len(orders) + 1:04d}", "item": item.lower(), "quantity": quantity,
             "date": date_str, "eggless": eggless, "pincode": pincode, "customer_name": customer_name,
             "phone": phone, "message_on_cake": message_on_cake,"status": "confirmed_by_owner" , **q}
    orders.append(order)
    with open(ORDERS_FILE, "w") as f:
        json.dump(orders, f, indent=2)
    return order

def notify_owner(order_id: str, phone: str, reason: str | None) -> dict:
    order_notifications = _order_notifications()
    order_notification = {"order_id": order_id, "phone": phone, "reason": reason}
    order_notifications.append(order_notification)
    with open(OWNER_INBOX, "w") as f:
        json.dump(order_notifications, f, indent=2)
    return order_notification
