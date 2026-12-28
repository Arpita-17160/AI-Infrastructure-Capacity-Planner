"""Locust load test for the sample shop.

Simulates three kinds of visitors (mix set by the `weight`s below):

    Browser  (70%)  browses categories and product pages, searches
    Shopper  (20%)  registers, fills a cart, checks out
    Returning(10%)  registers, looks at its order history

Every simulated visitor registers a new account when it starts, so the shop's
`shop_registered_users` gauge (the planner's `users` driver) grows during a
long run, like a real user base.

Run the web UI           locust -f loadtest/locustfile.py --host http://localhost:8001
Headless, fixed load     locust -f loadtest/locustfile.py --host http://localhost:8001 \
                               --headless -u 50 -r 5 -t 30m
Headless, daily cycle    LOCUST_SHAPE=daily locust -f loadtest/locustfile.py \
                               --host http://localhost:8001 --headless

Daily-cycle shape (LOCUST_SHAPE=daily) - realistic traffic for forecasting:
    DAY_SECONDS   length of one simulated "day" in real seconds (default 86400).
                  Use 3600 to squeeze a day into an hour for a quick demo. NOTE: the
                  planner aggregates by wall-clock HOUR, so for training data that
                  looks like real days leave this at 86400.
    PEAK_USERS    concurrent users at the afternoon peak            (default 60)
    MIN_USERS     concurrent users at the quietest hour             (default 8)
    WEEKEND_FACTOR  multiplier on Sat/Sun load                      (default 0.8)
    DAILY_GROWTH_PCT  compounding growth of load per simulated day  (default 0.5)
"""
from __future__ import annotations

import math
import os
import random
import time
import uuid

from locust import HttpUser, LoadTestShape, between, task

CATEGORIES = ["electronics", "home", "kitchen", "office", "outdoors", "books"]
SEARCH_TERMS = ["backpack", "lamp", "kettle", "headphones", "notebook", "bottle", "chair", "keyboard", "mug", "speaker"]
MAX_PRODUCT_ID = 2000          # seed.sql creates products 1..2000


class ShopUser(HttpUser):
    """Base class: registers an account on start."""

    abstract = True
    wait_time = between(1, 4)

    user_id: int | None = None

    def on_start(self) -> None:
        email = f"load-{uuid.uuid4().hex}@example.com"
        with self.client.post("/users", json={"email": email, "name": "Load Tester"},
                              name="/users", catch_response=True) as resp:
            if resp.status_code == 201:
                self.user_id = resp.json()["id"]
            else:
                resp.failure(f"registration failed: {resp.status_code}")

    # helpers ---------------------------------------------------------------
    def _random_product_id(self) -> int:
        return random.randint(1, MAX_PRODUCT_ID)

    def _browse_category(self) -> None:
        self.client.get("/products", params={"category": random.choice(CATEGORIES), "limit": 20},
                        name="/products?category")

    def _view_product(self) -> None:
        self.client.get(f"/products/{self._random_product_id()}", name="/products/[id]")


class Browser(ShopUser):
    weight = 7

    @task(5)
    def browse(self) -> None:
        self._browse_category()

    @task(4)
    def view_product(self) -> None:
        self._view_product()

    @task(2)
    def search(self) -> None:
        self.client.get("/products/search", params={"q": random.choice(SEARCH_TERMS)}, name="/products/search")


class Shopper(ShopUser):
    weight = 2

    @task
    def purchase_flow(self) -> None:
        if self.user_id is None:
            return
        self._browse_category()
        for _ in range(random.randint(1, 4)):
            self._view_product()
            self.client.post(f"/users/{self.user_id}/cart/items",
                             json={"product_id": self._random_product_id(), "quantity": random.randint(1, 3)},
                             name="/users/[id]/cart/items")
        self.client.get(f"/users/{self.user_id}/cart", name="/users/[id]/cart")
        self.client.post(f"/users/{self.user_id}/checkout", name="/users/[id]/checkout")


class Returning(ShopUser):
    weight = 1

    @task
    def order_history(self) -> None:
        if self.user_id is None:
            return
        self.client.get(f"/users/{self.user_id}/orders", name="/users/[id]/orders")
        self._browse_category()


# --------------------------------------------------------------------------
# Optional daily traffic cycle (only active when LOCUST_SHAPE=daily)
# --------------------------------------------------------------------------
if os.getenv("LOCUST_SHAPE", "").lower() == "daily":

    class DailyCycle(LoadTestShape):
        """Diurnal sine-like curve peaking mid-afternoon, lower on weekends, slowly growing."""

        day_seconds = float(os.getenv("DAY_SECONDS", 86400))
        peak = float(os.getenv("PEAK_USERS", 60))
        floor = float(os.getenv("MIN_USERS", 8))
        weekend_factor = float(os.getenv("WEEKEND_FACTOR", 0.8))
        daily_growth = float(os.getenv("DAILY_GROWTH_PCT", 0.5)) / 100.0

        def tick(self):
            run_time = self.get_run_time()
            sim_days = run_time / self.day_seconds
            hour = (sim_days % 1.0) * 24.0
            # smooth bump centred on 14:00 (same shape as the synthetic dataset)
            diurnal = 0.3 + 0.7 * math.exp(-0.5 * ((hour - 14.0) / 4.5) ** 2)
            weekday = time.localtime().tm_wday if self.day_seconds >= 86400 else int(sim_days) % 7
            weekend = self.weekend_factor if weekday >= 5 else 1.0
            growth = (1.0 + self.daily_growth) ** sim_days
            scale = (diurnal - 0.3) / 0.7          # 0 at the quietest hour .. 1 at the peak
            users = (self.floor + (self.peak - self.floor) * scale) * weekend * growth
            return max(1, round(users)), 5      # (target users, spawn rate / sec)
