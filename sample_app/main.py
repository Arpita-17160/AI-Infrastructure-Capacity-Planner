"""FastAPI e-commerce sample application.

    uvicorn sample_app.main:app --port 8001            # one worker, see metrics.py
    DATABASE_URL=postgresql://shop:shop@localhost:5432/shop

Endpoints
    GET  /health                         liveness + DB check
    GET  /metrics                        Prometheus metrics
    GET  /products?category=&limit=&offset=
    GET  /products/search?q=
    GET  /products/{id}
    POST /users                          register
    GET  /users/{id}
    POST /users/{id}/cart/items          add to cart
    GET  /users/{id}/cart
    POST /users/{id}/checkout            cart -> order (atomic, locks stock)
    GET  /users/{id}/orders
    GET  /orders/{id}
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Query, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg.errors import ForeignKeyViolation

from sample_app import db, metrics
from sample_app.schemas import Cart, CartItemIn, Order, Product, User, UserCreate
from sample_app.settings import Settings, get_settings

log = logging.getLogger("shop")


async def refresh_gauges(app: FastAPI) -> None:
    """Copy DB-derived values (users, orders, DB size, pool stats) into gauges."""
    stats = await db.db_stats(app.state.pool)
    metrics.REGISTERED_USERS.set(stats["users"])
    metrics.TOTAL_ORDERS.set(stats["orders"])
    metrics.DATABASE_SIZE_BYTES.set(stats["size_bytes"])
    pool_stats = app.state.pool.get_stats()
    metrics.DB_POOL_SIZE.set(pool_stats.get("pool_size", 0))
    metrics.DB_POOL_AVAILABLE.set(pool_stats.get("pool_available", 0))
    metrics.DB_POOL_WAITING.set(pool_stats.get("requests_waiting", 0))


async def _gauge_loop(app: FastAPI, interval: float) -> None:
    while True:
        try:
            await refresh_gauges(app)
        except asyncio.CancelledError:
            raise
        except Exception:  # keep the loop alive if the DB blips
            log.exception("gauge refresh failed")
        await asyncio.sleep(interval)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = db.make_pool(settings)
        await pool.open(wait=True, timeout=30)
        app.state.pool = pool
        await db.init_schema(pool, seed=settings.seed_on_start)
        await refresh_gauges(app)
        task = asyncio.create_task(_gauge_loop(app, settings.gauge_refresh_seconds))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await pool.close()

    app = FastAPI(title="Sample Shop", version="1.0.0", lifespan=lifespan)
    app.add_middleware(metrics.MetricsMiddleware)

    def pool():
        return app.state.pool

    # ---------------------------------------------------------------- ops
    @app.get("/health", tags=["ops"])
    async def health():
        try:
            await db.db_stats(pool())
        except Exception:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable")
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ----------------------------------------------------------- catalogue
    @app.get("/products", response_model=list[Product], tags=["catalogue"])
    async def list_products(
        category: str | None = None,
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        return await db.list_products(pool(), category, limit, offset)

    # declared BEFORE /products/{product_id} so "search" is not parsed as an id
    @app.get("/products/search", response_model=list[Product], tags=["catalogue"])
    async def search_products(q: str = Query(min_length=2, max_length=50), limit: int = Query(20, ge=1, le=100)):
        return await db.search_products(pool(), q, limit)

    @app.get("/products/{product_id}", response_model=Product, tags=["catalogue"])
    async def get_product(product_id: int):
        row = await db.get_product(pool(), product_id)
        if row is None:
            raise HTTPException(404, "product not found")
        return row

    # --------------------------------------------------------------- users
    @app.post("/users", response_model=User, status_code=201, tags=["users"])
    async def create_user(body: UserCreate):
        try:
            return await db.create_user(pool(), body.email, body.name)
        except db.DuplicateEmail:
            raise HTTPException(409, "email already registered")

    @app.get("/users/{user_id}", response_model=User, tags=["users"])
    async def get_user(user_id: int):
        row = await db.get_user(pool(), user_id)
        if row is None:
            raise HTTPException(404, "user not found")
        return row

    # ---------------------------------------------------------------- cart
    @app.post("/users/{user_id}/cart/items", status_code=204, tags=["cart"])
    async def add_to_cart(user_id: int, body: CartItemIn):
        try:
            await db.add_to_cart(pool(), user_id, body.product_id, body.quantity)
        except ForeignKeyViolation:
            raise HTTPException(404, "user or product not found")
        return Response(status_code=204)

    @app.get("/users/{user_id}/cart", response_model=Cart, tags=["cart"])
    async def get_cart(user_id: int):
        items = await db.get_cart(pool(), user_id)
        return {"user_id": user_id, "items": items, "total_cents": sum(i["line_total_cents"] for i in items)}

    # -------------------------------------------------------------- orders
    @app.post("/users/{user_id}/checkout", response_model=Order, status_code=201, tags=["orders"])
    async def checkout(user_id: int):
        try:
            order = await db.checkout(pool(), user_id)
        except db.EmptyCart:
            metrics.CHECKOUT_FAILURES.labels("empty_cart").inc()
            raise HTTPException(400, "cart is empty")
        except db.OutOfStock as exc:
            metrics.CHECKOUT_FAILURES.labels("out_of_stock").inc()
            raise HTTPException(409, str(exc))
        metrics.ORDERS.inc()
        metrics.ORDER_VALUE.inc(order["total_cents"] / 100)
        return order

    @app.get("/users/{user_id}/orders", response_model=list[Order], tags=["orders"])
    async def list_orders(user_id: int, limit: int = Query(10, ge=1, le=100)):
        return await db.list_user_orders(pool(), user_id, limit)

    @app.get("/orders/{order_id}", response_model=Order, tags=["orders"])
    async def get_order(order_id: int):
        row = await db.get_order(pool(), order_id)
        if row is None:
            raise HTTPException(404, "order not found")
        return row

    metrics.init_series(app.routes)
    return app


app = create_app()
