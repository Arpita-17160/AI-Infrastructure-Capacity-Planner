"""PostgreSQL access for the shop (psycopg 3, async connection pool).

All SQL lives here as module-level constants so it can be read - and run
against a real PostgreSQL with psql - without starting the web app.
"""
from __future__ import annotations

from typing import Any

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from sample_app.settings import SQL_DIR, Settings

Row = dict[str, Any]

# --------------------------------------------------------------------- SQL
SQL_LIST_PRODUCTS = """
    SELECT id, sku, name, description, category, price_cents, stock
    FROM products
    WHERE (%(category)s::text IS NULL OR category = %(category)s)
    ORDER BY id
    LIMIT %(limit)s OFFSET %(offset)s
"""
SQL_GET_PRODUCT = """
    SELECT id, sku, name, description, category, price_cents, stock
    FROM products WHERE id = %s
"""
# Deliberately a sequential ILIKE scan: a realistically "expensive" endpoint,
# so the load test produces a visible CPU / DB signal.
SQL_SEARCH_PRODUCTS = """
    SELECT id, sku, name, description, category, price_cents, stock
    FROM products
    WHERE name ILIKE %(pattern)s OR description ILIKE %(pattern)s
    ORDER BY id
    LIMIT %(limit)s
"""
SQL_CREATE_USER = """
    INSERT INTO users (email, name) VALUES (%s, %s)
    RETURNING id, email, name, created_at
"""
SQL_GET_USER = "SELECT id, email, name, created_at FROM users WHERE id = %s"

SQL_UPSERT_CART_ITEM = """
    INSERT INTO cart_items (user_id, product_id, quantity) VALUES (%s, %s, %s)
    ON CONFLICT (user_id, product_id)
    DO UPDATE SET quantity = LEAST(cart_items.quantity + EXCLUDED.quantity, 100)
"""
SQL_GET_CART = """
    SELECT ci.product_id, p.name, ci.quantity,
           p.price_cents AS unit_price_cents,
           (ci.quantity * p.price_cents)::bigint AS line_total_cents
    FROM cart_items ci JOIN products p ON p.id = ci.product_id
    WHERE ci.user_id = %s
    ORDER BY ci.product_id
"""
# Locks the product rows in id order (avoids deadlocks between concurrent checkouts)
SQL_LOCK_CART_PRODUCTS = """
    SELECT ci.product_id, ci.quantity, p.price_cents, p.stock
    FROM cart_items ci JOIN products p ON p.id = ci.product_id
    WHERE ci.user_id = %s
    ORDER BY ci.product_id
    FOR UPDATE OF p
"""
SQL_INSERT_ORDER = """
    INSERT INTO orders (user_id, total_cents) VALUES (%s, %s)
    RETURNING id, user_id, total_cents, status, created_at
"""
SQL_INSERT_ORDER_ITEM = """
    INSERT INTO order_items (order_id, product_id, quantity, unit_price_cents)
    VALUES (%s, %s, %s, %s)
"""
SQL_DECREMENT_STOCK = "UPDATE products SET stock = stock - %s WHERE id = %s"
SQL_CLEAR_CART = "DELETE FROM cart_items WHERE user_id = %s"
SQL_GET_ORDER = "SELECT id, user_id, total_cents, status, created_at FROM orders WHERE id = %s"
SQL_ORDER_ITEMS = """
    SELECT product_id, quantity, unit_price_cents FROM order_items
    WHERE order_id = %s ORDER BY product_id
"""
SQL_USER_ORDERS = """
    SELECT id, user_id, total_cents, status, created_at FROM orders
    WHERE user_id = %s ORDER BY created_at DESC LIMIT %s
"""
SQL_DB_STATS = """
    SELECT (SELECT count(*) FROM users)  AS users,
           (SELECT count(*) FROM orders) AS orders,
           pg_database_size(current_database()) AS size_bytes
"""


# ------------------------------------------------------------------ errors
class DuplicateEmail(Exception):
    pass


class EmptyCart(Exception):
    pass


class OutOfStock(Exception):
    def __init__(self, product_id: int) -> None:
        super().__init__(f"product {product_id} is out of stock")
        self.product_id = product_id


# -------------------------------------------------------------------- pool
def make_pool(settings: Settings) -> AsyncConnectionPool:
    """Create (but do not open) the pool; the app opens it in its lifespan."""
    return AsyncConnectionPool(
        settings.database_url,
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        kwargs={"row_factory": dict_row},
        open=False,
    )


async def init_schema(pool: AsyncConnectionPool, seed: bool = True) -> None:
    """Create tables (and the product catalogue on first run). Idempotent."""
    files = ["schema.sql"] + (["seed.sql"] if seed else [])
    async with pool.connection() as conn:
        for name in files:
            await conn.execute((SQL_DIR / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------- repository
async def list_products(pool, category: str | None, limit: int, offset: int) -> list[Row]:
    async with pool.connection() as conn:
        cur = await conn.execute(
            SQL_LIST_PRODUCTS, {"category": category, "limit": limit, "offset": offset}
        )
        return await cur.fetchall()


async def get_product(pool, product_id: int) -> Row | None:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_GET_PRODUCT, (product_id,))
        return await cur.fetchone()


async def search_products(pool, q: str, limit: int) -> list[Row]:
    # escape LIKE wildcards in user input
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_SEARCH_PRODUCTS, {"pattern": f"%{escaped}%", "limit": limit})
        return await cur.fetchall()


async def create_user(pool, email: str, name: str) -> Row:
    try:
        async with pool.connection() as conn:
            cur = await conn.execute(SQL_CREATE_USER, (email.lower(), name))
            return await cur.fetchone()
    except UniqueViolation as exc:
        raise DuplicateEmail(email) from exc


async def get_user(pool, user_id: int) -> Row | None:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_GET_USER, (user_id,))
        return await cur.fetchone()


async def add_to_cart(pool, user_id: int, product_id: int, quantity: int) -> None:
    """Raises psycopg.errors.ForeignKeyViolation for an unknown user/product."""
    async with pool.connection() as conn:
        await conn.execute(SQL_UPSERT_CART_ITEM, (user_id, product_id, quantity))


async def get_cart(pool, user_id: int) -> list[Row]:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_GET_CART, (user_id,))
        return await cur.fetchall()


async def checkout(pool, user_id: int) -> Row:
    """Turn the user's cart into an order, atomically.

    Raises EmptyCart or OutOfStock; in both cases nothing is changed.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            cur = await conn.execute(SQL_LOCK_CART_PRODUCTS, (user_id,))
            lines = await cur.fetchall()
            if not lines:
                raise EmptyCart()
            for line in lines:
                if line["stock"] < line["quantity"]:
                    raise OutOfStock(line["product_id"])

            total = sum(line["quantity"] * line["price_cents"] for line in lines)
            cur = await conn.execute(SQL_INSERT_ORDER, (user_id, total))
            order = await cur.fetchone()
            for line in lines:
                await conn.execute(
                    SQL_INSERT_ORDER_ITEM,
                    (order["id"], line["product_id"], line["quantity"], line["price_cents"]),
                )
                await conn.execute(SQL_DECREMENT_STOCK, (line["quantity"], line["product_id"]))
            await conn.execute(SQL_CLEAR_CART, (user_id,))
    order["items"] = [
        {"product_id": l["product_id"], "quantity": l["quantity"], "unit_price_cents": l["price_cents"]}
        for l in lines
    ]
    return order


async def get_order(pool, order_id: int) -> Row | None:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_GET_ORDER, (order_id,))
        order = await cur.fetchone()
        if order is None:
            return None
        cur = await conn.execute(SQL_ORDER_ITEMS, (order_id,))
        order["items"] = await cur.fetchall()
        return order


async def list_user_orders(pool, user_id: int, limit: int) -> list[Row]:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_USER_ORDERS, (user_id, limit))
        return await cur.fetchall()


async def db_stats(pool) -> Row:
    async with pool.connection() as conn:
        cur = await conn.execute(SQL_DB_STATS)
        return await cur.fetchone()
