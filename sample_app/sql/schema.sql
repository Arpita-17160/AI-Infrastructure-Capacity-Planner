-- E-commerce sample schema. Idempotent: safe to run on every start-up.

CREATE TABLE IF NOT EXISTS users (
    id          BIGSERIAL PRIMARY KEY,
    email       TEXT        NOT NULL UNIQUE,
    name        TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS products (
    id           BIGSERIAL PRIMARY KEY,
    sku          TEXT          NOT NULL UNIQUE,
    name         TEXT          NOT NULL,
    description  TEXT          NOT NULL DEFAULT '',
    category     TEXT          NOT NULL,
    price_cents  INTEGER       NOT NULL CHECK (price_cents >= 0),
    stock        INTEGER       NOT NULL CHECK (stock >= 0),
    created_at   TIMESTAMPTZ   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_products_category ON products (category);

CREATE TABLE IF NOT EXISTS cart_items (
    user_id     BIGINT  NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    product_id  BIGINT  NOT NULL REFERENCES products (id),
    quantity    INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (user_id, product_id)
);

CREATE TABLE IF NOT EXISTS orders (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT      NOT NULL REFERENCES users (id),
    total_cents  BIGINT      NOT NULL CHECK (total_cents >= 0),
    status       TEXT        NOT NULL DEFAULT 'paid',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_orders_user ON orders (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS order_items (
    order_id          BIGINT  NOT NULL REFERENCES orders (id) ON DELETE CASCADE,
    product_id        BIGINT  NOT NULL REFERENCES products (id),
    quantity          INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents  INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
