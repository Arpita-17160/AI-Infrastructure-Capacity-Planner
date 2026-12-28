-- Catalogue seed: ~2000 products. Only inserts when the table is empty.
INSERT INTO products (sku, name, description, category, price_cents, stock)
SELECT
    'SKU-' || lpad(g::text, 6, '0'),
    (ARRAY['Classic','Modern','Eco','Pro','Mini','Ultra','Smart','Vintage'])[1 + g % 8]
        || ' ' ||
    (ARRAY['Backpack','Lamp','Kettle','Headphones','Notebook','Bottle','Chair','Keyboard',
           'Mug','Speaker'])[1 + (g / 8) % 10]
        || ' ' || g,
    'Sample product number ' || g || '. ' || repeat('Lorem ipsum dolor sit amet. ', 4),
    (ARRAY['electronics','home','kitchen','office','outdoors','books'])[1 + g % 6],
    500 + (g * 37) % 49500,
    1000000
FROM generate_series(1, 2000) AS g
WHERE NOT EXISTS (SELECT 1 FROM products);
