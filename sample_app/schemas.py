"""Request / response models for the shop API."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UserCreate(_Strict):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    name: str = Field(min_length=1, max_length=100)


class User(BaseModel):
    id: int
    email: str
    name: str
    created_at: datetime


class Product(BaseModel):
    id: int
    sku: str
    name: str
    description: str
    category: str
    price_cents: int
    stock: int


class CartItemIn(_Strict):
    product_id: int = Field(gt=0)
    quantity: int = Field(default=1, gt=0, le=100)


class CartItem(BaseModel):
    product_id: int
    name: str
    quantity: int
    unit_price_cents: int
    line_total_cents: int


class Cart(BaseModel):
    user_id: int
    items: list[CartItem]
    total_cents: int


class OrderItem(BaseModel):
    product_id: int
    quantity: int
    unit_price_cents: int


class Order(BaseModel):
    id: int
    user_id: int
    total_cents: int
    status: str
    created_at: datetime
    items: list[OrderItem] = []
