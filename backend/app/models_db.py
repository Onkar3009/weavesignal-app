"""Database ORM tables matching the WeaveSignal spec."""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db import Base


class Product(Base):
    __tablename__ = "products"

    article_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    product_code: Mapped[str] = mapped_column(String(32), index=True)
    prod_name: Mapped[str] = mapped_column(String(160))
    product_group_name: Mapped[str] = mapped_column(String(80), index=True)
    department_name: Mapped[str] = mapped_column(String(80))
    colour_group_name: Mapped[str] = mapped_column(String(60))
    base_price: Mapped[float] = mapped_column(Float)
    popularity_score: Mapped[float] = mapped_column(Float, default=0.0)
    thumbnail_bytes: Mapped[bytes] = mapped_column(LargeBinary)
    thumbnail_mime: Mapped[str] = mapped_column(String(32), default="image/png")
    embedding_bytes: Mapped[bytes] = mapped_column(LargeBinary)  # float32[512] L2-normalized
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True)


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    display_label: Mapped[str] = mapped_column(String(48), index=True)  # e.g. "Customer #1042"
    external_key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    age: Mapped[float | None] = mapped_column(Float, nullable=True)
    club_member_status: Mapped[str] = mapped_column(String(40), default="Unknown")
    fashion_news_frequency: Mapped[str] = mapped_column(String(40), default="Unknown")
    fav_department: Mapped[str] = mapped_column(String(80), default="Unknown")
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True)


class Purchase(Base):
    __tablename__ = "purchases"
    __table_args__ = (Index("ix_purchases_cust_date", "customer_id", "t_dat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), index=True)
    article_id: Mapped[str] = mapped_column(ForeignKey("products.article_id", ondelete="CASCADE"))
    t_dat: Mapped[str] = mapped_column(String(10))  # YYYY-MM-DD
    price: Mapped[float] = mapped_column(Float)
    sales_channel_id: Mapped[int] = mapped_column(Integer, default=2)


class CustomerScore(Base):
    __tablename__ = "scores"

    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), primary_key=True)
    snapshot_date: Mapped[str] = mapped_column(String(10))
    churn_prob: Mapped[float] = mapped_column(Float, index=True)
    risk_tier: Mapped[str] = mapped_column(String(16), index=True)
    avg_60d_spend: Mapped[float] = mapped_column(Float)
    revenue_at_risk: Mapped[float] = mapped_column(Float, index=True)

    # Stored features for live what-if rescoring
    days_since_last_purchase: Mapped[float] = mapped_column(Float)
    purchase_days_30d: Mapped[float] = mapped_column(Float)
    purchase_days_90d: Mapped[float] = mapped_column(Float)
    purchase_days_180d: Mapped[float] = mapped_column(Float)
    total_spend: Mapped[float] = mapped_column(Float)
    avg_spend: Mapped[float] = mapped_column(Float)
    items_bought: Mapped[float] = mapped_column(Float)
    avg_gap_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    days_since_first_purchase: Mapped[float] = mapped_column(Float)
    online_share: Mapped[float] = mapped_column(Float)
    unique_categories: Mapped[float] = mapped_column(Float)
    spend_trend_90v90: Mapped[float] = mapped_column(Float)
    offers_lately: Mapped[int] = mapped_column(Integer, default=0)

    reasons_json: Mapped[str] = mapped_column(Text)
    rl_state: Mapped[int] = mapped_column(Integer)
    recommended_action: Mapped[str] = mapped_column(String(32))
    q_values_json: Mapped[str] = mapped_column(Text)


class Recommendation(Base):
    __tablename__ = "recommendations"
    __table_args__ = (Index("ix_recs_cust_rank", "customer_id", "rank"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), index=True)
    article_id: Mapped[str] = mapped_column(ForeignKey("products.article_id", ondelete="CASCADE"))
    rank: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)
    visual_score: Mapped[float] = mapped_column(Float)
    popularity_score: Mapped[float] = mapped_column(Float)
