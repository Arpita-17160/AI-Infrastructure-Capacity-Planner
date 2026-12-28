"""Sample e-commerce application (Phase 1: real workload integration).

A deliberately small FastAPI + PostgreSQL shop. It exists so the capacity
planner can be fed with REAL CPU / RAM / disk / network / request metrics
produced by a real workload (driven by Locust, scraped by Prometheus) instead
of synthetic numbers.
"""
