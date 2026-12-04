"""Daily hotel-rate snapshot pipeline.

Collects OTA nightly rates for a fixed hotel universe on a lead-time grid,
producing one CSV per snapshot day under ``data/snapshots/``.
"""
