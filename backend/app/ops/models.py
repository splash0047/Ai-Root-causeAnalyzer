"""Workspace records. Telemetry never stores raw logs or arbitrary attributes."""

import time
from sqlalchemy import Column, String, Integer, Float, JSON, Text
from app.database import Base


class Setting(Base):
    __tablename__ = "ops_settings"
    name = Column(String(96), primary_key=True)
    value = Column(Text, nullable=False)
    updated = Column(Float, default=time.time)


class Event(Base):
    __tablename__ = "ops_events"
    uid = Column(String(64), primary_key=True)
    source = Column(String(32), index=True)
    service = Column(String(128), index=True)
    trace = Column(String(100), index=True)
    at = Column(Float, index=True)
    received = Column(Float, default=time.time, index=True)
    incident = Column(String(64), index=True)
    data = Column(JSON, nullable=False)


class Incident(Base):
    __tablename__ = "ops_incidents"
    id = Column(String(64), primary_key=True)
    service = Column(String(128), index=True)
    fingerprint = Column(String(64), index=True)
    state = Column(String(20), default="open")
    severity = Column(String(12))
    opened = Column(Float, index=True)
    last = Column(Float, index=True)
    closed = Column(Float)
    count = Column(Integer, default=1)
    owner = Column(String(100), default="")
    resolution = Column(String(600), default="")
    verified = Column(Integer, default=0)
    data = Column(JSON)


class Task(Base):
    __tablename__ = "ops_tasks"
    id = Column(String(96), primary_key=True)
    kind = Column(String(32))
    due = Column(Float, index=True, default=time.time)
    attempts = Column(Integer, default=0)
    data = Column(JSON)
