"""Persistence of app-generated data (profiles, thumbs, events, list). The catalogue and MovieLens stay in files."""
import os
import time

from sqlalchemy import JSON, Float, Integer, String, create_engine, delete, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Profile(Base):
    __tablename__ = 'profiles'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(40))
    avatar: Mapped[str] = mapped_column(String(20))
    ml_user: Mapped[int | None] = mapped_column(Integer, nullable=True)
    genres: Mapped[list] = mapped_column(JSON, default=list)
    tagline: Mapped[str] = mapped_column(String(120), default='')
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    @property
    def key(self):
        return f'ml:{self.ml_user}' if self.ml_user else f'p:{self.id}'


class Rating(Base):
    __tablename__ = 'ratings'
    profile_key: Mapped[str] = mapped_column(String(20), primary_key=True)
    item: Mapped[str] = mapped_column(String(20), primary_key=True)
    rating: Mapped[float] = mapped_column(Float)
    ts: Mapped[float] = mapped_column(Float)


class Event(Base):
    __tablename__ = 'events'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    profile_key: Mapped[str] = mapped_column(String(20), index=True)
    item: Mapped[str | None] = mapped_column(String(20), nullable=True)
    type: Mapped[str] = mapped_column(String(30), index=True)
    context: Mapped[dict] = mapped_column(JSON, default=dict)
    ts: Mapped[float] = mapped_column(Float)


class ListItem(Base):
    __tablename__ = 'my_list'
    profile_key: Mapped[str] = mapped_column(String(20), primary_key=True)
    item: Mapped[str] = mapped_column(String(20), primary_key=True)
    ts: Mapped[float] = mapped_column(Float)


class Setting(Base):
    __tablename__ = 'settings'
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)


INTERACTIONS = ('play', 'list_add')


class Store:
    def __init__(self, url=None):
        url = url or os.environ.get('DATABASE_URL', 'sqlite:///cinelab.db')
        for attempt in range(30):
            try:
                self.engine = create_engine(url, pool_pre_ping=True)
                Base.metadata.create_all(self.engine)
                break
            except Exception:
                if attempt == 29:
                    raise
                time.sleep(2)
        self.session = sessionmaker(self.engine, expire_on_commit=False)

    def setting(self, key, default=None):
        with self.session() as s:
            row = s.get(Setting, key)
            return row.value if row else default

    def set_setting(self, key, value):
        with self.session() as s:
            row = s.get(Setting, key)
            if row:
                row.value = value
            else:
                s.add(Setting(key=key, value=value))
            s.commit()

    def anchor(self):
        """Fixed date at which the shifted MovieLens history ends (first start of the app)."""
        value = self.setting('anchor')
        if value is None:
            value = {'ts': time.time() - 86400}
            self.set_setting('anchor', value)
        return value['ts']

    # ---- profiles ----
    def profiles(self):
        with self.session() as s:
            return list(s.scalars(select(Profile).order_by(Profile.id)))

    def profile(self, pid):
        with self.session() as s:
            return s.get(Profile, pid)

    def add_profile(self, **fields):
        with self.session() as s:
            p = Profile(**fields)
            s.add(p)
            s.commit()
            return p

    def update_profile(self, pid, **fields):
        with self.session() as s:
            p = s.get(Profile, pid)
            for k, v in fields.items():
                setattr(p, k, v)
            s.commit()
            return p

    def delete_profile(self, pid):
        with self.session() as s:
            p = s.get(Profile, pid)
            if p:
                key = p.key
                for model in (Rating, Event, ListItem):
                    s.execute(delete(model).where(model.profile_key == key))
                s.delete(p)
                s.commit()

    def clear_history(self, key):
        """Forgets what a profile did in the app (MovieLens ratings live in files and are kept)."""
        with self.session() as s:
            for model in (Rating, Event, ListItem):
                s.execute(delete(model).where(model.profile_key == key))
            s.commit()

    def activity(self, since):
        """Counts per profile and per event type, plus the most recent events."""
        with self.session() as s:
            per_type = dict(s.execute(select(Event.type, func.count()).group_by(Event.type)).all())
            recent_types = dict(s.execute(select(Event.type, func.count()).where(Event.ts >= since).group_by(Event.type)).all())
            ratings = dict(s.execute(select(Rating.profile_key, func.count()).group_by(Rating.profile_key)).all())
            events = dict(s.execute(select(Event.profile_key, func.count()).where(Event.type != 'bandit_impression')
                                    .group_by(Event.profile_key)).all())
            lists = dict(s.execute(select(ListItem.profile_key, func.count()).group_by(ListItem.profile_key)).all())
            last = s.scalars(select(Event).where(Event.type != 'bandit_impression').order_by(Event.id.desc()).limit(25))
            recent = [{'profile_key': e.profile_key, 'item': e.item, 'type': e.type, 'ts': e.ts} for e in last]
        return {'per_type': per_type, 'recent_types': recent_types, 'ratings': ratings, 'events': events,
                'lists': lists, 'recent': recent}

    # ---- interactions ----
    def rate(self, key, item, rating):
        ts = time.time()
        with self.session() as s:
            row = s.get(Rating, (key, item))
            if rating is None:
                if row:
                    s.delete(row)
            elif row:
                row.rating, row.ts = rating, ts
            else:
                s.add(Rating(profile_key=key, item=item, rating=rating, ts=ts))
            s.commit()
        return ts

    def ratings_of(self, key):
        with self.session() as s:
            return {r.item: r.rating for r in s.scalars(select(Rating).where(Rating.profile_key == key))}

    def event(self, key, item, type_, context=None):
        ts = time.time()
        with self.session() as s:
            s.add(Event(profile_key=key, item=item, type=type_, context=context or {}, ts=ts))
            s.commit()
        return ts

    def delete_events(self, types):
        with self.session() as s:
            s.execute(delete(Event).where(Event.type.in_(types)))
            s.commit()

    def bandit_events(self):
        with self.session() as s:
            rows = s.scalars(select(Event).where(Event.type.in_(('bandit_impression', 'bandit_click'))).order_by(Event.id))
            return [{'type': e.type, 'item': e.item, 'context': e.context} for e in rows]

    def events_of(self, key, limit=50):
        with self.session() as s:
            rows = s.scalars(select(Event).where(Event.profile_key == key).order_by(Event.id.desc()).limit(limit))
            return [{'type': e.type, 'item': e.item, 'context': e.context, 'ts': e.ts} for e in rows]

    def interaction_records(self, catalog):
        """(user, item_idx, rating|nan, count, ts) records merged into the training data."""
        out = []
        with self.session() as s:
            for r in s.scalars(select(Rating)):
                if r.item in catalog.index:
                    out.append((r.profile_key, catalog.index[r.item], r.rating, 1.0, r.ts))
            for e in s.scalars(select(Event).where(Event.type.in_(INTERACTIONS))):
                if e.item in catalog.index:
                    out.append((e.profile_key, catalog.index[e.item], float('nan'), 1.0, e.ts))
        return out

    # ---- my list ----
    def my_list(self, key):
        with self.session() as s:
            return [r.item for r in s.scalars(select(ListItem).where(ListItem.profile_key == key).order_by(ListItem.ts.desc()))]

    def toggle_list(self, key, item):
        with self.session() as s:
            row = s.get(ListItem, (key, item))
            if row:
                s.delete(row)
                added = False
            else:
                s.add(ListItem(profile_key=key, item=item, ts=time.time()))
                added = True
            s.commit()
            return added
