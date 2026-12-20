"""Immutable user-imported European call chains for Heston calibration."""

from contextlib import closing
import csv
from datetime import timezone
from hashlib import sha256
import io
import json
from math import exp, isfinite
import sqlite3
from typing import Literal

from pydantic import AwareDatetime, Field

from .schemas import StrictModel

MAX_REQUEST_BYTES = 65_536
MAX_QUOTES = 256
FIELDS = ("years", "strike", "call_price")


class ChainImport(StrictModel):
    symbol: str = Field(pattern=r"^[A-Z][A-Z0-9.-]{0,19}$")
    source: str = Field(min_length=1, max_length=120, pattern=r"\S")
    as_of: AwareDatetime
    currency: Literal["USD"] = "USD"
    spot: float = Field(ge=1, le=10000)
    rate: float = Field(ge=-.1, le=.25)
    dividend: float = Field(ge=0, le=.2)
    csv: str = Field(min_length=1, max_length=MAX_REQUEST_BYTES)


def build_snapshot(spec: ChainImport):
    """Normalize row ordering and timestamps before computing the snapshot ID."""
    reader = csv.reader(io.StringIO(spec.csv, newline=""), strict=True)
    quotes = {}
    try:
        if next(reader, None) != list(FIELDS):
            raise ValueError("Expected CSV columns: years,strike,call_price")
        for row in reader:
            line = reader.line_num
            if len(row) != len(FIELDS):
                raise ValueError(f"Line {line} must contain maturity, strike and call price")
            try:
                years, strike, price = map(float, row)
            except ValueError as exc:
                raise ValueError(f"Line {line} must contain three numbers") from exc
            if not (0.02 <= years <= 5 and 1 <= strike <= 10000 and isfinite(price)):
                raise ValueError(f"Line {line} contains a quote outside the supported input range")
            prepaid = spec.spot * exp(-spec.dividend * years)
            lower = max(prepaid - strike * exp(-spec.rate * years), 0.)
            if not lower <= price <= prepaid:
                raise ValueError(f"Line {line} violates European call bounds")
            if (years, strike) in quotes:
                raise ValueError(f"Line {line} duplicates a maturity and strike")
            if len(quotes) >= MAX_QUOTES:
                raise ValueError(f"An option chain may contain at most {MAX_QUOTES} quotes")
            quotes[years, strike] = float(price or 0)
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV at line {reader.line_num}") from exc
    tenors = sorted({key[0] for key in quotes})
    strikes = sorted({key[1] for key in quotes})
    if len(tenors) < 2 or len(strikes) < 3 or len(tenors) * len(strikes) != len(quotes):
        raise ValueError("Supply a complete grid with at least two maturities and three strikes")

    try:
        as_of = spec.as_of.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError) as exc:
        raise ValueError("Snapshot timestamp cannot be represented in UTC") from exc

    snapshot = dict(
        schema_version=1,
        symbol=spec.symbol,
        provenance="Imported user data",
        source=spec.source.strip(),
        as_of=as_of,
        currency=spec.currency,
        settings=dict(spot=spec.spot, rate=spec.rate or 0., dividend=spec.dividend or 0.),
        chain=dict(tenors=tenors, strikes=strikes, prices=[[quotes[t, k] for k in strikes] for t in tenors]),
    )
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)
    snapshot["id"] = "csv-" + sha256(canonical.encode("utf8")).hexdigest()
    return snapshot


def _connect(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS market_snapshots (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    return connection


def store_snapshot(path, snapshot):
    """Keep previous versions and make reimporting identical data idempotent."""
    with closing(_connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO market_snapshots VALUES(?,?) ON CONFLICT(id) DO NOTHING",
            (snapshot["id"], json.dumps(snapshot, allow_nan=False)),
        )


def load_snapshot(path, uid):
    with closing(_connect(path)) as connection:
        row = connection.execute("SELECT payload FROM market_snapshots WHERE id=?", (uid,)).fetchone()
    return json.loads(row[0]) if row else None


def list_snapshots(path):
    with closing(_connect(path)) as connection:
        rows = connection.execute("SELECT payload FROM market_snapshots ORDER BY rowid DESC LIMIT 100").fetchall()
    return [{key: value for key, value in json.loads(row[0]).items() if key not in ("chain", "settings")}
            for row in rows]


PARQUET_METADATA = ("id", "schema_version", "symbol", "provenance", "source", "as_of", "currency")


def parquet_available():
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def snapshot_to_parquet(snapshot):
    """Write a stored snapshot as long-format Parquet with its provenance in the schema metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    chain = snapshot["chain"]
    rows = [(t, k, p) for t, row in zip(chain["tenors"], chain["prices"]) for k, p in zip(chain["strikes"], row)]
    columns = list(zip(*rows))
    metadata = {f"derivws.{key}": json.dumps(snapshot[key]) for key in PARQUET_METADATA}
    metadata["derivws.settings"] = json.dumps(snapshot["settings"], sort_keys=True)
    table = pa.table({name: pa.array(values, pa.float64()) for name, values in zip(FIELDS, columns)})
    table = table.replace_schema_metadata(metadata)
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue()


def snapshot_from_parquet(data):
    """Rebuild a snapshot from Parquet, revalidating every quote and checking the content ID."""
    import pyarrow.parquet as pq

    try:
        table = pq.read_table(io.BytesIO(data))
    except Exception as exc:  # pyarrow raises several unrelated exception types for corrupt input
        raise ValueError("Unreadable Parquet file") from exc
    if table.column_names != list(FIELDS):
        raise ValueError("Expected Parquet columns: years,strike,call_price")
    raw = {key.decode(): value.decode() for key, value in (table.schema.metadata or {}).items()}
    try:
        meta = {key: json.loads(raw[f"derivws.{key}"]) for key in PARQUET_METADATA}
        settings = json.loads(raw["derivws.settings"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Parquet file lacks workstation snapshot metadata") from exc
    if meta["schema_version"] != 1:
        raise ValueError("Unsupported snapshot schema version")
    if table.num_rows > MAX_QUOTES:
        raise ValueError(f"An option chain may contain at most {MAX_QUOTES} quotes")
    data_rows = zip(*(table.column(name).to_pylist() for name in FIELDS))
    body = "\n".join([",".join(FIELDS)] + [",".join(repr(float(x)) for x in row) for row in data_rows])
    rebuilt = build_snapshot(ChainImport(symbol=meta["symbol"], source=meta["source"], as_of=meta["as_of"],
                                         currency=meta["currency"], csv=body, **settings))
    if rebuilt["id"] != meta["id"]:
        raise ValueError("Parquet contents do not match the snapshot ID in its metadata")
    return rebuilt
