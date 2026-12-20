"""Parquet export and verified round-trip of imported market snapshots."""
import pytest

from backend import market_data
from backend.market_data import snapshot_from_parquet, snapshot_to_parquet
from tests.test_market_data import client, import_chain, market_spec  # noqa: F401  (fixture)


def test_parquet_unavailable_returns_501(market_spec, monkeypatch):  # noqa: F811
    saved = import_chain(market_spec)
    monkeypatch.setattr("backend.app.parquet_available", lambda: False)
    response = client.get(f"/api/market-snapshots/{saved['id']}/parquet")
    assert response.status_code == 501 and "pyarrow" in response.json()["detail"]
    assert client.get("/api/market-snapshots/csv-" + "0"*64 + "/parquet").status_code == 404


try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None
needs_pyarrow = pytest.mark.skipif(pa is None, reason="optional pyarrow dependency not installed")


@needs_pyarrow
def test_parquet_round_trip_preserves_snapshot_and_id(market_spec):  # noqa: F811
    saved = import_chain(market_spec)
    response = client.get(f"/api/market-snapshots/{saved['id']}/parquet")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.apache.parquet"
    stored = client.get(f"/api/market-snapshots/{saved['id']}").json()
    rebuilt = snapshot_from_parquet(response.content)
    assert rebuilt == stored
    import io
    table = pq.read_table(io.BytesIO(response.content))
    assert table.column_names == ["years", "strike", "call_price"]
    assert table.num_rows == len(stored["chain"]["tenors"])*len(stored["chain"]["strikes"])
    assert table.schema.metadata[b"derivws.provenance"] == b'"Imported user data"'


@needs_pyarrow
def test_tampered_parquet_is_rejected(market_spec):  # noqa: F811
    import io
    saved = import_chain(market_spec)
    snapshot = client.get(f"/api/market-snapshots/{saved['id']}").json()
    table = pq.read_table(io.BytesIO(snapshot_to_parquet(snapshot)))
    prices = table.column("call_price").to_pylist()
    prices[0] *= 1.0001
    tampered = table.set_column(2, "call_price", pa.array(prices)).replace_schema_metadata(table.schema.metadata)
    sink = io.BytesIO()
    pq.write_table(tampered, sink)
    with pytest.raises(ValueError, match="do not match the snapshot ID"):
        snapshot_from_parquet(sink.getvalue())
    bare = io.BytesIO()
    pq.write_table(table.replace_schema_metadata({}), bare)
    with pytest.raises(ValueError, match="metadata"):
        snapshot_from_parquet(bare.getvalue())
    with pytest.raises(ValueError, match="Unreadable"):
        snapshot_from_parquet(b"not parquet")
    assert market_data.parquet_available()
