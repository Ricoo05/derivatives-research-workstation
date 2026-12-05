import pytest
from fastapi.testclient import TestClient
from backend.app import app
client=TestClient(app)

@pytest.mark.parametrize("module",["workbench","pricing","surface","calibration","risk","scenario","hedging"])
def test_live_endpoint_contracts(module):
    result=client.post("/api/run",json={"module":module,"settings":{"seed":94}})
    assert result.status_code==200,result.text
    assert result.json()["spec"]["settings"]["seed"]==94
    assert result.json()["seconds"]>0

@pytest.mark.parametrize("settings",[{"spot":0},{"seed":-1},{"paths":1025},{"steps":99999},{"rate":"NaN"},{"snapshot":"unknown"}])
def test_bounds(settings):
    assert client.post("/api/run",json={"settings":settings}).status_code==422

def test_rejected_scenario():
    assert client.post("/api/run",json={"module":"scenario","settings":{"vol":.1,"vol_shock":-.2}}).status_code==422
