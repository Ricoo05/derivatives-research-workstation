"""Run from the repository root against the built frontend and live backend."""
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Thread
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def capture(page, path):
    # Place the status bar after the content in the full-page evidence.
    page.screenshot(path=path, full_page=True,
                    style=".app { padding-bottom: 0 } footer { position: static }")


def accept(page, url, screenshots):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def run_calc(trigger, module=None):
        def match(r):
            if r.request.method != "POST":
                return False
            if not (r.url.endswith("/api/run") or r.url.endswith("/api/jobs")):
                return False
            if module is None:
                return True
            try:
                return r.request.post_data_json.get("module") == module
            except Exception:
                return False

        with page.expect_response(match) as response:
            trigger()
        resp = response.value
        if resp.url.endswith("/api/run"):
            return resp.status, resp.json()
        job = resp.json()
        if resp.status != 202:
            return resp.status, job
        expect(page.get_by_role("button", name="Cancel calculation")).to_be_hidden(timeout=60000)
        expect(page.locator("footer")).to_contain_text("Tasks: Idle", timeout=60000)
        with urlopen(f"{url}/api/jobs/{job['id']}", timeout=5) as handle:
            final_job = json.loads(handle.read().decode("utf8"))
        if final_job["status"] == "succeeded":
            return 200, final_job["payload"]
        if final_job["status"] == "cancelled":
            return 499, {"detail": "Calculation cancelled"}
        return 422, {"detail": final_job.get("error") or "Calculation failed"}

    def navigation(name, module, heading):
        status, payload = run_calc(
            lambda: page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click(),
            module=module,
        )
        assert status == 200, payload
        expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
        return payload

    with page.expect_response("**/api/snapshot") as market, page.expect_response("**/api/run") as full_truncation:
        page.goto(url)
    assert market.value.json()["id"] == "SYN-EQ-01"
    expect(page.get_by_text("Synthetic simulation data", exact=False)).to_be_visible()
    expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=20000)
    expect(page.get_by_role("heading", name="Heston stochastic volatility")).to_be_visible()
    expect(page.get_by_role("heading", name="MC convergence")).to_be_visible()
    supplemental = page.get_by_text("Terminal distribution and valuation", exact=True)
    terminal = page.get_by_role("heading", name="Terminal distribution", exact=True)
    expect(terminal).to_be_hidden()
    supplemental.click()
    expect(terminal).to_be_visible()
    supplemental.click()
    expect(terminal).to_be_hidden()

    page.get_by_role("combobox", name="Heston scheme").select_option("qe_m")
    with page.expect_response("**/api/run") as qem:
        page.get_by_role("button", name="Run simulation").click()
    assert qem.value.ok, qem.value.json()
    simulation = qem.value.json()["result"]
    assert simulation["simulation_scheme"] == "qe_m"
    assert simulation["paths"] != full_truncation.value.json()["result"]["paths"]
    chart = page.locator("section").filter(has=page.get_by_role("heading", name="Heston stochastic volatility"))
    expect(chart.get_by_text("Quadratic exponential (QE-M)", exact=True)).to_be_visible()
    page.get_by_role("button", name="Variance", exact=True).click()
    expect(chart.get_by_role("group", name="Instantaneous variance")).to_be_visible()
    page.get_by_role("button", name="Normalized spot", exact=True).click()
    expect(chart.get_by_role("group", name="Normalized spot")).to_be_visible()
    capture(page, screenshots / "workbench-qem.png")

    with page.expect_response("**/api/experiments") as saved_qem:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_qem.value.status == 201
    qem_id = saved_qem.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_qem:
        page.locator(".entry").filter(has_text=qem_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_qem.value.json()["result"] == simulation
    expect(page.get_by_text("Numerical output matches", exact=False)).to_be_visible()
    expect(page.get_by_role("combobox", name="Heston scheme")).to_have_value("qe_m")
    with page.expect_download() as downloaded_qem:
        page.get_by_role("button", name="Export result").click()
    exported_qem = json.loads(downloaded_qem.value.path().read_text(encoding="utf8"))
    assert exported_qem["result"] == simulation
    assert exported_qem["spec"]["settings"]["heston_scheme"] == "qe_m"

    page.get_by_role("combobox", name="Simulation model").select_option("Merton")
    page.get_by_label("Jumps per year").fill("1.4")
    with page.expect_response("**/api/run") as jump_paths:
        page.get_by_role("button", name="Run simulation").click()
    assert jump_paths.value.ok, jump_paths.value.json()
    assert jump_paths.value.json()["spec"]["settings"]["jump_intensity"] == 1.4
    assert jump_paths.value.json()["result"]["paths"] != simulation["paths"]
    expect(page.get_by_role("heading", name="Merton jump diffusion")).to_be_visible()
    expect(page.get_by_role("combobox", name="Heston scheme")).to_be_hidden()
    capture(page, screenshots / "workbench-merton.png")

    basket = navigation("Basket laboratory", "basket", "Arithmetic basket valuation")["result"]
    assert basket["estimate"]["confidence_interval"]
    expect(page.get_by_role("heading", name="Correlated asset paths")).to_be_visible()
    page.get_by_label("Correlation 1 and 2").fill("-.4")
    page.get_by_role("button", name="Add asset").click()
    page.get_by_label("Correlation 1 and 3").fill(".95")
    page.get_by_label("Correlation 2 and 3").fill(".95")
    status_invalid, invalid_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "basket")
    assert status_invalid == 422, invalid_payload
    expect(page.get_by_role("alert")).to_contain_text("positive semidefinite")
    page.get_by_role("button", name="Remove asset 3").click()
    page.get_by_role("combobox", name="Sobol comparison").select_option("on")
    status_repriced, repriced_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "basket")
    assert status_repriced == 200, repriced_payload
    replay_target = repriced_payload["result"]
    assert len(replay_target["sobol"]["replicate_values"]) == 16
    expect(page.get_by_role("heading", name="Randomized Sobol estimate")).to_be_visible()
    assert replay_target["estimate"]["value"] < basket["estimate"]["value"]
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "basket.png")
    for width,height in ((1920,1080), (1366,768), (820,1180), (390,844)):
        page.set_viewport_size({"width":width, "height":height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width":1440, "height":900})
    with page.expect_response("**/api/experiments") as saved_basket:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_basket.value.status == 201
    basket_id = saved_basket.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_basket:
        page.locator(".entry").filter(has_text=basket_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_basket.value.json()["result"] == replay_target
    with page.expect_download() as basket_download:
        page.get_by_role("button", name="Export result").click()
    exported_basket = json.loads(basket_download.value.path().read_text(encoding="utf8"))
    assert exported_basket["result"] == replay_target
    assert exported_basket["spec"]["settings"]["basket"]["correlation"] == [[1.,-.4],[-.4,1.]]

    asian = navigation("Asian laboratory", "asian", "Arithmetic Asian valuation")["result"]
    assert asian["bridge"] and len(asian["fixing_times"]) == 12
    page.get_by_label("Fixing count").fill("16")
    page.get_by_role("combobox", name="Brownian bridge").select_option("off")
    page.get_by_role("combobox", name="Points per scramble").select_option("2048")
    status_asian, asian_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "asian")
    assert status_asian == 200, asian_payload
    asian = asian_payload["result"]
    assert not asian["bridge"] and len(asian["fixing_times"]) == 16
    assert asian["sobol"]["valuation_paths"] == 32768
    expect(page.get_by_text("Chronological increments", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "asian-sobol.png")
    with page.expect_response("**/api/experiments") as saved_asian:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_asian.value.status == 201
    asian_id = saved_asian.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_asian:
        page.locator(".entry").filter(has_text=asian_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_asian.value.json()["result"] == asian
    expect(page.get_by_role("combobox", name="Brownian bridge")).to_have_value("off")
    with page.expect_download() as exported_asian:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(exported_asian.value.path().read_text(encoding="utf8"))["result"] == asian

    barrier = navigation("Barrier laboratory", "barrier", "European barrier valuation")["result"]
    assert barrier["simulation"]["monitoring"] == "continuous"
    for label, value in (("Maturity (years)", ".2"), ("Risk-free rate", ".1"),
                         ("Dividend yield", "0"), ("BSM volatility", ".3"), ("Barrier level (USD)", "97")):
        page.get_by_label(label).fill(value)
    page.get_by_role("combobox", name="Monitoring", exact=False).select_option("discrete")
    page.get_by_label("Future monitoring dates").fill("50")
    status_monitored, monitored_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "barrier")
    assert status_monitored == 200, monitored_payload
    barrier = monitored_payload["result"]
    assert abs(barrier["continuous"]["knock_out"] - 3.060) < .0006
    assert barrier["simulation"]["monitoring_dates"] == 50
    assert barrier["simulation"]["knock_out"]["value"] > barrier["continuous"]["knock_out"] + .5
    expect(page.get_by_role("columnheader", name="Discrete Monte Carlo")).to_be_visible()
    expect(page.get_by_role("row", name="Knock-out 95% interval", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "barrier.png")
    for width,height in ((1920,1080), (1366,768), (820,1180), (390,844)):
        page.set_viewport_size({"width":width, "height":height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width":1440, "height":900})
    with page.expect_response("**/api/experiments") as saved_barrier:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_barrier.value.status == 201
    barrier_id = saved_barrier.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_barrier:
        page.locator(".entry").filter(has_text=barrier_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_barrier.value.json()["result"] == barrier
    expect(page.get_by_label("Future monitoring dates")).to_have_value("50")
    with page.expect_download() as exported_barrier:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(exported_barrier.value.path().read_text(encoding="utf8"))["result"] == barrier
    for label, value in (("Maturity (years)", "1"), ("Risk-free rate", ".035"),
                         ("Dividend yield", ".012"), ("BSM volatility", ".2")):
        page.get_by_label(label).fill(value)

    lookback = navigation("Lookback laboratory", "lookback", "European lookback valuation")["result"]
    assert lookback["simulation"]["monitoring"] == "continuous"
    expect(page.get_by_label("Strike (USD)", exact=True)).to_have_count(0)
    expect(page.get_by_label("Prior minimum (USD)")).to_be_visible()
    strike_type = page.get_by_role("combobox", name="Strike type")
    strike_type.select_option("fixed")
    expect(page.get_by_label("Strike (USD)", exact=True)).to_be_visible()
    expect(page.get_by_label("Prior maximum (USD)")).to_be_visible()
    page.get_by_label("Prior maximum (USD)").fill("110")
    status_fixed, fixed_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "lookback")
    assert status_fixed == 200, fixed_payload
    fixed_result = fixed_payload["result"]
    assert fixed_result["strike_type"] == "fixed" and fixed_result["prior_extremum"] == 110
    strike_type.select_option("floating")
    option_type = page.get_by_role("combobox", name="Option type")
    option_type.select_option("Put")
    expect(page.get_by_label("Prior maximum (USD)")).to_have_value("")
    for label, value in (("Maturity (years)", ".5"), ("Risk-free rate", ".1"),
                         ("Dividend yield", "0"), ("BSM volatility", ".3"), ("Prior maximum (USD)", "110")):
        page.get_by_label(label).fill(value)
    page.get_by_role("combobox", name="Monitoring").select_option("discrete")
    page.get_by_label("Future monitoring dates").fill("40")
    status_lookback, lookback_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "lookback")
    assert status_lookback == 200, lookback_payload
    lookback = lookback_payload["result"]
    assert abs(lookback["continuous"] - 16.84677) < .00001
    assert len(lookback["monitoring_times"]) == 40 and lookback["monitoring_times"][-1] == .5
    assert lookback["simulation"]["value"] < lookback["continuous"]
    expect(page.get_by_role("row", name="Discrete Monte Carlo", exact=False)).to_be_visible()
    expect(page.get_by_role("row", name="95% interval (USD)", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "lookback.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_lookback:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_lookback.value.status == 201
    lookback_id = saved_lookback.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_lookback:
        page.locator(".entry").filter(has_text=lookback_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_lookback.value.json()["result"] == lookback
    expect(page.get_by_label("Future monitoring dates")).to_have_value("40")
    expect(page.get_by_label("Prior maximum (USD)")).to_have_value("110")
    with page.expect_download() as exported_lookback:
        page.get_by_role("button", name="Export result").click()
    exported = json.loads(exported_lookback.value.path().read_text(encoding="utf-8"))
    assert exported["result"] == lookback
    assert exported["spec"]["settings"]["lookback"]["prior_extremum"] == 110
    option_type.select_option("Call")
    for label, value in (("Maturity (years)", "1"), ("Risk-free rate", ".035"),
                         ("Dividend yield", ".012"), ("BSM volatility", ".2")):
        page.get_by_label(label).fill(value)

    initial = navigation("Pricing laboratory", "pricing", "European option valuation")["result"]
    # A valid 95% interval can miss the true price. Check its construction
    # separately from a five-standard-error statistical regression threshold.
    assert initial["sobol"]["confidence_interval"]
    expect(page.get_by_role("heading", name="Randomized Sobol estimate")).to_be_visible()
    estimate = initial["mc"]
    assert estimate["se"] > 0
    assert abs(estimate["high"] - estimate["low"] - 3.92*estimate["se"]) < 1e-10
    assert abs(estimate["value"] - initial["analytical"]) < 5*estimate["se"]
    assert abs(initial["pde"] - initial["analytical"]) < .01
    page.get_by_label("Strike (USD)").fill("500")
    status_rare, rare_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_rare == 200, rare_payload
    rare_result = rare_payload["result"]
    assert rare_result["analytical"] > 0 and rare_result["mc"]["low"] is None
    expect(page.get_by_text("95% interval withheld", exact=False)).to_be_visible()
    expect(page.get_by_text(f'{rare_result["analytical"]:.4e}'.replace("e-0", "e-"), exact=True).first).to_be_visible()
    page.get_by_label("Strike (USD)").fill("105")
    status_changed, new = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_changed == 200, new
    assert new["result"]["analytical"] < initial["analytical"]
    expect(page.get_by_text(f'{new["result"]["analytical"]:.4f}', exact=True)).to_be_visible()
    expect(page.get_by_text("95% interval withheld", exact=False)).to_be_hidden()

    page.get_by_label("Pricing paths").fill("1000000")
    with page.expect_response(lambda r: r.url.endswith("/api/jobs") and r.request.method == "POST") as job_submit:
        page.get_by_role("button", name="Run calculation").click()
    assert job_submit.value.status == 202
    submitted_job = job_submit.value.json()
    cancel_btn = page.get_by_role("button", name="Cancel calculation")
    expect(cancel_btn).to_be_visible()
    expect(page.locator("footer")).to_contain_text("Active: Pricing laboratory")
    with page.expect_response(lambda r: f"/api/jobs/{submitted_job['id']}" in r.url and r.request.method == "DELETE"):
        cancel_btn.click()
    expect(page.get_by_role("status").filter(has_text="Calculation cancelled")).to_be_visible(timeout=15000)
    expect(cancel_btn).to_be_hidden(timeout=15000)
    with urlopen(f"{url}/api/jobs/{submitted_job['id']}", timeout=5) as handle:
        assert json.loads(handle.read().decode("utf8"))["status"] == "cancelled"
    page.get_by_label("Pricing paths").fill("65536")

    page.get_by_role("combobox", name="MC Greeks").select_option("on")
    status_pw, pw_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_pw == 200, pw_payload
    expect(page.get_by_role("heading", name="Monte Carlo sensitivities")).to_be_visible()
    mc_section = page.locator("section", has=page.get_by_role("heading", name="Monte Carlo sensitivities"))
    gamma_row = mc_section.locator("tbody tr").filter(has=page.locator("td:first-child", has_text="Gamma"))
    delta_row = mc_section.locator("tbody tr").filter(has=page.locator("td:first-child", has_text="Delta"))
    expect(gamma_row).to_contain_text("Unavailable")
    expect(gamma_row).to_contain_text("pathwise delta has a jump")
    expect(delta_row).to_contain_text("±")

    page.get_by_role("combobox", name="Estimator method").select_option("likelihood_ratio")
    page.get_by_label("Sensitivity paths").fill("500000")
    with page.expect_response(lambda r: r.url.endswith("/api/jobs") and r.request.method == "POST") as lr_job:
        page.get_by_role("button", name="Run calculation").click()
    assert lr_job.value.status == 202
    expect(page.get_by_role("button", name="Cancel calculation")).to_be_hidden(timeout=60000)
    expect(page.locator("footer")).to_contain_text("Tasks: Idle", timeout=60000)
    expect(gamma_row).to_contain_text("±")
    capture(page, screenshots / "pricing-mc-greeks.png")
    page.get_by_role("combobox", name="Exercise style").select_option("american")
    status_mc_am, payload_mc_am = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_mc_am == 200, payload_mc_am
    expect(page.get_by_role("heading", name="American option valuation")).to_be_visible()
    page.get_by_role("combobox", name="Exercise style").select_option("european")
    expect(page.get_by_role("combobox", name="MC Greeks")).to_have_value("off")
    status_off, _ = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_off == 200
    math_btn = page.get_by_role("button", name="Open math panel")
    expect(math_btn).to_be_visible()
    math_btn.click()
    expect(page.get_by_role("heading", name="Governing equations")).to_be_visible()
    expect(page.locator(".math-panel .katex").first).to_be_visible()
    capture(page, screenshots / "pricing-math.png")
    page.get_by_role("button", name="Hide math panel").click()
    capture(page, screenshots / "pricing.png")

    assert "fft" not in new["result"]
    page.get_by_role("combobox", name="FFT model").select_option("Heston")
    page.get_by_role("combobox", name="FFT points").select_option("16384")
    page.get_by_label("Damping").fill(".5")
    status_fft, fft_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_fft == 200, fft_payload
    strip = fft_payload["result"]["fft"]
    assert strip["grids"][0]["points"] == 16384 and strip["max_reference_difference"] < .00002
    expect(page.get_by_role("heading", name="Heston FFT strike comparison")).to_be_visible()
    expect(page.get_by_role("heading", name="FFT grid diagnostics")).to_be_visible()
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "pricing-fft.png")
    page.get_by_role("combobox", name="FFT model").select_option("Merton")
    expect(page.get_by_label("Jumps per year")).to_have_value("1.4")
    status_jump, jump_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_jump == 200, jump_payload
    strip = jump_payload["result"]["fft"]
    assert strip["model"] == "Merton" and strip["max_reference_difference"] < .00002
    assert 0 < strip["max_truncation_bound"] < 1e-9
    expect(page.get_by_role("heading", name="Merton FFT strike comparison")).to_be_visible()
    expect(page.get_by_role("row", name="Poisson truncation bound", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "pricing-merton.png")
    with page.expect_response("**/api/experiments") as saved_fft:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_fft.value.status == 201
    fft_id = saved_fft.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_fft:
        page.locator(".entry").filter(has_text=fft_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_fft.value.json()["result"]["fft"] == strip
    expect(page.get_by_role("combobox", name="FFT points")).to_have_value("16384")
    with page.expect_download() as downloaded_fft:
        page.get_by_role("button", name="Export result").click()
    exported_fft = json.loads(downloaded_fft.value.path().read_text(encoding="utf8"))
    assert exported_fft["result"]["fft"] == strip
    assert exported_fft["spec"]["settings"]["fft"] == {"model":"Merton","points":16384,"damping":.5}
    assert exported_fft["spec"]["settings"]["jump_intensity"] == 1.4

    page.get_by_label("Exercise style").select_option("american")
    page.get_by_label("Option type").select_option("Put")
    page.get_by_label("Strike (USD)").fill("100")
    page.get_by_label("Risk-free rate").fill(".05")
    page.get_by_label("Dividend yield").fill("0")
    expect(page.get_by_label("Random seed")).to_be_hidden()
    with page.expect_response("**/api/run") as exercise:
        page.get_by_role("button", name="Run calculation").click()
    assert exercise.value.ok, exercise.value.json()
    american = exercise.value.json()["result"]
    assert abs(american["value"] - 6.090458) < .005
    valuation = page.get_by_role("heading", name="American option valuation")
    expect(valuation).to_be_visible()
    expect(page.get_by_role("row", name="American PDE · backward Euler " + f'{american["value"]:.4f}')).to_be_visible()
    expect(page.get_by_role("heading", name="Grid refinement")).to_be_visible()
    expect(page.get_by_role("heading", name="Monte Carlo convergence")).to_be_hidden()
    assert "lsm" not in american
    page.get_by_role("combobox", name="Longstaff–Schwartz").select_option("on")
    page.get_by_label("Exercise intervals").fill("40")
    status_comp, comp_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "pricing")
    assert status_comp == 200, comp_payload
    combined = comp_payload["result"]
    assert combined["value"] == american["value"]
    assert combined["lsm"]["exercise_steps"] == 40
    assert combined["lsm"]["valuation_paths"] == 65536
    assert combined["lsm"]["confidence_interval"]
    expect(page.get_by_role("heading", name="Longstaff–Schwartz comparison")).to_be_visible()
    expect(page.get_by_role("row", name="Conditional 95% interval (USD)", exact=False)).to_be_visible()
    capture(page, screenshots / "pricing-american.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        expect(valuation).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    page.set_viewport_size({"width": 1440, "height": 900})

    with page.expect_response("**/api/experiments") as saved_american:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_american.value.status == 201
    american_id = saved_american.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_american:
        page.locator(".entry").filter(has_text=american_id[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert replay_american.value.json()["result"] == combined
    expect(valuation).to_be_visible()
    expect(page.get_by_label("Exercise style")).to_have_value("american")
    expect(page.get_by_label("Exercise intervals")).to_have_value("40")
    with page.expect_download() as exported_american:
        page.get_by_role("button", name="Export result").click()
    exported = json.loads(exported_american.value.path().read_text(encoding="utf8"))
    assert exported["result"] == combined
    assert exported["spec"]["settings"]["exercise_style"] == "american"

    for label, value in (("Strike (USD)", "105"), ("Risk-free rate", ".035"), ("Dividend yield", ".012")):
        page.get_by_label(label).fill(value)
    page.get_by_label("Option type").select_option("Call")
    page.get_by_label("Exercise style").select_option("european")

    result = navigation("Calibration studio", "calibration", "Heston parameter fit")["result"]
    assert result["success"] and result["rmse"] < 1e-5
    assert result["evaluations"] > 1 and result["rank"] == 5

    page.get_by_role("button", name="Import CSV chain").click()
    import_panel = page.locator("section").filter(has=page.get_by_role("heading", name="Market snapshot & CSV import"))
    import_panel.get_by_label("Symbol").fill("TEST-CSV")
    with page.expect_response(lambda r: r.url.endswith("/api/market-snapshots/import") and r.request.method == "POST") as imported_resp:
        import_panel.get_by_role("button", name="Import snapshot").click()
    assert imported_resp.value.status == 201, imported_resp.value.text()
    imported_snap = imported_resp.value.json()
    assert imported_snap["provenance"] == "Imported user data"
    expect(page.locator(".metadata")).to_contain_text("Imported user data")
    expect(page.locator(".metadata")).to_contain_text("TEST-CSV")

    status_csv_cal, csv_cal_payload = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_csv_cal == 200, csv_cal_payload
    assert csv_cal_payload["spec"]["market_snapshot_id"] == imported_snap["id"]
    assert csv_cal_payload["result"]["provenance"] == "Imported user data"
    assert csv_cal_payload["result"]["rmse"] < 1e-5

    with page.expect_response(lambda r: f"/api/market-snapshots/{imported_snap['id']}/parquet" in r.url) as parquet_resp:
        import_panel.get_by_role("button", name="Export Parquet").click()
    assert parquet_resp.value.status in (200, 501), parquet_resp.value.status

    import_panel.get_by_role("combobox", name="Market snapshot").select_option("")
    expect(page.locator(".metadata")).to_contain_text("Synthetic simulation data")
    status_syn_cal, _ = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_syn_cal == 200
    expect(page.get_by_role("heading", name="Parameter correlation matrix")).to_be_visible()
    expect(page.get_by_role("columnheader", name="Std. error")).to_be_visible()

    page.get_by_role("combobox", name="Objective").select_option("vega")
    page.get_by_label("Multi-start count").fill("2")
    page.get_by_label("Holdout every").fill("3")
    status_ms_cal, ms_payload = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_ms_cal == 200, ms_payload
    ms_res = ms_payload["result"]
    assert ms_res["objective"] == "vega" and len(ms_res["starts"]) == 2
    assert ms_res["holdout_count"] == 24 and ms_res["out_of_sample_rmse"] < 1e-4
    expect(page.get_by_role("heading", name="Per-start comparison")).to_be_visible()
    capture(page, screenshots / "calibration-multi.png")

    page.get_by_role("combobox", name="Optimizer").select_option("nelder_mead")
    page.get_by_label("Multi-start count").fill("1")
    page.get_by_label("Holdout every").fill("0")
    page.get_by_label("Max evaluations").fill("20")
    status_fail_cal, fail_payload = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_fail_cal == 200, fail_payload
    assert fail_payload["result"]["success"] is False
    expect(page.get_by_text("Solver failed", exact=True)).to_be_visible()
    expect(page.get_by_role("alert").filter(has_text="Calibration did not converge cleanly:")).to_be_visible()

    page.get_by_role("combobox", name="Objective").select_option("price")
    page.get_by_role("combobox", name="Optimizer").select_option("trf")
    page.get_by_label("Max evaluations").fill("150")
    status_restored_cal, _ = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_restored_cal == 200
    capture(page, screenshots / "calibration.png")

    page.get_by_role("combobox", name="Calibration model").select_option("sabr")
    expect(page.get_by_role("button", name="Save experiment")).to_be_disabled()
    page.get_by_label("Initial ATM scale").fill(".28")
    page.get_by_label("Fixed beta β").fill(".65")
    status_sabr, sabr_payload = run_calc(lambda: page.get_by_role("button", name="Fit SABR model").click(), "calibration")
    assert status_sabr == 200, sabr_payload
    sabr = sabr_payload["result"]
    assert sabr["rank"] == 3 and sabr["success"]
    assert sabr["parameters"]["beta"] == .65
    assert sabr["initial"]["alpha"] > 1
    assert len(sabr["residuals"]) == 13 and sabr["max_error"] < .001
    expect(page.get_by_role("heading", name="SABR implied volatility smile")).to_be_visible()
    expect(page.get_by_role("heading", name="SABR quote residuals")).to_be_visible()
    expect(page.locator(".metadata")).to_contain_text("SYN-SABR-01")
    expect(page.get_by_role("button", name="Save experiment")).to_be_enabled()
    capture(page, screenshots / "calibration-sabr.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_sabr:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_sabr.value.status == 201
    sabr_id = saved_sabr.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_sabr:
        page.locator(".entry").filter(has_text=sabr_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_sabr.value.json()["result"] == sabr
    expect(page.get_by_label("Fixed beta β")).to_have_value("0.65")
    with page.expect_download() as exported_sabr:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(exported_sabr.value.path().read_text(encoding="utf-8"))["result"] == sabr
    page.get_by_role("combobox", name="Calibration model").select_option("heston")
    status_heston2, heston2_payload = run_calc(lambda: page.get_by_role("button", name="Fit Heston model").click(), "calibration")
    assert status_heston2 == 200, heston2_payload
    assert heston2_payload["result"]["rank"] == 5
    expect(page.get_by_role("heading", name="Heston parameter fit")).to_be_visible()
    navigation("Volatility laboratory", "surface", "Implied volatility surface")
    page.get_by_role("combobox", name="Maturity").select_option("1")
    expect(page.get_by_role("heading", name="Smile cross-section")).to_be_visible()
    expect(page.locator(".gl-container canvas").first).to_be_visible(timeout=20000)
    capture(page, screenshots / "volatility.png")

    page.get_by_role("combobox", name="Surface model").select_option("ssvi")
    with page.expect_response("**/api/run") as reference_surface:
        page.get_by_role("button", name="Fit SSVI surface").click()
    assert reference_surface.value.ok, reference_surface.value.json()
    assert reference_surface.value.json()["result"]["rmse"] < 1e-12
    page.get_by_role("combobox", name="Synthetic quote set").select_option("distorted")
    expect(page.get_by_role("button", name="Save experiment")).to_be_disabled()
    with page.expect_response("**/api/run") as distorted_surface:
        page.get_by_role("button", name="Fit SSVI surface").click()
    assert distorted_surface.value.ok, distorted_surface.value.json()
    ssvi = distorted_surface.value.json()["result"]
    assert ssvi["observed_checks"]["calendar_violations"] == 1
    assert ssvi["observed_checks"]["convexity_violations"] == 3
    assert not any(ssvi["fitted_checks"].values())
    expect(page.locator(".metadata")).to_contain_text("SYN-SSVI-02")
    expect(page.get_by_role("heading", name="SSVI quote residuals")).to_be_visible()
    expect(page.locator(".gl-container canvas").first).to_be_visible(timeout=20000)
    page.get_by_role("combobox", name="Maturity").select_option("0.75")
    expect(page.get_by_text("Interpolated maturity", exact=True)).to_be_visible()
    page.get_by_role("combobox", name="Maturity").select_option("1")
    expect(page.get_by_text("Quoted maturity", exact=True)).to_be_visible()
    capture(page, screenshots / "volatility-ssvi.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_surface:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_surface.value.status == 201
    ssvi_id = saved_surface.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_ssvi:
        page.locator(".entry").filter(has_text=ssvi_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_ssvi.value.json()["result"] == ssvi
    expect(page.get_by_role("combobox", name="Synthetic quote set")).to_have_value("distorted")
    with page.expect_download() as exported_surface:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(exported_surface.value.path().read_text(encoding="utf8"))["result"] == ssvi
    page.get_by_role("combobox", name="Surface model").select_option("heston")
    with page.expect_response("**/api/run") as heston_surface:
        page.get_by_role("button", name="Run calculation").click()
    assert heston_surface.value.ok
    expect(page.get_by_role("heading", name="Implied volatility surface", exact=True)).to_be_visible()

    page.evaluate("localStorage.setItem('derivws.grid.v1.portfolio-exposures', 'null')")
    navigation("Portfolio risk", "risk", "Portfolio exposures")
    page.get_by_role("button", name="Add position").click()
    status_risk, result_payload = run_calc(lambda: page.get_by_role("button", name="Run calculation").click(), "risk")
    assert status_risk == 200, result_payload
    result = result_payload["result"]
    assert len(result["rows"]) == 3 and result["es"] >= result["var"]
    expect(page.get_by_text("Expected shortfall", exact=True)).to_be_visible()

    grid = page.get_by_role("table", name="Portfolio exposures")
    expect(grid).to_be_visible()
    strike_col = grid.get_by_role("columnheader", name="Strike")
    strike_col.get_by_role("button", name="Strike").click()
    expect(strike_col).to_have_attribute("aria-sort", "ascending")
    expect(grid.locator("tbody tr").first).to_contain_text("95.0000")
    strike_col.get_by_role("button", name="Strike").click()
    expect(strike_col).to_have_attribute("aria-sort", "descending")
    expect(grid.locator("tbody tr").first).to_contain_text("105.0000")
    strike_col.get_by_role("button", name="Strike").click()
    expect(strike_col).to_have_attribute("aria-sort", "none")

    page.get_by_label("Filter Portfolio exposures").fill("Put")
    expect(page.get_by_text("1 / 3 rows", exact=True)).to_be_visible()
    expect(grid.locator("tbody tr")).to_have_count(1)
    page.get_by_role("button", name="Clear filter").click()
    expect(page.get_by_text("3 / 3 rows", exact=True)).to_be_visible()

    first_row = grid.locator("tbody tr").first
    first_checkbox = first_row.get_by_role("checkbox")
    first_checkbox.check()
    expect(first_row).to_have_attribute("aria-selected", "true")
    expect(page.get_by_text("1 selected", exact=False)).to_be_visible()
    expect(page.get_by_text("Selected NPV:", exact=False)).to_be_visible()
    strike_col.get_by_role("button", name="Strike").click()
    selected_after_sort = grid.locator("tbody tr[aria-selected='true']")
    expect(selected_after_sort).to_have_count(1)
    expect(selected_after_sort).to_contain_text("100.0000")
    page.get_by_label("Filter Portfolio exposures").fill("Put")
    expect(grid.locator("tbody tr")).to_have_count(1)
    expect(page.get_by_text("1 selected", exact=False)).to_be_visible()
    page.get_by_role("button", name="Clear filter").click()
    strike_col.get_by_role("button", name="Strike").click()
    strike_col.get_by_role("button", name="Strike").click()
    expect(first_row).to_have_attribute("aria-selected", "true")
    first_checkbox.focus()
    page.keyboard.press("Space")
    expect(first_row).to_have_attribute("aria-selected", "false")
    grid.get_by_role("checkbox", name="Select all visible rows in Portfolio exposures").check()
    expect(page.get_by_text("3 selected", exact=False)).to_be_visible()
    page.get_by_role("button", name="Clear selection").click()

    page.get_by_role("button", name="Columns (7/7)").click()
    cols_region = page.get_by_role("region", name="Column visibility and order")
    cols_region.get_by_role("checkbox", name="Vega", exact=True).uncheck()
    expect(grid.get_by_role("columnheader", name="Vega")).to_have_count(0)
    cols_region.get_by_role("button", name="Move Strike left").click()
    expect(grid.locator("thead th").nth(1)).to_contain_text("Strike")
    page.keyboard.press("Escape")
    expect(cols_region).to_be_hidden()

    resizer = grid.get_by_role("separator", name="Resize Strike column")
    before_width = int(resizer.get_attribute("aria-valuenow"))
    resizer.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert int(resizer.get_attribute("aria-valuenow")) > before_width
    bounds = resizer.bounding_box()
    assert bounds is not None
    x, y = bounds["x"] + bounds["width"]/2, bounds["y"] + bounds["height"]/2
    before_drag = int(resizer.get_attribute("aria-valuenow"))
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 24, y, steps=4)
    page.mouse.up()
    assert int(resizer.get_attribute("aria-valuenow")) > before_drag
    strike_col.get_by_role("button", name="Strike").click()
    expect(strike_col).to_have_attribute("aria-sort", "ascending")
    strike_col.get_by_role("button", name="Strike").click()
    strike_col.get_by_role("button", name="Strike").click()

    with page.expect_download() as csv_dl:
        page.get_by_role("button", name="Export CSV").click()
    csv_lines = csv_dl.value.path().read_text(encoding="utf8").splitlines()
    assert csv_lines[0] == "Strike,Instrument,Years,Quantity,Base NPV,Delta", csv_lines[0]
    assert len(csv_lines) == 4, csv_lines

    first_row.get_by_role("checkbox").check()
    capture(page, screenshots / "portfolio-grid.png")
    first_row.get_by_role("checkbox").uncheck()
    page.get_by_role("button", name="Columns (6/7)").click()
    cols_region.get_by_role("button", name="Reset", exact=True).click()
    page.keyboard.press("Escape")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    capture(page, screenshots / "portfolio.png")

    page.get_by_role("combobox", name="Risk study").select_option("backtest")
    page.get_by_label("Prior return window").fill("84")
    page.get_by_label("Out-of-sample days").fill("126")
    status_bt, bt_payload = run_calc(lambda: page.get_by_role("button", name="Run VaR backtest").click(), "risk")
    assert status_bt == 200, bt_payload
    backtest = bt_payload["result"]
    assert len(backtest["losses"]) == 126 and len(backtest["methods"]) == 4
    expect(page.get_by_role("heading", name="Out-of-sample VaR backtest")).to_be_visible()
    expect(page.get_by_role("row", name="Kupiec p-value", exact=False)).to_be_visible()
    expect(page.locator(".metadata")).to_contain_text("SYN-EQ-BT-01")
    page.get_by_role("combobox", name="Forecast method").select_option("historical")
    count = backtest["methods"]["historical"]["coverage"]["exceptions"]
    expect(page.get_by_role("row", name="VaR exceptions", exact=False)).to_contain_text(str(count))
    capture(page, screenshots / "risk-backtest.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_backtest:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_backtest.value.status == 201
    backtest_id = saved_backtest.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_backtest:
        page.locator(".entry").filter(has_text=backtest_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_backtest.value.json()["result"] == backtest
    expect(page.get_by_label("Out-of-sample days")).to_have_value("126")
    with page.expect_download() as download_backtest:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download_backtest.value.path().read_text(encoding="utf8"))["result"] == backtest
    page.get_by_role("combobox", name="Risk study").select_option("correlated")
    page.get_by_role("combobox", name="Estimator").select_option("ewma")
    page.get_by_label("Diagonal shrinkage").fill(".25")
    page.get_by_role("button", name="Add option").click()
    page.get_by_role("combobox", name="Risk underlying 4").select_option("1")
    status_ma, ma_payload = run_calc(lambda: page.get_by_role("button", name="Run multi-asset risk").click(), "risk")
    assert status_ma == 200, ma_payload
    multiasset = ma_payload["result"]
    assert len(multiasset["rows"]) == 4 and multiasset["rows"][-1]["asset"] == 1
    assert len(multiasset["assets"]) == 3 and multiasset["rank"] == 3
    assert abs(sum(row["component_es"] for row in multiasset["assets"])-multiasset["es"]) < 1e-9
    expect(page.get_by_role("heading", name="Multi-asset portfolio risk")).to_be_visible()
    expect(page.get_by_role("heading", name="Expected-shortfall contributions")).to_be_visible()
    expect(page.locator(".metadata")).to_contain_text("SYN-MULTI-01")
    capture(page, screenshots / "risk-multiasset.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_multiasset:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_multiasset.value.status == 201
    multiasset_id = saved_multiasset.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_multiasset:
        page.locator(".entry").filter(has_text=multiasset_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_multiasset.value.json()["result"] == multiasset
    expect(page.get_by_label("Diagonal shrinkage")).to_have_value("0.25")
    with page.expect_download() as download_multiasset:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download_multiasset.value.path().read_text(encoding="utf8"))["result"] == multiasset
    page.get_by_role("combobox", name="Risk study").select_option("snapshot")
    stress = navigation("Scenario analysis", "scenario", "Hypothetical stress revaluation")["result"]
    assert abs(sum(stress["impact"])-stress["scenario_pnl"]) < 1e-9
    capture(page, screenshots / "scenario.png")

    page.get_by_role("combobox", name="Scenario study").select_option("matrix")
    page.get_by_role("button", name="Add scenario").click()
    page.get_by_label("Scenario name 4").fill(" -shock, =test")
    page.get_by_label("Rate move (bp) 4").fill("100")
    with page.expect_response("**/api/run") as csv_matrix_run:
        page.get_by_role("button", name="Run scenario matrix").click()
    assert csv_matrix_run.value.ok, csv_matrix_run.value.json()
    scenario_panel = page.locator("section").filter(has=page.get_by_role("heading", name="Hypothetical scenario comparison"))
    with page.expect_download() as scenario_csv_dl:
        scenario_panel.get_by_role("button", name="Export CSV").click()
    scenario_csv = scenario_csv_dl.value.path().read_text(encoding="utf8").splitlines()
    assert any(line.startswith("\"\'-shock, =test\",") for line in scenario_csv), scenario_csv
    exported_pnl = [float(row["P&L"]) for row in csv.DictReader(scenario_csv)]
    expected_pnl = [scenario["pnl"] for scenario in csv_matrix_run.value.json()["result"]["scenarios"]]
    assert any(value < 0 for value in exported_pnl)
    assert exported_pnl == expected_pnl

    page.get_by_label("Scenario name 4").fill("Rate-only test")
    page.get_by_label("Rate move (bp) 4").fill("100")
    with page.expect_response("**/api/run") as matrix_run:
        page.get_by_role("button", name="Run scenario matrix").click()
    assert matrix_run.value.ok, matrix_run.value.json()
    matrix = matrix_run.value.json()["result"]
    assert len(matrix["scenarios"]) == 4 and matrix["scenarios"][-1]["name"] == "Rate-only test"
    assert matrix["scenarios"][-1]["factor_contribution"][:2] == [0, 0]
    expect(page.get_by_role("heading", name="Hypothetical scenario comparison")).to_be_visible()
    page.get_by_role("combobox", name="Scenario", exact=True).select_option("3")
    expect(page.get_by_text("Rate-only test · USD", exact=True)).to_be_visible()
    page.get_by_role("combobox", name="Scenario", exact=True).select_option("0")
    capture(page, screenshots / "stress-matrix.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_matrix:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_matrix.value.status == 201
    matrix_id = saved_matrix.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_matrix:
        page.locator(".entry").filter(has_text=matrix_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_matrix.value.json()["result"] == matrix
    expect(page.get_by_label("Scenario name 4")).to_have_value("Rate-only test")
    with page.expect_download() as download_matrix:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download_matrix.value.path().read_text(encoding="utf8"))["result"] == matrix
    hedge = navigation("Hedging laboratory", "hedging", "Hedge cash account")
    assert hedge["result"]["rms"] > 0 and hedge["result"]["trace"][-1][3] == 0
    capture(page, screenshots / "hedging.png")

    with page.expect_response("**/api/experiments") as saved:
        page.get_by_role("button", name="Save experiment").click()
    assert saved.value.status == 201
    uid = saved.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/experiments/" + uid) as restored, page.expect_response("**/api/run") as replay:
        page.locator(".entry").filter(has_text=uid[:8]).get_by_role("button", name="Reload and reproduce").click()
    assert restored.value.json()["result"] == replay.value.json()["result"] == hedge["result"]
    with page.expect_download() as download:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download.value.path().read_text(encoding="utf8"))["result"] == hedge["result"]
    page.get_by_role("combobox", name="Hedging study").select_option("comparison")
    page.get_by_label("Base rebalancing intervals").fill("4")
    page.get_by_label("Comparison paths").fill("1024")
    page.get_by_label("Jumps per year").fill(".8")
    page.get_by_label("Costs (bp)").fill("5")
    status_hc, hc_payload = run_calc(lambda: page.get_by_role("button", name="Compare hedges").click(), "hedging")
    assert status_hc == 200, hc_payload
    paired = hc_payload["result"]
    assert [run["steps"] for run in paired["runs"]] == [4, 16, 64]
    expect(page.get_by_role("heading", name="Paired hedge comparison")).to_be_visible()
    expect(page.get_by_role("row", name="Net RMS error", exact=False)).to_be_visible()
    page.get_by_role("combobox", name="Rebalancing intervals").select_option("64")
    slider = page.get_by_role("slider", name="Replay step")
    slider.press("End")
    expect(page.get_by_label("Replay progress")).to_contain_text("64 / 64")
    expect(page.get_by_role("row", name="Settled option payoff", exact=False)).to_be_visible()
    page.get_by_role("button", name="Play replay").click()
    expect(page.get_by_role("button", name="Pause replay")).to_be_visible()
    page.get_by_role("button", name="Pause replay").click()
    slider.press("Home")
    for _ in range(8):
        slider.press("ArrowRight")
    expect(page.get_by_label("Replay progress")).to_contain_text("8 / 64")
    capture(page, screenshots / "hedging-comparison.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_comparison:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_comparison.value.status == 201
    paired_id = saved_comparison.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_comparison:
        page.locator(".entry").filter(has_text=paired_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_comparison.value.json()["result"] == paired
    expect(page.get_by_label("Base rebalancing intervals")).to_have_value("4")
    with page.expect_download() as download_comparison:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download_comparison.value.path().read_text(encoding="utf8"))["result"] == paired
    page.get_by_role("combobox", name="Hedging study").select_option("greeks")
    page.get_by_label("Study paths").fill("1024")
    page.get_by_label("Time steps").fill("48")
    page.get_by_label("Option half-spread (bp)").fill("12")
    status_gh, gh_payload = run_calc(lambda: page.get_by_role("button", name="Compare option hedges").click(), "hedging")
    assert status_gh == 200, gh_payload
    greeks = gh_payload["result"]
    assert len(greeks["trace"]) == 49 and len(greeks["strategies"]) == 4
    expect(page.get_by_role("heading", name="Option hedge comparison")).to_be_visible()
    expect(page.get_by_role("columnheader", name="Mean half-spread", exact=False)).to_be_visible()
    greek_slider = page.get_by_role("slider", name="Replay step")
    greek_slider.press("End")
    expect(page.get_by_label("Replay progress")).to_contain_text("48 / 48")
    assert greeks["trace"][-1]["positions"] == [[0, 0, 0]] * 4
    greek_slider.press("Home")
    expect(page.get_by_label("Replay progress")).to_contain_text("0 / 48")
    for _ in range(8):
        greek_slider.press("ArrowRight")
    expect(page.get_by_label("Replay progress")).to_contain_text("8 / 48")
    capture(page, screenshots / "hedging-options.png")
    for width, height in ((1920, 1080), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    with page.expect_response("**/api/experiments") as saved_greek:
        page.get_by_role("button", name="Save experiment").click()
    assert saved_greek.value.status == 201
    greek_id = saved_greek.value.json()["id"]
    page.get_by_role("navigation").get_by_role("button", name="Research experiments").click()
    with page.expect_response("**/api/run") as replay_greek:
        page.locator(".entry").filter(has_text=greek_id[:8]).get_by_role(
            "button", name="Reload and reproduce").click()
    assert replay_greek.value.json()["result"] == greeks
    expect(page.get_by_label("Option half-spread (bp)")).to_have_value("12")
    with page.expect_download() as download_greek:
        page.get_by_role("button", name="Export result").click()
    assert json.loads(download_greek.value.path().read_text(encoding="utf8"))["result"] == greeks
    splitter = page.get_by_role("separator", name="Resize inspector pane")
    initial_width = int(splitter.get_attribute("aria-valuenow"))
    splitter.focus()
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("ArrowLeft")
    resized_width = int(splitter.get_attribute("aria-valuenow"))
    assert resized_width > initial_width
    page.get_by_role("button", name="Save layout").click()
    page.reload()
    expect(page.get_by_role("heading", name="Hedging laboratory")).to_be_visible()
    expect(page.get_by_role("separator", name="Resize inspector pane")).to_have_attribute("aria-valuenow", str(resized_width))

    page.get_by_role("button", name="Hide inspector").click()
    page.get_by_role("button", name="Save layout").click()
    page.reload()
    expect(page.get_by_role("heading", name="Hedging laboratory")).to_be_visible()
    expect(page.get_by_role("button", name="Show inspector")).to_be_visible()
    page.keyboard.press("Alt+i")
    expect(page.get_by_role("button", name="Hide inspector")).to_be_visible()

    with urlopen(f"{url}/api/models", timeout=5) as handle:
        models_catalog = json.loads(handle.read().decode("utf8"))
    ext_by_name = {item["name"]: item for item in models_catalog.get("extensions", [])}
    # The workstation screens use these three; the API may list further extensions.
    assert {"rates", "fx", "credit"} <= set(ext_by_name), ext_by_name
    assert ext_by_name["rates"]["cap_models"] == ["black", "normal"]

    with page.expect_response(lambda r: r.url.endswith("/api/rates/curve") and r.request.method == "POST") as rates_init:
        page.get_by_role("navigation").get_by_role("button", name="Rates & fixed income", exact=True).click()
    assert rates_init.value.status == 200, rates_init.value.text()
    expect(page.locator(".metadata")).to_contain_text("/api/rates/curve")
    expect(page.get_by_role("heading", name="Zero & simple forward curve")).to_be_visible()
    expect(page.get_by_role("heading", name="Fixed-rate bond analytics")).to_be_visible()
    expect(page.get_by_role("heading", name="Interest rate swap analytics")).to_be_visible()
    expect(page.get_by_role("heading", name="Interest rate cap & floor")).to_be_visible()
    expect(page.get_by_role("heading", name="Curve conventions and limitations")).to_be_visible()
    rates_math = page.locator(".math-panel").get_by_role("button", name="Open math panel")
    rates_math.click()
    expect(page.locator(".math-panel .katex").first).to_be_visible()
    expect(page.locator(".math-panel")).to_contain_text("1e-12")
    expect(page.locator(".math-panel")).to_contain_text("1e-14")
    page.locator(".math-panel").get_by_role("button", name="Hide math panel").click()
    page.get_by_label("Quote rate 1").fill("0.045")
    with page.expect_response(lambda r: r.url.endswith("/api/rates/curve") and r.request.method == "POST") as rates_edit:
        page.get_by_role("button", name="Recalculate curve").first.click()
    assert rates_edit.value.status == 200, rates_edit.value.text()
    expect(page.locator("section", has=page.get_by_role("heading", name="Bootstrap repricing check"))).to_contain_text("0.0450")
    capture(page, screenshots / "rates.png")
    for width, height in ((1920, 1080), (1440, 900), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.get_by_label("Quote rate 1").fill("-0.01")
    page.get_by_label("Quote rate 2").fill("-0.01")
    page.get_by_label("Quote rate 3").fill("-0.005")
    with page.expect_response(lambda r: r.url.endswith("/api/rates/curve") and r.request.method == "POST") as rates_err:
        page.get_by_role("button", name="Recalculate curve").first.click()
    assert rates_err.value.status == 422
    expect(page.get_by_role("alert")).to_be_visible()
    expect(page.get_by_role("heading", name="Zero & simple forward curve")).to_have_count(0)
    page.get_by_role("combobox", name="Cap model").select_option("normal")
    with page.expect_response(lambda r: r.url.endswith("/api/rates/curve") and r.request.method == "POST") as rates_normal:
        page.get_by_role("button", name="Recalculate curve").first.click()
    assert rates_normal.value.status == 200
    expect(page.get_by_role("alert")).to_have_count(0)
    expect(page.get_by_role("heading", name="Zero & simple forward curve")).to_be_visible()

    with page.expect_response(lambda r: r.url.endswith("/api/fx/options") and r.request.method == "POST") as fx_init:
        page.get_by_role("navigation").get_by_role("button", name="FX options & deltas", exact=True).click()
    assert fx_init.value.status == 200, fx_init.value.text()
    expect(page.locator(".metadata")).to_contain_text("/api/fx/options")
    expect(page.get_by_role("heading", name="Garman–Kohlhagen valuation & delta conventions")).to_be_visible()
    expect(page.get_by_role("heading", name="Strikes from delta")).to_be_visible()
    expect(page.get_by_role("heading", name="At-the-money strikes")).to_be_visible()
    expect(page.get_by_role("heading", name="Delta vs strike conventions")).to_be_visible()
    expect(page.locator("section", has=page.get_by_role("heading", name="Strikes from delta"))).to_contain_text("Premium-adjusted forward")
    expect(page.locator("section", has=page.get_by_role("heading", name="Delta vs strike conventions")).locator(".js-plotly-plot")).to_be_visible(timeout=15000)
    page.locator(".math-panel").get_by_role("button", name="Open math panel").click()
    expect(page.locator(".math-panel .katex").first).to_be_visible()
    expect(page.locator(".math-panel")).to_contain_text("1e-12")
    expect(page.locator(".math-panel")).to_contain_text("1e-9")
    page.locator(".math-panel").get_by_role("button", name="Hide math panel").click()
    page.get_by_role("combobox", name="Delta convention").select_option("premium_adjusted_spot")
    page.get_by_label("FX volatility").fill("0.20")
    with page.expect_response(lambda r: r.url.endswith("/api/fx/options") and r.request.method == "POST") as fx_update:
        page.get_by_role("button", name="Price FX option").click()
    assert fx_update.value.status == 200
    expect(page.locator("section", has=page.get_by_role("heading", name="Garman–Kohlhagen valuation & delta conventions"))).to_contain_text("Selected delta (Premium-adjusted spot)")
    capture(page, screenshots / "fx.png")
    for width, height in ((1920, 1080), (1440, 900), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})

    with page.expect_response(lambda r: r.url.endswith("/api/credit/cds") and r.request.method == "POST") as credit_init:
        page.get_by_role("navigation").get_by_role("button", name="Credit & CVA", exact=True).click()
    assert credit_init.value.status == 200, credit_init.value.text()
    expect(page.locator(".metadata")).to_contain_text("/api/credit/cds")
    expect(page.get_by_role("heading", name="Piecewise-constant hazard curve")).to_be_visible()
    expect(page.get_by_role("heading", name="Survival probability curve")).to_be_visible()
    expect(page.get_by_role("heading", name="CDS valuation legs & repricing")).to_be_visible()
    expect(page.get_by_role("heading", name="Credit valuation adjustment (CVA)")).to_be_visible()
    page.locator(".math-panel").get_by_role("button", name="Open math panel").click()
    expect(page.locator(".math-panel .katex").first).to_be_visible()
    expect(page.locator(".math-panel")).to_contain_text("1e-11")
    expect(page.locator(".math-panel")).to_contain_text("1e-13")
    page.locator(".math-panel").get_by_role("button", name="Hide math panel").click()
    page.get_by_label("Exposure profile CSV").fill("0,5;1000000\n2;25000")
    page.get_by_role("button", name="Run credit analytics").first.click()
    expect(page.get_by_role("alert")).to_contain_text("line 1")
    expect(page.get_by_role("heading", name="Credit valuation adjustment (CVA)")).to_have_count(0)
    page.get_by_label("Exposure profile CSV").fill("years,expected_exposure\n0, 0\n2, -100")
    page.get_by_role("button", name="Run credit analytics").first.click()
    expect(page.get_by_role("alert")).to_contain_text("line 3")
    page.get_by_label("Exposure profile CSV").fill("years,expected_exposure\n0, 0\n2, 25000\n5, 18000\n10, 0")
    with page.expect_response(lambda r: r.url.endswith("/api/credit/cds") and r.request.method == "POST") as credit_cva:
        page.get_by_role("button", name="Run credit analytics").first.click()
    assert credit_cva.value.status == 200
    expect(page.get_by_role("alert")).to_have_count(0)
    cva_payload = credit_cva.value.json()
    assert cva_payload["cva"]["cva"] > 0
    assert len(cva_payload["cva"]["contributions"]) == 3
    expect(page.locator("section", has=page.get_by_role("heading", name="Credit valuation adjustment (CVA)"))).to_contain_text(f"{cva_payload['cva']['cva']:,.2f}")
    capture(page, screenshots / "credit.png")
    for width, height in ((1920, 1080), (1440, 900), (1366, 768), (820, 1180), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=5000)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.get_by_role("button", name="Save layout").click()
    with page.expect_response(lambda r: r.url.endswith("/api/credit/cds") and r.request.method == "POST") as credit_reloaded:
        page.reload()
    assert credit_reloaded.value.status == 200
    expect(page.get_by_role("heading", name="Credit & CVA")).to_be_visible()
    expect(page.get_by_role("heading", name="Credit valuation adjustment (CVA)")).to_be_visible()

    find_btn = page.get_by_role("button", name="Find workspace Ctrl K")
    find_btn.focus()
    page.keyboard.press("Control+k")
    palette = page.get_by_role("dialog", name="Command palette")
    expect(palette).to_be_visible()
    palette.get_by_placeholder("Find a workspace…").fill("FX")
    with page.expect_response(lambda r: r.url.endswith("/api/fx/options") and r.request.method == "POST") as fx_palette:
        page.keyboard.press("Enter")
    assert fx_palette.value.status == 200
    expect(page.get_by_role("heading", name="Garman–Kohlhagen valuation & delta conventions")).to_be_visible()
    find_btn.focus()
    page.keyboard.press("Control+k")
    expect(palette).to_be_visible()
    palette.get_by_role("button", name="Enable reduced motion").click()
    expect(page.locator("[data-reduced-motion='true']")).to_have_count(1)
    page.keyboard.press("Escape")
    expect(palette).to_be_hidden()
    assert page.evaluate("document.activeElement?.textContent?.includes('Find workspace')")
    page.keyboard.press("Control+k")
    palette.get_by_role("button", name="Disable reduced motion").click()
    palette.get_by_role("button", name="Reset layout").click()
    expect(page.get_by_role("heading", name="Heston stochastic volatility")).to_be_visible()
    assert not errors, errors


def serve(port):
    from uvicorn import Config, Server

    server = Server(Config("backend.app:app", host="127.0.0.1", port=port, log_level="warning",
                           timeout_graceful_shutdown=2))

    def parent_disconnected():
        # Poll without blocking. On some Windows hosts a thread blocked in a
        # synchronous pipe read stalls the server's socket I/O.
        if os.name == "nt":
            import ctypes
            import msvcrt
            available = ctypes.c_ulong()
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            alive = ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None)
            return not alive or available.value > 0
        import select
        return bool(select.select([sys.stdin], [], [], 0)[0])

    def stop_on_disconnect():
        while not parent_disconnected():
            time.sleep(.25)
        server.should_exit = True

    Thread(target=stop_on_disconnect, daemon=True).start()
    server.run()


def main():
    root = Path.cwd()
    screenshots = Path(os.environ.get("DERIVWS_SCREENSHOTS", root / "docs" / "screenshots"))
    screenshots.mkdir(exist_ok=True, parents=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="derivws-browser-") as temp:
        env = dict(os.environ, DERIVWS_DB=str(Path(temp) / "research.db"))
        child = subprocess.Popen([sys.executable, "-m", "scripts.browser_acceptance", "--serve", str(port)],
                                 env=env, stdin=subprocess.PIPE)
        try:
            for _ in range(100):
                try:
                    with urlopen(url + "/api/health", timeout=1):
                        break
                except URLError:
                    if child.poll() is not None:
                        raise RuntimeError("Backend exited during startup")
                    time.sleep(.1)
            else:
                raise RuntimeError("Backend did not become ready")
            with sync_playwright() as playwright:
                channel = os.environ.get("DERIVWS_BROWSER_CHANNEL")
                browser = playwright.chromium.launch(channel=channel, args=["--enable-unsafe-swiftshader"])
                page = browser.new_page(viewport={"width":1440,"height":900})
                accept(page, url, screenshots)
                for width,height in [(1920,1080),(1440,900),(1366,768),(820,1180),(390,844)]:
                    page = browser.new_page(viewport={"width":width,"height":height})
                    page.goto(url)
                    expect(page.get_by_role("heading", name="Heston stochastic volatility")).to_be_visible(timeout=20000)
                    expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=20000)
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
                    capture(page, screenshots / f"workbench-{width}x{height}.png")
                    page.close()
                browser.close()
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
                raise
    print("Browser acceptance passed, including five viewport sizes")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(int(sys.argv[2]))
    else:
        main()
