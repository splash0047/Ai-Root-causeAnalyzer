"""Run against the disposable Compose demo. Never supply hosted credentials."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright, expect

URL = "http://localhost:5173/"
with sync_playwright() as p, TemporaryDirectory() as folder:
    executable = os.environ.get("TEST_CHROME")
    browser = (
        p.chromium.launch(executable_path=executable)
        if executable
        else p.chromium.launch(channel="chrome")
    )
    errors = []
    page = browser.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(15000)
    page.goto(URL)
    page.locator(".showcase").wait_for()
    page.evaluate("document.fonts.ready")
    for width in (320, 390, 520, 780, 1040, 1260):
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width
    # The sample should advance on its own, then yield to manual inspection.
    page.mouse.move(1, 1)
    page.get_by_role("button", name="Pause incident animation").click()
    expect(page.locator(".stepProgress")).to_have_css("animation-play-state", "paused")
    page.locator(".eventCard button").first.click()
    page.get_by_role("button", name="Play incident animation").click()
    expect(page.locator(".leadCard h3:visible")).to_have_text("Likely cause", timeout=9000)
    page.locator(".eventCard button").last.click()
    expect(page.locator(".leadCard h3:visible")).to_have_text("Impact")
    expect(page.locator(".stepProgress")).to_have_css("animation-play-state", "paused")
    page.emulate_media(reduced_motion="reduce")
    page.reload()
    expect(page.get_by_role("button", name="Play incident animation")).to_be_visible()
    expect(page.locator(".packet").first).to_be_hidden()
    page.emulate_media(reduced_motion="no-preference")
    print("Browser passed animated incident playback and reduced motion")
    # Check interactions in a clean browser profile with no workspace credentials.
    nav = page.get_by_role("navigation")

    def navigate(label):
        nav.get_by_role("button", name=label, exact=True).click()

    navigate("Operations")
    expect(page.locator(".workspaceHeading:visible")).to_have_css("animation-name", "panelEnter")
    page.get_by_role("button", name="Analyze error logs").click()
    log = page.get_by_label("Error log", exact=True)
    log.fill("Connection refused")
    navigate("Ask Rootcause")
    page.get_by_role("button", name="Worker memory").click()
    page.get_by_text("What caused this failure?", exact=True).first.click()
    expect(page.locator(".askPage .question")).to_have_count(1)
    navigate("Investigate")
    expect(log).to_have_value("Connection refused")
    navigate("Ask Rootcause")
    expect(page.locator(".askPage .question")).to_have_count(1)
    navigate("Reports")
    page.get_by_role("button", name="New investigation").click()
    expect(page.get_by_role("tab", name="Datasets")).to_have_attribute("aria-selected", "true")
    page.locator(".examples button").first.click()
    page.get_by_role("button", name="Save report", exact=True).click()
    navigate("Reports")
    page.locator(".saved button").first.click()
    expect(page.locator(".reportTitle")).to_be_visible()
    navigate("Model lab")
    page.get_by_role("button", name="Ablation", exact=True).click()
    expect(page.get_by_label("Samples", exact=True)).to_be_visible()
    page.get_by_role("button", name="Simulator", exact=True).click()
    expect(page.get_by_label("Noise factor", exact=True)).to_be_visible()
    page.emulate_media(reduced_motion="reduce")
    navigate("Reports")
    expect(page.locator(".workspaceHeading:visible")).to_have_css("animation-name", "none")
    page.emulate_media(reduced_motion="no-preference")
    print("Browser passed workspace motion, forms, reports and cross-page state")
    for route in ("status", "ask", "incidents"):
        page.goto(URL + "?case=" + route + "#" + route)
        if route == "status":
            page.get_by_text("Backend operational", exact=True).wait_for()
            assert page.locator(".healthStrip i").count() == 24
        elif route == "ask":
            for name in (
                "First event",
                "Next event",
                "Replay",
                "Pause",
                "Prepare a repair",
            ):
                page.get_by_role("button", name=name, exact=True).click()
            page.get_by_text("Find the affected file in a local repository").click()
            Path(folder, "sample.js").write_text("export const answer = 42")
            page.get_by_label("Choose repository folder").set_input_files(folder)
            page.get_by_text("sample.js", exact=True).click()
            expect(page.get_by_label("Original file")).to_have_value(
                "export const answer = 42"
            )
            page.get_by_label("Proposed replacement").fill("export const answer = 43")
            page.get_by_label("Regression test", exact=True).fill("import 'node:test'")
            page.get_by_role("button", name="Review changes").click()
            download = page.get_by_role("button", name="Download test")
            assert download.is_disabled()
            page.get_by_role("checkbox", name="I reviewed the proposed files").check()
            with page.expect_download() as saved:
                download.click()
            assert saved.value.suggested_filename == "rootcause.test.mjs"
        else:
            page.get_by_label("Workspace key").fill(os.environ["RCA_API_KEY"])
            page.get_by_role("button", name="Open workspace").click()
            page.get_by_text("Preview a checkout incident").click()
            page.get_by_text("Linked spans", exact=False).first.wait_for()
        for width in (320, 390, 780, 1200):
            page.set_viewport_size({"width": width, "height": 800})
            page.evaluate("document.fonts.ready")
            assert page.evaluate("document.documentElement.scrollWidth") <= width, (
                route,
                width,
            )
        print("Browser passed", route)
    assert not errors, errors
    browser.close()
