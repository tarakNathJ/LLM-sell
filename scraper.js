/**
 * ════════════════════════════════════════════════════════════════
 *  VAHAN DASHBOARD SCRAPER — RTO-wise Vehicle Registration Data (ALL Fuel Types)
 *  Uses Playwright to scrape PrimeFaces-based Vahan dashboard
 * ════════════════════════════════════════════════════════════════
 *
 *  USAGE:
 *    npm install && npx playwright install chromium
 *    node scraper.js                              # all states, years 2010-2026
 *    node scraper.js --states "Delhi,Karnataka"   # specific states
 *    node scraper.js --years "2025,2026"          # specific years
 *
 *  OUTPUT (written LIVE, row-by-row):
 *    output/vahan_rto_data.json
 *    output/vahan_rto_data.csv
 *    output/scrape_log.json
 * ════════════════════════════════════════════════════════════════
 */

const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

// ─── CLI ARGS ────────────────────────────────────────────────
const args = process.argv.slice(2);
function getArg(name) {
  const idx = args.indexOf(name);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : null;
}
const cliStates = getArg("--states")
  ? getArg("--states").split(",").map((s) => s.trim())
  : [];
const cliYears = getArg("--years")
  ? getArg("--years").split(",").map((y) => y.trim())
  : [];

// ─── CONFIG ──────────────────────────────────────────────────
const CONFIG = {
  headless: false,
  slowMo: 60,
  navigationTimeout: 120_000,
  actionTimeout: 30_000,
  retryAttempts: 3,
  years: cliYears.length > 0 ? cliYears : Array.from({ length: 17 }, (_, i) => String(2010 + i)),
  limitToStates: cliStates,
  outputDir: path.join(__dirname, "output"),
  vahanURL:
    "https://vahan.parivahan.gov.in/vahan4dashboard/vahan/view/reportview.xhtml",
};

// ─── OUTPUT FILES ────────────────────────────────────────────
if (!fs.existsSync(CONFIG.outputDir))
  fs.mkdirSync(CONFIG.outputDir, { recursive: true });

const JSON_PATH = path.join(CONFIG.outputDir, "vahan_rto_data.json");
const CSV_PATH = path.join(CONFIG.outputDir, "vahan_rto_data.csv");
const LOG_PATH = path.join(CONFIG.outputDir, "scrape_log.json");

const CSV_HEADERS = [
  "scrapedAt",
  "state",
  "year",
  "rtoName",
  "fuelType",
  "count",
];

// ─── FILE WRITERS ────────────────────────────────────────────

let jsonStore = [];
if (fs.existsSync(JSON_PATH)) {
  try {
    jsonStore = JSON.parse(fs.readFileSync(JSON_PATH, "utf-8"));
    console.log(`📂  Resuming — ${jsonStore.length} existing rows loaded.`);
  } catch {
    jsonStore = [];
  }
}

// Fresh CSV each run
fs.writeFileSync(CSV_PATH, CSV_HEADERS.join(",") + "\n", "utf-8");

function csvEscape(val) {
  const s = String(val ?? "");
  return s.includes(",") || s.includes('"') || s.includes("\n")
    ? '"' + s.replace(/"/g, '""') + '"'
    : s;
}

function saveRecord(record) {
  jsonStore.push(record);
  fs.writeFileSync(JSON_PATH, JSON.stringify(jsonStore, null, 2), "utf-8");
  const row = CSV_HEADERS.map((h) => csvEscape(record[h])).join(",") + "\n";
  fs.appendFileSync(CSV_PATH, row, "utf-8");
  console.log(
    `  ✍️  ${record.rtoName} | ${record.fuelType} | ${record.count}`
  );
}

// ─── HELPERS ─────────────────────────────────────────────────
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Dynamically find the State dropdown ID since PrimeFaces generated IDs (like j_idt36) change.
 */
async function getStateDropdownId(page) {
  return page.evaluate(() => {
    const dropdowns = document.querySelectorAll("div.ui-selectonemenu");
    for (const d of dropdowns) {
      if (
        d.textContent.includes("Vahan4 Running States") ||
        d.textContent.includes("Andaman") ||
        d.textContent.includes("Delhi")
      ) {
        return d.id;
      }
    }
    return null;
  });
}

/**
 * Wait for AJAX requests to finish (PrimeFaces uses jQuery for AJAX)
 */
async function waitForAjax(page, timeout = 15_000) {
  try {
    await page.waitForFunction(
      () => {
        // PrimeFaces AJAX indicator
        const ajaxStatus = document.getElementById("j_idt20");
        if (ajaxStatus && ajaxStatus.style.display !== "none") return false;
        // jQuery active count
        if (typeof jQuery !== "undefined" && jQuery.active > 0) return false;
        return true;
      },
      { timeout }
    );
  } catch {
    // Timeout is OK — AJAX might have finished already
  }
  await sleep(500);
}

/**
 * Select an option from a PrimeFaces custom dropdown.
 * IMPORTANT: Uses page.evaluate click to trigger PrimeFaces AJAX properly.
 */
async function pfSelect(page, dropdownId, optionText, retries = 2) {
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      // Close any previously open panels
      await page.evaluate(() => {
        document
          .querySelectorAll(".ui-selectonemenu-panel")
          .forEach((p) => (p.style.display = "none"));
      });
      await sleep(300);

      // Click the dropdown trigger to open
      const trigger =
        (await page.$(`#${dropdownId}_label`)) ||
        (await page.$(`#${dropdownId} .ui-selectonemenu-trigger`)) ||
        (await page.$(`#${dropdownId}`));
      if (!trigger)
        throw new Error(`Dropdown #${dropdownId} not found on page`);

      await trigger.click();
      await sleep(800);

      // Wait for panel to be visible
      const panelSel = `#${dropdownId}_panel`;
      await page.waitForSelector(panelSel, {
        state: "visible",
        timeout: 5_000,
      });
      await sleep(300);

      // Click matching option
      const clicked = await page.evaluate(
        ({ pid, text }) => {
          const panel = document.querySelector(pid);
          if (!panel) return false;
          const items = panel.querySelectorAll("li.ui-selectonemenu-item");
          const lower = text.toLowerCase();
          // Exact match first
          for (const item of items) {
            const t = (
              item.textContent ||
              item.getAttribute("data-label") ||
              ""
            )
              .trim()
              .toLowerCase();
            if (t === lower) {
              item.click();
              return true;
            }
          }
          // Partial match
          for (const item of items) {
            const t = (
              item.textContent ||
              item.getAttribute("data-label") ||
              ""
            )
              .trim()
              .toLowerCase();
            if (t.includes(lower)) {
              item.click();
              return true;
            }
          }
          return false;
        },
        { pid: panelSel, text: optionText }
      );

      if (!clicked)
        throw new Error(
          `Option "${optionText}" not found in #${dropdownId}`
        );

      // Wait for AJAX to process the selection
      await waitForAjax(page);
      await sleep(1000);
      return true;
    } catch (err) {
      if (attempt === retries) throw err;
      console.log(
        `  ⚠️  pfSelect retry ${attempt + 1}: "${optionText}" in #${dropdownId}: ${err.message}`
      );
      await sleep(500);
    }
  }
}

/**
 * Get all option texts from a PrimeFaces dropdown
 */
async function pfGetOptions(page, dropdownId) {
  try {
    await page.evaluate(() => {
      document
        .querySelectorAll(".ui-selectonemenu-panel")
        .forEach((p) => (p.style.display = "none"));
    });
    await sleep(200);

    const trigger =
      (await page.$(`#${dropdownId}_label`)) ||
      (await page.$(`#${dropdownId}`));
    if (!trigger) return [];

    await trigger.click();
    await sleep(800);

    const panelSel = `#${dropdownId}_panel`;
    await page
      .waitForSelector(panelSel, { state: "visible", timeout: 5_000 })
      .catch(() => {});

    const options = await page.evaluate((pid) => {
      const panel = document.querySelector(pid);
      if (!panel) return [];
      return Array.from(
        panel.querySelectorAll("li.ui-selectonemenu-item")
      )
        .map(
          (item) =>
            (
              item.textContent ||
              item.getAttribute("data-label") ||
              ""
            ).trim()
        )
        .filter((t) => t);
    }, panelSel);

    await page.keyboard.press("Escape");
    await sleep(300);
    return options;
  } catch {
    return [];
  }
}

/**
 * Click the Refresh button and wait for table
 */
async function clickRefresh(page) {
  // Find Refresh button by iterating possible IDs
  const clicked = await page.evaluate(() => {
    // Try by text content
    const allBtns = document.querySelectorAll(
      "button, a.ui-button, .ui-button, input[type=button]"
    );
    for (const el of allBtns) {
      const text = (el.textContent || el.value || "").trim().toLowerCase();
      if (text.includes("refresh")) {
        el.click();
        return true;
      }
    }
    // Try by known IDs
    for (const id of ["j_idt67", "j_idt68", "j_idt69", "j_idt70"]) {
      const el = document.getElementById(id);
      if (el) {
        el.click();
        return true;
      }
    }
    return false;
  });

  if (!clicked) {
    console.log("    ⚠️  Refresh button not found, trying keyboard Enter...");
    await page.keyboard.press("Enter");
  }

  await sleep(2000);
  await waitForAjax(page, 30_000);
  await page
    .waitForLoadState("networkidle", { timeout: 30_000 })
    .catch(() => {});
  await sleep(2000);
}

/**
 * Verify the table shows expected Y/X axis configuration.
 * Returns the actual table title text.
 */
async function getTableTitle(page) {
  return page
    .evaluate(() => {
      // Look for the table title
      const titleEl = document.querySelector(
        ".ui-datatable-header, .ui-panel-title, [class*='header']"
      );
      return titleEl ? titleEl.textContent.trim() : "";
    })
    .catch(() => "");
}

/**
 * Scrape the PrimeFaces datatable.
 *
 * The table `#groupingTable` has this structure:
 *   - Header row 0: empty spacer cells
 *   - Header row 1: ["S No", "<Y-axis label>", "<X-axis label>", "TOTAL"]  (or similar)
 *   - Header row 2: actual sub-column names (e.g., fuel types or RTO names)
 *   - Body: each row = [S.No, RowLabel, ...fuel/RTO values..., TOTAL]
 *
 * We need header row 2 (the actual sub-column names) to map to data.
 */
async function scrapeTable(page) {
  return page.evaluate(() => {
    const table =
      document.getElementById("groupingTable") ||
      document.getElementById("vchgroupTable") ||
      document.querySelector(".ui-datatable");
    if (!table) return { frozenHeaders: [], dataHeaders: [], rows: [], rowCount: 0 };

    // ── Get all header rows from scrollable header ─────
    const scrollHeader = table.querySelector(
      ".ui-datatable-scrollable-header"
    );
    const frozenHeader = table.querySelector(".ui-datatable-frozenheader");

    // Collect all header rows
    const allHeaderRows = [];
    const headerArea = scrollHeader || frozenHeader || table;
    headerArea.querySelectorAll("thead tr").forEach((tr) => {
      const cells = [];
      tr.querySelectorAll("th").forEach((th) =>
        cells.push(th.textContent.trim())
      );
      allHeaderRows.push(cells);
    });

    // The last header row contains the actual data columns
    // The second-to-last contains the group labels like "S No", "Rto", "Fuel", "TOTAL"
    const dataHeaders =
      allHeaderRows.length > 0
        ? allHeaderRows[allHeaderRows.length - 1]
        : [];
    const frozenHeaders =
      allHeaderRows.length > 1
        ? allHeaderRows[allHeaderRows.length - 2]
        : [];

    // ── Get body rows ──────────────────────────────────
    const rows = [];
    const scrollBodies = table.querySelectorAll(
      ".ui-datatable-scrollable-body tbody"
    );
    const tbody =
      scrollBodies.length > 0
        ? scrollBodies[0]
        : table.querySelector("tbody");

    if (tbody) {
      tbody.querySelectorAll("tr").forEach((tr) => {
        const cells = [];
        tr.querySelectorAll("td").forEach((td) =>
          cells.push(td.textContent.trim())
        );
        if (cells.length > 0 && cells.some((c) => c !== ""))
          rows.push(cells);
      });
    }

    return {
      frozenHeaders,
      dataHeaders,
      rows,
      rowCount: rows.length,
      allHeaderRows,
    };
  });
}

/**
 * Scrape all paginated pages
 */
async function scrapeAllPages(page) {
  let allRows = [];
  let tableInfo = null;

  // Go to first page
  try {
    const firstBtn = await page.$(
      ".ui-paginator-first:not(.ui-state-disabled)"
    );
    if (firstBtn) {
      await firstBtn.click();
      await sleep(1500);
      await waitForAjax(page);
      await sleep(1000);
    }
  } catch {}

  let pageNum = 1;
  while (true) {
    const info = await scrapeTable(page);
    if (pageNum === 1) tableInfo = info;

    if (info.rows.length === 0) break;
    allRows = [...allRows, ...info.rows];
    console.log(`      Page ${pageNum}: ${info.rows.length} rows`);

    // Check for next page
    try {
      const nextBtn = await page.$(
        ".ui-paginator-next:not(.ui-state-disabled)"
      );
      if (!nextBtn) break;
      const disabled = await nextBtn.evaluate((el) =>
        el.classList.contains("ui-state-disabled")
      );
      if (disabled) break;

      await nextBtn.click();
      await sleep(1500);
      await waitForAjax(page);
      await sleep(1000);
      pageNum++;
    } catch {
      break;
    }
  }

  return {
    frozenHeaders: tableInfo?.frozenHeaders || [],
    dataHeaders: tableInfo?.dataHeaders || [],
    rows: allRows,
    allHeaderRows: tableInfo?.allHeaderRows || [],
  };
}

// ─── MAIN SCRAPER ────────────────────────────────────────────
async function runScraper() {
  console.log("\n🚗  VAHAN SCRAPER — RTO-wise Vehicle Registration Data (ALL Fuel Types)");
  console.log("═══════════════════════════════════════════════════════");
  console.log(`📅  Started: ${new Date().toISOString()}`);
  if (CONFIG.limitToStates.length > 0)
    console.log(`🎯  States: ${CONFIG.limitToStates.join(", ")}`);
  console.log(`📆  Years: ${CONFIG.years.join(", ")}\n`);

  const runLog = {
    startedAt: new Date().toISOString(),
    finishedAt: null,
    totalRecords: 0,
    statesScraped: [],
    statesFailed: [],
    errors: [],
  };

  const browser = await chromium.launch({
    headless: CONFIG.headless,
    slowMo: CONFIG.slowMo,
    args: ["--no-sandbox", "--disable-setuid-sandbox"],
  });

  const context = await browser.newContext({
    viewport: { width: 1400, height: 900 },
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
  });

  const page = await context.newPage();
  page.setDefaultTimeout(CONFIG.actionTimeout);
  page.setDefaultNavigationTimeout(CONFIG.navigationTimeout);

  try {
    // ── LOAD PAGE ──────────────────────────────────────
    console.log("🌐  Loading Vahan dashboard...");
    await page.goto(CONFIG.vahanURL, { waitUntil: "networkidle" });
    await sleep(5000);
    console.log("✅  Loaded\n");

    // ── GET STATE LIST ─────────────────────────────────
    console.log("📋  Getting state list...");
    const stateDropdownId = await getStateDropdownId(page);
    if (!stateDropdownId) {
      throw new Error("Could not find the State dropdown on the page");
    }
    console.log(`   State dropdown ID detected: ${stateDropdownId}`);
    
    const stateOptions = await pfGetOptions(page, stateDropdownId);
    console.log(`   Found ${stateOptions.length} states`);

    let statesToScrape = stateOptions.filter(
      (s) =>
        s &&
        !s.toLowerCase().includes("all vahan") &&
        !s.toLowerCase().startsWith("all")
    );

    if (CONFIG.limitToStates.length > 0) {
      statesToScrape = statesToScrape.filter((s) => {
        const stateLower = s.toLowerCase();
        return CONFIG.limitToStates.some((ls) => {
          const query = ls.toLowerCase();
          if (stateLower.includes(query)) return true;
          // Aliases for UT of DNH and DD (Dadra & Nagar Haveli and Daman & Diu)
          if (
            (query.includes("dadra") || query.includes("daman") || query.includes("dnh") || query.includes("diu")) &&
            (stateLower.includes("dnh") || stateLower.includes("daman") || stateLower.includes("dadra") || stateLower.includes("diu"))
          ) {
            return true;
          }
          return false;
        });
      });
    }

    console.log(`🎯  Will scrape ${statesToScrape.length} states\n`);

    if (statesToScrape.length === 0) {
      console.log("⚠️  No matching states found. Available:");
      stateOptions.forEach((s) => console.log(`   - ${s}`));
      return;
    }

    // ── LOOP: STATE × YEAR ─────────────────────────────
    for (let si = 0; si < statesToScrape.length; si++) {
      const stateName = statesToScrape[si];
      console.log(
        `\n[${si + 1}/${statesToScrape.length}] 📍 ${stateName}`
      );
      console.log("─".repeat(50));

      let stateSuccess = false;

      for (const year of CONFIG.years) {
        console.log(`\n  📆 Year: ${year}`);

        let success = false;
        for (let attempt = 1; attempt <= CONFIG.retryAttempts; attempt++) {
          try {
            // ── Configure dropdowns (ORDER matters for PrimeFaces AJAX) ──

            // 1. Select State FIRST (this populates RTO options and enables Rto in Y-axis)
            await pfSelect(page, stateDropdownId, stateName);
            console.log(`    ✓ State → ${stateName}`);
            await sleep(2000); // Extra wait for AJAX to populate dependent dropdowns

            // 2. Y-Axis = "Rto" (this is the key — show RTOs as rows)
            await pfSelect(page, "yaxisVar", "Rto");
            console.log(`    ✓ Y-Axis → Rto`);
            await sleep(1500);

            // 3. X-Axis = "Fuel" (show fuel types as columns)
            await pfSelect(page, "xaxisVar", "Fuel");
            console.log(`    ✓ X-Axis → Fuel`);
            await sleep(1500);

            // 4. Year
            await pfSelect(page, "selectedYear", String(year));
            console.log(`    ✓ Year → ${year}`);
            await sleep(1000);

            // 5. Click Refresh and wait
            await clickRefresh(page);
            console.log(`    ✓ Refreshed`);
            await sleep(3000);

            // 6. Scrape all pages
            const { frozenHeaders, dataHeaders, rows, allHeaderRows } =
              await scrapeAllPages(page);

            // Debug output
            console.log(`    📊 Header rows: ${allHeaderRows.length}`);
            for (let hi = 0; hi < allHeaderRows.length; hi++) {
              const hdr = allHeaderRows[hi].filter((h) => h !== "");
              if (hdr.length > 0) {
                console.log(
                  `       Row ${hi}: ${hdr.slice(0, 6).join(" | ")}${hdr.length > 6 ? ` ... (${hdr.length} cols)` : ""}`
                );
              }
            }
            console.log(`    📊 ${rows.length} data rows`);

            if (rows.length === 0) {
              console.log(`    ⚠️  No data for ${stateName} / ${year}`);
              success = true;
              break;
            }

            // 7. Parse the table
            // The table structure (after setting Y=Rto, X=Fuel):
            //   allHeaderRows[-2]: ["S No", "Rto", "Fuel", "TOTAL"]  (frozen/group headers)
            //   allHeaderRows[-1]: ["BIO-CNG", "DIESEL", ..., "ELECTRIC(BOV)", ..., "STRONG HYBRID EV"]
            //   row: ["1", "RTO_NAME", "val1", "val2", ..., "evCount", ..., "total"]
            //
            // If Y=Rto is NOT applied (table shows Vehicle Class instead):
            //   allHeaderRows[-2]: ["S No", "Vehicle Class", "Fuel", "TOTAL"]
            //   allHeaderRows[-1]: same fuel columns
            //   row: ["1", "VEHICLE_CLASS", "val1", ...]
            //
            // In both cases, the data structure is the same:
            //   - Cols 0,1 = S.No + row label (RTO or Vehicle Class)
            //   - Cols 2..N-1 = fuel values matching dataHeaders
            //   - Col N = TOTAL

            // Build the fuel column mapping
            // dataHeaders (last header row) contains the fuel type names
            // But it may also include "S No", "Rto", etc. if there's no frozen split

            // Determine how many "frozen" columns are in the data
            // First two columns in each row are S.No and the label
            const frozenColCount = 2; // S.No + label (Rto name or Vehicle Class)

            // The dataHeaders may or may not include the frozen columns
            // Check if dataHeaders starts with fuel names (no frozen cols in headers)
            // or includes "S No" etc.
            let fuelHeaders = [];
            let fuelStartInRow = frozenColCount;

            const firstDH = (dataHeaders[0] || "").toUpperCase();
            if (
              firstDH === "S NO" ||
              firstDH === "" ||
              firstDH === "S.NO"
            ) {
              // dataHeaders includes frozen cols; skip first N to get fuel names
              // Find where fuel names start in dataHeaders
              let startIdx = 0;
              for (let i = 0; i < dataHeaders.length; i++) {
                const h = dataHeaders[i].toUpperCase();
                if (
                  h !== "" &&
                  h !== "S NO" &&
                  h !== "S.NO" &&
                  h !== "RTO" &&
                  h !== "VEHICLE CLASS" &&
                  h !== "MAKER" &&
                  h !== "NORMS"
                ) {
                  startIdx = i;
                  break;
                }
              }
              fuelHeaders = dataHeaders.slice(startIdx);
              fuelStartInRow = startIdx;
            } else {
              // dataHeaders only has fuel names (frozen cols are separate)
              fuelHeaders = dataHeaders;
              fuelStartInRow = frozenColCount;
            }

            console.log(
              `    🔧 Fuel headers (${fuelHeaders.length}): ${fuelHeaders.slice(0, 5).join(", ")}${fuelHeaders.length > 5 ? " ..." : ""}`
            );

            // Detect if Y-axis is actually "Rto" by checking frozen headers
            const isRtoAxis =
              frozenHeaders.some(
                (h) => h.toUpperCase().includes("RTO")
              ) ||
              (allHeaderRows.length > 1 &&
                allHeaderRows[allHeaderRows.length - 2].some(
                  (h) => h.toUpperCase().includes("RTO")
                ));

            console.log(
              `    📐 Y-Axis detected: ${isRtoAxis ? "Rto ✓" : "Vehicle Class (fallback)"}`
            );

            // 8. Extract ALL fuel type records from each row
            for (const row of rows) {
              if (row.length < 3) continue;

              // Col 0 = S.No (number), Col 1 = RTO name (or Vehicle Class)
              const label = row[1] || row[0] || "";

              // Skip empty, header-like, or total rows
              if (
                !label ||
                label.toUpperCase() === "TOTAL" ||
                label.toUpperCase() === "S NO" ||
                label.toUpperCase() === "RTO"
              )
                continue;

              // Save ALL fuel types for this RTO
              for (let i = 0; i < fuelHeaders.length; i++) {
                const fuelName = fuelHeaders[i];
                if (!fuelName || fuelName.toUpperCase() === "TOTAL")
                  continue;

                const cellIdx = fuelStartInRow + i;
                const countStr = row[cellIdx] || "0";
                const count =
                  parseInt(countStr.replace(/,/g, ""), 10) || 0;

                saveRecord({
                  scrapedAt: new Date().toISOString(),
                  state: stateName,
                  year: String(year),
                  rtoName: label,
                  fuelType: fuelName,
                  count,
                });
                runLog.totalRecords++;
              }
            }

            success = true;
            stateSuccess = true;
            break;
          } catch (err) {
            console.error(
              `    ❌ Attempt ${attempt}/${CONFIG.retryAttempts}: ${err.message}`
            );
            runLog.errors.push({
              state: stateName,
              year,
              attempt,
              error: err.message,
            });

            if (attempt < CONFIG.retryAttempts) {
              console.log(`    🔄 Retrying — reloading page...`);
              await sleep(3000);
              try {
                await page.goto(CONFIG.vahanURL, {
                  waitUntil: "networkidle",
                });
                await sleep(5000);
              } catch {}
            }
          }
        }

        if (!success)
          console.log(`    ❌ Failed: ${stateName} / ${year}`);

        await sleep(1500);
      }

      if (stateSuccess) runLog.statesScraped.push(stateName);
      else runLog.statesFailed.push(stateName);

      fs.writeFileSync(LOG_PATH, JSON.stringify(runLog, null, 2), "utf-8");
      await sleep(2000);
    }
  } catch (fatal) {
    console.error(`\n💥 FATAL: ${fatal.message}`);
    console.error(fatal.stack);
    runLog.errors.push({ fatal: fatal.message });
  } finally {
    await browser.close();
    runLog.finishedAt = new Date().toISOString();
    fs.writeFileSync(LOG_PATH, JSON.stringify(runLog, null, 2), "utf-8");

    const mins = (
      (new Date(runLog.finishedAt) - new Date(runLog.startedAt)) /
      60_000
    ).toFixed(1);

    console.log(
      "\n═══════════════════════════════════════════════════════"
    );
    console.log("✅  SCRAPE COMPLETE");
    console.log(`⏱️   ${mins} min | 📊 ${runLog.totalRecords} records`);
    console.log(
      `✅  OK: ${runLog.statesScraped.length} | ❌ Failed: ${runLog.statesFailed.length}`
    );
    if (runLog.statesFailed.length > 0)
      console.log(`    Failed: ${runLog.statesFailed.join(", ")}`);
    console.log(`📁  JSON: ${JSON_PATH}`);
    console.log(`📁  CSV:  ${CSV_PATH}`);
    console.log(`📁  Log:  ${LOG_PATH}`);
    console.log(
      "═══════════════════════════════════════════════════════\n"
    );
  }
}

// ─── RUN ─────────────────────────────────────────────────────
runScraper().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});
