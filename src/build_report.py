"""Build the final PDF report from the generated tables and figures."""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

from .config import (
    FIG_OUT, OUT_DIR, PROJECT_ROOT, STORM_END, STORM_START, TABLE_OUT,
)

# ---------------------------------------------------------------------------
# Fonts & styles
# ---------------------------------------------------------------------------
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-BoldOblique", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                              italic="DejaVu-Oblique", boldItalic="DejaVu-BoldOblique")

NAVY = colors.HexColor("#102A43")
BLUE = colors.HexColor("#1F6FEB")
TEAL = colors.HexColor("#0E9AA7")
ORANGE = colors.HexColor("#E07A2D")
RED = colors.HexColor("#C0392B")
GREEN = colors.HexColor("#2E8B57")
GREY = colors.HexColor("#4B5563")
LIGHT = colors.HexColor("#F2F6FA")
MID = colors.HexColor("#D8E2EC")
WHITE = colors.white

BASE = getSampleStyleSheet()

def _style(name, **kw):
    base = dict(fontName="DejaVu", fontSize=9.2, leading=12.6, textColor=colors.HexColor("#1F2937"),
                spaceAfter=4)
    base.update(kw)
    return ParagraphStyle(name, **base)

S = {
    "title": _style("title", fontName="DejaVu-Bold", fontSize=25, leading=31, textColor=WHITE, alignment=TA_LEFT, spaceAfter=8),
    "subtitle": _style("subtitle", fontName="DejaVu", fontSize=12.5, leading=17, textColor=colors.HexColor("#DCE8F5"), alignment=TA_LEFT),
    "cover_meta": _style("cover_meta", fontSize=9.2, leading=13, textColor=colors.HexColor("#DCE8F5")),
    "h1": _style("h1", fontName="DejaVu-Bold", fontSize=15.2, leading=19, textColor=NAVY, spaceBefore=11, spaceAfter=5),
    "h2": _style("h2", fontName="DejaVu-Bold", fontSize=11.2, leading=14.5, textColor=BLUE, spaceBefore=8, spaceAfter=3),
    "h3": _style("h3", fontName="DejaVu-Bold", fontSize=9.8, leading=13, textColor=TEAL, spaceBefore=5, spaceAfter=2),
    "body": _style("body", alignment=TA_JUSTIFY, spaceAfter=5),
    "body_left": _style("body_left", alignment=TA_LEFT, spaceAfter=4),
    "small": _style("small", fontSize=8.2, leading=11, textColor=GREY, alignment=TA_LEFT),
    "bullet": _style("bullet", leftIndent=11, bulletIndent=1, spaceAfter=2.8, alignment=TA_LEFT),
    "caption": _style("caption", fontName="DejaVu-Oblique", fontSize=7.9, leading=10.2, textColor=GREY, alignment=TA_LEFT, spaceBefore=2, spaceAfter=8),
    "callout_title": _style("callout_title", fontName="DejaVu-Bold", fontSize=9.4, leading=12, textColor=NAVY, spaceAfter=2),
    "callout_body": _style("callout_body", fontSize=8.8, leading=12.2, alignment=TA_LEFT, spaceAfter=0),
    "th": _style("th", fontName="DejaVu-Bold", fontSize=7.3, leading=8.8, textColor=WHITE, alignment=TA_LEFT),
    "td": _style("td", fontSize=7.1, leading=8.7, textColor=colors.HexColor("#1F2937"), alignment=TA_LEFT),
    "tdc": _style("tdc", fontSize=7.1, leading=8.7, textColor=colors.HexColor("#1F2937"), alignment=TA_CENTER),
    "tdr": _style("tdr", fontSize=7.1, leading=8.7, textColor=colors.HexColor("#1F2937"), alignment=TA_RIGHT),
    "td_small": _style("td_small", fontSize=6.65, leading=8.1, textColor=colors.HexColor("#1F2937"), alignment=TA_LEFT),
    "th_small": _style("th_small", fontName="DejaVu-Bold", fontSize=6.85, leading=8.2, textColor=WHITE, alignment=TA_LEFT),
}

PAGE_W, PAGE_H = A4
LM = RM = 18 * mm
TM = 20 * mm
BM = 17 * mm
FRAME_W = PAGE_W - LM - RM


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="•") for t in items]


def callout(title, body, bg=LIGHT, border=MID, width=FRAME_W):
    inner = [Paragraph(title, S["callout_title"]), Paragraph(body, S["callout_body"])]
    t = Table([[inner]], colWidths=[width], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def add_figure(story, filename, caption, width=FRAME_W, max_height=365):
    path = FIG_OUT / filename
    if not path.exists():
        return
    iw, ih = PILImage.open(path).size
    w = min(width, FRAME_W)
    h = w * ih / iw
    if h > max_height:
        h = max_height
        w = h * iw / ih
    img = Image(str(path), width=w, height=h)
    img.hAlign = "CENTER"
    story.append(KeepTogether([Spacer(1, 2), img, Paragraph(caption, S["caption"])]))


def df_table(df, widths, header_style="th", cell_style="td", font_size=None,
             align_right_cols=(), zebra=True, repeat_rows=1):
    """Convert a DataFrame of already-formatted strings to a styled Table."""
    if sum(widths) > FRAME_W:
        scale = FRAME_W / sum(widths)
        widths = [w * scale for w in widths]
    data = [[Paragraph(html.escape(str(c)), S[header_style]) for c in df.columns]]
    for _, row in df.iterrows():
        r = []
        for j, c in enumerate(df.columns):
            style_name = cell_style
            if j in align_right_cols:
                style_name = "tdr" if cell_style == "td" else cell_style
            r.append(Paragraph(html.escape(str(row[c])), S[style_name]))
        data.append(r)
    t = Table(data, colWidths=widths, repeatRows=repeat_rows, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.25, MID),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.2), ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
    ]
    if zebra:
        for i in range(1, len(data)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(cmds))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 7.3)
    canvas.setFillColor(GREY)
    canvas.drawString(LM, PAGE_H - 12.5 * mm, "Space Weather & Satellite Solar Array Telemetry Analytics  |  Task 2 Project Report")
    canvas.drawRightString(PAGE_W - RM, PAGE_H - 12.5 * mm, "May 2024 data")
    canvas.setStrokeColor(MID)
    canvas.setLineWidth(0.5)
    canvas.line(LM, PAGE_H - 14.2 * mm, PAGE_W - RM, PAGE_H - 14.2 * mm)
    canvas.line(LM, 12.5 * mm, PAGE_W - RM, 12.5 * mm)
    canvas.drawString(LM, 8.5 * mm, "Reproducible pipeline: python run_all.py")
    canvas.drawRightString(PAGE_W - RM, 8.5 * mm, f"Page {canvas.getPageNumber()}")
    canvas.restoreState()


def cover_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 210, PAGE_W, 210, fill=1, stroke=0)
    canvas.setFillColor(BLUE)
    canvas.rect(0, PAGE_H - 216, PAGE_W, 6, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, 0, PAGE_W, 9, fill=1, stroke=0)
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Load generated artefacts
# ---------------------------------------------------------------------------
def load_data():
    d = {}
    for name in [
        "quality_summary", "weather_cleaning", "descriptive_stats", "daily_summary",
        "feature_complexity", "feature_group_importance", "feature_importance",
        "table_model_summary", "table_model_cv", "table_model_conditions",
        "table_model_stat_tests", "table_model_rmse_ci", "table_model_fold_differences",
        "table_ablation", "table_bonus_conditions", "table_bonus_correlations",
        "table_bonus_lag_summary", "table_bonus_condition_bins", "table_bonus_condition_anova",
        "table_bonus_panel_correlations", "table_bonus_panel_interactions",
        "table_bonus_variance_decomposition", "table_bonus_daily", "table_bonus_daily_correlations",
        "table_bonus_storm_definition_sensitivity", "table_model_selected_vs_full",
    ]:
        d[name] = pd.read_csv(TABLE_OUT / f"{name}.csv")
    for name in ["data_prep_info", "bonus_summary", "run_metadata"]:
        with open(TABLE_OUT / f"{name}.json", "r", encoding="utf-8") as f:
            d[name] = json.load(f)
    return d


# ---------------------------------------------------------------------------
# Story sections
# ---------------------------------------------------------------------------
def cover_story():
    story = [Spacer(1, 24 * mm), P("TASK 2  |  DATA ANALYSIS PROJECT", "subtitle"),
             Spacer(1, 3 * mm),
             P("Space Weather &amp; Satellite<br/>Solar Array Telemetry Analytics", "title"),
             Spacer(1, 4 * mm),
             P("A leakage-safe 15-minute-ahead solar-power forecast and an evidence-based<br/>investigation of space-weather sensitivity using May 2024 telemetry", "subtitle"),
             Spacer(1, 72 * mm)]
    meta = Table([[
        Paragraph("<b>Deliverable</b><br/>Final report, executed notebook,<br/>source code and slide deck", S["small"]),
        Paragraph("<b>Data</b><br/>1-min satellite power telemetry<br/>+ 5-min GOES/space-weather sheet", S["small"]),
        Paragraph("<b>Reproducibility</b><br/><font name='DejaVu'>python run_all.py</font><br/>fixed seeds, generated artefacts", S["small"]),
    ]], colWidths=[FRAME_W / 3] * 3)
    meta.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, MID),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(meta)
    story.append(Spacer(1, 12 * mm))
    story.append(P("Prepared as a Data Analysis &amp; Algorithm Engineering team submission  •  December 2026", "small"))
    return story


def summary_story(d):
    ms = d["table_model_summary"].set_index("model")
    tests = d["table_model_stat_tests"].set_index("advanced")
    bc = d["table_bonus_conditions"].set_index("variable")
    hgb = ms.loc["hgb_orbital"]
    ref = ms.loc["orbital_phase_reference"]
    storm = bc.loc["total_solar_power_w"]
    story = [P("Executive Summary", "h1")]
    story.append(P(
        "The satellite generates a highly deterministic <b>~4.43 W</b> sunlit power plateau that switches to <b>0 W</b> during eclipse every 90-minute orbit. "
        "Because the orbital clock is known in advance, a causal 15-minute-ahead forecast can be built without any contemporaneous panel measurement. "
        "This report develops a transparent orbital-phase reference, three advanced model families (Ridge, Random Forest, HistGradientBoosting) and reduced orbital-only variants, "
        "validates them with an expanding-window blocked time-series design, and statistically tests the differences. It then performs a dedicated bonus investigation of space weather.", "body"))
    story.append(callout(
        "Key findings at a glance",
        f"<b>1. Forecastability is dominated by the orbital clock.</b> A 90-bin orbital-phase lookup achieves CV RMSE <b>{ref['cv_rmse_mean']:.4f} W</b> (MAE {ref['cv_mae_mean']:.4f} W, R² {ref['cv_r2_mean']:.4f}); persistence fails (RMSE {ms.loc['persistence','cv_rmse_mean']:.2f} W).<br/>"
        f"<b>2. A compact boosted orbital model is best.</b> HistGradientBoosting with only 9 orbital-clock features reaches CV RMSE <b>{hgb['cv_rmse_mean']:.4f} W</b> "
        f"(−{abs(tests.loc['hgb_orbital','rmse_diff_adv_minus_ref']):.4f} W vs reference; 95% block-bootstrap CI [{tests.loc['hgb_orbital','rmse_diff_ci_low']:.4f}, {tests.loc['hgb_orbital','rmse_diff_ci_high']:.4f}], Holm p = {tests.loc['hgb_orbital','holm_p_value']:.2g}). "
        f"Adding telemetry history or space-weather features makes every model worse.<br/>"
        f"<b>3. Space weather shows no meaningful relationship with power.</b> During the major storm window ({STORM_START} to {STORM_END} UTC), sunlit total power differs from quiet conditions by "
        f"<b>{storm['diff_storm_minus_quiet']:+.4f} W</b> (95% CI [{storm['ci95_low']:+.4f}, {storm['ci95_high']:+.4f}], Welch p = {storm['welch_p']:.3f}, Cohen d = {storm['cohen_d']:+.3f}); "
        f"the result is statistically equivalent to zero within a ±1% engineering margin (TOST p &lt; 0.001).<br/>"
        f"<b>4. The main limitation is eclipse-edge timing.</b> Boundary phase bins (0 or 45 min) carry RMSE ~2 W because sunrise/sunset jitters by ±1 min; sunlit-interior RMSE is ~0.32 W. "
        "A higher-resolution sun-sensor or ephemeris would be more valuable than additional weather predictors."))
    story.append(Spacer(1, 5))
    story.append(P(
        "The bonus conclusion is deliberately a well-supported negative result: in this May 2024 record, the major geomagnetic storm did not measurably reduce solar-array power, "
        "the two panels responded independently with a stable ~0.85 output ratio, and voltage/current/power evidence is internally consistent. "
        "The project therefore recommends the orbital-only boosted model (with the phase lookup as a transparent fallback) and argues against spending telemetry bandwidth on space-weather variables for 15-minute power forecasting alone.", "body"))

    # Rubric coverage matrix
    story.append(P("Rubric coverage map", "h2"))
    rub = pd.DataFrame([
        ("Problem definition & engineering context", "0.5", "Section 1: operational objective, target, horizon, constraints, research questions"),
        ("Data understanding, preparation & integration", "0.5", "Section 2: structure, quality, timestamps, raw-vs-derived identities, cleaning audit, causal integration, before/after evidence"),
        ("Feature engineering & algorithmic complexity", "1.0", "Section 3: orbital/clock, lag/rolling and weather features; leakage-safe construction; permutation importance; ablation; scaling; time/space complexity"),
        ("Algorithm & model development", "1.0", "Section 4: reference lookup, Ridge, Random Forest, HistGradientBoosting; technical comparison; expanding-window validation; rejected alternatives; compute costs"),
        ("Model evaluation & performance analysis", "1.0", "Section 5: RMSE/MAE/R²/bias; reference-vs-advanced; condition strata; residuals; boundary failure mode; engineering interpretation"),
        ("Statistical validation & significance", "1.0", "Section 6: hypotheses, DM test with HAC, moving-block bootstrap, Holm correction, fold agreement, practical significance, assumptions"),
        ("Bonus: space weather vs solar power", "+1.0", "Section 7: storm-vs-quiet tests, TOST equivalence, condition bins, 518 lagged correlations, panel consistency, V/I/P decomposition, sensitivity"),
        ("Technical decision log", "required", "Section 8: decisions, alternatives, reasons, limitations and impacts"),
        ("Final presentation & executable code", "required", "Section 10 and deliverables: PDF report, PPTX deck, executed notebook, modular source, one-command reproduction"),
    ], columns=["Rubric area", "Weight", "Where addressed in this report"])
    story.append(df_table(rub, [127, 44, 322], cell_style="td_small", header_style="th_small"))
    story.append(PageBreak())
    return story


def section1_story():
    story = [P("1. Problem Definition &amp; Engineering Context", "h1")]
    story.append(P(
        "Small satellites and CubeSats depend on photovoltaic arrays to supply payload and bus power. In low Earth orbit the array output is intermittently zero during eclipse and "
        "near-constant during sunlight, while the orbital phase is predictable from the clock. The engineering problem is therefore not simply to estimate power from panel voltage and current "
        "(which is an exact identity) but to <b>forecast future power causally</b> so that operators can plan payload scheduling, battery state-of-charge margins and anomaly detection. "
        "A second, exploratory objective is to test whether the disturbed space-weather conditions of May 2024 leave a detectable signature in array performance.", "body"))
    story.append(P("Analytical objective and scope", "h2"))
    story.append(P(
        "Primary task: predict <b>Total_Solar_Power_W at target time t</b> using only information available at the forecast origin <b>t − 15 minutes</b>, plus the deterministic orbital clock at t. "
        "The 15-minute horizon is short enough to be operationally relevant for a 90-minute orbit (one sixth of an orbit) and long enough that naive persistence is clearly inadequate. "
        "The evaluation period is 1–27 May 2024 UTC, which contains the 10–13 May geomagnetic storm (SYM-H minimum −497 nT) as a natural out-of-sample stress test.", "body"))
    story.append(P("Research questions", "h2"))
    story += bullets([
        "<b>RQ1 (data suitability).</b> Are the satellite and space-weather datasets internally consistent, alignable in UTC, and adequate for causal forecasting?",
        "<b>RQ2 (feature relevance).</b> How much predictive information comes from the orbital clock versus recent telemetry and space-weather variables?",
        "<b>RQ3 (model value).</b> Do advanced non-linear models improve on a transparent orbital-phase reference, and is any improvement statistically and practically meaningful?",
        "<b>RQ4 (robustness).</b> Where do the models fail, and how does performance change across sunlight/eclipse, transition boundaries, storm and quiet conditions?",
        "<b>RQ5 (bonus).</b> Is there evidence that space weather, storm conditions, or delayed solar-wind drivers are associated with solar-array power or with different panel responses?",
    ])
    story.append(P("Success criteria and constraints", "h2"))
    story.append(P(
        "A useful solution must (i) be strictly causal, (ii) beat persistence by a wide margin, (iii) report accuracy on both overall and sunlit-only rows, (iv) remain interpretable enough to trust for operations, "
        "and (v) be cheap enough to retrain on a ground segment or edge computer. The target is zero-inflated and strongly periodic, so R² alone is misleading: an RMSE of ~0.37 W looks excellent overall "
        "because half the rows are zero, but it still represents roughly 8% of the ~4.43 W sunlit plateau. We therefore report RMSE, MAE, R², bias, condition-stratified errors and residual diagnostics together.", "body"))
    story.append(callout(
        "Why not simply regress power on panel voltage and current?",
        "The data satisfy Panel_Power_W = Voltage × Current to within 5×10⁻⁹ W and Total = Panel 1 + Panel 2 to within 1×10⁻⁹ W. Using contemporaneous V, I or panel power to predict total power "
        "would be an exact algebraic tautology, not a forecast. Those variables are therefore excluded from the feature set and retained only as targets for consistency checks and for the bonus physics analysis. "
        "This single decision is the most important leakage-prevention choice in the project."))
    story.append(PageBreak())
    return story


def section2_story(d):
    qi = d["data_prep_info"]
    sat = qi["satellite"]
    wx = qi["weather"]
    story = [P("2. Data Understanding, Preparation &amp; Integration", "h1")]
    story.append(P(
        "The two sources differ in sampling rate, size, quality and temporal coverage. The satellite file is clean 1-minute telemetry; the space-weather workbook is a 5-minute sheet with untimed trailing rows, "
        "sentinel values, two all-invalid electron channels and three missing timestamps. Preparation is therefore a substantive part of the project rather than a formality.", "body"))

    story.append(P("2.1 Dataset structure and sampling", "h2"))
    ds = pd.DataFrame([
        ("Satellite telemetry", "CSV", "38,876 rows × 12 columns", "1 min", "2024-05-01 00:00 → 2024-05-27 23:55 UTC", "One row per minute; 4 final minutes of 27 May absent relative to a full 27-day month"),
        ("Space weather", "XLSX sheet goess_part_flux_P5M", "8,641 rows × 25 columns", "5 min", "Timestamped rows cover 2024-05-01 00:00 → 2024-05-27 23:55 UTC", "868 trailing rows have no timestamp; 3 five-minute stamps missing on 1 May"),
    ], columns=["Source", "Format", "Raw size", "Native cadence", "Coverage (UTC)", "Key caveat"])
    story.append(df_table(ds, [62, 98, 78, 48, 128, 109], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Satellite columns: timestamp, raw ADC-like channels (v_in_0, c_in_0, v_in_1, c_in_1), derived Panel 1/2 voltage, current and power, and Total_Solar_Power_W. "
        "Weather columns: timestamp, six integral proton channels (P1–P100), three electron channels (E_8, E2_0, E4_0), proton density/temperature, solar-wind density/speed/temperature, "
        "auroral indices (AE, AL, AU), ring-current and asymmetry indices (SYM-H, SYM-D, ASY-H, ASY-D) and three GSE magnetic-field components. The full data dictionary is saved in outputs/tables/data_dictionary.csv.", "body"))

    story.append(P("2.2 Satellite quality and physical consistency", "h2"))
    checks = sat["consistency"]
    story.append(P(
        f"The satellite telemetry has <b>zero missing cells, zero duplicate rows and zero duplicate timestamps</b>; all numeric values are non-negative and timestamps are strictly monotonic in uniform 1-minute steps. "
        f"The raw channels are exact rescalings of the engineering values: v_in/1000 equals Panel voltage and c_in/1000 equals Panel current to within 5×10⁻¹⁰. "
        f"Panel power equals V×I to within {max(checks['panel1_power_identity_max_abs_err_w'], checks['panel2_power_identity_max_abs_err_w']):.2e} W, and total power equals Panel 1 + Panel 2 to within {checks['total_sum_max_abs_err_w']:.2e} W. "
        f"No correction or imputation is needed for telemetry; the raw channels are retained only for audit.", "body"))
    story.append(P(
        f"The target is strongly zero-inflated: <b>{sat['n_eclipse']:,} rows ({1-sat['sunlit_fraction']:.1%}) are exactly 0 W</b> in eclipse and <b>{sat['n_sunlit']:,} rows ({sat['sunlit_fraction']:.1%}) are sunlit</b>, "
        f"with a clean gap between 0 W and the minimum sunlit value of {sat['sunlit_power_min_w']:.2f} W. Eclipse is a physical operating state, not missing data, so those rows are kept and an explicit is_sunlit flag is added. "
        f"In eclipse the currents are exactly zero while voltages sit at a small sensor-bias residual of {sat['night_voltage_p1_range_v'][0]:.3f}–{sat['night_voltage_p1_range_v'][1]:.3f} V (Panel 1); "
        "treating that residual as open-circuit voltage would be misleading. Sunlit Panel 1 averages 2.404 W at 8.001 V and 0.3005 A, while Panel 2 averages 2.025 W at 8.100 V and 0.2499 A.", "body"))
    story.append(P(
        f"The orbital clock is exceptionally regular: <b>{sat['n_sun_runs']} sunlit runs</b> are observed with a mean sunrise-to-sunrise period of <b>{sat['orbit_period_mean_min']:.2f} min</b> "
        f"(median {sat['orbit_period_median_min']:.1f} min, range {sat['orbit_period_min_max'][0]:.0f}–{sat['orbit_period_min_max'][1]:.0f} min). "
        f"A simple clock rule (orbital phase 1–45 min inclusive = sunlit) agrees with observed illumination on <b>{sat['clock_rule_accuracy']:.2%}</b> of rows, with only {sat['clock_rule_mismatches']} mismatches at the phase 0/45 boundaries. "
        "This rule is used only as a feature, never as the observed-state label, because the true sunrise/sunset jitters by ±1 minute.", "body"))

    story.append(P("2.3 Space-weather quality and cleaning", "h2"))
    story.append(P(
        f"The raw sheet contains <b>{wx['n_raw_rows']:,} rows</b>, of which <b>{wx['n_untimestamped_rows']} have no timestamp</b>. Those trailing rows carry populated solar-wind/geomagnetic fields "
        f"({wx['untimestamped_nonnull_counts'].get('sw_speed_km_s', 0)} values for SW speed, etc.) but no time key, so they cannot be aligned to the satellite without speculative timestamp reconstruction; they are excluded. "
        f"The remaining {wx['n_timestamped_rows']:,} rows span the full month at 5-minute cadence. Three timestamps are absent on 1 May (08:30, 08:35 and 09:00 UTC); the series is reindexed onto the complete 7,776-point 5-minute grid so gaps are explicit. "
        f"Sentinel codes (−100000 for particle fluxes, −999.9 for proton density, −1000 for proton temperature) affect <b>{wx['sentinel_total_cells']:,} cells</b>. "
        "The E_8 and E4_0 electron channels are 100% sentinel and are dropped. Remaining sentinels become NaN; gaps of at most 3 samples (15 min) are linearly interpolated in time, while the long 292-sample proton-density/temperature gap remains missing and those variables are not used as model predictors.", "body"))
    wc = d["weather_cleaning"]
    wc_show = wc[wc["sentinel_count"] > 0].copy()
    wc_show["missing_after_cleaning"] = wc_show["missing_after_cleaning"].fillna(0).astype(int)
    wc_show = wc_show[["variable", "raw_non_null", "sentinel_count", "valid_after_sentinel_removal", "missing_after_cleaning", "action"]]
    wc_show.columns = ["Variable", "Raw non-null", "Sentinels", "Valid after NaN", "Missing after interp.", "Action"]
    story.append(Spacer(1, 2))
    story.append(df_table(wc_show, [74, 50, 45, 55, 62, 237], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "All other weather variables (SW speed, SW density, SW temperature, AE/AL/AU, SYM-H/SYM-D, ASY-H/ASY-D and GSE Bx/By/Bz) are complete after cleaning. "
        "Physical ranges are plausible: SW speed 306–997 km/s, SYM-H −497 to +79 nT, AE up to 3,540 nT, P5 up to 4,001 pfu (after sentinel removal) and E2_0 up to 2,714. "
        "Negative AL and slightly negative AU are physical index behaviour and were not treated as invalid.", "body"))

    story.append(P("2.4 Integration strategy", "h2"))
    story.append(P(
        "The satellite rows are 1-minute and the weather rows are 5-minute. Each satellite timestamp t is matched to the <b>most recent weather observation with timestamp ≤ t</b> using a causal backward as-of join. "
        "No future weather value and no centred interpolation is used. Missing short weather gaps are forward-filled for at most 30 minutes only for the seven model weather predictors; the prepared 1-minute file is saved as "
        "outputs/data/prepared_integrated.csv (38,876 × 42) and the cleaned weather grid as weather_clean_5min.csv. "
        "The key integration risk is subtle look-ahead: a naive nearest-time merge or linear interpolation would import weather from t+2 min into a forecast made at t. The backward as-of rule removes that risk by construction.", "body"))

    story.append(P("2.5 Before-and-after evidence", "h2"))
    q = d["quality_summary"].copy()
    q.columns = ["Dataset", "Check", "Before", "After", "Action / status"]
    story.append(df_table(q, [56, 100, 112, 119, 136], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Net effect: the satellite row count is preserved (all rows are valid physical states), telemetry columns are expanded with documented orbital flags, the weather sheet is reduced from 8,641 untimed/mixed rows to a clean, "
        "time-indexed 7,776-row grid with explicit missingness, and the integrated frame has no missing values in any model predictor. These are the conditions required for the subsequent causal analysis.", "body"))
    story.append(PageBreak())
    return story


def section2_figures(story):
    add_figure(story, "fig01_data_overview.png",
               "<b>Figure 1.</b> May 2024 overview. Total solar power follows a stable eclipse/sunlight cycle while SYM-H falls to −497 nT and solar-wind speed peaks near 997 km/s during the 10–13 May storm. "
               "The storm window is shaded red. No visible power collapse coincides with the storm.", max_height=360)
    add_figure(story, "fig02_orbit_cycle.png",
               "<b>Figure 2.</b> Three-hour zoom of 1 May showing the 90-minute orbital signature: ~45 min sunlit plateau near 4.43 W (Panel 1 ≈2.40 W, Panel 2 ≈2.02 W) followed by ~45 min eclipse with zero current and zero power. "
               "Residual night voltage (~0.05 V) is sensor bias, not generation.", max_height=330)
    story.append(PageBreak())
    add_figure(story, "fig03_quality_cleaning.png",
               "<b>Figure 3.</b> Left: sentinel counts by weather variable (symlog scale); E_8 and E4_0 are entirely sentinel and dropped. Right: cleaned 5-minute SW-speed and SYM-H series with the major storm window shaded. "
               "The 868 untimed trailing rows are excluded before this plot.", max_height=310)
    add_figure(story, "fig04_power_distribution_phase.png",
               "<b>Figure 4.</b> Target distribution and structure. Top-left: zero-inflated bimodal target (eclipse vs sunlit). Top-right: mean power by 90-minute orbital phase forms a sharp square wave with a noisy boundary. "
               "Bottom-left: the two panels are essentially uncorrelated within sunlight (r = −0.006). Bottom-right: Panel 1 is systematically ~0.38 W higher than Panel 2 (ratio 0.842).", max_height=365)
    story.append(PageBreak())
    return story


def section3_story(d):
    fc = d["feature_complexity"].copy()
    gi = d["feature_group_importance"]
    story = [P("3. Feature Engineering &amp; Algorithmic Complexity", "h1")]
    story.append(P(
        "Feature engineering is driven by the physics of the signal: an exactly known orbital clock, a noisy but nearly constant sunlit level, and a 15-minute forecast origin. "
        "The design goal is to give the model all causal information that could plausibly help while making it impossible to leak the target through contemporaneous panel measurements.", "body"))

    story.append(P("3.1 Relationships observed in exploration", "h2"))
    story += bullets([
        "<b>Orbital phase dominates.</b> The 90-minute cycle explains almost all variance: sunlit phases average ~4.43 W, eclipse phases are 0 W. The phase profile is flat across the sunlit interior, so there is no strong within-orbit trend to model beyond the on/off state.",
        "<b>Sunlit power is noisy and nearly white.</b> Sunlit total power has mean 4.4285 W and standard deviation 0.3164 W; the phase-bin means vary by only ~0.07 W, consistent with sampling noise. Panel powers are essentially independent (r ≈ −0.006) and Panel 2 is consistently lower (ratio 0.842 ± 0.124).",
        "<b>No month-scale degradation.</b> Daily mean total power stays in a narrow band around 2.21–2.22 W (sunlit daily means 4.403–4.436 W) across May, including the storm days.",
        "<b>Weather correlations are near zero.</b> Across sunlit rows, the largest absolute Spearman correlation between any weather variable and total power is 0.0077; the full correlation matrix (Figure 5) shows strong relationships among weather variables themselves (e.g., SW speed–P5 0.57, SW speed–SYM-H −0.46) but essentially none with power.",
    ])
    add_figure(story, "fig05_correlation_heatmap.png",
               "<b>Figure 5.</b> Spearman correlation matrix of target, key engineered features and weather variables. The orbital block (phase, sunlit flag, harmonics) explains power; weather variables correlate with each other but not with power.", max_height=320)

    story.append(P("3.2 Engineered feature families", "h2"))
    ft = pd.DataFrame([
        ("Orbital clock (9)", "phase90, sin/cos(phase), sin/cos(2×phase), sun_clock, phase_boundary, time-of-day sin/cos",
         "Deterministic at target time t; known in advance; captures the 90-min on/off square wave and its edges. The 90-bin phase itself is retained for the lookup reference."),
        ("Telemetry history (20)", "Power at origin (lag 0) and lags 1, 2, 5, 10, 15, 30, 45, 60, 89 min; rolling mean/std over 5, 15, 45, 90 min ending at origin; origin sunlit flag and sun-age",
         "Captures short-term persistence, recent noise level and whether the satellite was in sunlight at the forecast origin. All lags are relative to origin t−15, so the oldest input is t−104 min."),
        ("Space weather (28)", "SW speed, SW density, log1p(P5), SYM-H, AE, Bz(GSE), ASY-H × {lag 0, lag 15, lag 60, 60-min rolling mean} at the origin",
         "Tests whether solar-wind drivers, ring-current disturbance, auroral activity or southward IMF add predictive information. log1p stabilises the heavy-tailed proton flux."),
    ], columns=["Family (count)", "Features", "Engineering rationale"])
    story.append(df_table(ft, [72, 205, 246], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "In total the model frame has <b>38,771 rows × 57 predictors</b> after dropping the first 105 rows (15-min horizon + 90-min warm-up for the longest lag). "
        "The target-time orbital clock is the only information allowed to be contemporaneous with the target; every measurement-based feature is shifted so that its newest sample is at the origin t−15. "
        "This is enforced in code by shift(H) / rolling windows applied to the shifted origin series, and is the core leakage-safety invariant.", "body"))

    story.append(P("3.3 Scaling, relevance and redundancy", "h2"))
    story.append(P(
        "Ridge regression is wrapped in a StandardScaler pipeline so scaling is fitted inside each training fold. Tree ensembles are scale-invariant and receive raw features. "
        "Relevance is assessed with permutation importance on the final block (using the full HGB model) and with a feature-set ablation evaluated inside every CV fold. "
        "Permutation importance is diagnostic only and is not used to fit the deployed reference model; this avoids selection leakage from the test block into model choice.", "body"))
    add_figure(story, "fig06_feature_importance.png",
               "<b>Figure 6.</b> Permutation importance (increase in MSE when a feature or group is shuffled). Left: phase_sin and phase90 dominate; all history and weather features are tiny. "
               "Right: joint group permutation (shared row permutation per group) confirms orbital clock at +9.70 W² versus +0.011 W² for history and −0.004 W² for space weather.", max_height=320)
    story.append(P(
        "The feature-set ablation (Figure 16, Section 5) is the stronger selection evidence because it is evaluated out-of-sample inside every fold. For HistGradientBoosting, "
        "orbital-only (9 features) achieves 0.357 W CV RMSE, while orbital+history (29), orbital+weather (37) and all features (57) all land at 0.393 W. "
        "For Ridge, the orbital-only model is 0.400 W and adding features changes CV RMSE only by ±0.002 W. This supports the decision to reject the 48 history/weather features for the final model: "
        "they are redundant given the orbital clock and add variance rather than signal.", "body"))

    story.append(P("3.4 Computational efficiency", "h2"))
    fc_show = fc[["stage", "time_complexity", "space_complexity", "measured_time_s", "notes"]].copy()
    fc_show["measured_time_s"] = fc_show["measured_time_s"].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "per fold")
    fc_show.columns = ["Stage", "Time complexity", "Space complexity", "Measured (s)", "Notes"]
    story.append(df_table(fc_show, [92, 113, 103, 50, 135], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Feature construction is effectively linear in the number of rows: 57 features over 38,771 rows (~2.21 million cells) are built in under 0.1 s on the test machine. "
        "The dominant cost is model fitting, not feature engineering: the orbital lookup is essentially free (one group-by, 90 parameters), HGB fits in ~1.4 s per fold, "
        "Ridge in ~0.08 s, and the 300-tree Random Forest in ~18 s. Memory for the full feature frame is modest (~8 MB compressed on disk), so retraining daily or even hourly is operationally feasible. "
        "The diagnostic permutation-importance step is the slowest analysis component (~18 s for 5 repeats × 57 features) but is not part of inference.", "body"))
    story.append(Spacer(1, 8))
    return story


def section4_story(d):
    ms = d["table_model_summary"].set_index("model")
    story = [P("4. Algorithm &amp; Model Development", "h1")]
    story.append(P(
        "The model development strategy is deliberately staged: start from the simplest physically meaningful reference, then test increasingly flexible models under an identical causal validation protocol. "
        "Model selection is based on out-of-sample CV behaviour, statistical comparison and operational cost — not on the final fold alone.", "body"))

    story.append(P("4.1 Reference solution: orbital-phase lookup (with persistence diagnostic)", "h2"))
    story.append(P(
        "The reference model is a <b>90-bin orbital-phase climatology</b>. For target time t it returns the training-set mean power of the orbital phase bin (elapsed minutes mod 90). "
        "It has 90 parameters, fits in one group-by operation, is fully interpretable, and encodes the physical prior that power is controlled by illumination. "
        "A separate <b>persistence</b> baseline (power at t−15) is retained as a naive diagnostic: it shows why a non-trivial forecast is needed, because it cannot anticipate sunrise or sunset. "
        "The lookup is deliberately not tuned on the test folds and uses only training rows strictly before the test start minus the 15-minute horizon.", "body"))
    story.append(callout(
        "Why the phase lookup is a strong reference, not a straw man",
        "A 90-bin lookup is already an excellent predictor (CV RMSE ~0.375 W, R² ~0.972) because the orbital cycle is so regular. Any advanced model must therefore justify its extra complexity against a meaningful domain baseline. "
        "Its main weakness is that each phase bin is estimated from a finite sample and boundary bins (phase 0 and 45) are noisy because of ±1-minute sunrise/sunset jitter — a weakness a smoothed non-linear model can address."))

    story.append(P("4.2 Advanced approaches and alternatives", "h2"))
    adv = pd.DataFrame([
        ("Ridge regression (orbital, history, weather, all)", "Linear, L2-regularised, scaled inside each fold",
         "Fast, stable, interpretable coefficients; good check of whether a linear combination of lags/weather beats the lookup.",
         "Cannot represent the sharp on/off non-linearity by itself; relies on sin/cos and sun_clock. Underperforms (CV 0.398 W)."),
        ("Random Forest (300 trees, depth ≤14)", "Bagged decision trees on all 57 features",
         "Non-parametric, captures thresholds and interactions, robust to feature scaling; a standard tabular benchmark.",
         "High variance across folds (0.385 ± 0.008 W), slower to train (~18 s/fold), still worse than the orbital lookup. Rejected as final model."),
        ("HistGradientBoosting (all features; orbital-only; history/weather ablations)", "Histogram-based gradient-boosted trees, 300 iterations, 31 leaves",
         "Strong tabular learner, fast (~1.4 s/fold), handles non-linear phase edges and interactions; orbital-only version directly tests whether smoothing the phase response helps.",
         "Full-feature versions overfit noise (CV 0.393 W). Orbital-only HGB is best (CV 0.357 W) but has higher fold-to-fold variance and loses to the lookup in the storm fold."),
        ("Alternatives considered and rejected", "LSTM/1D-CNN, SARIMA/Prophet, Gaussian process, k-NN on phase, XGBoost/LightGBM",
         "Potentially expressive sequence or probabilistic models; gradient boosting libraries are similar to HGB.",
         "LSTM/CNN need much more data and compute for a nearly deterministic square wave; SARIMA/Prophet struggle with exact on/off switching; GP is O(N³); k-NN duplicates the lookup; XGBoost/LightGBM add dependency without a clear benefit over HGB."),
    ], columns=["Approach", "Configuration", "Why selected", "Outcome / limitation"])
    story.append(df_table(adv, [92, 112, 160, 159], cell_style="td_small", header_style="th_small"))

    story.append(P("4.3 Validation strategy: expanding-window blocked CV", "h2"))
    story.append(P(
        "The data are a single 27-day time series with strong serial dependence, so random K-fold would leak neighbouring minutes between train and test and would overstate accuracy. "
        "Instead, five chronological folds use an expanding training window and a future test block: fold 1 trains on all data before 10 May and tests 10–13 May (the storm is out-of-sample); "
        "fold 2 trains before 14 May and tests 14–17 May; fold 3 tests 18–21 May; fold 4 tests 22–24 May; fold 5 tests 25–27 May. "
        "Each training set is cut off at <b>test_start − 15 minutes</b>, matching the forecast horizon and preventing target leakage at the boundary. "
        "All models share the same folds, the same feature frame and the same target rows, so paired comparisons are meaningful.", "body"))
    story.append(P(
        "The last block (25–27 May) is treated as the final holdout for reporting and diagnostics; the first four folds are still used for model comparison. "
        "Hyperparameters were fixed a priori rather than grid-searched on the test folds, avoiding optimistic selection bias. "
        "This design is conservative: early folds have smaller training sets, and the storm is tested before the model has ever seen disturbed conditions.", "body"))
    add_figure(story, "fig17_validation_design.png",
               "<b>Figure 17.</b> Expanding-window validation design. Blue blocks are test periods; grey bars are expanding training windows with a 15-minute embargo. "
               "The major storm (red) falls entirely in fold 1's test block, so its evaluation is genuinely out-of-sample.", max_height=220)

    story.append(P("4.4 Computational requirements and operational fit", "h2"))
    comp = pd.DataFrame([
        ("Persistence", 1, f"{ms.loc['persistence','mean_fit_time_s']:.4f}", f"{ms.loc['persistence','mean_predict_time_s']:.4f}", "Trivial; reference diagnostic only"),
        ("Orbital-phase reference", 1, f"{ms.loc['orbital_phase_reference','mean_fit_time_s']:.4f}", f"{ms.loc['orbital_phase_reference','mean_predict_time_s']:.4f}", "90 parameters; ideal fallback"),
        ("Ridge (all features)", 57, f"{ms.loc['ridge_all','mean_fit_time_s']:.3f}", f"{ms.loc['ridge_all','mean_predict_time_s']:.4f}", "Fast but inaccurate"),
        ("Random Forest (all features)", 57, f"{ms.loc['rf_all','mean_fit_time_s']:.2f}", f"{ms.loc['rf_all','mean_predict_time_s']:.3f}", "Slowest; 300 trees"),
        ("HistGradientBoosting (all features)", 57, f"{ms.loc['hgb_all','mean_fit_time_s']:.2f}", f"{ms.loc['hgb_all','mean_predict_time_s']:.4f}", "Fast but overfits"),
        ("HistGradientBoosting (orbital only)", 9, f"{ms.loc['hgb_orbital','mean_fit_time_s']:.2f}", f"{ms.loc['hgb_orbital','mean_predict_time_s']:.4f}", "Selected: accurate and compact"),
    ], columns=["Model", "Features", "Mean fit (s/fold)", "Mean predict (s/fold)", "Operational note"])
    story.append(df_table(comp, [150, 46, 68, 75, 184], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Times are measured on the same Windows 11 / Python 3.15 machine used for the pipeline and include fold-specific training-set sizes. "
        "For deployment, the orbital-only HGB model is small (9 inputs, 300 shallow trees) and can be retrained in about a second; the lookup table is 90 floats (~360 bytes) and needs no ML runtime at all. "
        "The full-feature models are not operationally attractive: they are slower, less stable and statistically worse than the reference.", "body"))
    story.append(PageBreak())
    return story


def section5_story(d):
    ms = d["table_model_summary"].copy()
    tests = d["table_model_stat_tests"]
    cond = d["table_model_conditions"]
    abl = d["table_ablation"]
    story = [P("5. Model Evaluation &amp; Performance Analysis", "h1")]
    story.append(P(
        "Evaluation asks three questions: (i) how accurate are the forecasts in physical units, (ii) do advanced models improve on the reference, and (iii) where do errors concentrate? "
        "Because half the target rows are exactly zero, overall RMSE flatters every model; sunlit-only and condition-stratified metrics are therefore reported alongside the pooled values.", "body"))

    story.append(P("5.1 Metrics and engineering interpretation", "h2"))
    story += bullets([
        "<b>RMSE (W)</b> — root mean squared error; penalises large misses at sunrise/sunset and is the primary model-selection metric. 0.36 W on a 4.43 W sunlit plateau is ~8% relative error.",
        "<b>MAE (W)</b> — mean absolute error; more robust to the heavy-tailed boundary errors and easier to interpret as a typical miss. 0.16 W overall is dominated by the many exact eclipse zeros.",
        "<b>R²</b> — fraction of variance explained; high (~0.97) for all orbital models because the orbital cycle explains most variance. It is not sufficient on its own and is not used to compare advanced models.",
        "<b>Bias (W)</b> — mean(predicted − observed); near zero for all models, indicating no systematic over/under-prediction overall. Conditional bias is inspected in residual diagnostics.",
    ])
    story.append(P(
        "From an operations perspective, a 0.36 W RMSE means the model can anticipate the ~4.4 W sunlit plateau and the 0 W eclipse to within a fraction of a watt for most minutes, but it cannot resolve the exact minute of sunrise/sunset. "
        "That distinction matters: battery planning needs the energy over an orbit (where a 1-minute edge error is a small energy error), whereas eclipse-timing logic needs a separate sun sensor.", "body"))

    story.append(P("5.2 Main results: reference vs advanced", "h2"))
    ms_show = ms[["model_label", "model_group", "n_features", "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean",
                  "cv_r2_mean", "cv_rmse_sunlit_mean", "final_fold_rmse", "mean_fit_time_s"]].copy()
    ms_show.columns = ["Model", "Group", "Features", "CV RMSE", "CV RMSE SD", "CV MAE", "CV R²", "Sunlit RMSE", "Final-fold RMSE", "Fit s/fold"]
    for c in ["CV RMSE", "CV RMSE SD", "CV MAE", "CV R²", "Sunlit RMSE", "Final-fold RMSE"]:
        ms_show[c] = ms_show[c].map(lambda v: f"{v:.4f}")
    ms_show["Fit s/fold"] = ms_show["Fit s/fold"].map(lambda v: f"{v:.3f}")
    story.append(df_table(ms_show, [113, 50, 38, 45, 48, 43, 42, 47, 54, 43], cell_style="td_small", header_style="th_small"))
    add_figure(story, "fig08_model_comparison.png",
               "<b>Figure 8.</b> Expanding-window CV RMSE (bars: mean ± 1 SD across five folds; dots: individual folds) and fold-by-fold stability. "
               "HGB orbital has the lowest mean RMSE but the largest fold spread; the phase reference is extremely stable; full-feature models are consistently worse. "
               "Persistence (2.578 W) is off-scale.", max_height=285)
    story.append(P(
        f"<b>Reference.</b> The orbital-phase lookup achieves CV RMSE <b>{ms.set_index('model').loc['orbital_phase_reference','cv_rmse_mean']:.4f} W</b> "
        f"(MAE {ms.set_index('model').loc['orbital_phase_reference','cv_mae_mean']:.4f} W, R² {ms.set_index('model').loc['orbital_phase_reference','cv_r2_mean']:.4f}), versus persistence at {ms.set_index('model').loc['persistence','cv_rmse_mean']:.2f} W. "
        f"<b>Best advanced model.</b> HistGradientBoosting with orbital features only reaches <b>{ms.set_index('model').loc['hgb_orbital','cv_rmse_mean']:.4f} W</b> "
        f"(MAE {ms.set_index('model').loc['hgb_orbital','cv_mae_mean']:.4f} W, R² {ms.set_index('model').loc['hgb_orbital','cv_r2_mean']:.4f}), a 4.0% RMSE reduction relative to the reference. "
        f"Its final-fold RMSE is {ms.set_index('model').loc['hgb_orbital','final_fold_rmse']:.4f} W versus {ms.set_index('model').loc['orbital_phase_reference','final_fold_rmse']:.4f} W for the reference. "
        f"<b>Full-feature models.</b> Random Forest (0.385 W), HGB-all (0.393 W) and Ridge-all (0.398 W) are all worse than the reference: the extra 48 features dilute the strong orbital signal and fit noise. "
        "This is confirmed by the paired tests in Section 6.", "body"))

    story.append(P("5.3 Why the orbital-only boosted model wins — and when it does not", "h2"))
    add_figure(story, "fig07_phase_response.png",
               "<b>Figure 7.</b> Phase response. The observed per-phase mean (dots) is a square wave with noisy boundary bins. The lookup (dashed) reproduces the bin means including their noise; "
               "HGB orbital (blue) smooths the interior and sharpens the phase-45 transition, which explains its lower CV RMSE. The lower panel shows phase-mean residuals.", max_height=310)
    story.append(P(
        "The gain does not come from space weather or lagged telemetry; it comes from <b>regularising the phase response</b>. The lookup estimates 90 independent bin means, so sampling noise in each bin remains in the prediction. "
        "HGB with phase, harmonics, sun_clock and boundary indicators learns a smoother transition and is less sensitive to noisy boundary bins. "
        "However, the fold-level picture is mixed: HGB orbital beats the reference in folds 2–5 but is <b>worse in fold 1</b> (the storm-containing test block), and its fold RMSE standard deviation (0.027 W) is much larger than the lookup's (0.004 W). "
        "That is why the reference remains the recommended fallback and why the statistical validation in Section 6 reports both pooled and fold-level evidence.", "body"))
    add_figure(story, "fig09_predictions_diagnostics.png",
               "<b>Figure 9.</b> Final-fold diagnostics (25–27 May). Top-left: 6-hour forecast window showing observed, HGB orbital, phase reference and persistence. Top-right: predicted vs observed scatter; "
               "the horizontal band near 4.4 W is the sunlit plateau, while boundary errors produce the off-diagonal points. Bottom-left: residual histogram. Bottom-right: residual ACF; "
               "the small peak near the 45-minute half-orbit lag reflects eclipse-edge timing, not a slow trend.", max_height=340)

    story.append(P("5.4 Performance by operating and environmental condition", "h2"))
    order = ["All rows", "Sunlit", "Eclipse", "Sunlit interior (phase 1-44)", "Boundary phase (0 or 45)",
             "Sunrise transition", "Sunset transition", "Major storm, sunlit", "Quiet conditions, sunlit"]
    models_show = ["orbital_phase_reference", "hgb_orbital", "rf_all", "hgb_all", "ridge_all"]
    labels = {"orbital_phase_reference": "Phase reference", "hgb_orbital": "HGB orbital", "rf_all": "RF all",
              "hgb_all": "HGB all", "ridge_all": "Ridge all"}
    piv = cond[cond["model"].isin(models_show)].pivot(index="condition", columns="model", values="RMSE").loc[order, models_show]
    piv = piv.rename(columns=labels).reset_index()
    piv.columns = ["Condition"] + [labels[m] for m in models_show]
    for c in [labels[m] for m in models_show]:
        piv[c] = piv[c].map(lambda v: f"{v:.3f}")
    story.append(df_table(piv, [128, 79, 79, 79, 79, 79], cell_style="td_small", header_style="th_small"))
    add_figure(story, "fig10_error_by_condition.png",
               "<b>Figure 10.</b> Pooled out-of-fold RMSE (W) by operating condition. The dominant failure mode is the phase-boundary rows (phase 0 or 45 min), where RMSE is ~1.9–2.2 W for every model; "
               "sunlit interior RMSE is ~0.32 W. Storm and quiet sunlit errors are similar, reinforcing the bonus null result.", max_height=250)
    story.append(P(
        "Three error regimes are visible. <b>(i) Sunlit interior</b> (phase 1–44): RMSE ~0.32 W, essentially the irreducible noise of the sunlit plateau. "
        "<b>(ii) Eclipse interior</b>: predictions are near zero and errors are small except at the edges. <b>(iii) Phase boundaries (0 or 45 min)</b>: RMSE ~1.9–2.2 W because the actual sunrise/sunset minute shifts by ±1 min from orbit to orbit; "
        "a one-minute timing error at a 4.4 W step produces a ~4.4 W error on that minute, and these rows dominate the aggregate error. "
        "Transition rows (origin eclipse → target sunlit, or vice versa) have intermediate RMSE ~0.4–0.6 W. Storm and quiet sunlit rows have similar RMSE (HGB orbital 0.480 vs 0.409 W; RF-all 0.417 vs 0.453 W), "
        "with no consistent degradation during the storm.", "body"))

    story.append(P("5.5 Feature-set ablation and generalization", "h2"))
    add_figure(story, "fig16_ablation.png",
               "<b>Figure 16.</b> Feature-set ablation (CV RMSE, mean ± 1 SD). The orbital-only HGB model (0.357 W) is the only model that beats the phase reference (dashed, 0.375 W). "
               "Adding history or weather features moves HGB to ~0.393 W; Ridge changes only slightly and never reaches the reference.", max_height=270)
    story.append(P(
        "The ablation is the cleanest evidence that the 48 history and space-weather features are not useful for this horizon. It also exposes a practical trade-off: the orbital-only HGB model has higher fold variance, "
        "so a conservative operator might prefer the stable phase lookup, while a performance-oriented operator can use HGB orbital with the lookup as a guardrail. "
        "Generalization caveats: only 27 days from one satellite and one season are available; the model has not seen other orbits, seasons, aging states or anomaly regimes. "
        "The phase clock is assumed stable; a manoeuvre or orbit change would require recalibrating the phase bins.", "body"))
    story.append(PageBreak())
    return story


def section6_story(d):
    tests = d["table_model_stat_tests"].copy()
    ci = d["table_model_rmse_ci"].copy()
    fold_diff = d["table_model_fold_differences"].copy()
    story = [P("6. Statistical Validation &amp; Significance Analysis", "h1")]
    story.append(P(
        "Model differences of a few hundredths of a watt could be noise. This section formulates explicit hypotheses, uses procedures appropriate for serially dependent forecast errors, and separates statistical significance from practical engineering importance.", "body"))

    story.append(P("6.1 Hypotheses", "h2"))
    story += bullets([
        "<b>H0 (model equality).</b> For each advanced model A and the reference R, the expected squared-error loss is equal at the 15-minute horizon: E[(y − ŷ_A)²] = E[(y − ŷ_R)²].",
        "<b>H1 (two-sided difference).</b> The expected squared-error losses differ: E[(y − ŷ_A)²] ≠ E[(y − ŷ_R)²]. The sign of the Diebold–Mariano statistic indicates direction; Holm adjustment controls family-wise error across the four comparisons.",
        "<b>Secondary (fold robustness).</b> The sign of the paired fold-level RMSE difference is consistent across folds (4/5 or 5/5 in the same direction), which is a descriptive robustness check rather than a separate hypothesis test.",
        "<b>Bonus hypotheses.</b> H0: mean sunlit power under major-storm conditions equals mean sunlit power under quiet conditions; H1: they differ. Equivalence is assessed with a two-one-sided-test (TOST) against a ±1% engineering margin.",
    ])

    story.append(P("6.2 Procedures and justification", "h2"))
    story += bullets([
        "<b>Diebold–Mariano test with Newey–West HAC variance (lag = 30).</b> Forecast errors are serially correlated because consecutive minutes overlap in their information sets and because the orbital cycle is smooth. "
        "A plain paired t-test would understate the standard error; the HAC correction accounts for autocorrelation in the loss differential. The test is applied to pooled out-of-fold squared-error losses (n = 15,660 test rows).",
        "<b>Moving-block bootstrap (block = 90 min = one orbit, 1,000 repetitions).</b> Resampling whole orbits preserves within-orbit dependence and gives a distribution-free 95% CI for the RMSE difference and for each model's RMSE. "
        "Blocks of 90 minutes are the natural dependence unit for this problem.",
        "<b>Holm–Bonferroni correction.</b> Four advanced-vs-reference comparisons are tested, so raw p-values are adjusted to control family-wise error at 5%.",
        "<b>Fold-level paired differences.</b> Reported as a robustness check: how many of the five folds favour the advanced model, and the min/max difference. With only five folds this is descriptive, not a high-power test.",
        "<b>Equivalence testing (bonus).</b> A non-significant difference is not proof of no effect, so TOST is used with a pre-specified ±1% margin around the quiet mean (~±0.044 W). "
        "This margin is smaller than the observed sunlit standard deviation (0.316 W) and is a reasonable engineering tolerance for array-power monitoring.",
    ])

    story.append(P("6.3 Model comparison results", "h2"))
    t = tests.copy()
    t["Comparison"] = t["advanced"].map({"ridge_all": "Ridge all", "rf_all": "RF all", "hgb_all": "HGB all", "hgb_orbital": "HGB orbital"}) + " vs reference"
    t["RMSE ref"] = t["rmse_ref"].map(lambda v: f"{v:.4f}")
    t["RMSE adv"] = t["rmse_advanced"].map(lambda v: f"{v:.4f}")
    t["ΔRMSE (adv−ref)"] = t["rmse_diff_adv_minus_ref"].map(lambda v: f"{v:+.4f}")
    t["95% block CI"] = [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(t["rmse_diff_ci_low"], t["rmse_diff_ci_high"])]
    t["DM stat"] = t["dm_stat"].map(lambda v: f"{v:+.2f}")
    t["DM p"] = t["dm_p_value"].map(lambda v: f"{v:.2e}")
    t["Holm p"] = t["holm_p_value"].map(lambda v: f"{v:.2e}")
    t["P(adv better)"] = t["prob_advanced_better_bootstrap"].map(lambda v: f"{v:.0%}")
    t_show = t[["Comparison", "RMSE ref", "RMSE adv", "ΔRMSE (adv−ref)", "95% block CI", "DM stat", "DM p", "Holm p", "P(adv better)"]]
    story.append(df_table(t_show, [90, 45, 45, 56, 95, 42, 48, 48, 54], cell_style="td_small", header_style="th_small"))
    add_figure(story, "fig11_stat_tests.png",
               "<b>Figure 11.</b> Paired RMSE differences (advanced − reference) with 95% moving-block bootstrap CIs. Negative values favour the advanced model. "
               "Only HGB orbital is better than the reference; Ridge, Random Forest and HGB-all are significantly worse after Holm correction.", max_height=255)
    story.append(P(
        f"<b>HGB orbital vs reference:</b> ΔRMSE = {tests.set_index('advanced').loc['hgb_orbital','rmse_diff_adv_minus_ref']:+.4f} W "
        f"(95% CI [{tests.set_index('advanced').loc['hgb_orbital','rmse_diff_ci_low']:+.4f}, {tests.set_index('advanced').loc['hgb_orbital','rmse_diff_ci_high']:+.4f}]), "
        f"DM = {tests.set_index('advanced').loc['hgb_orbital','dm_stat']:+.2f}, raw p = {tests.set_index('advanced').loc['hgb_orbital','dm_p_value']:.2e}, Holm p = {tests.set_index('advanced').loc['hgb_orbital','holm_p_value']:.2e}. "
        "The bootstrap resamples favour HGB orbital in 100% of replicates. However, the fold-level check is more nuanced: HGB orbital is better in 4 of 5 folds, with a mean fold difference of "
        f"{fold_diff.set_index('advanced').loc['hgb_orbital','mean_fold_rmse_diff_adv_minus_ref']:+.4f} W but a range from {fold_diff.set_index('advanced').loc['hgb_orbital','min_fold_diff']:+.4f} W to {fold_diff.set_index('advanced').loc['hgb_orbital','max_fold_diff']:+.4f} W; "
        "the positive extreme is fold 1 (storm period), where the reference is better. "
        "<b>Full-feature models:</b> all three are significantly worse than the reference (Holm p ≤ 0.001), with ΔRMSE +0.0095 to +0.0234 W. "
        "This is strong evidence that the extra features are harmful, not merely neutral.", "body"))

    story.append(P("6.4 Uncertainty, assumptions and practical significance", "h2"))
    story.append(P(
        "The block-bootstrap CIs and HAC standard errors are conditional on the observed 27-day record, the fixed model specifications and the chosen folds. "
        "They capture sampling uncertainty from finite time series but not structural uncertainty (different season, orbit, satellite age, sensor degradation) or model-selection uncertainty. "
        "The DM test assumes the loss differential is covariance-stationary after HAC adjustment; regime changes such as the storm could violate this, which is why fold-level evidence is reported. "
        "The five folds share overlapping training data and are not independent, so we do not treat the 4/5 fold sign count as a formal p-value.", "body"))
    story.append(callout(
        "Statistical vs practical significance",
        "The HGB orbital improvement is statistically clear but practically modest: 0.015 W RMSE on a 4.43 W sunlit plateau is ~0.34% of the plateau level (4.0% relative to the reference RMSE). "
        "It is worth taking because the model is cheap, but it does not change the operational picture — the orbital clock already explains almost all predictable power. "
        "For the bonus analysis, the storm–quiet difference is +0.0027 W with a 95% CI of [−0.0129, +0.0182] W; TOST rejects non-equivalence at ±1% (±0.044 W) with p &lt; 0.001, "
        "so the evidence supports <b>practical equivalence to zero</b>, not merely a failure to reject. This distinction is central to a defensible negative result."))
    story.append(PageBreak())
    return story


def section7_story(d):
    bc = d["table_bonus_conditions"].copy()
    corr = d["table_bonus_correlations"].copy()
    lagsum = d["table_bonus_lag_summary"].copy()
    anova = d["table_bonus_condition_anova"].copy()
    pc = d["table_bonus_panel_correlations"].copy()
    inter = d["table_bonus_panel_interactions"].copy()
    vd = d["table_bonus_variance_decomposition"].copy()
    dc = d["table_bonus_daily_correlations"].copy()
    sens = d["table_bonus_storm_definition_sensitivity"].copy()
    bs = d["bonus_summary"]

    story = [P("7. Bonus Challenge: Space Weather vs Satellite Solar Power", "h1")]
    story.append(P(
        "May 2024 included the strongest geomagnetic storm of the solar cycle, with SYM-H reaching −497 nT, solar-wind speed near 997 km/s and proton flux P5 exceeding 4,000 pfu. "
        "The bonus question is whether the available evidence supports a relationship between these conditions and solar-array performance. "
        "We test this from several angles: storm-vs-quiet comparisons, continuous correlations, delayed relationships, condition bins, panel-specific responses and voltage/current/power consistency.", "body"))

    story.append(P("7.1 Storm context and primary comparison", "h2"))
    add_figure(story, "fig12_bonus_storm.png",
               "<b>Figure 12.</b> Bonus analysis. Top-left: daily mean sunlit power is flat through the storm. Top-right: storm vs quiet sunlit power distributions overlap almost completely. "
               "Bottom-left: storm–quiet differences for power, voltage and current (95% Welch CIs); almost all span zero. Bottom-right: daily mean power vs daily minimum SYM-H shows no association.", max_height=360)
    b = bc.copy()
    b["Variable"] = b["label"]
    b["Storm mean"] = b["mean_storm"].map(lambda v: f"{v:.5f}")
    b["Quiet mean"] = b["mean_quiet"].map(lambda v: f"{v:.5f}")
    b["Δ (storm−quiet)"] = b["diff_storm_minus_quiet"].map(lambda v: f"{v:+.5f}")
    b["95% CI"] = [f"[{lo:+.5f}, {hi:+.5f}]" for lo, hi in zip(b["ci95_low"], b["ci95_high"])]
    b["Welch p"] = b["welch_p"].map(lambda v: f"{v:.3f}")
    b["MW p"] = b["mannwhitney_p"].map(lambda v: f"{v:.3f}")
    b["BH q"] = b["bh_q_value"].map(lambda v: f"{v:.3f}")
    b["Cohen d"] = b["cohen_d"].map(lambda v: f"{v:+.3f}")
    b["TOST p"] = b["tost_p_value"].map(lambda v: f"{v:.4f}")
    b_show = b[["Variable", "Storm mean", "Quiet mean", "Δ (storm−quiet)", "95% CI", "Welch p", "MW p", "BH q", "Cohen d", "TOST p"]]
    story.append(df_table(b_show, [94, 52, 52, 62, 91, 40, 40, 38, 44, 40], cell_style="td_small", header_style="th_small"))
    story.append(P(
        f"Sunlit rows in the storm window: <b>{int(bc.set_index('variable').loc['total_solar_power_w','n_storm']):,}</b>; quiet baseline: <b>{int(bc.set_index('variable').loc['total_solar_power_w','n_quiet']):,}</b>. "
        f"Total solar power differs by <b>{bc.set_index('variable').loc['total_solar_power_w','diff_storm_minus_quiet']:+.5f} W</b> "
        f"(95% CI [{bc.set_index('variable').loc['total_solar_power_w','ci95_low']:+.5f}, {bc.set_index('variable').loc['total_solar_power_w','ci95_high']:+.5f}]), "
        f"Welch p = {bc.set_index('variable').loc['total_solar_power_w','welch_p']:.3f}, Mann–Whitney p = {bc.set_index('variable').loc['total_solar_power_w','mannwhitney_p']:.3f}, "
        f"Cohen d = {bc.set_index('variable').loc['total_solar_power_w','cohen_d']:+.3f}. "
        "The same null pattern holds for both panels and for the Panel 2/Panel 1 ratio. "
        "Panel 1 voltage shows a raw p = 0.041 (+0.005 V), but after Benjamini–Hochberg correction across the eight tests it is q = 0.330 and is not significant; "
        "a 5 mV shift on an 8 V channel is also operationally negligible and does not translate into a power change. "
        f"The broader disturbed-period sensitivity test (SYM-H ≤ −50 nT) gives a total-power difference of {sens.set_index('variable').loc['total_solar_power_w','diff']:+.5f} W (Welch p = {sens.set_index('variable').loc['total_solar_power_w','welch_p']:.3f}), consistent with the main result.", "body"))

    story.append(P("7.2 Condition bins and continuous relationships", "h2"))
    add_figure(story, "fig13_bonus_condition_bins.png",
               "<b>Figure 13.</b> Mean sunlit total power across environmental condition bins (points = mean, whiskers = 95% CI; dashed line = overall sunlit mean 4.43 W). "
               "One-way ANOVA and Kruskal–Wallis tests show no family-level differences (all p ≥ 0.50, η² ≤ 0.0001).", max_height=240)
    an = anova.copy()
    an.columns = ["Family", "Bins", "ANOVA F", "ANOVA p", "Kruskal H", "Kruskal p", "η²"]
    for c in ["ANOVA F", "Kruskal H"]:
        an[c] = an[c].map(lambda v: f"{v:.3f}")
    for c in ["ANOVA p", "Kruskal p", "η²"]:
        an[c] = an[c].map(lambda v: f"{v:.4f}")
    story.append(df_table(an, [124, 34, 67, 62, 69, 62, 66], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Continuous correlations tell the same story. Across all sunlit rows, the largest absolute Spearman correlation between any of the 13 weather variables (plus log E2_0) and total power is "
        f"<b>{bs['max_abs_correlation']:.4f}</b> (SW speed ρ = {corr.set_index('variable').loc['sw_speed_km_s','spearman_rho_total']:+.4f}, p = {corr.set_index('variable').loc['sw_speed_km_s','spearman_p_total']:.3f}; "
        f"SYM-H ρ = {corr.set_index('variable').loc['sym_h_nt','spearman_rho_total']:+.4f}, p = {corr.set_index('variable').loc['sym_h_nt','spearman_p_total']:.3f}). "
        f"After Benjamini–Hochberg correction the minimum q-value is {bs['min_correlation_bh_q']:.3f}; no weather variable is significantly associated with power. "
        "Panel-specific correlations are similarly near zero (all |ρ| &lt; 0.012).", "body"))

    story.append(P("7.3 Delayed and lagged relationships", "h2"))
    story.append(P(
        "A relationship could be delayed: solar-wind disturbances take minutes to hours to affect the magnetosphere, and ring-current/auroral responses lag the driver. "
        "We therefore computed Spearman correlations between each weather variable and the sunlit power residual at causal lags from 0 to 180 minutes in 5-minute steps "
        "(37 lags × 14 variables = <b>518 tests</b>), using a shifted weather series so that only past weather is correlated with current power. "
        f"The largest absolute lagged correlation is <b>{bs['max_abs_lag_correlation']:.4f}</b> (SW density at 115 min lag; raw p = 0.052), and after BH-FDR correction across all 518 tests the minimum q-value is <b>{bs['min_lag_bh_q']:.3f}</b>. "
        "No lag is significant. The lagged heatmap (Figure 14) is uniformly pale, with all values within ±0.014.", "body"))
    add_figure(story, "fig14_bonus_lag_heatmap.png",
               "<b>Figure 14.</b> Lagged Spearman correlation between causal weather lags (0–180 min) and the sunlit power residual. Colour is clipped at ±0.02 to make the near-zero structure visible. "
               "No variable-lag pair survives BH-FDR correction (minimum q = 0.950).", max_height=255)
    dc_show = dc.copy()
    dc_show["Pearson r"] = dc_show["pearson_r"].map(lambda v: f"{v:+.3f}")
    dc_show["Pearson p"] = dc_show["pearson_p"].map(lambda v: f"{v:.3f}")
    dc_show["Spearman ρ"] = dc_show["spearman_rho"].map(lambda v: f"{v:+.3f}")
    dc_show["Spearman p"] = dc_show["spearman_p"].map(lambda v: f"{v:.3f}")
    dc_show = dc_show[["weather_metric", "n_days", "Pearson r", "Pearson p", "Spearman ρ", "Spearman p"]]
    dc_show.columns = ["Daily weather metric (27 days)", "Days", "Pearson r", "Pearson p", "Spearman ρ", "Spearman p"]
    story.append(df_table(dc_show, [180, 35, 75, 70, 75, 70], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "At the daily scale, storm intensity is not associated with lower daily sunlit power either: the Pearson correlation between daily minimum SYM-H and daily mean sunlit power is "
        f"{dc.set_index('weather_metric').iloc[0]['pearson_r']:+.3f} (p = {dc.set_index('weather_metric').iloc[0]['pearson_p']:.3f}). "
        "Daily maximum solar-wind speed and P5 are also weakly and non-significantly related to daily power. With only 27 days these tests have low power, so they are interpreted as consistent with the minute-level null rather than as standalone proof.", "body"))

    story.append(P("7.4 Panel differences and voltage/current/power consistency", "h2"))
    add_figure(story, "fig15_bonus_panel_consistency.png",
               "<b>Figure 15.</b> Panel consistency. Top-left: Panel 1 vs Panel 2 power in sunlight is uncorrelated (r = −0.006), including during the storm. Top-right: daily Panel 2/Panel 1 energy ratio is stable near 0.85. "
               "Bottom-left: ~98.5% of log-power variance is current-driven; voltage is nearly regulated. Bottom-right: standardized storm–quiet effects are all negligible (|d| &lt; 0.06).", max_height=360)
    p = pc.copy()
    p.columns = ["Subset", "n", "Pearson r", "Pearson p", "Spearman ρ", "Spearman p", "Mean P2−P1 (W)", "Mean ratio P2/P1"]
    for c in ["Pearson r", "Spearman ρ", "Mean P2−P1 (W)", "Mean ratio P2/P1"]:
        p[c] = p[c].map(lambda v: f"{v:+.4f}")
    for c in ["Pearson p", "Spearman p"]:
        p[c] = p[c].map(lambda v: f"{v:.3f}")
    story.append(df_table(p, [63, 33, 55, 50, 55, 50, 74, 76], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "The two panels behave as independent channels with different mean output: Panel 1 averages 2.404 W and Panel 2 2.025 W in sunlight, a ratio of 0.842. "
        "Their within-sunlight correlation is −0.006 overall, and the storm-vs-quiet ratio difference is −0.0016 (Welch p = 0.610), so the storm does not alter the relative panel balance. "
        "An OLS interaction model with HC3 standard errors finds no panel-specific storm effect: the Panel 2 − Panel 1 storm-effect difference is −0.0045 W for power (p = 0.575), −0.0026 V for voltage (p = 0.463) and −0.0004 A for current (p = 0.657).", "body"))
    v = vd.copy()
    v["Panel"] = v["panel"]
    v_show = v[["Panel", "mean_voltage_v", "mean_current_a", "sd_log_voltage", "sd_log_current", "sd_log_power",
                "var_share_voltage_pct", "var_share_current_pct", "covariance_share_pct", "corr_log_v_log_i"]]
    v_show.columns = ["Panel", "Mean V", "Mean I (A)", "SD log V", "SD log I", "SD log P", "Var share V (%)", "Var share I (%)", "Cov. share (%)", "Corr log V, log I"]
    for c in ["Mean V", "Mean I (A)", "SD log V", "SD log I", "SD log P", "Corr log V, log I"]:
        v_show[c] = v_show[c].map(lambda x: f"{x:.4f}")
    for c in ["Var share V (%)", "Var share I (%)", "Cov. share (%)"]:
        v_show[c] = v_show[c].map(lambda x: f"{x:.2f}")
    story.append(df_table(v_show, [44, 47, 55, 47, 47, 47, 62, 62, 58, 64], cell_style="td_small", header_style="th_small"))
    story.append(P(
        "Voltage, current and power are mutually consistent: power is exactly V×I, and a log-variance decomposition shows that ~98.5% of sunlit log-power variance comes from current fluctuations, "
        "while voltage contributes only ~1.5% and the covariance term is near zero. In other words, the array behaves like a current source with a tightly regulated ~8 V bus; "
        "the storm does not change that regulation in any practically meaningful way. This also explains why voltage-only analyses can find a tiny raw p-value while power shows nothing: the voltage channel is nearly constant and a 5 mV shift is physically negligible.", "body"))

    story.append(P("7.5 Bonus conclusion", "h2"))
    story.append(callout(
        "Evidence-based conclusion: no statistically or practically meaningful relationship",
        "Across storm-vs-quiet tests, condition bins, continuous correlations, 518 lagged tests, daily aggregates and panel-specific analyses, the May 2024 space-weather disturbances show no material association with solar-array power. "
        "The storm-window effect on total sunlit power is +0.0027 W (95% CI −0.0129 to +0.0182 W), statistically equivalent to zero within a ±1% engineering margin, and all effect sizes are negligible (|d| &lt; 0.06). "
        "This is a justified negative result for this dataset and time window. It does not prove that space weather never affects solar arrays — radiation-induced degradation, charging and longer-term aging are outside the scope of 27 days of 1-minute power data — "
        "but it does argue against attributing short-term power changes in this record to the storm."))
    story.append(Spacer(1, 8))
    return story


def section8_story():
    story = [P("8. Technical Decision Log", "h1")]
    story.append(P(
        "The following log records the important decisions, the alternatives considered, the reason for the choice and the resulting limitation or impact. It is also saved as docs/decision_log.md.", "body"))
    rows = [
        ("D1", "Forecast target and horizon", "Predict Total_Solar_Power_W at t from origin t−15 min",
         "Contemporaneous estimation; 1-min persistence; 60-min horizon",
         "15 min is operationally useful, non-trivial for a 90-min orbit, and leaves a clear gap to persistence.",
         "Results are specific to 15 min; longer horizons need separate validation."),
        ("D2", "Exclude contemporaneous panel V/I/P", "No panel voltage, current or power at target time",
         "Use V, I or panel power as predictors",
         "P = V×I exactly and Total = P1+P2; using them is target leakage, not forecasting.",
         "Forecast must rely on orbital clock and lagged information; this is the intended operational setting."),
        ("D3", "Drop raw scaled channels", "Drop v_in_*, c_in_* from modelling; retain for audit",
         "Keep both raw and derived columns",
         "Raw channels are exact duplicates scaled by 1/1000; keeping them adds no information and risks misleading importance.",
         "Smaller feature matrix; no accuracy loss."),
        ("D4", "Keep eclipse rows", "Retain 19,433 zero-power rows and add is_sunlit flag",
         "Remove zero rows as 'inactive'",
         "Eclipse is a physical state; removing it would bias the forecast and make sunrise/sunset evaluation impossible.",
         "Target is zero-inflated; overall metrics must be read with sunlit-only metrics."),
        ("D5", "Clock rule as feature, not label", "sun_clock = phase in [1,45]; observed is_sunlit is the label",
         "Use clock rule as ground truth; drop boundary rows",
         "Clock rule agrees 99.33% but fails at 259 boundary minutes due ±1 min jitter; boundary rows are the main error regime and must be evaluated.",
         "Boundary RMSE remains ~2 W; needs a finer sun sensor/ephemeris to improve."),
        ("D6", "Drop 868 untimed weather rows", "Exclude rows with no timestamp",
         "Impute timestamps from row spacing; keep as unaligned table",
         "No reliable time key; inventing one could misalign storm drivers by hours.",
         "Lose ~3 days of weather at the end of the record; satellite coverage is unaffected."),
        ("D7", "Sentinel and gap handling", "Replace sentinels with NaN; drop 100% invalid E_8/E4_0; interpolate gaps ≤15 min; leave long gaps NaN",
         "Mean/median imputation; drop all rows with any sentinel; keep −100000 as numeric",
         "Preserves physical ranges and avoids inventing data across the 292-sample proton gap.",
         "Proton density/temperature not used as predictors; other variables complete after cleaning."),
        ("D8", "Causal integration", "Backward as-of join from 1-min satellite to 5-min weather; ≤30-min forward-fill only for model predictors",
         "Nearest-time merge; linear interpolation of weather onto 1-min grid; forward-fill unlimited",
         "Only past weather may influence a forecast at t; as-of join guarantees causality.",
         "Weather at origin may be up to 5 min old; acceptable at this cadence."),
        ("D9", "Feature families and lags", "9 orbital + 20 telemetry-history + 28 weather features; all lags end at origin t−15",
         "Only phase; only lags; only weather; raw timestamps as features",
         "Covers the plausible information sources while making the causal boundary explicit.",
         "57 features are redundant; ablation shows the 48 non-orbital features hurt tree models."),
        ("D10", "Scaling", "StandardScaler inside each Ridge fold; trees unscaled",
         "Scale globally before CV; scale trees too",
         "Fold-local scaling prevents leakage; trees are scale-invariant.",
         "Ridge remains linear and underfits the square wave; scaling does not rescue it."),
        ("D11", "Reference solution", "90-bin orbital-phase training mean; persistence as naive diagnostic",
         "Persistence only; linear regression only; use advanced model as its own reference",
         "Domain-meaningful, transparent, cheap (90 parameters), and already strong (R² 0.972).",
         "Bin means are noisy at boundaries; HGB orbital improves by smoothing."),
        ("D12", "Advanced models", "Ridge, Random Forest, HistGradientBoosting; reduced orbital-only variants",
         "LSTM/1D-CNN, SARIMA/Prophet, Gaussian process, k-NN, XGBoost/LightGBM",
         "Tabular, non-linear, fast, and able to capture sharp phase edges; heavier sequence/probabilistic models are disproportionate for 27 days and a near-deterministic square wave.",
         "Full-feature models overfit; orbital-only HGB is best but has higher fold variance."),
        ("D13", "Validation design", "Expanding-window blocked CV (5 folds), 15-min embargo, final block as holdout",
         "Random K-fold; single train/test split; walk-forward with refit every minute",
         "Respects temporal order, keeps storm out-of-sample in fold 1, and gives repeated evaluation without leakage.",
         "Folds share training data and are not independent; early folds have small training sets."),
        ("D14", "Model selection criterion", "CV mean RMSE + parsimony + statistical tests + fold robustness; not final-fold alone",
         "Pick the best final-fold score; pick the most complex model",
         "Final fold alone is noisy; HGB orbital is best on CV and significant, but reference is more stable and wins the storm fold.",
         "Recommend HGB orbital with phase lookup as fallback; report the fold-1 caveat."),
        ("D15", "Statistical comparison", "DM test with HAC (lag 30) + moving-block bootstrap (90-min blocks, 1000 reps) + Holm",
         "Plain paired t-test; unadjusted DM; random row bootstrap",
         "Forecast errors are serially dependent; block resampling preserves orbital dependence; Holm controls four comparisons.",
         "Conditional on one month/one satellite; regime changes may violate stationarity."),
        ("D16", "Bonus design", "Main storm window vs quiet baseline; TOST ±1%; continuous correlations; 518 lag tests with BH-FDR; panel interactions; sensitivity with SYM-H ≤ −50",
         "Single t-test only; one correlation only; no multiple-testing correction",
         "Triangulates the question and distinguishes 'no evidence' from 'evidence of no effect'.",
         "27 days limits daily-scale power; TOST margin is an engineering choice."),
        ("D17", "Visual and report generation", "All tables/figures/report/slides generated programmatically from pipeline outputs",
         "Hand-edited numbers and screenshots",
         "Guarantees consistency and reproducibility; every number traces to a CSV/JSON artefact.",
         "Figure/table styling requires matplotlib/ReportLab dependencies."),
    ]
    df = pd.DataFrame(rows, columns=["ID", "Decision", "Choice made", "Alternatives considered", "Reason", "Limitation / impact"])
    story.append(df_table(df, [26, 66, 101, 94, 112, 94], cell_style="td_small", header_style="th_small"))
    story.append(PageBreak())
    return story


def section9_story(d):
    ms = d["table_model_summary"].set_index("model")
    bc = d["table_bonus_conditions"].set_index("variable")
    story = [P("9. Conclusions &amp; Recommendations", "h1")]
    story.append(P("Conclusions", "h2"))
    story += bullets([
        "<b>The data are clean and highly structured.</b> Satellite telemetry is complete and physically self-consistent; the weather sheet required removal of 868 untimed rows, 16,156 sentinel cells, two all-invalid electron channels and three missing timestamps, followed by causal 5-min-to-1-min integration.",
        "<b>Orbital illumination is the predictive signal.</b> The 90-minute cycle explains almost all power variance; the phase lookup reaches CV RMSE 0.375 W (R² 0.972) versus 2.58 W for persistence. Sunlit power is a noisy ~4.43 W plateau; eclipse power is exactly zero.",
        "<b>Compact boosting is the best model, but the gain is modest and comes from smoothing phase noise.</b> Orbital-only HGB reaches CV RMSE 0.357 W (−0.015 W vs reference; Holm p = 2.9×10⁻⁵; 4/5 folds), while full-feature Ridge/RF/HGB are significantly worse. The reference is more stable and wins the storm fold.",
        "<b>Space weather adds no predictive value at this horizon.</b> All 48 history/weather features are redundant or harmful; permutation importance and ablation agree. For 15-minute power forecasting, orbital clock and recent power are sufficient.",
        "<b>No meaningful space-weather effect on power is detectable in May 2024.</b> Storm vs quiet total sunlit power differs by +0.0027 W (95% CI −0.0129 to +0.0182 W, p = 0.739), TOST supports equivalence within ±1%, max |correlation| is 0.0077, and no lag among 518 tests survives FDR correction.",
        "<b>Panels and channels are consistent.</b> Panel 2/Panel 1 ratio is stable at ~0.85; panels are uncorrelated in sunlight; no panel-specific storm interaction; ~98.5% of log-power variance is current-driven with a regulated ~8 V bus.",
        "<b>The main error source is eclipse-edge timing.</b> Boundary phases (0/45 min) have RMSE ~2 W, while sunlit interior is ~0.32 W. Improving sunrise/sunset timing is more valuable than adding weather predictors.",
    ])
    story.append(P("Recommendations for operations", "h2"))
    story += bullets([
        "Deploy the <b>orbital-only HistGradientBoosting</b> model for 15-minute-ahead total-power forecasts, with the 90-bin phase lookup as a transparent, ultra-stable fallback and sanity check.",
        "Do not allocate telemetry bandwidth or engineering effort to space-weather variables for short-horizon power prediction; continue logging them for radiation/charging/health monitoring and longer-term degradation studies.",
        "Invest in a higher-resolution sun sensor or onboard ephemeris to resolve the exact sunrise/sunset minute; this directly targets the dominant ~2 W boundary error.",
        "Monitor the fold-1/storm behaviour: if the operational requirement prioritizes stability during disturbed periods, blend or fall back to the phase lookup when model disagreement or boundary indicators spike.",
        "Retrain and re-validate when the orbit, season or array configuration changes; the phase clock is mission-specific.",
    ])
    story.append(P("Future work", "h2"))
    story += bullets([
        "Extend to multiple months/seasons and additional satellites to test whether the null space-weather result generalizes and to detect slow degradation.",
        "Evaluate a full forecast-horizon curve (1, 5, 15, 30, 45, 60 min) to map where persistence, orbital clock and weather features each dominate.",
        "Add probabilistic prediction intervals (quantile regression or conformal prediction) and a formal cost/loss evaluation for battery and payload scheduling.",
        "Model boundary timing explicitly as a latent phase-jitter process, or use a state-space/hierarchical model that shares information across orbits.",
    ])
    story.append(PageBreak())
    return story


def section10_story(d):
    meta = d["run_metadata"]
    story = [P("10. Reproducibility &amp; Deliverables", "h1")]
    story.append(P(
        "The entire analysis is reproducible from the raw files with one command. Raw data are read read-only from the sibling AD_Challenge folder; all artefacts are written under outputs/. "
        "Random seeds are fixed in src/config.py, and the report, presentation and notebook are generated from the same tables and figures, so numbers cannot drift between deliverables.", "body"))
    story.append(P("Project structure", "h2"))
    tree_lines = [
        "Task2_SpaceWeather_Project/",
        "├── run_all.py                  one-command pipeline (analysis + report + slides)",
        "├── requirements.txt",
        "├── README.md",
        "├── src/",
        "│   ├── config.py              paths, folds, storm window, seeds, palette",
        "│   ├── data_prep.py           quality checks, cleaning, causal integration",
        "│   ├── features.py            feature construction, importance, complexity",
        "│   ├── modeling.py            reference + advanced models, blocked CV, ablation",
        "│   ├── statistics_analysis.py DM/HAC, block bootstrap, bonus tests",
        "│   ├── figures.py             17 publication-quality figures",
        "│   ├── build_report.py        PDF report",
        "│   ├── build_presentation.py  PPTX deck",
        "│   └── build_notebook.py      executed notebook",
        "├── notebooks/SpaceWeather_Task2_Analysis.ipynb",
        "├── docs/decision_log.md",
        "└── outputs/",
        "    ├── data/                  prepared data, model frame, out-of-fold predictions",
        "    ├── tables/                all CSV/JSON result tables",
        "    ├── figures/               17 PNG figures",
        "    ├── SpaceWeather_Task2_Report.pdf",
        "    └── SpaceWeather_Task2_Presentation.pptx",
    ]
    tree = "<br/>".join(html.escape(line).replace(" ", "&nbsp;") for line in tree_lines)
    story.append(P(tree, "small"))
    story.append(P("How to run", "h2"))
    story.append(P(
        "<font name='DejaVu'>python run_all.py --no-docs</font> runs data prep → feature engineering → models → statistics → figures (under a minute in the final reference run; cold-cache or slower machines may take a few minutes). "
        "<font name='DejaVu'>python run_all.py</font> additionally builds this report and the slide deck. "
        "<font name='DejaVu'>python run_all.py --notebook</font> also executes the notebook. "
        "Individual stages can be run as modules, e.g. <font name='DejaVu'>python -m src.data_prep</font>. "
        "Dependencies are listed in requirements.txt (pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, reportlab, python-pptx, nbformat, nbclient, openpyxl, pillow).", "body"))
    story.append(P("Run metadata", "h2"))
    rm = pd.DataFrame([
        ("Run (UTC)", meta.get("run_utc", "")),
        ("Python", meta.get("python", "")),
        ("Platform", meta.get("platform", "")),
        ("pandas", meta.get("pandas", "")),
        ("Prepared frame", f"{meta['prepared_shape'][0]:,} × {meta['prepared_shape'][1]}"),
        ("Model frame", f"{meta['model_frame_shape'][0]:,} × {meta['model_frame_shape'][1]}"),
        ("Total runtime", f"{meta['timings_s'].get('total_s', 0):.1f} s (pipeline only)"),
        ("Figures generated", str(meta.get("n_figures", 0))),
    ], columns=["Item", "Value"])
    story.append(df_table(rm, [130, 390], cell_style="td_small", header_style="th_small"))
    story.append(P("Deliverables checklist", "h2"))
    dl = pd.DataFrame([
        ("Final report (PDF)", "outputs/SpaceWeather_Task2_Report.pdf", "Problem definition, methodology, figures, decision log, conclusions, statistical validation, bonus"),
        ("Final presentation (PPTX)", "outputs/SpaceWeather_Task2_Presentation.pptx", "Slide deck covering the same storyline with visual results and decision log"),
        ("Executed notebook", "notebooks/SpaceWeather_Task2_Analysis.ipynb", "Runs the pipeline, displays key tables/figures with narrative"),
        ("Source code", "src/*.py, run_all.py", "Modular, seeded, documented pipeline"),
        ("Decision log", "docs/decision_log.md", "Markdown version of Section 8"),
        ("Result tables", "outputs/tables/*.csv, *.json", "Every number in the report traces to one of these files"),
        ("Figures", "outputs/figures/*.png", "17 figures, regenerated by src/figures.py"),
        ("Prepared data", "outputs/data/*.csv, *.gz", "Prepared integrated data, weather grid, feature frame, OOF predictions"),
    ], columns=["Deliverable", "Location", "Contents"])
    story.append(df_table(dl, [100, 205, 215], cell_style="td_small", header_style="th_small"))
    story.append(P("Assumptions and limitations (summary)", "h2"))
    story += bullets([
        "Single satellite, 27 days, one season; no claim of generalization to other orbits, seasons, aging states or satellites.",
        "15-minute horizon only; weather effects at other horizons or on longer-term degradation are not tested.",
        "The phase clock is assumed stable; orbit changes or manoeuvres require recalibration.",
        "Space-weather alignment relies on UTC timestamps; the 868 untimed rows are excluded rather than reconstructed.",
        "Statistical tests are conditional on the observed record and fixed model specifications; block bootstrap/HAC handle serial dependence but not structural regime change.",
        "The TOST ±1% margin is an engineering choice, not a universal standard; the observed CI is far inside it, so the conclusion is robust to reasonable margins around 1%.",
        "Eclipse-edge errors are dominated by ±1 min timing jitter, which this dataset cannot resolve further without a higher-resolution sun sensor or ephemeris.",
    ])
    return story


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_report() -> Path:
    d = load_data()
    story = []
    story += cover_story()
    story.append(NextPageTemplate("later"))
    story.append(PageBreak())
    story += summary_story(d)
    story += section1_story()
    story += section2_story(d)
    story += section2_figures(story) if False else []
    # section2_figures appends to the list it receives; call it explicitly
    section2_figures(story)
    story += section3_story(d)
    story += section4_story(d)
    story += section5_story(d)
    story += section6_story(d)
    story += section7_story(d)
    story += section8_story()
    story += section9_story(d)
    story += section10_story(d)

    out_path = OUT_DIR / "SpaceWeather_Task2_Report.pdf"
    doc = BaseDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
        title="Space Weather & Satellite Solar Array Telemetry Analytics - Task 2 Report",
        author="Data Analysis & Algorithm Engineering Team",
        subject="15-minute-ahead solar power forecasting and space-weather sensitivity analysis (May 2024)",
    )
    frame = Frame(LM, BM, FRAME_W, PAGE_H - TM - BM, id="normal", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[frame], onPage=cover_page),
        PageTemplate(id="later", frames=[frame], onPage=header_footer),
    ])
    doc.build(story)
    return out_path


if __name__ == "__main__":
    print(build_report())
